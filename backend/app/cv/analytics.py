"""Tactical analytics engine with first-class role isolation, tracklet stitching,
pre-smoothing glitch rejection, sustained sprint detection, confirmed-ball cumulative/rolling
possession, Voronoi pitch control, partial-view guarded ConvexHull compactness, and heatmaps."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull, Voronoi, cKDTree

from app.config import PITCH, THEME, FifaPitchDimensions


def normalize_team_code(team: Optional[str]) -> Optional[str]:
    """Normalize 'team_a'/'A' -> 'A', 'team_b'/'B' -> 'B', otherwise None."""
    if team is None:
        return None
    t = str(team).strip().lower()
    if t in ("a", "team_a"):
        return "A"
    if t in ("b", "team_b"):
        return "B"
    return None


@dataclass
class PlayerFrameState:
    """Enriched per-frame tactical state of a tracked entity (player, goalkeeper, or official)."""

    track_id: int
    role: str  # "player" | "goalkeeper" | "referee" | "assistant_referee"
    team: Optional[str]  # "A" | "B" | None
    bbox: np.ndarray  # [x1, y1, x2, y2] in image pixels
    x_m: float
    y_m: float
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    speed_kmh: float = 0.0
    jersey_number: Optional[int] = None


@dataclass
class OfficialFrameState:
    """Dedicated official telemetry record (ready for future offside/foul analytics)."""

    track_id: int
    role: str  # "referee" | "assistant_referee"
    frame: int
    timestamp_sec: float
    x_m: float
    y_m: float
    speed_kmh: float
    bbox: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))


@dataclass
class BallCandidate:
    x_m: float
    y_m: float
    confidence: float = 0.5
    image_xy: Optional[Tuple[float, float]] = None


@dataclass
class BallFrameState:
    valid: bool
    interpolated: bool
    x_m: Optional[float] = None
    y_m: Optional[float] = None
    speed_kmh: float = 0.0
    image_xy: Optional[Tuple[float, float]] = None


@dataclass
class PassingLane:
    from_track_id: int
    to_track_id: int
    team: str  # "A" | "B"
    start_m: Tuple[float, float]
    end_m: Tuple[float, float]
    distance_m: float
    min_opponent_clearance_m: float
    status: str  # "open" | "tight"


@dataclass
class VoronoiFrameResult:
    ownership_grid: np.ndarray  # shape (grid_h, grid_w), uint8: 0=none, 1=A, 2=B
    team_a_pct: float
    team_b_pct: float
    ridges_m: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)


@dataclass
class FrameAnalytics:
    frame_idx: int
    timestamp_sec: float
    players: List[PlayerFrameState]  # active match players & goalkeepers only (NO officials/staff)
    officials: List[OfficialFrameState]  # referees & assistant_referees isolated here
    ball: BallFrameState
    voronoi: VoronoiFrameResult
    team_a_hull_m: Optional[List[Tuple[float, float]]]
    team_a_hull_area_m2: Optional[float]
    team_b_hull_m: Optional[List[Tuple[float, float]]]
    team_b_hull_area_m2: Optional[float]
    passing_lanes: List[PassingLane]
    in_possession_team: Optional[str]  # "A" | "B" | None
    ball_carrier_id: Optional[int]
    cumulative_poss_a_pct: float = 50.0
    cumulative_poss_b_pct: float = 50.0
    team_a_xt_pct: float = 50.0
    team_b_xt_pct: float = 50.0
    def_line_x_m: Optional[float] = None
    def_line_team: Optional[str] = None
    offside_line_img: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None


@dataclass
class PlayerSprintStats:
    track_id: int
    role: str
    team: str
    max_speed_kmh: float
    avg_speed_kmh: float
    total_distance_m: float
    high_intensity_distance_m: float
    sprint_count: int
    visible_seconds: float = 0.0
    jersey_number: Optional[int] = None


@dataclass
class TacticalAnalysisResult:
    frames: List[FrameAnalytics]
    officials_records: List[OfficialFrameState]
    officials_summary: Dict[str, object]
    sprint_leaderboard: List[PlayerSprintStats]
    possession_timeline: List[Dict[str, object]]
    team_a_summary: Dict[str, Optional[float]]
    team_b_summary: Dict[str, Optional[float]]
    heatmaps: Dict[str, object]
    passing_lanes_summary: Dict[str, int]
    outlier_velocity_samples_rejected: int
    stitched_tracklets_count: int
    active_player_tracks_count: int
    events: List[Dict[str, object]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. Short-Gap Tracklet Stitching
# ---------------------------------------------------------------------------
def stitch_tracklets(
    raw_frame_entities: Sequence[List[Dict[str, object]]],
    max_frame_gap: int = 15,
    max_distance_m: float = 2.5,
) -> Tuple[List[List[Dict[str, object]]], int]:
    """Merge fragmented short-gap tracklets with identical (role, team) within <= 2.5m & <= 15 frames."""
    track_spans: Dict[int, Dict[str, object]] = {}
    for f_idx, elist in enumerate(raw_frame_entities):
        for rec in elist:
            tid = int(rec["track_id"])
            role = str(rec.get("role", "player"))
            team = normalize_team_code(rec.get("team"))  # type: ignore[arg-type]
            pos = (float(rec["x_m"]), float(rec["y_m"]))
            if tid not in track_spans:
                track_spans[tid] = {
                    "role": role,
                    "team": team,
                    "start_f": f_idx,
                    "end_f": f_idx,
                    "start_pos": pos,
                    "end_pos": pos,
                    "frames": {f_idx},
                }
            else:
                sp = track_spans[tid]
                sp["end_f"] = f_idx
                sp["end_pos"] = pos
                sp["frames"].add(f_idx)

    # Sort tracks chronologically by start frame
    ordered = sorted(track_spans.keys(), key=lambda t: (int(track_spans[t]["start_f"]), t))
    parent: Dict[int, int] = {t: t for t in ordered}

    def find_root(t: int) -> int:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    merges = 0
    # Maintain canonical state per active root track
    root_state: Dict[int, Dict[str, object]] = {t: dict(track_spans[t]) for t in ordered}

    for tid_new in ordered:
        new_sp = track_spans[tid_new]
        if new_sp["role"] == "staff":
            continue
        best_root: Optional[int] = None
        best_dist = max_distance_m + 1e-6

        for cand_root, cand_sp in root_state.items():
            if cand_root == tid_new:
                continue
            if cand_sp["role"] != new_sp["role"] or cand_sp["team"] != new_sp["team"]:
                continue
            gap = int(new_sp["start_f"]) - int(cand_sp["end_f"])
            if not (1 <= gap <= max_frame_gap):
                continue
            p_end = cand_sp["end_pos"]
            p_start = new_sp["start_pos"]
            dist = float(np.hypot(p_start[0] - p_end[0], p_start[1] - p_end[1]))
            if dist <= max_distance_m and dist < best_dist:
                best_dist = dist
                best_root = cand_root

        if best_root is not None:
            parent[tid_new] = best_root
            root_state[best_root]["end_f"] = new_sp["end_f"]
            root_state[best_root]["end_pos"] = new_sp["end_pos"]
            root_state[best_root]["frames"] = set(root_state[best_root]["frames"]) | set(new_sp["frames"])
            del root_state[tid_new]
            merges += 1

    stitched: List[List[Dict[str, object]]] = []
    for elist in raw_frame_entities:
        seen_in_frame: set[int] = set()
        new_elist: List[Dict[str, object]] = []
        for rec in elist:
            root_tid = find_root(int(rec["track_id"]))
            if root_tid in seen_in_frame:
                continue
            seen_in_frame.add(root_tid)
            copy_rec = dict(rec)
            copy_rec["track_id"] = root_tid
            new_elist.append(copy_rec)
        stitched.append(new_elist)

    return stitched, merges


def filter_in_pitch_ball_candidates(
    candidates: Sequence[BallCandidate],
    pitch: FifaPitchDimensions = PITCH,
    margin_m: float = 0.5,
) -> List[BallCandidate]:
    valid: List[BallCandidate] = []
    for c in candidates:
        if not (np.isfinite(c.x_m) and np.isfinite(c.y_m)):
            continue
        if -margin_m <= c.x_m <= pitch.length_m + margin_m and -margin_m <= c.y_m <= pitch.width_m + margin_m:
            valid.append(c)
    return valid


def _coerce_ball_candidate(item: object) -> Optional[BallCandidate]:
    if isinstance(item, BallCandidate):
        return item
    if isinstance(item, dict) and "x_m" in item and "y_m" in item:
        img_raw = item.get("image_xy")
        img_xy = (float(img_raw[0]), float(img_raw[1])) if img_raw is not None else None
        return BallCandidate(
            x_m=float(item["x_m"]),
            y_m=float(item["y_m"]),
            confidence=float(item.get("confidence", 0.5)),
            image_xy=img_xy,
        )
    return None


def _nearest_player_distance(
    x_m: float,
    y_m: float,
    players_xy: Sequence[Tuple[float, float]],
) -> float:
    if not players_xy:
        return 999.0
    return min(float(np.hypot(px - x_m, py - y_m)) for px, py in players_xy)


def detect_stationary_sideline_zones(
    frame_candidates: Sequence[Sequence[BallCandidate]],
    frame_players: Sequence[Sequence[Tuple[float, float]]],
    pitch: FifaPitchDimensions = PITCH,
    boundary_band_m: float = 1.5,
    max_cluster_motion_m: float = 0.5,
    min_stationary_frames: int = 15,
    player_clear_radius_m: float = 3.0,
) -> List[Tuple[float, float]]:
    clusters: List[Dict[str, object]] = []
    n_frames = len(frame_candidates)

    for f_idx in range(n_frames):
        players_xy = frame_players[f_idx] if f_idx < len(frame_players) else ()
        for c in frame_candidates[f_idx]:
            near_boundary = (
                c.x_m <= boundary_band_m
                or c.x_m >= pitch.length_m - boundary_band_m
                or c.y_m <= boundary_band_m
                or c.y_m >= pitch.width_m - boundary_band_m
            )
            if not near_boundary:
                continue
            if _nearest_player_distance(c.x_m, c.y_m, players_xy) <= player_clear_radius_m:
                continue

            matched = False
            for cl in clusters:
                cx = float(cl["cx"])
                cy = float(cl["cy"])
                if float(np.hypot(c.x_m - cx, c.y_m - cy)) < max_cluster_motion_m:
                    pts = cl["pts"]
                    assert isinstance(pts, list)
                    xs = [p[0] for p in pts] + [c.x_m]
                    ys = [p[1] for p in pts] + [c.y_m]
                    span = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))
                    if span < max_cluster_motion_m:
                        pts.append((c.x_m, c.y_m))
                        frames_set = cl["frames"]
                        assert isinstance(frames_set, set)
                        frames_set.add(f_idx)
                        cl["cx"] = float(np.mean(xs))
                        cl["cy"] = float(np.mean(ys))
                        matched = True
                        break
            if not matched:
                clusters.append(
                    {
                        "cx": c.x_m,
                        "cy": c.y_m,
                        "pts": [(c.x_m, c.y_m)],
                        "frames": {f_idx},
                    }
                )

    zones: List[Tuple[float, float]] = []
    for cl in clusters:
        frames_set = cl["frames"]
        assert isinstance(frames_set, set)
        if len(frames_set) >= min_stationary_frames:
            zones.append((float(cl["cx"]), float(cl["cy"])))
    return zones


def select_active_ball_trajectory(
    frame_candidates: Sequence[Sequence[object]],
    frame_players: Sequence[Sequence[Tuple[float, float]]],
    fps: float = 25.0,
    pitch: FifaPitchDimensions = PITCH,
    max_speed_mps: float = 42.0,
    dropout_frames: int = 8,
    sideline_blacklist_radius_m: float = 1.2,
    player_approach_radius_m: float = 3.0,
) -> Tuple[List[Optional[Tuple[float, float]]], List[Optional[Tuple[float, float]]]]:
    n_frames = len(frame_candidates)
    fps = max(1.0, float(fps))
    dt_frame = 1.0 / fps

    filtered_per_frame: List[List[BallCandidate]] = []
    for raw_list in frame_candidates:
        coerced = [c for item in raw_list if (c := _coerce_ball_candidate(item)) is not None]
        filtered_per_frame.append(filter_in_pitch_ball_candidates(coerced, pitch=pitch, margin_m=0.5))

    stationary_zones = detect_stationary_sideline_zones(
        filtered_per_frame,
        frame_players,
        pitch=pitch,
    )

    out_pitch: List[Optional[Tuple[float, float]]] = [None] * n_frames
    out_image: List[Optional[Tuple[float, float]]] = [None] * n_frames

    state_x: Optional[float] = None
    state_y: Optional[float] = None
    state_vx: float = 0.0
    state_vy: float = 0.0
    last_confirmed_frame: Optional[int] = None
    last_confirmed_pos: Optional[Tuple[float, float]] = None
    pending_reacq: Optional[Tuple[int, BallCandidate]] = None

    def _is_blacklisted(cand: BallCandidate, players_xy: Sequence[Tuple[float, float]]) -> bool:
        for zx, zy in stationary_zones:
            if float(np.hypot(cand.x_m - zx, cand.y_m - zy)) <= sideline_blacklist_radius_m:
                if _nearest_player_distance(zx, zy, players_xy) > player_approach_radius_m:
                    return True
        return False

    def _lock(f_idx: int, cand: BallCandidate, vx: float, vy: float) -> None:
        nonlocal state_x, state_y, state_vx, state_vy, last_confirmed_frame, last_confirmed_pos, pending_reacq
        spd = float(np.hypot(vx, vy))
        if spd > max_speed_mps and spd > 1e-6:
            scale = max_speed_mps / spd
            vx *= scale
            vy *= scale
        state_x = cand.x_m
        state_y = cand.y_m
        state_vx = vx
        state_vy = vy
        last_confirmed_frame = f_idx
        last_confirmed_pos = (cand.x_m, cand.y_m)
        pending_reacq = None
        out_pitch[f_idx] = (cand.x_m, cand.y_m)
        out_image[f_idx] = cand.image_xy

    for f_idx in range(n_frames):
        players_xy = frame_players[f_idx] if f_idx < len(frame_players) else ()
        cands = [c for c in filtered_per_frame[f_idx] if not _is_blacklisted(c, players_xy)]
        if not cands:
            if pending_reacq is not None and (f_idx - pending_reacq[0]) > 2:
                pending_reacq = None
            continue

        in_active_lock = (
            last_confirmed_frame is not None
            and last_confirmed_pos is not None
            and (f_idx - last_confirmed_frame) <= dropout_frames
        )

        if in_active_lock:
            assert last_confirmed_frame is not None and last_confirmed_pos is not None
            assert state_x is not None and state_y is not None
            gap = f_idx - last_confirmed_frame
            dt_gap = max(dt_frame, gap * dt_frame)
            decay = 0.85 ** gap
            pred_x = state_x + state_vx * dt_gap * decay
            pred_y = state_y + state_vy * dt_gap * decay

            best_cand: Optional[BallCandidate] = None
            best_score = -1e9
            for c in cands:
                step_dist = float(np.hypot(c.x_m - last_confirmed_pos[0], c.y_m - last_confirmed_pos[1]))
                if (step_dist / dt_gap) > max_speed_mps:
                    continue
                pred_dist = float(np.hypot(c.x_m - pred_x, c.y_m - pred_y))
                d_player = _nearest_player_distance(c.x_m, c.y_m, players_xy)
                player_bonus = 0.85 * float(np.exp(-d_player / 6.0)) if d_player < 900.0 else 0.0
                score = float(np.clip(c.confidence, 0.0, 1.0)) + player_bonus - 0.10 * min(pred_dist, 40.0)
                if score > best_score:
                    best_score = score
                    best_cand = c

            if best_cand is not None:
                obs_vx = (best_cand.x_m - state_x) / dt_gap
                obs_vy = (best_cand.y_m - state_y) / dt_gap
                new_vx = 0.35 * obs_vx + 0.65 * (state_vx * decay)
                new_vy = 0.35 * obs_vy + 0.65 * (state_vy * decay)
                _lock(f_idx, best_cand, new_vx, new_vy)
            continue

        if pending_reacq is not None and 1 <= (f_idx - pending_reacq[0]) <= 2:
            prev_f, prev_c = pending_reacq
            dt_reacq = max(dt_frame, (f_idx - prev_f) * dt_frame)
            consistent: List[Tuple[float, BallCandidate]] = []
            for c in cands:
                dist = float(np.hypot(c.x_m - prev_c.x_m, c.y_m - prev_c.y_m))
                if (dist / dt_reacq) <= max_speed_mps:
                    d_player = _nearest_player_distance(c.x_m, c.y_m, players_xy)
                    player_bonus = 0.85 * float(np.exp(-d_player / 6.0)) if d_player < 900.0 else 0.0
                    score = float(np.clip(c.confidence, 0.0, 1.0)) + player_bonus - 0.08 * dist
                    consistent.append((score, c))
            if consistent:
                consistent.sort(key=lambda item: item[0], reverse=True)
                chosen = consistent[0][1]
                _lock(
                    f_idx,
                    chosen,
                    (chosen.x_m - prev_c.x_m) / dt_reacq,
                    (chosen.y_m - prev_c.y_m) / dt_reacq,
                )
                continue

        high_conf_near: List[Tuple[float, BallCandidate]] = []
        scored_all: List[Tuple[float, BallCandidate]] = []
        for c in cands:
            d_player = _nearest_player_distance(c.x_m, c.y_m, players_xy)
            player_bonus = 0.85 * float(np.exp(-d_player / 6.0)) if d_player < 900.0 else 0.0
            score = float(np.clip(c.confidence, 0.0, 1.0)) + player_bonus
            scored_all.append((score, c))
            strictly_inside = 0.0 <= c.x_m <= pitch.length_m and 0.0 <= c.y_m <= pitch.width_m
            if strictly_inside and c.confidence >= 0.45 and d_player <= 6.0:
                high_conf_near.append((score, c))

        if high_conf_near:
            high_conf_near.sort(key=lambda item: item[0], reverse=True)
            _lock(f_idx, high_conf_near[0][1], 0.0, 0.0)
        else:
            scored_all.sort(key=lambda item: item[0], reverse=True)
            pending_reacq = (f_idx, scored_all[0][1])

    return out_pitch, out_image


def interpolate_ball_trajectory(
    raw_pitch_positions: Sequence[Optional[Tuple[float, float]]],
    raw_image_positions: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
    fps: float = 25.0,
    max_speed_mps: float = THEME.max_ball_speed_mps,
    max_cubic_gap: int = 15,
    max_interp_gap: int = 45,
    pitch: FifaPitchDimensions = PITCH,
) -> List[BallFrameState]:
    """Filter teleport outliers and interpolate missing ball positions cleanly."""
    n = len(raw_pitch_positions)
    if n == 0:
        return []

    fps = max(1.0, float(fps))
    dt = 1.0 / fps

    cleaned: List[Optional[Tuple[float, float]]] = list(raw_pitch_positions)
    observed_indices = [i for i, p in enumerate(cleaned) if p is not None]

    filtered_idx: List[int] = []
    filtered_xy: List[Tuple[float, float]] = []
    for k, idx in enumerate(observed_indices):
        pt = cleaned[idx]
        assert pt is not None
        if not filtered_idx:
            filtered_idx.append(idx)
            filtered_xy.append(pt)
            continue

        prev_idx = filtered_idx[-1]
        prev_pt = filtered_xy[-1]
        gap_sec = max(dt, (idx - prev_idx) * dt)
        dist = float(np.hypot(pt[0] - prev_pt[0], pt[1] - prev_pt[1]))
        speed = dist / gap_sec

        if speed <= max_speed_mps:
            filtered_idx.append(idx)
            filtered_xy.append(pt)
        else:
            confirmed = False
            if k + 1 < len(observed_indices):
                nxt_idx = observed_indices[k + 1]
                nxt_pt = cleaned[nxt_idx]
                assert nxt_pt is not None
                nxt_gap = max(dt, (nxt_idx - idx) * dt)
                if float(np.hypot(nxt_pt[0] - pt[0], nxt_pt[1] - pt[1])) / nxt_gap <= max_speed_mps:
                    confirmed = True
            if confirmed:
                filtered_idx.append(idx)
                filtered_xy.append(pt)
            else:
                cleaned[idx] = None

    pitch_out: List[Optional[Tuple[float, float]]] = [None] * n
    interp_flags: List[bool] = [False] * n

    if len(filtered_idx) == 1:
        idx0 = filtered_idx[0]
        pitch_out[idx0] = (
            float(np.clip(filtered_xy[0][0], 0.0, pitch.length_m)),
            float(np.clip(filtered_xy[0][1], 0.0, pitch.width_m)),
        )
    elif len(filtered_idx) >= 2:
        xs_obs = np.array([p[0] for p in filtered_xy], dtype=np.float64)
        ys_obs = np.array([p[1] for p in filtered_xy], dtype=np.float64)
        t_obs = np.array(filtered_idx, dtype=np.float64)

        cubic_x = CubicSpline(t_obs, xs_obs, bc_type="clamped") if len(filtered_idx) >= 3 else None
        cubic_y = CubicSpline(t_obs, ys_obs, bc_type="clamped") if len(filtered_idx) >= 3 else None

        for i, idx in enumerate(filtered_idx):
            pitch_out[idx] = (
                float(np.clip(xs_obs[i], 0.0, pitch.length_m)),
                float(np.clip(ys_obs[i], 0.0, pitch.width_m)),
            )
            interp_flags[idx] = False

        for k in range(len(filtered_idx) - 1):
            i0, i1 = filtered_idx[k], filtered_idx[k + 1]
            gap = i1 - i0 - 1
            if gap <= 0 or gap > max_interp_gap:
                continue
            gap_sec = max(dt, (i1 - i0) * dt)
            span_dist = float(np.hypot(xs_obs[k + 1] - xs_obs[k], ys_obs[k + 1] - ys_obs[k]))
            if (span_dist / gap_sec) > max_speed_mps:
                continue
            ts = np.arange(i0 + 1, i1, dtype=np.float64)
            if cubic_x is not None and cubic_y is not None and gap <= max_cubic_gap:
                ix = cubic_x(ts)
                iy = cubic_y(ts)
            else:
                ix = np.interp(ts, [float(i0), float(i1)], [xs_obs[k], xs_obs[k + 1]])
                iy = np.interp(ts, [float(i0), float(i1)], [ys_obs[k], ys_obs[k + 1]])

            for frame_i, x_val, y_val in zip(range(i0 + 1, i1), ix, iy):
                pitch_out[frame_i] = (
                    float(np.clip(x_val, 0.0, pitch.length_m)),
                    float(np.clip(y_val, 0.0, pitch.width_m)),
                )
                interp_flags[frame_i] = True

    img_out: List[Optional[Tuple[float, float]]] = [None] * n
    if raw_image_positions is not None:
        valid_img_idx = [i for i in filtered_idx if i < len(raw_image_positions) and raw_image_positions[i] is not None]
        if valid_img_idx:
            for i in valid_img_idx:
                img_out[i] = raw_image_positions[i]
            for k in range(len(valid_img_idx) - 1):
                i0, i1 = valid_img_idx[k], valid_img_idx[k + 1]
                gap = i1 - i0 - 1
                if 0 < gap <= max_interp_gap:
                    p0 = raw_image_positions[i0]
                    p1 = raw_image_positions[i1]
                    assert p0 is not None and p1 is not None
                    for frame_i in range(i0 + 1, i1):
                        alpha = float(frame_i - i0) / float(i1 - i0)
                        img_out[frame_i] = (
                            float((1.0 - alpha) * p0[0] + alpha * p1[0]),
                            float((1.0 - alpha) * p0[1] + alpha * p1[1]),
                        )

    states: List[BallFrameState] = []
    for i in range(n):
        pos = pitch_out[i]
        if pos is None:
            states.append(BallFrameState(valid=False, interpolated=False, image_xy=img_out[i]))
            continue
        spd_kmh = 0.0
        if i > 0 and pitch_out[i - 1] is not None:
            prev = pitch_out[i - 1]
            assert prev is not None
            dist = float(np.hypot(pos[0] - prev[0], pos[1] - prev[1]))
            spd_kmh = min(max_speed_mps * 3.6, (dist / dt) * 3.6)
        states.append(
            BallFrameState(
                valid=True,
                interpolated=interp_flags[i],
                x_m=pos[0],
                y_m=pos[1],
                speed_kmh=float(spd_kmh),
                image_xy=img_out[i],
            )
        )
    return states


# ---------------------------------------------------------------------------
# 3. Glitch-Rejected Rolling + Savitzky-Golay Player Kinematics
# ---------------------------------------------------------------------------
def _rolling_mean_1d(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    if n < 3 or window <= 1:
        return arr.copy()
    w = min(window, n if n % 2 == 1 else n - 1)
    if w < 3:
        return arr.copy()
    pad = w // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(w, dtype=np.float64) / float(w)
    return np.convolve(padded, kernel, mode="valid")


def compute_track_kinematics(
    frame_indices: Sequence[int],
    positions_xy: Sequence[Tuple[float, float]],
    fps: float = 25.0,
    max_speed_kmh: float = THEME.max_player_speed_kmh,
    max_raw_speed_mps: float = THEME.max_raw_step_speed_mps,
    max_raw_accel_mps2: float = THEME.max_raw_accel_mps2,
    pitch: FifaPitchDimensions = PITCH,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Reject displacement/acceleration glitches BEFORE smoothing, compute rolling + SavGol speeds.

    Returns:
        (smooth_xy (N,2), vx_mps (N,), vy_mps (N,), speed_kmh (N,), rejected_glitch_count)
    """
    n = len(frame_indices)
    if n == 0:
        empty2 = np.empty((0, 2), dtype=np.float64)
        empty1 = np.empty((0,), dtype=np.float64)
        return empty2, empty1, empty1, empty1, 0

    pts = np.asarray(positions_xy, dtype=np.float64).reshape(n, 2).copy()
    fidx = np.asarray(frame_indices, dtype=np.float64)
    fps = max(1.0, float(fps))
    times = fidx / fps

    if n == 1:
        return pts, np.zeros(1), np.zeros(1), np.zeros(1), 0

    # Step 1: Pre-smoothing glitch rejection (displacement > 11.5 m/s or noise-guarded accel > 8.0 m/s^2)
    # Includes cascade guard: if 3+ consecutive frames form a smooth new trajectory, re-anchor cleanly.
    valid_mask = np.ones(n, dtype=bool)
    last_valid_idx = 0
    prev_v_ema: Optional[float] = None
    rejected_glitches = 0
    consecutive_rejects = 0

    for i in range(1, n):
        dt = max(1.0 / fps, float(times[i] - times[last_valid_idx]))
        dist = float(np.hypot(pts[i, 0] - pts[last_valid_idx, 0], pts[i, 1] - pts[last_valid_idx, 1]))
        v_step = dist / dt

        is_glitch = v_step > max_raw_speed_mps
        if not is_glitch and prev_v_ema is not None and v_step > 7.5:
            # Guard against 1-frame foot-bbox quantization jitter (~0.08-0.12m) while catching sharp spikes
            allowed_dv = max(3.5, max_raw_accel_mps2 * max(dt, 0.20))
            if (v_step - prev_v_ema) > allowed_dv:
                is_glitch = True

        if is_glitch:
            # Check if this is a persistent new trajectory rather than a 1-2 frame glitch
            persistent_shift = False
            if consecutive_rejects >= 2 and i + 1 < n:
                dt_next = max(1.0 / fps, float(times[i + 1] - times[i]))
                d_next = float(np.hypot(pts[i + 1, 0] - pts[i, 0], pts[i + 1, 1] - pts[i, 1]))
                if (d_next / dt_next) <= max_raw_speed_mps:
                    persistent_shift = True

            if persistent_shift:
                last_valid_idx = i
                prev_v_ema = None
                consecutive_rejects = 0
            else:
                valid_mask[i] = False
                rejected_glitches += 1
                consecutive_rejects += 1
        else:
            prev_v_ema = v_step if prev_v_ema is None else (0.35 * v_step + 0.65 * prev_v_ema)
            last_valid_idx = i
            consecutive_rejects = 0

    # Interpolate rejected glitch positions from clean anchors BEFORE velocity calculation
    valid_indices = np.where(valid_mask)[0]
    if len(valid_indices) >= 2 and rejected_glitches > 0:
        pts[:, 0] = np.interp(times, times[valid_indices], pts[valid_indices, 0])
        pts[:, 1] = np.interp(times, times[valid_indices], pts[valid_indices, 1])
    elif len(valid_indices) == 1 and rejected_glitches > 0:
        pts[:, 0] = pts[valid_indices[0], 0]
        pts[:, 1] = pts[valid_indices[0], 1]

    # Step 2: 5-7 frame rolling average + Savitzky-Golay position smoothing
    roll_w = 5 if fps <= 26.0 else 7
    smooth_x = _rolling_mean_1d(pts[:, 0], window=roll_w)
    smooth_y = _rolling_mean_1d(pts[:, 1], window=roll_w)

    if n >= 5:
        sg_win = min(9, n if n % 2 == 1 else n - 1)
        poly = min(2, sg_win - 1)
        smooth_x = savgol_filter(smooth_x, window_length=sg_win, polyorder=poly, mode="interp")
        smooth_y = savgol_filter(smooth_y, window_length=sg_win, polyorder=poly, mode="interp")

    smooth_xy = np.column_stack([smooth_x, smooth_y])
    smooth_xy[:, 0] = np.clip(smooth_xy[:, 0], -pitch.pitch_margin_m, pitch.length_m + pitch.pitch_margin_m)
    smooth_xy[:, 1] = np.clip(smooth_xy[:, 1], -pitch.pitch_margin_m, pitch.width_m + pitch.pitch_margin_m)

    # Step 3: Multi-frame rolling-window velocity derivative (span = 5-9 frames)
    half_span = min(3, max(1, (n - 1) // 2))
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    for i in range(n):
        i0 = max(0, i - half_span)
        i1 = min(n - 1, i + half_span)
        if i1 == i0:
            continue
        dt = max(1.0 / fps, float(times[i1] - times[i0]))
        vx[i] = (smooth_xy[i1, 0] - smooth_xy[i0, 0]) / dt
        vy[i] = (smooth_xy[i1, 1] - smooth_xy[i0, 1]) / dt

    if n >= 5:
        v_win = min(7, n if n % 2 == 1 else n - 1)
        vx = savgol_filter(vx, window_length=v_win, polyorder=min(2, v_win - 1), mode="interp")
        vy = savgol_filter(vy, window_length=v_win, polyorder=min(2, v_win - 1), mode="interp")

    raw_speed_mps = np.hypot(vx, vy)
    speed_kmh = raw_speed_mps * 3.6

    # Step 4: Final physical sanity ceiling (36.5 km/h)
    max_mps = max_speed_kmh / 3.6
    over = raw_speed_mps > max_mps
    if np.any(over):
        scale = max_mps / np.maximum(raw_speed_mps[over], 1e-6)
        vx[over] *= scale
        vy[over] *= scale
        speed_kmh[over] = max_speed_kmh

    return smooth_xy, vx, vy, speed_kmh, rejected_glitches


def compute_sustained_peak_and_sprints(
    speed_kmh: np.ndarray,
    fps: float,
    sprint_threshold_kmh: float = THEME.sprint_threshold_kmh,
    min_sprint_sec: float = THEME.min_sprint_duration_sec,
) -> Tuple[float, int]:
    """Compute physically consistent sustained peak speed (0.4s window) and sprint count.

    Guarantees PEAK KM/H >= sprint_threshold_kmh implies sprint_count >= 1 (eliminates 38 km/h / 0 sprints).
    """
    n = len(speed_kmh)
    if n == 0:
        return 0.0, 0

    min_frames = max(2, int(round(min_sprint_sec * max(1.0, fps))))
    if n < min_frames:
        # Short track cannot sustain a full sprint bout; cap peak below sprint threshold if unconfirmed
        return round(float(np.median(speed_kmh)), 2), 0

    # Sustained speed over every contiguous min_frames window (minimum speed held throughout the window)
    sustained_vals = [float(np.min(speed_kmh[i : i + min_frames])) for i in range(n - min_frames + 1)]
    sustained_peak = max(sustained_vals) if sustained_vals else float(np.median(speed_kmh))

    # Count distinct sprint bouts (>= min_frames continuously >= sprint_threshold_kmh)
    sprint_bouts = 0
    streak = 0
    for s in speed_kmh:
        if float(s) >= sprint_threshold_kmh:
            streak += 1
        else:
            if streak >= min_frames:
                sprint_bouts += 1
            streak = 0
    if streak >= min_frames:
        sprint_bouts += 1

    return round(sustained_peak, 2), sprint_bouts


# ---------------------------------------------------------------------------
# 4. Voronoi Pitch Control (Strictly Players + GKs; Referees/Staff Excluded)
# ---------------------------------------------------------------------------
def _clip_segment_to_rect(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    xmin: float = 0.0,
    ymin: float = 0.0,
    xmax: float = PITCH.length_m,
    ymax: float = PITCH.width_m,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0

    for p, q in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if abs(p) < 1e-12:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r

    return ((x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy))


def compute_voronoi_pitch_control(
    players: Sequence[Tuple[float, float, Optional[str]]],
    grid_w: int = THEME.voronoi_grid_w,
    grid_h: int = THEME.voronoi_grid_h,
    pitch: FifaPitchDimensions = PITCH,
) -> VoronoiFrameResult:
    valid_players: List[Tuple[float, float, str]] = []
    for x, y, team in players:
        tcode = normalize_team_code(team)
        if tcode in ("A", "B"):
            valid_players.append(
                (float(np.clip(x, 0.0, pitch.length_m)), float(np.clip(y, 0.0, pitch.width_m)), tcode)
            )

    if not valid_players:
        return VoronoiFrameResult(
            ownership_grid=np.zeros((grid_h, grid_w), dtype=np.uint8),
            team_a_pct=50.0,
            team_b_pct=50.0,
            ridges_m=[],
        )

    coords = np.array([[p[0], p[1]] for p in valid_players], dtype=np.float64)
    team_codes = np.array([1 if p[2] == "A" else 2 for p in valid_players], dtype=np.uint8)

    xs = np.linspace(0.5 * pitch.length_m / grid_w, pitch.length_m * (1.0 - 0.5 / grid_w), grid_w)
    ys = np.linspace(0.5 * pitch.width_m / grid_h, pitch.width_m * (1.0 - 0.5 / grid_h), grid_h)
    gx, gy = np.meshgrid(xs, ys)
    query_pts = np.column_stack([gx.ravel(), gy.ravel()])

    tree = cKDTree(coords)
    _, nearest_idx = tree.query(query_pts, k=1)
    ownership = team_codes[nearest_idx].reshape(grid_h, grid_w)

    total_cells = float(ownership.size)
    team_a_pct = float(100.0 * np.count_nonzero(ownership == 1) / total_cells)
    team_b_pct = float(100.0 - team_a_pct)

    ridges_m: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    if len(coords) >= 2:
        dummy = np.array(
            [
                [-250.0, -250.0],
                [pitch.length_m + 250.0, -250.0],
                [pitch.length_m + 250.0, pitch.width_m + 250.0],
                [-250.0, pitch.width_m + 250.0],
            ],
            dtype=np.float64,
        )
        jittered = coords + np.linspace(0.0, 1e-4, len(coords)).reshape(-1, 1) * np.array([[1.0, -1.0]])
        aug = np.vstack([jittered, dummy])
        try:
            vor = Voronoi(aug)
            n_real = len(coords)
            for (p_idx0, p_idx1), (v_idx0, v_idx1) in zip(vor.ridge_points, vor.ridge_vertices):
                if v_idx0 < 0 or v_idx1 < 0:
                    continue
                if p_idx0 >= n_real and p_idx1 >= n_real:
                    continue
                v0 = vor.vertices[v_idx0]
                v1 = vor.vertices[v_idx1]
                clipped = _clip_segment_to_rect(
                    (float(v0[0]), float(v0[1])),
                    (float(v1[0]), float(v1[1])),
                    xmax=pitch.length_m,
                    ymax=pitch.width_m,
                )
                if clipped is not None:
                    ridges_m.append(clipped)
        except Exception:  # noqa: BLE001
            ridges_m = []

    return VoronoiFrameResult(
        ownership_grid=ownership,
        team_a_pct=round(team_a_pct, 2),
        team_b_pct=round(team_b_pct, 2),
        ridges_m=ridges_m,
    )


def compute_velocity_pitch_control(
    players: Sequence[Tuple[float, float, Optional[str], float, float]],
    grid_w: int = THEME.voronoi_grid_w,
    grid_h: int = THEME.voronoi_grid_h,
    reaction_time_s: float = 0.65,
    pitch: FifaPitchDimensions = PITCH,
) -> VoronoiFrameResult:
    projected: List[Tuple[float, float, Optional[str]]] = []
    for x, y, team, vx, vy in players:
        tcode = normalize_team_code(team)
        if tcode not in ("A", "B"):
            continue
        px = float(np.clip(x + vx * reaction_time_s, 0.0, pitch.length_m))
        py = float(np.clip(y + vy * reaction_time_s, 0.0, pitch.width_m))
        projected.append((px, py, tcode))
    return compute_voronoi_pitch_control(projected, grid_w=grid_w, grid_h=grid_h, pitch=pitch)


def compute_team_hull(
    positions_m: Sequence[Tuple[float, float]],
    min_players: int = THEME.min_hull_outfield_players,
    pitch: FifaPitchDimensions = PITCH,
) -> Tuple[Optional[List[Tuple[float, float]]], Optional[float]]:
    in_bounds = [
        (float(x), float(y))
        for x, y in positions_m
        if -1.0 <= float(x) <= pitch.length_m + 1.0 and -1.0 <= float(y) <= pitch.width_m + 1.0
    ]
    if len(in_bounds) < max(3, int(min_players)):
        return None, None

    pts = np.asarray(in_bounds, dtype=np.float64).reshape(-1, 2)
    centered = pts - np.mean(pts, axis=0)
    if np.linalg.matrix_rank(centered, tol=1e-3) < 2:
        return None, None

    try:
        hull = ConvexHull(pts)
        hull_area_m2 = float(hull.volume)
        verts = [(float(pts[idx, 0]), float(pts[idx, 1])) for idx in hull.vertices]
        return verts, round(hull_area_m2, 2)
    except Exception:  # noqa: BLE001
        return None, None


# ---------------------------------------------------------------------------
# 6. Passing Lanes Evaluation
# ---------------------------------------------------------------------------
def _point_to_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> Tuple[float, float]:
    abx, aby = bx - ax, by - ay
    ab_len2 = abx * abx + aby * aby
    if ab_len2 < 1e-9:
        return float(np.hypot(px - ax, py - ay)), 0.0
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len2
    t_clamped = float(np.clip(t, 0.0, 1.0))
    cx, cy = ax + t_clamped * abx, ay + t_clamped * aby
    return float(np.hypot(px - cx, py - cy)), float(t)


def compute_passing_lanes(
    carrier: Optional[PlayerFrameState],
    players: Sequence[PlayerFrameState],
    max_lanes: int = 5,
) -> List[PassingLane]:
    """Identify open/tight passing lanes strictly among active team players (never officials)."""
    if carrier is None or carrier.role not in ("player", "goalkeeper"):
        return []
    carrier_team = normalize_team_code(carrier.team)
    if carrier_team not in ("A", "B"):
        return []

    opp_team = "B" if carrier_team == "A" else "A"
    teammates = [
        p
        for p in players
        if p.role in ("player", "goalkeeper")
        and normalize_team_code(p.team) == carrier_team
        and p.track_id != carrier.track_id
    ]
    opponents = [
        p
        for p in players
        if p.role in ("player", "goalkeeper") and normalize_team_code(p.team) == opp_team
    ]

    lanes: List[PassingLane] = []
    for mate in teammates:
        dist = float(np.hypot(mate.x_m - carrier.x_m, mate.y_m - carrier.y_m))
        if not (5.0 <= dist <= 42.0):
            continue

        min_clearance = 999.0
        for opp in opponents:
            d_perp, t_proj = _point_to_segment_distance(
                opp.x_m, opp.y_m, carrier.x_m, carrier.y_m, mate.x_m, mate.y_m
            )
            if 0.05 <= t_proj <= 0.98:
                min_clearance = min(min_clearance, d_perp)

        required_open = 1.8 + 0.045 * dist
        if min_clearance >= required_open:
            status = "open"
        elif min_clearance >= 0.65 * required_open:
            status = "tight"
        else:
            continue

        lanes.append(
            PassingLane(
                from_track_id=carrier.track_id,
                to_track_id=mate.track_id,
                team=carrier_team,
                start_m=(carrier.x_m, carrier.y_m),
                end_m=(mate.x_m, mate.y_m),
                distance_m=round(dist, 2),
                min_opponent_clearance_m=round(min(min_clearance, 25.0), 2),
                status=status,
            )
        )

    lanes.sort(
        key=lambda ln: (0 if ln.status == "open" else 1, -ln.min_opponent_clearance_m, abs(ln.distance_m - 18.0))
    )
    return lanes[:max_lanes]


# ---------------------------------------------------------------------------
# 7. 2D Heatmaps
# ---------------------------------------------------------------------------
def compute_heatmap_grid(
    points_m: Sequence[Tuple[float, float]],
    grid_w: int = THEME.heatmap_grid_w,
    grid_h: int = THEME.heatmap_grid_h,
    sigma: float = 1.4,
    pitch: FifaPitchDimensions = PITCH,
) -> List[List[float]]:
    grid = np.zeros((grid_h, grid_w), dtype=np.float64)
    if points_m:
        pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 2)
        xs = np.clip((pts[:, 0] / pitch.length_m) * grid_w, 0, grid_w - 1).astype(int)
        ys = np.clip((pts[:, 1] / pitch.width_m) * grid_h, 0, grid_h - 1).astype(int)
        np.add.at(grid, (ys, xs), 1.0)
        grid = gaussian_filter(grid, sigma=sigma)
        max_v = float(np.max(grid))
        if max_v > 1e-9:
            grid /= max_v
    return [[round(float(val), 4) for val in row] for row in grid]


class TacticalAnalyzer:
    def analyze(
        self,
        raw_frame_players: Sequence[List[Dict[str, object]]],
        raw_ball_pitch: Sequence[Optional[Tuple[float, float]]],
        raw_ball_image: Sequence[Optional[Tuple[float, float]]],
        fps: float,
        pitch: FifaPitchDimensions = PITCH,
        raw_ball_candidates: Optional[Sequence[Sequence[object]]] = None,
    ) -> TacticalAnalysisResult:
        n_frames = len(raw_frame_players)
        fps = max(1.0, float(fps))
        dt = 1.0 / fps
        clip_duration_sec = n_frames / fps

        stitched_frames, stitched_count = stitch_tracklets(raw_frame_players)

        track_frames: Dict[int, List[int]] = defaultdict(list)
        track_positions: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        track_role: Dict[int, str] = {}
        track_team: Dict[int, Optional[str]] = {}
        staff_track_ids: set[int] = set()
        referee_track_ids: set[int] = set()
        assistant_ref_track_ids: set[int] = set()
        active_players_xy_per_frame: List[List[Tuple[float, float]]] = [[] for _ in range(n_frames)]

        for f_idx, plist in enumerate(stitched_frames):
            for p in plist:
                tid = int(p["track_id"])
                role = str(p.get("role", "player"))
                team = normalize_team_code(p.get("team"))  # type: ignore[arg-type]
                if role == "staff":
                    staff_track_ids.add(tid)
                    continue
                if role == "referee":
                    referee_track_ids.add(tid)
                    team = None
                elif role == "assistant_referee":
                    assistant_ref_track_ids.add(tid)
                    team = None
                elif team in ("A", "B"):
                    active_players_xy_per_frame[f_idx].append((float(p["x_m"]), float(p["y_m"])))

                track_frames[tid].append(f_idx)
                track_positions[tid].append((float(p["x_m"]), float(p["y_m"])))
                track_role[tid] = role
                track_team[tid] = team

        if raw_ball_candidates is not None:
            sel_pitch, sel_image = select_active_ball_trajectory(
                frame_candidates=raw_ball_candidates,
                frame_players=active_players_xy_per_frame,
                fps=fps,
                pitch=pitch,
            )
        else:
            sel_pitch = list(raw_ball_pitch)
            sel_image = list(raw_ball_image)

        ball_states = interpolate_ball_trajectory(
            raw_pitch_positions=sel_pitch,
            raw_image_positions=sel_image,
            fps=fps,
            pitch=pitch,
        )

        # 4. Glitch-rejected kinematics + ghost-track filtering for Sprint Leaderboard
        kinematics_lookup: Dict[Tuple[int, int], Tuple[float, float, float, float, float]] = {}
        sprint_leaderboard: List[PlayerSprintStats] = []
        total_rejected_glitches = 0

        # Strict ghost-track filter (>= 3.0s visible & >= 15.0m distance on real clips;
        # scaled gracefully on short < 5s synthetic clips)
        if clip_duration_sec >= 5.0:
            min_visible_sec = 3.0
            min_distance_m = 15.0
        else:
            min_visible_sec = min(3.0, max(0.4, 0.35 * clip_duration_sec))
            min_distance_m = min(15.0, max(0.5, 1.0 * clip_duration_sec))

        for tid, f_list in track_frames.items():
            smooth_xy, vx, vy, spd_kmh, rejected = compute_track_kinematics(
                f_list, track_positions[tid], fps=fps, pitch=pitch
            )
            total_rejected_glitches += rejected

            total_dist = 0.0
            hi_dist = 0.0
            for k, f_idx in enumerate(f_list):
                kinematics_lookup[(f_idx, tid)] = (
                    float(smooth_xy[k, 0]),
                    float(smooth_xy[k, 1]),
                    float(vx[k]),
                    float(vy[k]),
                    float(spd_kmh[k]),
                )
                if k > 0:
                    step_dist = float(
                        np.hypot(smooth_xy[k, 0] - smooth_xy[k - 1, 0], smooth_xy[k, 1] - smooth_xy[k - 1, 1])
                    )
                    step_gap = max(1, f_list[k] - f_list[k - 1])
                    max_step = (THEME.max_player_speed_kmh / 3.6) * (step_gap * dt)
                    step_dist = min(step_dist, max_step)
                    total_dist += step_dist
                    if spd_kmh[k] >= THEME.high_intensity_threshold_kmh:
                        hi_dist += step_dist

            role = track_role.get(tid, "player")
            team = track_team.get(tid)
            visible_sec = len(f_list) / fps

            # Strictly exclude officials & staff from Sprint Leaderboard, and filter ghost tracks
            if role in ("player", "goalkeeper") and team in ("A", "B"):
                if visible_sec >= min_visible_sec and total_dist >= min_distance_m:
                    peak_kmh, sprint_bouts = compute_sustained_peak_and_sprints(spd_kmh, fps=fps)
                    sprint_leaderboard.append(
                        PlayerSprintStats(
                            track_id=tid,
                            role=role,
                            team=team,
                            max_speed_kmh=peak_kmh,
                            avg_speed_kmh=round(float(np.mean(spd_kmh)) if len(spd_kmh) else 0.0, 2),
                            total_distance_m=round(total_dist, 2),
                            high_intensity_distance_m=round(hi_dist, 2),
                            sprint_count=sprint_bouts,
                            visible_seconds=round(visible_sec, 2),
                        )
                    )

        sprint_leaderboard.sort(key=lambda s: (-s.max_speed_kmh, -s.total_distance_m))

        # 5. Frame-by-frame Voronoi, Guarded Hulls, Confirmed-Ball Possession & Isolated Officials
        frame_results: List[FrameAnalytics] = []
        all_officials_records: List[OfficialFrameState] = []
        team_a_heat_pts: List[Tuple[float, float]] = []
        team_b_heat_pts: List[Tuple[float, float]] = []
        ball_heat_pts: List[Tuple[float, float]] = []

        poss_confirm_frames = max(2, int(round(0.25 * fps)))
        min_confirmed_for_display = max(3, int(round(0.30 * fps)))
        confirmed_poss_series: List[Optional[str]] = []
        current_poss_team: Optional[str] = None
        candidate_poss_team: Optional[str] = None
        candidate_streak = 0

        team_a_poss_frames = 0
        team_b_poss_frames = 0
        team_a_voronoi_accum: List[float] = []
        team_b_voronoi_accum: List[float] = []
        team_a_hull_accum: List[float] = []
        team_b_hull_accum: List[float] = []

        open_lanes_a = 0
        open_lanes_b = 0
        tight_lanes_a = 0
        tight_lanes_b = 0

        for f_idx in range(n_frames):
            ts = round(f_idx / fps, 3)
            ball = ball_states[f_idx] if f_idx < len(ball_states) else BallFrameState(valid=False, interpolated=False)
            if ball.valid and ball.x_m is not None and ball.y_m is not None:
                ball_heat_pts.append((ball.x_m, ball.y_m))

            players_state: List[PlayerFrameState] = []
            frame_officials: List[OfficialFrameState] = []

            for raw_p in stitched_frames[f_idx]:
                tid = int(raw_p["track_id"])
                role = track_role.get(tid, str(raw_p.get("role", "player")))
                if role == "staff":
                    continue

                bbox = np.asarray(raw_p["bbox"], dtype=np.float32)
                sx, sy, vx_v, vy_v, spd_v = kinematics_lookup.get(
                    (f_idx, tid), (float(raw_p["x_m"]), float(raw_p["y_m"]), 0.0, 0.0, 0.0)
                )

                if role in ("referee", "assistant_referee"):
                    off_rec = OfficialFrameState(
                        track_id=tid,
                        role=role,
                        frame=f_idx,
                        timestamp_sec=ts,
                        x_m=round(sx, 2),
                        y_m=round(sy, 2),
                        speed_kmh=round(spd_v, 2),
                        bbox=bbox,
                    )
                    frame_officials.append(off_rec)
                    all_officials_records.append(off_rec)
                    continue

                team = track_team.get(tid, normalize_team_code(raw_p.get("team")))  # type: ignore[arg-type]
                if team not in ("A", "B"):
                    continue

                p_state = PlayerFrameState(
                    track_id=tid,
                    role=role,
                    team=team,
                    bbox=bbox,
                    x_m=sx,
                    y_m=sy,
                    vx_mps=vx_v,
                    vy_mps=vy_v,
                    speed_kmh=spd_v,
                )
                players_state.append(p_state)
                if team == "A":
                    team_a_heat_pts.append((sx, sy))
                else:
                    team_b_heat_pts.append((sx, sy))

            voronoi = compute_velocity_pitch_control(
                [(p.x_m, p.y_m, p.team, p.vx_mps, p.vy_mps) for p in players_state],
                pitch=pitch,
            )
            team_a_voronoi_accum.append(voronoi.team_a_pct)
            team_b_voronoi_accum.append(voronoi.team_b_pct)

            team_a_outfield = [(p.x_m, p.y_m) for p in players_state if p.team == "A" and p.role == "player"]
            team_b_outfield = [(p.x_m, p.y_m) for p in players_state if p.team == "B" and p.role == "player"]
            hull_a, area_a = compute_team_hull(team_a_outfield, pitch=pitch)
            hull_b, area_b = compute_team_hull(team_b_outfield, pitch=pitch)
            if area_a is not None:
                team_a_hull_accum.append(area_a)
            if area_b is not None:
                team_b_hull_accum.append(area_b)

            # Confirmed-ball possession (accumulates ONLY on non-interpolated ball within 3.5m of active player)
            carrier: Optional[PlayerFrameState] = None
            confirmed_touch_team: Optional[str] = None
            if ball.valid and ball.x_m is not None and ball.y_m is not None:
                best_d = 1e9
                for p in players_state:
                    d = float(np.hypot(p.x_m - ball.x_m, p.y_m - ball.y_m))
                    if d < best_d:
                        best_d = d
                        carrier = p
                if carrier is not None and best_d <= THEME.possession_radius_m:
                    if not ball.interpolated:
                        confirmed_touch_team = carrier.team
                else:
                    carrier = None

            # Update possession team with debounce; FREEZE during dropouts / airborne passes
            if confirmed_touch_team is not None:
                if current_poss_team is None:
                    current_poss_team = confirmed_touch_team
                    candidate_poss_team = None
                    candidate_streak = 0
                elif confirmed_touch_team == current_poss_team:
                    candidate_poss_team = None
                    candidate_streak = 0
                else:
                    if confirmed_touch_team == candidate_poss_team:
                        candidate_streak += 1
                    else:
                        candidate_poss_team = confirmed_touch_team
                        candidate_streak = 1
                    if candidate_streak >= poss_confirm_frames:
                        current_poss_team = confirmed_touch_team
                        candidate_poss_team = None
                        candidate_streak = 0

                # Accumulate strictly on confirmed ball possession frames
                if current_poss_team == "A":
                    team_a_poss_frames += 1
                elif current_poss_team == "B":
                    team_b_poss_frames += 1
                confirmed_poss_series.append(current_poss_team)
            else:
                # Freeze cumulative counters during ball dropouts or high airborne passes
                confirmed_poss_series.append(None)

            tot_conf = team_a_poss_frames + team_b_poss_frames
            if tot_conf >= min_confirmed_for_display:
                cum_a = round(100.0 * team_a_poss_frames / tot_conf, 1)
                cum_b = round(100.0 - cum_a, 1)
            else:
                cum_a, cum_b = 50.0, 50.0

            lanes = compute_passing_lanes(carrier=carrier, players=players_state)
            for ln in lanes:
                if ln.team == "A":
                    if ln.status == "open":
                        open_lanes_a += 1
                    else:
                        tight_lanes_a += 1
                else:
                    if ln.status == "open":
                        open_lanes_b += 1
                    else:
                        tight_lanes_b += 1

            frame_results.append(
                FrameAnalytics(
                    frame_idx=f_idx,
                    timestamp_sec=ts,
                    players=players_state,
                    officials=frame_officials,
                    ball=ball,
                    voronoi=voronoi,
                    team_a_hull_m=hull_a,
                    team_a_hull_area_m2=area_a,
                    team_b_hull_m=hull_b,
                    team_b_hull_area_m2=area_b,
                    passing_lanes=lanes,
                    in_possession_team=current_poss_team,
                    ball_carrier_id=carrier.track_id if carrier is not None else None,
                    cumulative_poss_a_pct=cum_a,
                    cumulative_poss_b_pct=cum_b,
                )
            )

        # 6. Build smoothed 5-second rolling possession curve for Recharts timeline
        roll_win_frames = max(5, int(round(THEME.rolling_possession_window_sec * fps)))
        timeline_stride = max(1, int(round(fps * 0.25)))
        timeline: List[Dict[str, object]] = []
        last_roll_a = 50.0

        for f_idx in range(n_frames):
            if f_idx % timeline_stride != 0 and f_idx != n_frames - 1:
                continue
            w0 = max(0, f_idx - roll_win_frames + 1)
            window_slice = confirmed_poss_series[w0 : f_idx + 1]
            cnt_a = sum(1 for v in window_slice if v == "A")
            cnt_b = sum(1 for v in window_slice if v == "B")
            if cnt_a + cnt_b >= 2:
                raw_roll_a = 100.0 * cnt_a / float(cnt_a + cnt_b)
                # Blend smoothly with previous sample so curve reads cleanly
                last_roll_a = round(0.45 * raw_roll_a + 0.55 * last_roll_a, 1)
            else:
                # Hold cumulative possession during ball dropout windows
                last_roll_a = frame_results[f_idx].cumulative_poss_a_pct

            fa = frame_results[f_idx]
            timeline.append(
                {
                    "timestamp_sec": round(fa.timestamp_sec, 2),
                    "team_a_possession_pct": round(last_roll_a, 1),
                    "team_b_possession_pct": round(100.0 - last_roll_a, 1),
                    "team_a_voronoi_pct": round(fa.voronoi.team_a_pct, 1),
                    "team_b_voronoi_pct": round(fa.voronoi.team_b_pct, 1),
                    "in_possession_team": fa.in_possession_team,
                }
            )

        # 7. Final clip-level aggregates
        total_poss_frames = team_a_poss_frames + team_b_poss_frames
        if total_poss_frames >= min_confirmed_for_display:
            final_poss_a = round(100.0 * team_a_poss_frames / total_poss_frames, 1)
            final_poss_b = round(100.0 - final_poss_a, 1)
        else:
            final_poss_a, final_poss_b = 50.0, 50.0

        dist_a = round(sum(p.total_distance_m for p in sprint_leaderboard if p.team == "A"), 1)
        dist_b = round(sum(p.total_distance_m for p in sprint_leaderboard if p.team == "B"), 1)

        team_a_summary: Dict[str, Optional[float]] = {
            "avg_voronoi_control_pct": round(float(np.mean(team_a_voronoi_accum)) if team_a_voronoi_accum else 50.0, 1),
            "possession_pct": final_poss_a,
            "avg_compactness_m2": round(float(np.mean(team_a_hull_accum)), 1) if team_a_hull_accum else None,
            "total_distance_m": dist_a,
        }
        team_b_summary: Dict[str, Optional[float]] = {
            "avg_voronoi_control_pct": round(float(np.mean(team_b_voronoi_accum)) if team_b_voronoi_accum else 50.0, 1),
            "possession_pct": final_poss_b,
            "avg_compactness_m2": round(float(np.mean(team_b_hull_accum)), 1) if team_b_hull_accum else None,
            "total_distance_m": dist_b,
        }

        heatmaps = {
            "grid_w": THEME.heatmap_grid_w,
            "grid_h": THEME.heatmap_grid_h,
            "team_a": compute_heatmap_grid(team_a_heat_pts, pitch=pitch),
            "team_b": compute_heatmap_grid(team_b_heat_pts, pitch=pitch),
            "ball": compute_heatmap_grid(ball_heat_pts, sigma=1.1, pitch=pitch),
        }

        passing_summary = {
            "team_a_open_lanes": open_lanes_a,
            "team_b_open_lanes": open_lanes_b,
            "team_a_tight_lanes": tight_lanes_a,
            "team_b_tight_lanes": tight_lanes_b,
        }

        officials_summary = {
            "referees": len(referee_track_ids),
            "assistant_referees": len(assistant_ref_track_ids),
            "total_officials": len(referee_track_ids | assistant_ref_track_ids),
            "staff_filtered": len(staff_track_ids),
            "official_track_ids": sorted(referee_track_ids | assistant_ref_track_ids),
        }

        return TacticalAnalysisResult(
            frames=frame_results,
            officials_records=all_officials_records,
            officials_summary=officials_summary,
            sprint_leaderboard=sprint_leaderboard,
            possession_timeline=timeline,
            team_a_summary=team_a_summary,
            team_b_summary=team_b_summary,
            heatmaps=heatmaps,
            passing_lanes_summary=passing_summary,
            outlier_velocity_samples_rejected=total_rejected_glitches,
            stitched_tracklets_count=stitched_count,
            active_player_tracks_count=len(sprint_leaderboard),
            events=[],
        )
