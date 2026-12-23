from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.config import PITCH, FifaPitchDimensions
from app.cv.analytics import FrameAnalytics, PlayerFrameState, TacticalAnalysisResult

XT_GRID_12X8 = np.array(
    [
        [0.0063, 0.0078, 0.0101, 0.0124, 0.0148, 0.0177, 0.0213, 0.0258, 0.0329, 0.0440, 0.0641, 0.0880],
        [0.0075, 0.0094, 0.0119, 0.0142, 0.0170, 0.0205, 0.0252, 0.0324, 0.0436, 0.0628, 0.1012, 0.1480],
        [0.0088, 0.0110, 0.0136, 0.0161, 0.0195, 0.0241, 0.0308, 0.0405, 0.0585, 0.0954, 0.1680, 0.2540],
        [0.0094, 0.0118, 0.0144, 0.0172, 0.0208, 0.0259, 0.0335, 0.0452, 0.0672, 0.1145, 0.2060, 0.3120],
        [0.0094, 0.0118, 0.0144, 0.0172, 0.0208, 0.0259, 0.0335, 0.0452, 0.0672, 0.1145, 0.2060, 0.3120],
        [0.0088, 0.0110, 0.0136, 0.0161, 0.0195, 0.0241, 0.0308, 0.0405, 0.0585, 0.0954, 0.1680, 0.2540],
        [0.0075, 0.0094, 0.0119, 0.0142, 0.0170, 0.0205, 0.0252, 0.0324, 0.0436, 0.0628, 0.1012, 0.1480],
        [0.0063, 0.0078, 0.0101, 0.0124, 0.0148, 0.0177, 0.0213, 0.0258, 0.0329, 0.0440, 0.0641, 0.0880],
    ],
    dtype=np.float64,
)

OFFSIDE_DISCLAIMER = "Analytical positional indicator — not a VAR ruling."


@dataclass
class TacticalEventsResult:
    events: List[Dict[str, object]] = field(default_factory=list)
    moments: List[Dict[str, object]] = field(default_factory=list)
    pass_network: Dict[str, object] = field(default_factory=dict)
    team_a_attacks_right: bool = True
    team_a_avg_xt_pct: float = 50.0
    team_b_avg_xt_pct: float = 50.0
    frame_def_line_x_m: List[Optional[float]] = field(default_factory=list)
    frame_def_line_team: List[Optional[str]] = field(default_factory=list)
    frame_offside_img_segment: List[Optional[Tuple[Tuple[int, int], Tuple[int, int]]]] = field(default_factory=list)
    frame_xt_control: List[Tuple[float, float]] = field(default_factory=list)
    team_a_formation: Optional[str] = None
    team_b_formation: Optional[str] = None
    team_a_avg_def_line_height_m: Optional[float] = None
    team_b_avg_def_line_height_m: Optional[float] = None
    team_a_progressive_carries: int = 0
    team_b_progressive_carries: int = 0


def infer_team_formation(
    outfield_xs: Sequence[float],
    attacks_right: bool = True,
    pitch: FifaPitchDimensions = PITCH,
) -> Optional[str]:
    if pitch.length_m >= 85.0:
        min_outfield = 9
    elif pitch.length_m >= 50.0:
        min_outfield = 6
    else:
        min_outfield = 4

    if len(outfield_xs) < min_outfield:
        return None
    depths = np.array(outfield_xs, dtype=np.float64)
    if not attacks_right:
        depths = -depths
    depths.sort()
    n = len(depths)
    gaps = np.diff(depths)
    if len(gaps) < 2 or float(np.max(gaps)) < 1.5:
        return None

    if n <= 5:
        c1 = int(np.argmax(gaps)) + 1
        c1 = max(1, min(n - 1, c1))
        return f"{c1}-{n - c1}"

    best_cuts: Optional[Tuple[int, int]] = None
    best_score = -1e9
    for c1 in range(2, min(6, n - 2)):
        for c2 in range(c1 + 2, min(c1 + 6, n)):
            d_cnt = c1
            m_cnt = c2 - c1
            f_cnt = n - c2
            if not (2 <= d_cnt <= 5 and 2 <= m_cnt <= 5 and 1 <= f_cnt <= 4):
                continue
            sep = float(gaps[c1 - 1] + gaps[c2 - 1])
            within = (
                float(np.var(depths[:c1]))
                + float(np.var(depths[c1:c2]))
                + float(np.var(depths[c2:]))
            )
            score = sep - 0.15 * within
            if score > best_score:
                best_score = score
                best_cuts = (c1, c2)

    if best_cuts is None:
        return None
    c1, c2 = best_cuts
    return f"{c1}-{c2 - c1}-{n - c2}"


def compute_xt_pitch_control(
    ownership_grid: np.ndarray,
    team_a_attacks_right: bool = True,
) -> Tuple[float, float]:
    if ownership_grid.size == 0:
        return 50.0, 50.0
    gh, gw = ownership_grid.shape[:2]
    xt_right = cv2.resize(XT_GRID_12X8, (gw, gh), interpolation=cv2.INTER_LINEAR)
    xt_left = np.fliplr(xt_right)
    xt_a = xt_right if team_a_attacks_right else xt_left
    xt_b = xt_left if team_a_attacks_right else xt_right

    score_a = float(np.sum(xt_a[ownership_grid == 1]))
    score_b = float(np.sum(xt_b[ownership_grid == 2]))
    total = score_a + score_b
    if total <= 1e-12:
        return 50.0, 50.0
    pct_a = round(100.0 * score_a / total, 1)
    return pct_a, round(100.0 - pct_a, 1)


def infer_attacking_directions(
    frames: Sequence[FrameAnalytics],
    pitch: FifaPitchDimensions = PITCH,
) -> bool:
    gk_xs: Dict[str, List[float]] = {"A": [], "B": []}
    team_xs: Dict[str, List[float]] = {"A": [], "B": []}
    for fa in frames:
        for p in fa.players:
            if p.team not in ("A", "B"):
                continue
            team_xs[p.team].append(p.x_m)
            if p.role == "goalkeeper":
                gk_xs[p.team].append(p.x_m)

    if gk_xs["A"] and gk_xs["B"]:
        return float(np.mean(gk_xs["A"])) < float(np.mean(gk_xs["B"]))
    if gk_xs["A"]:
        return float(np.mean(gk_xs["A"])) < (pitch.length_m * 0.5)
    if gk_xs["B"]:
        return float(np.mean(gk_xs["B"])) > (pitch.length_m * 0.5)
    if team_xs["A"] and team_xs["B"]:
        return float(np.mean(team_xs["A"])) <= float(np.mean(team_xs["B"]))
    return True


def compute_second_last_defender_x(
    players: Sequence[PlayerFrameState],
    defending_team: str,
    defending_goal_on_left: bool,
) -> Optional[float]:
    xs = [p.x_m for p in players if p.team == defending_team and p.role in ("player", "goalkeeper")]
    if len(xs) < 2:
        return None
    xs.sort(reverse=not defending_goal_on_left)
    return round(float(xs[1]), 2)


def project_offside_line_to_image(
    def_line_x_m: float,
    H_pitch_from_img: np.ndarray,
    frame_shape: Tuple[int, int],
    pitch: FifaPitchDimensions = PITCH,
) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    if H_pitch_from_img is None or H_pitch_from_img.shape != (3, 3):
        return None
    det = float(np.linalg.det(H_pitch_from_img))
    if not np.isfinite(det) or abs(det) < 1e-12:
        return None
    try:
        H_img_from_pitch = np.linalg.inv(H_pitch_from_img)
    except np.linalg.LinAlgError:
        return None

    h_img, w_img = int(frame_shape[0]), int(frame_shape[1])
    if w_img < 2 or h_img < 2:
        return None

    ys = np.linspace(0.0, pitch.width_m, 25, dtype=np.float64)
    pts_pitch = np.column_stack([np.full_like(ys, float(def_line_x_m)), ys, np.ones_like(ys)])
    proj = (H_img_from_pitch @ pts_pitch.T).T
    valid = np.isfinite(proj[:, 0]) & np.isfinite(proj[:, 1]) & np.isfinite(proj[:, 2]) & (proj[:, 2] > 1e-4)
    if int(np.count_nonzero(valid)) < 2:
        return None

    uv = proj[valid, :2] / proj[valid, 2:3]
    p0 = (int(round(float(uv[0, 0]))), int(round(float(uv[0, 1]))))
    p1 = (int(round(float(uv[-1, 0]))), int(round(float(uv[-1, 1]))))
    clipped, c0, c1 = cv2.clipLine((0, 0, w_img, h_img), p0, p1)
    if not clipped:
        return None
    return ((int(c0[0]), int(c0[1])), (int(c1[0]), int(c1[1])))


def count_defenders_bypassed(
    passer_x_m: float,
    receiver_x_m: float,
    opponent_outfield_xs: Sequence[float],
    attacks_right: bool,
) -> int:
    forward = (receiver_x_m - passer_x_m) if attacks_right else (passer_x_m - receiver_x_m)
    if forward <= 0.5:
        return 0
    lo = min(passer_x_m, receiver_x_m)
    hi = max(passer_x_m, receiver_x_m)
    return sum(1 for ox in opponent_outfield_xs if lo < ox < hi)


class TacticalEventsAnalyzer:
    def analyze(
        self,
        analysis: TacticalAnalysisResult,
        fps: float,
        homographies: Optional[Sequence[np.ndarray]] = None,
        frame_shape: Optional[Tuple[int, int]] = None,
        pitch: FifaPitchDimensions = PITCH,
        jersey_numbers: Optional[Dict[int, int]] = None,
    ) -> TacticalEventsResult:
        frames = analysis.frames
        n_frames = len(frames)
        fps = max(1.0, float(fps))
        jnums = jersey_numbers or {}

        if n_frames == 0:
            return TacticalEventsResult(
                pass_network={
                    "team_a": {"nodes": [], "edges": [], "total_passes": 0, "total_defenders_bypassed": 0},
                    "team_b": {"nodes": [], "edges": [], "total_passes": 0, "total_defenders_bypassed": 0},
                }
            )

        team_a_attacks_right = infer_attacking_directions(frames, pitch=pitch)
        events: List[Dict[str, object]] = []

        frame_def_line_x: List[Optional[float]] = []
        frame_def_line_team: List[Optional[str]] = []
        frame_offside_seg: List[Optional[Tuple[Tuple[int, int], Tuple[int, int]]]] = []
        frame_xt_control: List[Tuple[float, float]] = []

        last_offside_ts: Dict[Tuple[str, int], float] = {}
        last_press_ts: Dict[str, float] = {}
        last_stoppage_ts: float = -10.0

        press_min_frames = max(2, int(round(0.35 * fps)))
        press_streak = 0
        press_streak_team: Optional[str] = None
        press_streak_carrier: Optional[int] = None
        press_streak_ids: set[int] = set()
        press_streak_min_dist = 999.0
        press_streak_max_close = 0.0
        press_streak_start_f = 0

        speed_history: Dict[int, List[Tuple[int, float]]] = defaultdict(list)

        last_confirmed_carrier: Optional[Dict[str, object]] = None
        pass_records: List[Dict[str, object]] = []
        team_node_pos: Dict[str, Dict[int, List[Tuple[float, float]]]] = {"A": defaultdict(list), "B": defaultdict(list)}
        team_node_inv: Dict[str, Dict[int, int]] = {"A": defaultdict(int), "B": defaultdict(int)}
        team_edge_stats: Dict[str, Dict[Tuple[int, int], List[int]]] = {"A": defaultdict(list), "B": defaultdict(list)}

        deepest_high_line_moment: Optional[Dict[str, object]] = None
        deepest_high_line_score = -1.0
        compactness_extreme_moment: Optional[Dict[str, object]] = None
        min_hull_area = 1e9
        peak_sprint_moment: Optional[Dict[str, object]] = None
        peak_sprint_speed = 0.0

        def_heights: Dict[str, List[float]] = {"A": [], "B": []}
        formation_votes: Dict[str, Dict[str, int]] = {"A": defaultdict(int), "B": defaultdict(int)}
        active_carry: Optional[Dict[str, object]] = None
        progressive_carries_count: Dict[str, int] = {"A": 0, "B": 0}
        best_carry_moment: Optional[Dict[str, object]] = None
        best_carry_gain = 0.0

        for f_idx, fa in enumerate(frames):
            ts = fa.timestamp_sec

            xt_a, xt_b = compute_xt_pitch_control(
                fa.voronoi.ownership_grid, team_a_attacks_right=team_a_attacks_right
            )
            frame_xt_control.append((xt_a, xt_b))
            fa.team_a_xt_pct = xt_a
            fa.team_b_xt_pct = xt_b

            for p in fa.players:
                speed_history[p.track_id].append((f_idx, p.speed_kmh))
                if p.team in ("A", "B") and p.speed_kmh > peak_sprint_speed:
                    peak_sprint_speed = p.speed_kmh
                    if peak_sprint_speed >= 20.0:
                        tag = f"#{jnums[p.track_id]}" if p.track_id in jnums else f"#{p.track_id}"
                        peak_sprint_moment = {
                            "moment_type": "peak_sprint",
                            "frame": f_idx,
                            "timestamp_sec": round(ts, 2),
                            "team": p.team,
                            "label": "Peak Sprint",
                            "metric_text": f"{tag} · {peak_sprint_speed:.1f} km/h",
                        }

            for tcode, area in (("A", fa.team_a_hull_area_m2), ("B", fa.team_b_hull_area_m2)):
                if area is not None and area > 25.0 and area < min_hull_area:
                    min_hull_area = area
                    compactness_extreme_moment = {
                        "moment_type": "compactness_extreme",
                        "frame": f_idx,
                        "timestamp_sec": round(ts, 2),
                        "team": tcode,
                        "label": "Tightest Block",
                        "metric_text": f"Team {tcode} · {area:.0f} m²",
                    }

            attacking_team = fa.in_possession_team if fa.in_possession_team in ("A", "B") else "A"
            defending_team = "B" if attacking_team == "A" else "A"
            att_attacks_right = team_a_attacks_right if attacking_team == "A" else (not team_a_attacks_right)
            def_goal_left = not att_attacks_right

            def_line_x = compute_second_last_defender_x(
                fa.players, defending_team=defending_team, defending_goal_on_left=def_goal_left
            )
            frame_def_line_x.append(def_line_x)
            frame_def_line_team.append(defending_team if def_line_x is not None else None)
            fa.def_line_x_m = def_line_x
            fa.def_line_team = defending_team if def_line_x is not None else None

            img_seg: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
            if (
                def_line_x is not None
                and homographies is not None
                and frame_shape is not None
                and f_idx < len(homographies)
            ):
                img_seg = project_offside_line_to_image(
                    def_line_x_m=def_line_x,
                    H_pitch_from_img=homographies[f_idx],
                    frame_shape=frame_shape,
                    pitch=pitch,
                )
            frame_offside_seg.append(img_seg)
            fa.offside_line_img = img_seg

            if def_line_x is not None:
                height_from_own_goal = def_line_x if def_goal_left else (pitch.length_m - def_line_x)
                def_heights[defending_team].append(height_from_own_goal)
                if height_from_own_goal > deepest_high_line_score:
                    deepest_high_line_score = height_from_own_goal
                    deepest_high_line_moment = {
                        "moment_type": "deepest_high_line",
                        "frame": f_idx,
                        "timestamp_sec": round(ts, 2),
                        "team": defending_team,
                        "label": "Highest Def Line",
                        "metric_text": f"Team {defending_team} · {height_from_own_goal:.1f}m",
                    }

            if f_idx % max(1, int(round(fps * 0.5))) == 0:
                for tcode, t_right in (("A", team_a_attacks_right), ("B", not team_a_attacks_right)):
                    xs_out = [p.x_m for p in fa.players if p.team == tcode and p.role == "player"]
                    shape = infer_team_formation(xs_out, attacks_right=t_right, pitch=pitch)
                    if shape is not None:
                        formation_votes[tcode][shape] += 1

            if (
                def_line_x is not None
                and fa.ball.valid
                and fa.ball.x_m is not None
                and fa.in_possession_team in ("A", "B")
            ):
                prev_f = max(0, f_idx - max(2, int(round(0.20 * fps))))
                prev_ball = frames[prev_f].ball
                ball_forward = False
                if prev_ball.valid and prev_ball.x_m is not None:
                    prog = (fa.ball.x_m - prev_ball.x_m) if att_attacks_right else (prev_ball.x_m - fa.ball.x_m)
                    ball_forward = prog >= 0.70

                if ball_forward:
                    half_x = pitch.length_m * 0.5
                    offside_ref = (
                        max(def_line_x, fa.ball.x_m, half_x)
                        if att_attacks_right
                        else min(def_line_x, fa.ball.x_m, half_x)
                    )
                    for p in fa.players:
                        if p.team != attacking_team or p.role != "player" or p.track_id == fa.ball_carrier_id:
                            continue
                        margin = (p.x_m - offside_ref) if att_attacks_right else (offside_ref - p.x_m)
                        if margin >= 0.35:
                            key = (attacking_team, p.track_id)
                            if ts - last_offside_ts.get(key, -10.0) >= 2.0:
                                last_offside_ts[key] = ts
                                events.append(
                                    {
                                        "event_type": "offside_flag",
                                        "frame": f_idx,
                                        "timestamp_sec": round(ts, 2),
                                        "details": {
                                            "team": attacking_team,
                                            "attacker_track_id": p.track_id,
                                            "attacker_x_m": round(p.x_m, 2),
                                            "def_line_x_m": def_line_x,
                                            "margin_m": round(margin, 2),
                                            "disclaimer": OFFSIDE_DISCLAIMER,
                                        },
                                    }
                                )

            carrier: Optional[PlayerFrameState] = None
            if fa.ball_carrier_id is not None and fa.ball.valid and not fa.ball.interpolated:
                for p in fa.players:
                    if p.track_id == fa.ball_carrier_id and p.team in ("A", "B"):
                        carrier = p
                        break

            if carrier is not None and carrier.team in ("A", "B"):
                opp_team = "B" if carrier.team == "A" else "A"
                opp_xs = [p.x_m for p in fa.players if p.team == opp_team and p.role == "player"]
                if last_confirmed_carrier is not None:
                    prev_tid = int(last_confirmed_carrier["track_id"])
                    prev_team = str(last_confirmed_carrier["team"])
                    prev_ts = float(last_confirmed_carrier["timestamp_sec"])
                    prev_x = float(last_confirmed_carrier["x_m"])
                    prev_y = float(last_confirmed_carrier["y_m"])
                    prev_opp_xs = last_confirmed_carrier["opp_xs"]

                    if prev_team == carrier.team and prev_tid != carrier.track_id:
                        dt_pass = ts - prev_ts
                        dist_pass = float(np.hypot(carrier.x_m - prev_x, carrier.y_m - prev_y))
                        if dist_pass >= 5.0 and 0.0 < dt_pass <= 4.0:
                            c_attacks_right = team_a_attacks_right if carrier.team == "A" else (not team_a_attacks_right)
                            bypassed = count_defenders_bypassed(
                                passer_x_m=prev_x,
                                receiver_x_m=carrier.x_m,
                                opponent_outfield_xs=prev_opp_xs,  # type: ignore[arg-type]
                                attacks_right=c_attacks_right,
                            )
                            pass_rec = {
                                "team": carrier.team,
                                "from_track_id": prev_tid,
                                "to_track_id": carrier.track_id,
                                "frame": f_idx,
                                "timestamp_sec": round(ts, 2),
                                "distance_m": round(dist_pass, 2),
                                "duration_sec": round(dt_pass, 2),
                                "defenders_bypassed": bypassed,
                            }
                            pass_records.append(pass_rec)
                            team_node_pos[carrier.team][prev_tid].append((prev_x, prev_y))
                            team_node_pos[carrier.team][carrier.track_id].append((carrier.x_m, carrier.y_m))
                            team_node_inv[carrier.team][prev_tid] += 1
                            team_node_inv[carrier.team][carrier.track_id] += 1
                            team_edge_stats[carrier.team][(prev_tid, carrier.track_id)].append(bypassed)

                            events.append(
                                {
                                    "event_type": "pass_event",
                                    "frame": f_idx,
                                    "timestamp_sec": round(ts, 2),
                                    "details": pass_rec,
                                }
                            )

                last_confirmed_carrier = {
                    "track_id": carrier.track_id,
                    "team": carrier.team,
                    "frame": f_idx,
                    "timestamp_sec": ts,
                    "x_m": carrier.x_m,
                    "y_m": carrier.y_m,
                    "opp_xs": opp_xs,
                }

                c_attacks_right = team_a_attacks_right if carrier.team == "A" else (not team_a_attacks_right)
                if active_carry is None or int(active_carry["track_id"]) != carrier.track_id:
                    active_carry = {
                        "track_id": carrier.track_id,
                        "team": carrier.team,
                        "start_x": carrier.x_m,
                        "start_f": f_idx,
                        "start_ts": ts,
                        "emitted": False,
                    }
                else:
                    gain = (
                        (carrier.x_m - float(active_carry["start_x"]))
                        if c_attacks_right
                        else (float(active_carry["start_x"]) - carrier.x_m)
                    )
                    if gain >= 10.0 and not bool(active_carry["emitted"]):
                        active_carry["emitted"] = True
                        progressive_carries_count[carrier.team] += 1
                        events.append(
                            {
                                "event_type": "progressive_carry",
                                "frame": f_idx,
                                "timestamp_sec": round(ts, 2),
                                "details": {
                                    "team": carrier.team,
                                    "track_id": carrier.track_id,
                                    "gain_m": round(gain, 2),
                                    "start_x_m": round(float(active_carry["start_x"]), 2),
                                    "end_x_m": round(carrier.x_m, 2),
                                },
                            }
                        )
                        if gain > best_carry_gain:
                            best_carry_gain = gain
                            ctag = f"#{jnums[carrier.track_id]}" if carrier.track_id in jnums else f"#{carrier.track_id}"
                            best_carry_moment = {
                                "moment_type": "progressive_carry",
                                "frame": int(active_carry["start_f"]),
                                "timestamp_sec": round(float(active_carry["start_ts"]), 2),
                                "team": carrier.team,
                                "label": "Progressive Carry",
                                "metric_text": f"{ctag} · +{gain:.1f}m",
                            }

                pressers: List[Tuple[int, float, float]] = []
                for opp in fa.players:
                    if opp.team != opp_team or opp.role != "player":
                        continue
                    dx = carrier.x_m - opp.x_m
                    dy = carrier.y_m - opp.y_m
                    dist = float(np.hypot(dx, dy))
                    if dist <= 5.5 and dist > 1e-4:
                        closing_mps = (dx * opp.vx_mps + dy * opp.vy_mps) / dist
                        if closing_mps >= 2.5:
                            pressers.append((opp.track_id, dist, closing_mps))

                if len(pressers) >= 2:
                    if press_streak == 0 or press_streak_team != opp_team:
                        press_streak = 1
                        press_streak_team = opp_team
                        press_streak_carrier = carrier.track_id
                        press_streak_start_f = f_idx
                        press_streak_ids = {p[0] for p in pressers}
                        press_streak_min_dist = min(p[1] for p in pressers)
                        press_streak_max_close = max(p[2] for p in pressers)
                    else:
                        press_streak += 1
                        press_streak_ids.update(p[0] for p in pressers)
                        press_streak_min_dist = min(press_streak_min_dist, min(p[1] for p in pressers))
                        press_streak_max_close = max(press_streak_max_close, max(p[2] for p in pressers))

                    if press_streak == press_min_frames and (ts - last_press_ts.get(opp_team, -10.0) >= 2.5):
                        last_press_ts[opp_team] = ts
                        events.append(
                            {
                                "event_type": "press_trigger",
                                "frame": press_streak_start_f,
                                "timestamp_sec": round(frames[press_streak_start_f].timestamp_sec, 2),
                                "details": {
                                    "pressing_team": opp_team,
                                    "carrier_track_id": press_streak_carrier,
                                    "presser_track_ids": sorted(press_streak_ids),
                                    "presser_count": len(press_streak_ids),
                                    "min_dist_m": round(press_streak_min_dist, 2),
                                    "max_closing_speed_mps": round(press_streak_max_close, 2),
                                    "duration_sec": round(press_streak / fps, 2),
                                },
                            }
                        )
                else:
                    press_streak = 0
                    press_streak_team = None
            else:
                press_streak = 0
                press_streak_team = None

            ball_stalled = (not fa.ball.valid) or (fa.ball.speed_kmh <= 6.0)
            if ball_stalled and (ts - last_stoppage_ts >= 3.0) and len(fa.players) >= 2:
                team_a_p = [p for p in fa.players if p.team == "A"]
                team_b_p = [p for p in fa.players if p.team == "B"]
                best_pair: Optional[Tuple[PlayerFrameState, PlayerFrameState, float]] = None
                for pa in team_a_p:
                    for pb in team_b_p:
                        d = float(np.hypot(pa.x_m - pb.x_m, pa.y_m - pb.y_m))
                        if d <= 1.5 and (best_pair is None or d < best_pair[2]):
                            best_pair = (pa, pb, d)

                if best_pair is not None:
                    pa, pb, sep_m = best_pair
                    decel_ok = False
                    lookback = max(3, int(round(0.40 * fps)))
                    for pl in (pa, pb):
                        hist = speed_history.get(pl.track_id, [])
                        prior = [s for fi, s in hist if f_idx - lookback <= fi < f_idx]
                        if prior and (max(prior) - pl.speed_kmh) >= 9.0:
                            decel_ok = True
                            break
                    if decel_ok:
                        cx = 0.5 * (pa.x_m + pb.x_m)
                        cy = 0.5 * (pa.y_m + pb.y_m)
                        ref_dist_m: Optional[float] = None
                        if fa.officials:
                            ref_dist_m = round(
                                min(float(np.hypot(o.x_m - cx, o.y_m - cy)) for o in fa.officials), 2
                            )
                        last_stoppage_ts = ts
                        events.append(
                            {
                                "event_type": "stoppage_proximity",
                                "frame": f_idx,
                                "timestamp_sec": round(ts, 2),
                                "details": {
                                    "player_a_track_id": pa.track_id,
                                    "player_b_track_id": pb.track_id,
                                    "separation_m": round(sep_m, 2),
                                    "x_m": round(cx, 2),
                                    "y_m": round(cy, 2),
                                    "ref_dist_m": ref_dist_m,
                                },
                            }
                        )

        pass_network: Dict[str, object] = {}
        for tcode, key in (("A", "team_a"), ("B", "team_b")):
            nodes = []
            for tid, pts in team_node_pos[tcode].items():
                mx = float(np.mean([p[0] for p in pts]))
                my = float(np.mean([p[1] for p in pts]))
                nodes.append(
                    {
                        "track_id": tid,
                        "jersey_number": jnums.get(tid),
                        "mean_x_m": round(mx, 2),
                        "mean_y_m": round(my, 2),
                        "involvement_count": int(team_node_inv[tcode][tid]),
                    }
                )
            nodes.sort(key=lambda n: (-int(n["involvement_count"]), int(n["track_id"])))

            edges = []
            for (src, dst), bypass_list in team_edge_stats[tcode].items():
                edges.append(
                    {
                        "from_track_id": src,
                        "to_track_id": dst,
                        "pass_count": len(bypass_list),
                        "avg_defenders_bypassed": round(float(np.mean(bypass_list)), 2),
                        "total_defenders_bypassed": int(sum(bypass_list)),
                    }
                )
            edges.sort(key=lambda e: (-int(e["pass_count"]), -float(e["avg_defenders_bypassed"])))

            pass_network[key] = {
                "nodes": nodes,
                "edges": edges,
                "total_passes": sum(int(e["pass_count"]) for e in edges),
                "total_defenders_bypassed": sum(int(e["total_defenders_bypassed"]) for e in edges),
            }

        moments: List[Dict[str, object]] = []
        if peak_sprint_moment is not None:
            moments.append(peak_sprint_moment)

        press_events = [ev for ev in events if ev["event_type"] == "press_trigger"]
        if press_events:
            tightest = min(press_events, key=lambda e: float(e["details"]["min_dist_m"]))  # type: ignore[index]
            d = tightest["details"]
            moments.append(
                {
                    "moment_type": "tightest_press",
                    "frame": tightest["frame"],
                    "timestamp_sec": tightest["timestamp_sec"],
                    "team": d["pressing_team"],  # type: ignore[index]
                    "label": "Tightest Press",
                    "metric_text": f"{d['presser_count']} pressers · {d['min_dist_m']}m",  # type: ignore[index]
                }
            )

        if deepest_high_line_moment is not None:
            moments.append(deepest_high_line_moment)
        if compactness_extreme_moment is not None:
            moments.append(compactness_extreme_moment)

        if pass_records:
            best_pass = max(
                pass_records,
                key=lambda r: (int(r["defenders_bypassed"]), float(r["distance_m"])),
            )
            moments.append(
                {
                    "moment_type": "top_bypass_pass",
                    "frame": best_pass["frame"],
                    "timestamp_sec": best_pass["timestamp_sec"],
                    "team": best_pass["team"],
                    "label": "Line-Breaking Pass",
                    "metric_text": f"{best_pass['defenders_bypassed']} bypassed · {best_pass['distance_m']}m",
                }
            )

        stoppage_events = [ev for ev in events if ev["event_type"] == "stoppage_proximity"]
        if stoppage_events:
            first_stop = stoppage_events[0]
            sd = first_stop["details"]
            ref_txt = f"Ref {sd['ref_dist_m']}m" if sd.get("ref_dist_m") is not None else "No ref in view"  # type: ignore[union-attr]
            moments.append(
                {
                    "moment_type": "stoppage_proximity",
                    "frame": first_stop["frame"],
                    "timestamp_sec": first_stop["timestamp_sec"],
                    "team": None,
                    "label": "Stoppage Clash",
                    "metric_text": f"{sd['separation_m']}m · {ref_txt}",  # type: ignore[index]
                }
            )

        if best_carry_moment is not None:
            moments.append(best_carry_moment)

        moments.sort(key=lambda m: (float(m["timestamp_sec"]), str(m["moment_type"])))
        events.sort(key=lambda e: (int(e["frame"]), str(e["event_type"])))

        avg_xt_a = round(float(np.mean([pair[0] for pair in frame_xt_control])), 1)
        avg_xt_b = round(100.0 - avg_xt_a, 1)

        form_a = max(formation_votes["A"].items(), key=lambda kv: kv[1])[0] if formation_votes["A"] else None
        form_b = max(formation_votes["B"].items(), key=lambda kv: kv[1])[0] if formation_votes["B"] else None
        def_h_a = round(float(np.mean(def_heights["A"])), 1) if def_heights["A"] else None
        def_h_b = round(float(np.mean(def_heights["B"])), 1) if def_heights["B"] else None

        return TacticalEventsResult(
            events=events,
            moments=moments,
            pass_network=pass_network,
            team_a_attacks_right=team_a_attacks_right,
            team_a_avg_xt_pct=avg_xt_a,
            team_b_avg_xt_pct=avg_xt_b,
            frame_def_line_x_m=frame_def_line_x,
            frame_def_line_team=frame_def_line_team,
            frame_offside_img_segment=frame_offside_seg,
            frame_xt_control=frame_xt_control,
            team_a_formation=form_a,
            team_b_formation=form_b,
            team_a_avg_def_line_height_m=def_h_a,
            team_b_avg_def_line_height_m=def_h_b,
            team_a_progressive_carries=progressive_carries_count["A"],
            team_b_progressive_carries=progressive_carries_count["B"],
        )
