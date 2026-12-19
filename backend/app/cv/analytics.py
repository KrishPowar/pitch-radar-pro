"""Tactical analytics engine: ball interpolation, Savitzky-Golay speed, Voronoi pitch control,
team compactness hulls, passing lanes, possession timeline, and 2D heatmaps."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull, Voronoi, cKDTree

from app.config import PITCH, THEME


@dataclass
class PlayerFrameState:
    """Enriched per-frame tactical state of a tracked player."""

    track_id: int
    team: str  # "team_a" | "team_b" | "goalkeeper" | "referee"
    bbox: np.ndarray  # [x1, y1, x2, y2] in image pixels
    x_m: float
    y_m: float
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    speed_kmh: float = 0.0


@dataclass
class BallFrameState:
    """Enriched per-frame ball state in pitch & image space."""

    valid: bool
    interpolated: bool
    x_m: Optional[float] = None
    y_m: Optional[float] = None
    speed_kmh: float = 0.0
    image_xy: Optional[Tuple[float, float]] = None


@dataclass
class PassingLane:
    """Evaluated passing corridor from ball carrier to a teammate."""

    from_track_id: int
    to_track_id: int
    team: str
    start_m: Tuple[float, float]
    end_m: Tuple[float, float]
    distance_m: float
    min_opponent_clearance_m: float
    status: str  # "open" | "tight"


@dataclass
class VoronoiFrameResult:
    """Voronoi pitch control grid, percentages, and clipped ridge geometry."""

    ownership_grid: np.ndarray  # shape (grid_h, grid_w), uint8: 0=none, 1=team_a, 2=team_b
    team_a_pct: float
    team_b_pct: float
    ridges_m: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)


@dataclass
class FrameAnalytics:
    """Complete tactical snapshot for a single video frame."""

    frame_idx: int
    timestamp_sec: float
    players: List[PlayerFrameState]
    ball: BallFrameState
    voronoi: VoronoiFrameResult
    team_a_hull_m: Optional[List[Tuple[float, float]]]
    team_a_hull_area_m2: float
    team_b_hull_m: Optional[List[Tuple[float, float]]]
    team_b_hull_area_m2: float
    passing_lanes: List[PassingLane]
    in_possession_team: Optional[str]  # "team_a" | "team_b" | None
    ball_carrier_id: Optional[int]


@dataclass
class PlayerSprintStats:
    track_id: int
    team: str
    max_speed_kmh: float
    avg_speed_kmh: float
    total_distance_m: float
    high_intensity_distance_m: float
    sprint_count: int


@dataclass
class TacticalAnalysisResult:
    """Full clip-level tactical analytics bundle for rendering & JSON export."""

    frames: List[FrameAnalytics]
    sprint_leaderboard: List[PlayerSprintStats]
    possession_timeline: List[Dict[str, object]]
    team_a_summary: Dict[str, float]
    team_b_summary: Dict[str, float]
    heatmaps: Dict[str, object]
    passing_lanes_summary: Dict[str, int]


# ---------------------------------------------------------------------------
# 1. Ball Outlier Rejection & Cubic/Linear Interpolation
# ---------------------------------------------------------------------------
def interpolate_ball_trajectory(
    raw_pitch_positions: Sequence[Optional[Tuple[float, float]]],
    raw_image_positions: Optional[Sequence[Optional[Tuple[float, float]]]] = None,
    fps: float = 25.0,
    max_speed_mps: float = THEME.max_ball_speed_mps,
    max_cubic_gap: int = 15,
    max_interp_gap: int = 45,
) -> List[BallFrameState]:
    """Filter teleport outliers and interpolate missing ball positions cleanly."""
    n = len(raw_pitch_positions)
    if n == 0:
        return []

    fps = max(1.0, float(fps))
    dt = 1.0 / fps

    # Step 1: Reject physically impossible isolated teleports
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
            # Check if the subsequent observation agrees with this new position (real fast shot)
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

    # Step 2: Interpolate gaps in pitch space
    pitch_out: List[Optional[Tuple[float, float]]] = [None] * n
    interp_flags: List[bool] = [False] * n

    if len(filtered_idx) == 1:
        idx0 = filtered_idx[0]
        pitch_out[idx0] = (
            float(np.clip(filtered_xy[0][0], 0.0, PITCH.length_m)),
            float(np.clip(filtered_xy[0][1], 0.0, PITCH.width_m)),
        )
    elif len(filtered_idx) >= 2:
        xs_obs = np.array([p[0] for p in filtered_xy], dtype=np.float64)
        ys_obs = np.array([p[1] for p in filtered_xy], dtype=np.float64)
        t_obs = np.array(filtered_idx, dtype=np.float64)

        cubic_x = CubicSpline(t_obs, xs_obs, bc_type="clamped") if len(filtered_idx) >= 3 else None
        cubic_y = CubicSpline(t_obs, ys_obs, bc_type="clamped") if len(filtered_idx) >= 3 else None

        for i, idx in enumerate(filtered_idx):
            pitch_out[idx] = (
                float(np.clip(xs_obs[i], 0.0, PITCH.length_m)),
                float(np.clip(ys_obs[i], 0.0, PITCH.width_m)),
            )
            interp_flags[idx] = False

        # Fill interior gaps between consecutive observations
        for k in range(len(filtered_idx) - 1):
            i0, i1 = filtered_idx[k], filtered_idx[k + 1]
            gap = i1 - i0 - 1
            if gap <= 0 or gap > max_interp_gap:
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
                    float(np.clip(x_val, 0.0, PITCH.length_m)),
                    float(np.clip(y_val, 0.0, PITCH.width_m)),
                )
                interp_flags[frame_i] = True

    # Step 3: Interpolate image-space ball coordinates for smooth broadcast trail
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

    # Step 4: Compute ball speed (km/h)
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
# 2. Savitzky-Golay Player Velocity & Speed Capping
# ---------------------------------------------------------------------------
def compute_track_kinematics(
    frame_indices: Sequence[int],
    positions_xy: Sequence[Tuple[float, float]],
    fps: float = 25.0,
    max_speed_kmh: float = THEME.max_player_speed_kmh,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Smooth a player's trajectory with Savitzky-Golay and compute physically capped speeds.

    Returns:
        (smooth_xy (N,2), vx_mps (N,), vy_mps (N,), speed_kmh (N,))
    """
    n = len(frame_indices)
    if n == 0:
        empty2 = np.empty((0, 2), dtype=np.float64)
        empty1 = np.empty((0,), dtype=np.float64)
        return empty2, empty1, empty1, empty1

    pts = np.asarray(positions_xy, dtype=np.float64).reshape(n, 2)
    fidx = np.asarray(frame_indices, dtype=np.float64)
    fps = max(1.0, float(fps))

    if n == 1:
        return pts.copy(), np.zeros(1), np.zeros(1), np.zeros(1)

    if n >= 5:
        win = min(11, n if n % 2 == 1 else n - 1)
        poly = min(2, win - 1)
        smooth_x = savgol_filter(pts[:, 0], window_length=win, polyorder=poly, mode="interp")
        smooth_y = savgol_filter(pts[:, 1], window_length=win, polyorder=poly, mode="interp")
        smooth_xy = np.column_stack([smooth_x, smooth_y])
    else:
        smooth_xy = pts.copy()

    # Clamp smoothed positions within pitch bounds + margin
    smooth_xy[:, 0] = np.clip(smooth_xy[:, 0], -PITCH.pitch_margin_m, PITCH.length_m + PITCH.pitch_margin_m)
    smooth_xy[:, 1] = np.clip(smooth_xy[:, 1], -PITCH.pitch_margin_m, PITCH.width_m + PITCH.pitch_margin_m)

    times = fidx / fps
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)

    for i in range(n):
        if i == 0:
            dt = max(1.0 / fps, times[1] - times[0])
            vx[i] = (smooth_xy[1, 0] - smooth_xy[0, 0]) / dt
            vy[i] = (smooth_xy[1, 1] - smooth_xy[0, 1]) / dt
        elif i == n - 1:
            dt = max(1.0 / fps, times[n - 1] - times[n - 2])
            vx[i] = (smooth_xy[n - 1, 0] - smooth_xy[n - 2, 0]) / dt
            vy[i] = (smooth_xy[n - 1, 1] - smooth_xy[n - 2, 1]) / dt
        else:
            dt = max(1.0 / fps, times[i + 1] - times[i - 1])
            vx[i] = (smooth_xy[i + 1, 0] - smooth_xy[i - 1, 0]) / dt
            vy[i] = (smooth_xy[i + 1, 1] - smooth_xy[i - 1, 1]) / dt

    # Light velocity smoothing to suppress remaining derivative jitter
    if n >= 5:
        v_win = min(7, n if n % 2 == 1 else n - 1)
        vx = savgol_filter(vx, window_length=v_win, polyorder=min(2, v_win - 1), mode="interp")
        vy = savgol_filter(vy, window_length=v_win, polyorder=min(2, v_win - 1), mode="interp")

    raw_speed_mps = np.hypot(vx, vy)
    speed_kmh = raw_speed_mps * 3.6

    # Hard physical cap (suppresses any residual homography/bbox jitter)
    max_mps = max_speed_kmh / 3.6
    over = raw_speed_mps > max_mps
    if np.any(over):
        scale = max_mps / np.maximum(raw_speed_mps[over], 1e-6)
        vx[over] *= scale
        vy[over] *= scale
        speed_kmh[over] = max_speed_kmh

    return smooth_xy, vx, vy, speed_kmh


# ---------------------------------------------------------------------------
# 3. Voronoi Pitch Control
# ---------------------------------------------------------------------------
def _clip_segment_to_rect(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    xmin: float = 0.0,
    ymin: float = 0.0,
    xmax: float = PITCH.length_m,
    ymax: float = PITCH.width_m,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Liang-Barsky segment clipping against FIFA pitch rectangle."""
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
    players: Sequence[Tuple[float, float, str]],
    grid_w: int = THEME.voronoi_grid_w,
    grid_h: int = THEME.voronoi_grid_h,
) -> VoronoiFrameResult:
    """Compute vectorized Voronoi territorial control grid + clipped Voronoi ridge lines.

    Args:
        players: sequence of (x_m, y_m, team_label) where team_label in {"team_a", "team_b"}.
    """
    valid_players = [
        (float(np.clip(x, 0.0, PITCH.length_m)), float(np.clip(y, 0.0, PITCH.width_m)), team)
        for x, y, team in players
        if team in ("team_a", "team_b")
    ]

    if not valid_players:
        return VoronoiFrameResult(
            ownership_grid=np.zeros((grid_h, grid_w), dtype=np.uint8),
            team_a_pct=50.0,
            team_b_pct=50.0,
            ridges_m=[],
        )

    coords = np.array([[p[0], p[1]] for p in valid_players], dtype=np.float64)
    team_codes = np.array([1 if p[2] == "team_a" else 2 for p in valid_players], dtype=np.uint8)

    # Vectorized KD-tree pitch grid evaluation
    xs = np.linspace(0.5 * PITCH.length_m / grid_w, PITCH.length_m * (1.0 - 0.5 / grid_w), grid_w)
    ys = np.linspace(0.5 * PITCH.width_m / grid_h, PITCH.width_m * (1.0 - 0.5 / grid_h), grid_h)
    gx, gy = np.meshgrid(xs, ys)
    query_pts = np.column_stack([gx.ravel(), gy.ravel()])

    tree = cKDTree(coords)
    _, nearest_idx = tree.query(query_pts, k=1)
    ownership = team_codes[nearest_idx].reshape(grid_h, grid_w)

    total_cells = float(ownership.size)
    team_a_pct = float(100.0 * np.count_nonzero(ownership == 1) / total_cells)
    team_b_pct = float(100.0 - team_a_pct)

    # Clipped Voronoi ridge lines (padded with 4 far dummy points so Voronoi always succeeds)
    ridges_m: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    if len(coords) >= 2:
        dummy = np.array(
            [
                [-250.0, -250.0],
                [PITCH.length_m + 250.0, -250.0],
                [PITCH.length_m + 250.0, PITCH.width_m + 250.0],
                [-250.0, PITCH.width_m + 250.0],
            ],
            dtype=np.float64,
        )
        # Jitter duplicate identical player coordinates slightly to prevent Qhull degeneracy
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
                clipped = _clip_segment_to_rect((float(v0[0]), float(v0[1])), (float(v1[0]), float(v1[1])))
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


# ---------------------------------------------------------------------------
# 4. Team Compactness Convex Hull
# ---------------------------------------------------------------------------
def compute_team_hull(
    positions_m: Sequence[Tuple[float, float]],
) -> Tuple[Optional[List[Tuple[float, float]]], float]:
    """Compute 2D ConvexHull vertices and polygon area (m^2) for a team's outfield players."""
    if len(positions_m) < 3:
        return None, 0.0

    pts = np.asarray(positions_m, dtype=np.float64).reshape(-1, 2)
    centered = pts - np.mean(pts, axis=0)
    if np.linalg.matrix_rank(centered, tol=1e-3) < 2:
        return None, 0.0

    try:
        hull = ConvexHull(pts)
        # In 2D scipy.spatial.ConvexHull: volume = area (m^2), area = perimeter (m)
        hull_area_m2 = float(hull.volume)
        verts = [(float(pts[idx, 0]), float(pts[idx, 1])) for idx in hull.vertices]
        return verts, round(hull_area_m2, 2)
    except Exception:  # noqa: BLE001
        return None, 0.0


# ---------------------------------------------------------------------------
# 5. Passing Lanes Evaluation
# ---------------------------------------------------------------------------
def _point_to_segment_distance(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> Tuple[float, float]:
    """Return (distance_m, projection_param_t) from point P to segment AB."""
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
    """Identify open and tight passing lanes from the ball carrier to teammates."""
    if carrier is None or carrier.team not in ("team_a", "team_b"):
        return []

    opp_team = "team_b" if carrier.team == "team_a" else "team_a"
    teammates = [p for p in players if p.team == carrier.team and p.track_id != carrier.track_id]
    opponents = [p for p in players if p.team == opp_team]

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
                team=carrier.team,
                start_m=(carrier.x_m, carrier.y_m),
                end_m=(mate.x_m, mate.y_m),
                distance_m=round(dist, 2),
                min_opponent_clearance_m=round(min(min_clearance, 25.0), 2),
                status=status,
            )
        )

    # Prioritize open lanes with generous clearance and tactical medium distance
    lanes.sort(
        key=lambda ln: (0 if ln.status == "open" else 1, -ln.min_opponent_clearance_m, abs(ln.distance_m - 18.0))
    )
    return lanes[:max_lanes]


# ---------------------------------------------------------------------------
# 6. 2D Heatmaps
# ---------------------------------------------------------------------------
def compute_heatmap_grid(
    points_m: Sequence[Tuple[float, float]],
    grid_w: int = THEME.heatmap_grid_w,
    grid_h: int = THEME.heatmap_grid_h,
    sigma: float = 1.4,
) -> List[List[float]]:
    """Compute Gaussian-smoothed, [0..1]-normalized 2D pitch occupancy heatmap."""
    grid = np.zeros((grid_h, grid_w), dtype=np.float64)
    if points_m:
        pts = np.asarray(points_m, dtype=np.float64).reshape(-1, 2)
        xs = np.clip((pts[:, 0] / PITCH.length_m) * grid_w, 0, grid_w - 1).astype(int)
        ys = np.clip((pts[:, 1] / PITCH.width_m) * grid_h, 0, grid_h - 1).astype(int)
        np.add.at(grid, (ys, xs), 1.0)
        grid = gaussian_filter(grid, sigma=sigma)
        max_v = float(np.max(grid))
        if max_v > 1e-9:
            grid /= max_v
    return [[round(float(val), 4) for val in row] for row in grid]


# ---------------------------------------------------------------------------
# 7. Clip-Level Tactical Analyzer Orchestrator
# ---------------------------------------------------------------------------
class TacticalAnalyzer:
    """Computes full clip kinematics, possession, Voronoi, hulls, passing lanes & heatmaps."""

    def analyze(
        self,
        raw_frame_players: Sequence[List[Dict[str, object]]],
        raw_ball_pitch: Sequence[Optional[Tuple[float, float]]],
        raw_ball_image: Sequence[Optional[Tuple[float, float]]],
        fps: float,
    ) -> TacticalAnalysisResult:
        n_frames = len(raw_frame_players)
        fps = max(1.0, float(fps))
        dt = 1.0 / fps

        # 1. Interpolate ball trajectory
        ball_states = interpolate_ball_trajectory(
            raw_pitch_positions=raw_ball_pitch,
            raw_image_positions=raw_ball_image,
            fps=fps,
        )

        # 2. Group player trajectories per track_id & compute Savitzky-Golay kinematics
        track_frames: Dict[int, List[int]] = defaultdict(list)
        track_positions: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        track_team: Dict[int, str] = {}

        for f_idx, plist in enumerate(raw_frame_players):
            for p in plist:
                tid = int(p["track_id"])
                track_frames[tid].append(f_idx)
                track_positions[tid].append((float(p["x_m"]), float(p["y_m"])))
                track_team[tid] = str(p["team"])

        kinematics_lookup: Dict[Tuple[int, int], Tuple[float, float, float, float, float]] = {}
        sprint_leaderboard: List[PlayerSprintStats] = []
        min_sprint_frames = max(2, int(round(0.35 * fps)))

        for tid, f_list in track_frames.items():
            smooth_xy, vx, vy, spd_kmh = compute_track_kinematics(f_list, track_positions[tid], fps=fps)

            total_dist = 0.0
            hi_dist = 0.0
            sprint_bouts = 0
            cur_sprint_len = 0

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
                    # Cap single-frame displacement to physical max
                    step_gap = max(1, f_list[k] - f_list[k - 1])
                    max_step = (THEME.max_player_speed_kmh / 3.6) * (step_gap * dt)
                    step_dist = min(step_dist, max_step)
                    total_dist += step_dist
                    if spd_kmh[k] >= THEME.high_intensity_threshold_kmh:
                        hi_dist += step_dist

                if spd_kmh[k] >= THEME.sprint_threshold_kmh:
                    cur_sprint_len += 1
                else:
                    if cur_sprint_len >= min_sprint_frames:
                        sprint_bouts += 1
                    cur_sprint_len = 0
            if cur_sprint_len >= min_sprint_frames:
                sprint_bouts += 1

            team = track_team.get(tid, "team_a")
            if team in ("team_a", "team_b"):
                sprint_leaderboard.append(
                    PlayerSprintStats(
                        track_id=tid,
                        team=team,
                        max_speed_kmh=round(float(np.max(spd_kmh)) if len(spd_kmh) else 0.0, 2),
                        avg_speed_kmh=round(float(np.mean(spd_kmh)) if len(spd_kmh) else 0.0, 2),
                        total_distance_m=round(total_dist, 2),
                        high_intensity_distance_m=round(hi_dist, 2),
                        sprint_count=sprint_bouts,
                    )
                )

        sprint_leaderboard.sort(key=lambda s: (-s.max_speed_kmh, -s.total_distance_m))

        # 3. Frame-by-frame Voronoi, Hulls, Possession (with hysteresis), Passing Lanes
        frame_results: List[FrameAnalytics] = []
        team_a_heat_pts: List[Tuple[float, float]] = []
        team_b_heat_pts: List[Tuple[float, float]] = []
        ball_heat_pts: List[Tuple[float, float]] = []

        poss_hysteresis_frames = max(3, int(round(0.30 * fps)))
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

        timeline: List[Dict[str, object]] = []
        timeline_stride = max(1, int(round(fps * 0.25)))  # ~4 points/sec for smooth Recharts plots

        for f_idx in range(n_frames):
            ball = ball_states[f_idx] if f_idx < len(ball_states) else BallFrameState(valid=False, interpolated=False)
            if ball.valid and ball.x_m is not None and ball.y_m is not None:
                ball_heat_pts.append((ball.x_m, ball.y_m))

            players_state: List[PlayerFrameState] = []
            for raw_p in raw_frame_players[f_idx]:
                tid = int(raw_p["track_id"])
                team = str(raw_p["team"])
                bbox = np.asarray(raw_p["bbox"], dtype=np.float32)
                sx, sy, vx_v, vy_v, spd_v = kinematics_lookup.get(
                    (f_idx, tid), (float(raw_p["x_m"]), float(raw_p["y_m"]), 0.0, 0.0, 0.0)
                )
                p_state = PlayerFrameState(
                    track_id=tid,
                    team=team,
                    bbox=bbox,
                    x_m=sx,
                    y_m=sy,
                    vx_mps=vx_v,
                    vy_mps=vy_v,
                    speed_kmh=spd_v,
                )
                players_state.append(p_state)
                if team == "team_a":
                    team_a_heat_pts.append((sx, sy))
                elif team == "team_b":
                    team_b_heat_pts.append((sx, sy))

            voronoi = compute_voronoi_pitch_control([(p.x_m, p.y_m, p.team) for p in players_state])
            team_a_voronoi_accum.append(voronoi.team_a_pct)
            team_b_voronoi_accum.append(voronoi.team_b_pct)

            team_a_pts = [(p.x_m, p.y_m) for p in players_state if p.team == "team_a"]
            team_b_pts = [(p.x_m, p.y_m) for p in players_state if p.team == "team_b"]
            hull_a, area_a = compute_team_hull(team_a_pts)
            hull_b, area_b = compute_team_hull(team_b_pts)
            if area_a > 0:
                team_a_hull_accum.append(area_a)
            if area_b > 0:
                team_b_hull_accum.append(area_b)

            # Determine ball carrier & smoothed possession
            carrier: Optional[PlayerFrameState] = None
            raw_poss_team: Optional[str] = None
            if ball.valid and ball.x_m is not None and ball.y_m is not None:
                best_d = 1e9
                for p in players_state:
                    if p.team not in ("team_a", "team_b"):
                        continue
                    d = float(np.hypot(p.x_m - ball.x_m, p.y_m - ball.y_m))
                    if d < best_d:
                        best_d = d
                        carrier = p
                if carrier is not None and best_d <= THEME.possession_radius_m:
                    raw_poss_team = carrier.team
                else:
                    carrier = None

            if raw_poss_team is not None:
                if current_poss_team is None:
                    current_poss_team = raw_poss_team
                    candidate_poss_team = None
                    candidate_streak = 0
                elif raw_poss_team == current_poss_team:
                    candidate_poss_team = None
                    candidate_streak = 0
                else:
                    if raw_poss_team == candidate_poss_team:
                        candidate_streak += 1
                    else:
                        candidate_poss_team = raw_poss_team
                        candidate_streak = 1
                    if candidate_streak >= poss_hysteresis_frames:
                        current_poss_team = raw_poss_team
                        candidate_poss_team = None
                        candidate_streak = 0

            if current_poss_team == "team_a":
                team_a_poss_frames += 1
            elif current_poss_team == "team_b":
                team_b_poss_frames += 1

            lanes = compute_passing_lanes(carrier=carrier, players=players_state)
            for ln in lanes:
                if ln.team == "team_a":
                    if ln.status == "open":
                        open_lanes_a += 1
                    else:
                        tight_lanes_a += 1
                else:
                    if ln.status == "open":
                        open_lanes_b += 1
                    else:
                        tight_lanes_b += 1

            ts = round(f_idx / fps, 3)
            frame_results.append(
                FrameAnalytics(
                    frame_idx=f_idx,
                    timestamp_sec=ts,
                    players=players_state,
                    ball=ball,
                    voronoi=voronoi,
                    team_a_hull_m=hull_a,
                    team_a_hull_area_m2=area_a,
                    team_b_hull_m=hull_b,
                    team_b_hull_area_m2=area_b,
                    passing_lanes=lanes,
                    in_possession_team=current_poss_team,
                    ball_carrier_id=carrier.track_id if carrier is not None else None,
                )
            )

            if f_idx % timeline_stride == 0 or f_idx == n_frames - 1:
                tot_poss = max(1, team_a_poss_frames + team_b_poss_frames)
                poss_a_pct = round(100.0 * team_a_poss_frames / tot_poss, 1) if (team_a_poss_frames + team_b_poss_frames) > 0 else 50.0
                poss_b_pct = round(100.0 - poss_a_pct, 1)
                timeline.append(
                    {
                        "timestamp_sec": round(ts, 2),
                        "team_a_possession_pct": poss_a_pct,
                        "team_b_possession_pct": poss_b_pct,
                        "team_a_voronoi_pct": round(voronoi.team_a_pct, 1),
                        "team_b_voronoi_pct": round(voronoi.team_b_pct, 1),
                        "in_possession_team": current_poss_team,
                    }
                )

        # 4. Aggregate team summaries & heatmaps
        total_poss_frames = team_a_poss_frames + team_b_poss_frames
        final_poss_a = round(100.0 * team_a_poss_frames / total_poss_frames, 1) if total_poss_frames > 0 else 50.0
        final_poss_b = round(100.0 - final_poss_a, 1)

        dist_a = round(sum(p.total_distance_m for p in sprint_leaderboard if p.team == "team_a"), 1)
        dist_b = round(sum(p.total_distance_m for p in sprint_leaderboard if p.team == "team_b"), 1)

        team_a_summary = {
            "avg_voronoi_control_pct": round(float(np.mean(team_a_voronoi_accum)) if team_a_voronoi_accum else 50.0, 1),
            "possession_pct": final_poss_a,
            "avg_compactness_m2": round(float(np.mean(team_a_hull_accum)) if team_a_hull_accum else 0.0, 1),
            "total_distance_m": dist_a,
        }
        team_b_summary = {
            "avg_voronoi_control_pct": round(float(np.mean(team_b_voronoi_accum)) if team_b_voronoi_accum else 50.0, 1),
            "possession_pct": final_poss_b,
            "avg_compactness_m2": round(float(np.mean(team_b_hull_accum)) if team_b_hull_accum else 0.0, 1),
            "total_distance_m": dist_b,
        }

        heatmaps = {
            "grid_w": THEME.heatmap_grid_w,
            "grid_h": THEME.heatmap_grid_h,
            "team_a": compute_heatmap_grid(team_a_heat_pts),
            "team_b": compute_heatmap_grid(team_b_heat_pts),
            "ball": compute_heatmap_grid(ball_heat_pts, sigma=1.1),
        }

        passing_summary = {
            "team_a_open_lanes": open_lanes_a,
            "team_b_open_lanes": open_lanes_b,
            "team_a_tight_lanes": tight_lanes_a,
            "team_b_tight_lanes": tight_lanes_b,
        }

        return TacticalAnalysisResult(
            frames=frame_results,
            sprint_leaderboard=sprint_leaderboard,
            possession_timeline=timeline,
            team_a_summary=team_a_summary,
            team_b_summary=team_b_summary,
            heatmaps=heatmaps,
            passing_lanes_summary=passing_summary,
        )
