"""Unit tests for PitchRadar Pro core CV mathematics, role isolation, tracking, and analytics."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.config import PITCH, THEME
from app.cv.analytics import (
    BallCandidate,
    PlayerFrameState,
    TacticalAnalyzer,
    compute_heatmap_grid,
    compute_passing_lanes,
    compute_sustained_peak_and_sprints,
    compute_team_hull,
    compute_track_kinematics,
    compute_voronoi_pitch_control,
    interpolate_ball_trajectory,
    select_active_ball_trajectory,
    stitch_tracklets,
)
from app.cv.broadcast_annotator import split_broadcast_ball_trail
from app.cv.detector import is_ball_candidate_on_turf
from app.cv.radar_renderer import split_radar_ball_trail
from app.cv.tactical_events import TacticalEventsAnalyzer
from app.cv.homography import (
    PitchHomographyTracker,
    compute_homography,
    estimate_interframe_homography,
    project_points,
)
from app.cv.team_classifier import TeamClassifier, TorsoSample


def test_homography_projection_accuracy() -> None:
    """Homography maps known image landmarks to exact FIFA pitch meters."""
    img_pts = [
        (180.0, 120.0),
        (1100.0, 120.0),
        (1240.0, 680.0),
        (40.0, 680.0),
    ]
    pitch_pts = [
        (0.0, 0.0),
        (PITCH.length_m, 0.0),
        (PITCH.length_m, PITCH.width_m),
        (0.0, PITCH.width_m),
    ]
    H = compute_homography(img_pts, pitch_pts)
    projected = project_points(np.array(img_pts), H, clamp=False)
    np.testing.assert_allclose(projected, np.array(pitch_pts), atol=1e-3)

    center_img = np.array([[640.0, 400.0]])
    center_pitch = project_points(center_img, H, clamp=False)[0]
    assert abs(center_pitch[0] - PITCH.length_m / 2.0) < 1e-2
    assert 0.0 < center_pitch[1] < PITCH.width_m


def test_homography_rejects_collinear_points() -> None:
    """Collinear calibration points must raise ValueError instead of producing a singular matrix."""
    collinear = [(100.0, 100.0), (200.0, 100.0), (300.0, 100.0), (400.0, 100.0)]
    pitch_pts = [(0.0, 0.0), (105.0, 0.0), (105.0, 68.0), (0.0, 68.0)]
    with pytest.raises(ValueError):
        compute_homography(collinear, pitch_pts)


def test_ransac_outlier_rejection_and_cut_guard() -> None:
    """RANSAC accurately recovers camera pan despite heavy outliers and rejects impossible zoom/cuts."""
    rng = np.random.default_rng(123)
    n_inliers = 80
    n_outliers = 30

    prev_in = rng.uniform([80, 80], [1200, 640], size=(n_inliers, 2))
    curr_in = prev_in + np.array([6.0, -3.0]) + rng.normal(0.0, 0.25, size=(n_inliers, 2))

    prev_out = rng.uniform([80, 80], [1200, 640], size=(n_outliers, 2))
    curr_out = prev_out + rng.uniform(-220.0, 220.0, size=(n_outliers, 2))

    prev_all = np.vstack([prev_in, prev_out])
    curr_all = np.vstack([curr_in, curr_out])

    dH, inlier_count, ratio, reproj_err = estimate_interframe_homography(
        curr_pts=curr_all,
        prev_pts=prev_all,
        frame_shape=(720, 1280),
    )
    assert dH is not None
    assert inlier_count >= 70
    assert ratio >= 0.60
    assert reproj_err < 2.0

    test_pt = np.array([[640.0, 360.0]])
    warped = project_points(test_pt, dH, clamp=False)[0]
    assert abs(warped[0] - 634.0) < 0.6
    assert abs(warped[1] - 363.0) < 0.6

    # Hard cut / extreme 2.5x zoom explosion must be rejected
    curr_exploded = prev_in * 0.4
    dH_bad, _, _, _ = estimate_interframe_homography(
        curr_pts=curr_exploded,
        prev_pts=prev_in,
        frame_shape=(720, 1280),
    )
    assert dH_bad is None


def test_homography_right_penalty_box_reanchor() -> None:
    """Visible right goal-line boundary softly corrects midfield drift back toward X = 88.5..105m."""
    h, w = 540, 960
    # Deliberately drifted initial homography where the right edge of turf (x_px=820) maps near 74m
    img_pts = [(100.0, 90.0), (820.0, 90.0), (840.0, 500.0), (80.0, 500.0)]
    drifted_pitch_pts = [(22.0, 0.0), (74.0, 0.0), (74.0, 68.0), (22.0, 68.0)]
    H_init = compute_homography(img_pts, drifted_pitch_pts)

    # Synthetic broadcast frame showing green turf terminating cleanly at the right goal line (x=820px)
    frame = np.full((h, w, 3), (38, 42, 48), dtype=np.uint8)
    turf_poly = np.array([[0, 90], [820, 90], [840, 500], [0, 500]], dtype=np.int32)
    cv2.fillPoly(frame, [turf_poly], (46, 132, 52))
    # Right goal line & penalty box white markings
    cv2.line(frame, (820, 90), (840, 500), (242, 245, 242), 3, cv2.LINE_AA)
    cv2.rectangle(frame, (640, 175), (828, 415), (242, 245, 242), 2, cv2.LINE_AA)

    tracker = PitchHomographyTracker(
        initial_homography=H_init,
        frame_shape=(h, w),
        calibration_mode="auto",
        reanchor_interval=4,
    )
    before_box_x = float(project_points(np.array([[760.0, 295.0]]), tracker.H_current, clamp=False)[0, 0])
    assert before_box_x < 75.0

    for _ in range(32):
        tracker.update(frame)

    after_box_x = float(project_points(np.array([[760.0, 295.0]]), tracker.H_current, clamp=False)[0, 0])
    assert 88.5 <= after_box_x <= 105.0, f"Expected right penalty box x in [88.5, 105.0], got {after_box_x:.2f}"


def test_kmeans_grass_masked_clustering_and_majority_voting() -> None:
    """Grass-masked torso extraction isolates jersey hue, K-Means splits 2 teams, voting kills flicker."""
    frame = np.full((400, 800, 3), (45, 135, 50), dtype=np.uint8)
    samples: list[TorsoSample] = []

    for i in range(4):
        x1 = 40 + i * 85
        bbox = np.array([x1, 100, x1 + 50, 240], dtype=np.float32)
        cv2.rectangle(frame, (x1 + 8, 120), (x1 + 42, 185), (215, 70, 25), -1)
        extracted = TeamClassifier.extract_torso_color(frame, bbox)
        assert extracted is not None
        lab, bgr = extracted
        assert bgr[0] > bgr[1] + 50
        samples.append(TorsoSample(track_id=i + 1, role="player", lab=lab, bgr=bgr, x_m=30.0 + i * 5.0, y_m=34.0))

    for i in range(4):
        x1 = 420 + i * 85
        bbox = np.array([x1, 100, x1 + 50, 240], dtype=np.float32)
        cv2.rectangle(frame, (x1 + 8, 120), (x1 + 42, 185), (30, 35, 225), -1)
        extracted = TeamClassifier.extract_torso_color(frame, bbox)
        assert extracted is not None
        lab, bgr = extracted
        assert bgr[2] > bgr[1] + 50
        samples.append(TorsoSample(track_id=i + 5, role="player", lab=lab, bgr=bgr, x_m=65.0 + i * 5.0, y_m=34.0))

    blue_lab, blue_bgr = samples[0].lab, samples[0].bgr
    red_lab, red_bgr = samples[4].lab, samples[4].bgr
    for _ in range(5):
        samples.append(TorsoSample(track_id=1, role="player", lab=blue_lab, bgr=blue_bgr, x_m=30.0, y_m=34.0))
    samples.append(TorsoSample(track_id=1, role="player", lab=red_lab, bgr=red_bgr, x_m=30.0, y_m=34.0))

    clf = TeamClassifier()
    palette = clf.fit(samples)
    assert palette.team_a_hex.startswith("#")
    assert palette.team_b_hex.startswith("#")

    assignments = clf.assign_tracks_majority(samples)
    team_blue = {assignments[i] for i in (1, 2, 3, 4)}
    team_red = {assignments[i] for i in (5, 6, 7, 8)}
    assert len(team_blue) == 1
    assert len(team_red) == 1
    assert team_blue != team_red

    # Edge-case: green away kit falls back to inner torso
    green_frame = np.full((200, 200, 3), (45, 135, 50), dtype=np.uint8)
    assert TeamClassifier.extract_torso_color(green_frame, [50, 30, 110, 170]) is not None


def test_team_classifier_first_class_role_separation() -> None:
    """Classifier separates outfield players, neon-yellow referee, penalty-box GK, sideline AR, and off-pitch staff."""

    def _to_lab(bgr_tuple: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        bgr_arr = np.array(bgr_tuple, dtype=np.float32)
        lab_arr = cv2.cvtColor(np.array([[bgr_tuple]], dtype=np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        return lab_arr, bgr_arr

    blue_lab, blue_bgr = _to_lab((215, 75, 25))
    red_lab, red_bgr = _to_lab((30, 38, 225))
    yellow_lab, yellow_bgr = _to_lab((20, 235, 240))  # Neon yellow referee kit
    gk_lab, gk_bgr = _to_lab((210, 220, 35))  # Cyan goalkeeper kit
    coat_lab, coat_bgr = _to_lab((50, 50, 55))

    samples: list[TorsoSample] = []
    # 5 Team A players (left/midfield) & 5 Team B players (right/midfield)
    for i in range(5):
        for _ in range(4):
            samples.append(TorsoSample(i + 1, "player", blue_lab, blue_bgr, 25.0 + i * 5.0, 20.0 + i * 6.0))
            samples.append(TorsoSample(i + 11, "player", red_lab, red_bgr, 60.0 + i * 5.0, 20.0 + i * 6.0))

    # Track 50: Neon-yellow referee in midfield -> must become role="referee", team=None
    for step in range(6):
        samples.append(TorsoSample(50, "player", yellow_lab, yellow_bgr, 50.0 + step * 1.2, 34.0))

    # Track 51: Penalty-box goalkeeper with distinct cyan kit -> role="goalkeeper", team="A"
    for step in range(6):
        samples.append(TorsoSample(51, "player", gk_lab, gk_bgr, 5.5, 33.0 + step * 0.3))

    # Track 52: Touchline runner in sideline band y=-2.0m -> role="assistant_referee", team=None
    for step in range(6):
        samples.append(TorsoSample(52, "player", yellow_lab, yellow_bgr, 45.0 + step * 2.5, -2.0))

    # Track 53: Deep off-pitch coach at y=-6.5m -> role="staff", team=None
    for step in range(6):
        samples.append(TorsoSample(53, "player", coat_lab, coat_bgr, 48.0, -6.5))

    clf = TeamClassifier()
    clf.fit(samples)
    identities = clf.assign_track_identities(samples)

    assert identities[1].role == "player" and identities[1].team in ("A", "B")
    assert identities[11].role == "player" and identities[11].team != identities[1].team
    assert identities[50].role == "referee" and identities[50].team is None
    assert identities[51].role == "goalkeeper" and identities[51].team == identities[1].team
    assert identities[52].role == "assistant_referee" and identities[52].team is None
    assert identities[53].role == "staff" and identities[53].team is None


def test_voronoi_grid_generation_and_edge_cases() -> None:
    """Voronoi produces balanced 50/50 control on symmetric layouts and handles <4 players safely."""
    players = [
        (25.0, 20.0, "A"),
        (25.0, 48.0, "A"),
        (80.0, 20.0, "B"),
        (80.0, 48.0, "B"),
    ]
    res = compute_voronoi_pitch_control(players, grid_w=210, grid_h=136)
    assert res.ownership_grid.shape == (136, 210)
    assert abs((res.team_a_pct + res.team_b_pct) - 100.0) < 0.05
    assert abs(res.team_a_pct - 50.0) < 2.0
    assert len(res.ridges_m) > 0
    for (x0, y0), (x1, y1) in res.ridges_m:
        assert -1e-6 <= x0 <= PITCH.length_m + 1e-6
        assert -1e-6 <= x1 <= PITCH.length_m + 1e-6
        assert -1e-6 <= y0 <= PITCH.width_m + 1e-6
        assert -1e-6 <= y1 <= PITCH.width_m + 1e-6

    assert compute_voronoi_pitch_control([]).team_a_pct == 50.0
    assert compute_voronoi_pitch_control([(50.0, 34.0, "A")]).team_a_pct == 100.0
    # Referees/officials with team=None must be completely ignored by Voronoi
    with_ref = compute_voronoi_pitch_control([(25.0, 34.0, "A"), (80.0, 34.0, "B"), (10.0, 34.0, None)])
    without_ref = compute_voronoi_pitch_control([(25.0, 34.0, "A"), (80.0, 34.0, "B")])
    assert abs(with_ref.team_a_pct - without_ref.team_a_pct) < 1e-6


def test_glitch_rejection_prevents_flat_speed_clamping_and_sprint_mismatch() -> None:
    """Single-frame teleport spikes are rejected BEFORE smoothing (no flat 38.0 clamping) & sprints match peak."""
    fps = 25.0
    n = 60
    frames = list(range(n))
    rng = np.random.default_rng(7)

    # Constant 7.2 m/s (25.92 km/h) sustained run with minor sensor jitter
    true_x = 10.0 + np.arange(n) * (7.2 / fps)
    noisy_pos = [(float(x + rng.normal(0, 0.03)), float(34.0 + rng.normal(0, 0.03))) for x in true_x]
    _, _, _, spd, rejected_clean = compute_track_kinematics(frames, noisy_pos, fps=fps)
    mid_speed = float(np.median(spd[10:50]))
    assert 24.0 <= mid_speed <= 27.5
    assert rejected_clean == 0

    # Inject a huge 1-frame teleport spike (+25m jump -> ~2250 km/h)
    spike_pos = list(noisy_pos)
    spike_pos[25] = (spike_pos[25][0] + 25.0, spike_pos[25][1])
    _, vx_s, vy_s, spd_s, rejected_spike = compute_track_kinematics(frames, spike_pos, fps=fps)

    # Glitch must be caught and rejected BEFORE smoothing — NOT clamped flat to 38.0 or 36.5 km/h
    assert rejected_spike >= 1
    assert float(np.max(spd_s)) < 31.0, f"Glitch should be interpolated away, not clamped high: {np.max(spd_s)}"
    assert float(np.max(np.hypot(vx_s, vy_s) * 3.6)) <= THEME.max_player_speed_kmh + 1e-6

    # Sustained peak speed & sprint count consistency: sustained >= 24.0 km/h implies sprint_count >= 1
    peak_kmh, sprint_count = compute_sustained_peak_and_sprints(spd_s, fps=fps)
    assert peak_kmh >= THEME.sprint_threshold_kmh
    assert sprint_count >= 1

    # Brief 2-frame spike above 30 km/h inside a slow 12 km/h jog must NOT produce a false sprint or 30+ peak
    jog_speeds = np.full(50, 12.0, dtype=np.float64)
    jog_speeds[20:22] = 32.0
    jog_peak, jog_sprints = compute_sustained_peak_and_sprints(jog_speeds, fps=fps)
    assert jog_peak < THEME.sprint_threshold_kmh
    assert jog_sprints == 0


def test_tracklet_stitching_reduces_id_fragmentation() -> None:
    """Short-gap tracklets with matching (role, team) within <=2.5m & <=15 frames merge cleanly."""
    dummy_box = np.array([0, 0, 20, 40], dtype=np.float32)
    frames: list[list[dict[str, object]]] = [[] for _ in range(30)]
    # Track 1 runs frames 0..9 ending at (40.0, 30.0)
    for f in range(10):
        frames[f].append({"track_id": 1, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 38.0 + f * 0.2, "y_m": 30.0})
    # Track 2 resumes after a 5-frame gap at frame 15 at (40.8, 30.2) -> SAME role & team, dist ~ 1.0m -> MUST MERGE
    for f in range(15, 25):
        frames[f].append({"track_id": 2, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 40.8 + (f - 15) * 0.2, "y_m": 30.2})
    # Track 3 resumes at frame 15 nearby but belongs to Team B -> MUST NOT MERGE
    for f in range(15, 25):
        frames[f].append({"track_id": 3, "role": "player", "team": "B", "bbox": dummy_box, "x_m": 40.5, "y_m": 30.0})
    # Track 4 resumes at frame 15 same team but 12m away -> MUST NOT MERGE
    for f in range(15, 25):
        frames[f].append({"track_id": 4, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 52.0, "y_m": 30.0})

    stitched, merge_count = stitch_tracklets(frames, max_frame_gap=15, max_distance_m=2.5)
    assert merge_count == 1
    ids_at_20 = {int(r["track_id"]) for r in stitched[20]}
    assert 1 in ids_at_20  # Track 2 stitched back into Track 1
    assert 2 not in ids_at_20
    assert 3 in ids_at_20 and 4 in ids_at_20


def test_ball_interpolation_and_outlier_rejection() -> None:
    """Ball pipeline rejects isolated teleports and smoothly interpolates occlusion gaps."""
    fps = 25.0
    n = 30
    gt = [(20.0 + i * 0.6, 30.0 + 2.0 * np.sin(i * 0.15)) for i in range(n)]
    raw: list[tuple[float, float] | None] = list(gt)

    for i in range(10, 16):
        raw[i] = None
    raw[22] = (102.0, 65.0)

    states = interpolate_ball_trajectory(raw, fps=fps)
    assert len(states) == n

    for i in range(10, 16):
        assert states[i].valid is True
        assert states[i].interpolated is True
        assert states[i].x_m is not None and states[i].y_m is not None
        assert float(np.hypot(states[i].x_m - gt[i][0], states[i].y_m - gt[i][1])) < 1.2

    assert states[22].valid is True
    assert states[22].interpolated is True
    assert states[22].x_m is not None and states[22].y_m is not None
    assert float(np.hypot(states[22].x_m - gt[22][0], states[22].y_m - gt[22][1])) < 1.5


def test_partial_view_convex_hull_guard_and_passing_lanes() -> None:
    """ConvexHull requires >=5 outfield players (else returns None); passing lanes ignore blockers cleanly."""
    # Partial view (< 5 players) must emit (None, None)
    partial_hull, partial_area = compute_team_hull([(10.0, 10.0), (30.0, 10.0), (30.0, 20.0), (10.0, 20.0)])
    assert partial_hull is None
    assert partial_area is None

    # Full view (>= 5 players) computes exact area
    rect_pts = [(10.0, 10.0), (30.0, 10.0), (30.0, 20.0), (10.0, 20.0), (20.0, 15.0)]
    hull, area = compute_team_hull(rect_pts)
    assert hull is not None and len(hull) == 4
    assert area is not None and abs(area - 200.0) < 1e-2

    dummy_box = np.array([0, 0, 10, 20], dtype=np.float32)
    carrier = PlayerFrameState(1, "player", "A", dummy_box, 30.0, 34.0)
    mate_open = PlayerFrameState(2, "player", "A", dummy_box, 48.0, 20.0)
    mate_blocked = PlayerFrameState(3, "player", "A", dummy_box, 48.0, 34.0)
    blocker = PlayerFrameState(10, "player", "B", dummy_box, 39.0, 34.2)

    lanes = compute_passing_lanes(carrier, [carrier, mate_open, mate_blocked, blocker])
    lane_targets = {ln.to_track_id: ln.status for ln in lanes}
    assert lane_targets.get(2) == "open"
    assert 3 not in lane_targets

    hmap = compute_heatmap_grid([(52.5, 34.0), (53.0, 34.5), (52.0, 33.5)])
    arr = np.array(hmap)
    assert arr.shape == (THEME.heatmap_grid_h, THEME.heatmap_grid_w)
    assert 0.99 <= float(np.max(arr)) <= 1.001
    assert float(np.min(arr)) >= 0.0


def test_referee_isolation_staff_filtering_gk_hull_and_possession_stability() -> None:
    """End-to-end TacticalAnalyzer check for role isolation, GK hull exclusion, and ball-dropout possession."""
    fps = 25.0
    n_frames = 100  # 4 seconds
    dummy_box = np.array([100, 100, 130, 180], dtype=np.float32)

    raw_frames: list[list[dict[str, object]]] = []
    raw_ball_pitch: list[tuple[float, float] | None] = []
    raw_ball_image: list[tuple[float, float] | None] = []

    for f in range(n_frames):
        dx = f * 0.12  # gentle movement (~3 m/s)
        entities: list[dict[str, object]] = [
            # 4 outfield Team A players (< 5 -> Team A hull MUST remain None even with GK present!)
            {"track_id": 1, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 25.0 + dx, "y_m": 20.0},
            {"track_id": 2, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 35.0 + dx, "y_m": 20.0},
            {"track_id": 3, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 35.0 + dx, "y_m": 48.0},
            {"track_id": 4, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 25.0 + dx, "y_m": 48.0},
            # Team A goalkeeper (5th Team A entity overall, MUST be excluded from outfield ConvexHull!)
            {"track_id": 5, "role": "goalkeeper", "team": "A", "bbox": dummy_box, "x_m": 4.0 + dx * 0.1, "y_m": 34.0},
            # 5 outfield Team B players (>= 5 -> Team B hull MUST be computed!)
            {"track_id": 11, "role": "player", "team": "B", "bbox": dummy_box, "x_m": 65.0 + dx, "y_m": 18.0},
            {"track_id": 12, "role": "player", "team": "B", "bbox": dummy_box, "x_m": 80.0 + dx, "y_m": 18.0},
            {"track_id": 13, "role": "player", "team": "B", "bbox": dummy_box, "x_m": 80.0 + dx, "y_m": 50.0},
            {"track_id": 14, "role": "player", "team": "B", "bbox": dummy_box, "x_m": 65.0 + dx, "y_m": 50.0},
            {"track_id": 15, "role": "player", "team": "B", "bbox": dummy_box, "x_m": 72.0 + dx, "y_m": 34.0},
            # Officials: Referee standing right next to the ball in early frames + Assistant Referee on touchline
            {"track_id": 90, "role": "referee", "team": None, "bbox": dummy_box, "x_m": 25.2 + dx, "y_m": 20.1},
            {"track_id": 91, "role": "assistant_referee", "team": None, "bbox": dummy_box, "x_m": 50.0 + dx, "y_m": -1.8},
            # Off-pitch Staff: MUST be completely dropped from players, officials, and leaderboard
            {"track_id": 99, "role": "staff", "team": None, "bbox": dummy_box, "x_m": 45.0, "y_m": -6.0},
        ]
        raw_frames.append(entities)

        # Ball schedule:
        #   Frames 0..29: confirmed near Team A player #1
        #   Frames 30..59: complete ball dropout (None -> possession MUST freeze, NOT flicker 0/100!)
        #   Frames 60..99: confirmed near Team B player #11
        if f < 30:
            raw_ball_pitch.append((25.5 + dx, 20.4))
            raw_ball_image.append((200.0, 200.0))
        elif f < 60:
            raw_ball_pitch.append(None)
            raw_ball_image.append(None)
        else:
            raw_ball_pitch.append((65.4 + dx, 18.3))
            raw_ball_image.append((600.0, 200.0))

    analyzer = TacticalAnalyzer()
    res = analyzer.analyze(raw_frames, raw_ball_pitch, raw_ball_image, fps=fps)

    # 1. Officials persist in dedicated officials layer & summary
    assert res.officials_summary["referees"] == 1
    assert res.officials_summary["assistant_referees"] == 1
    assert res.officials_summary["total_officials"] == 2
    assert res.officials_summary["staff_filtered"] == 1
    assert len(res.officials_records) == 2 * n_frames

    # 2. Strict exclusion: officials & staff NEVER appear in active players or Sprint Leaderboard
    leaderboard_ids = {s.track_id for s in res.sprint_leaderboard}
    assert 90 not in leaderboard_ids
    assert 91 not in leaderboard_ids
    assert 99 not in leaderboard_ids
    for fr in res.frames:
        player_ids = {p.track_id for p in fr.players}
        assert 90 not in player_ids and 91 not in player_ids and 99 not in player_ids
        assert {o.track_id for o in fr.officials} == {90, 91}

    # 3. Goalkeeper excluded from Team A outfield ConvexHull (4 outfield + 1 GK -> hull is None!)
    assert res.team_a_summary["avg_compactness_m2"] is None
    # Team B has 5 outfield players -> hull computed cleanly (~480 m^2)
    assert res.team_b_summary["avg_compactness_m2"] is not None
    assert 400.0 <= float(res.team_b_summary["avg_compactness_m2"]) <= 560.0

    # 4. Possession freezes cleanly during dropout (frames 30..59) and settles realistically between A and B
    poss_at_29 = res.frames[29].cumulative_poss_a_pct
    poss_at_45 = res.frames[45].cumulative_poss_a_pct
    assert poss_at_45 == poss_at_29  # Frozen during dropout (interpolated frames don't pollute possession)
    final_a = float(res.team_a_summary["possession_pct"] or 0.0)
    final_b = float(res.team_b_summary["possession_pct"] or 0.0)
    assert 30.0 <= final_a <= 60.0
    assert abs((final_a + final_b) - 100.0) < 0.2
    assert res.events == []


def test_off_pitch_spare_ball_and_hud_logo_rejection() -> None:
    frame = np.full((720, 1280, 3), (45, 135, 50), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (1280, 95), (30, 32, 36), -1)
    cv2.circle(frame, (1180, 48), 16, (240, 240, 245), -1)
    cv2.circle(frame, (640, 380), 9, (245, 245, 245), -1)

    assert is_ball_candidate_on_turf(frame, [1164.0, 32.0, 1196.0, 64.0]) is False
    assert is_ball_candidate_on_turf(frame, [631.0, 371.0, 649.0, 389.0]) is True

    n = 12
    players = [[(50.0, 34.0)] for _ in range(n)]
    cands: list[list[BallCandidate]] = []
    for f in range(n):
        spare = BallCandidate(x_m=52.0, y_m=-2.2, confidence=0.96, image_xy=(640.0, 90.0))
        if 4 <= f <= 6:
            cands.append([spare])
        else:
            active = BallCandidate(x_m=50.5 + f * 0.2, y_m=34.0, confidence=0.48, image_xy=(640.0, 380.0))
            cands.append([spare, active])

    sel_pitch, _ = select_active_ball_trajectory(cands, players, fps=25.0)
    for f in range(n):
        if 4 <= f <= 6:
            assert sel_pitch[f] is None
        else:
            assert sel_pitch[f] is not None
            assert 49.0 <= sel_pitch[f][0] <= 55.0
            assert 33.0 <= sel_pitch[f][1] <= 35.0


def test_stationary_sideline_multiball_suppression() -> None:
    n = 30
    players = [[(52.5, 34.0)] for _ in range(n)]
    cands: list[list[BallCandidate]] = []
    for f in range(n):
        cone_ball = BallCandidate(x_m=48.0 + (f % 2) * 0.05, y_m=0.6, confidence=0.92, image_xy=(500.0, 120.0))
        cands.append([cone_ball])

    sel_pitch, _ = select_active_ball_trajectory(cands, players, fps=25.0)
    assert all(p is None for p in sel_pitch)

    players_approach = [[(48.0, 2.0)] if f >= 20 else [(52.5, 34.0)] for f in range(n)]
    sel_approach, _ = select_active_ball_trajectory(cands, players_approach, fps=25.0)
    assert all(p is None for p in sel_approach[:20])
    assert sel_approach[20] is not None


def test_ball_teleport_rejected_no_false_pass_or_possession_flip() -> None:
    fps = 25.0
    n = 40
    dummy_box = np.array([100, 100, 130, 180], dtype=np.float32)

    raw_frames: list[list[dict[str, object]]] = []
    raw_ball_cands: list[list[BallCandidate]] = []
    for f in range(n):
        raw_frames.append(
            [
                {"track_id": 1, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 30.0, "y_m": 34.0},
                {"track_id": 2, "role": "player", "team": "A", "bbox": dummy_box, "x_m": 70.0, "y_m": 34.0},
                {"track_id": 11, "role": "player", "team": "B", "bbox": dummy_box, "x_m": 70.5, "y_m": 34.5},
            ]
        )
        if f == 18:
            raw_ball_cands.append([BallCandidate(x_m=70.2, y_m=34.2, confidence=0.95, image_xy=(900.0, 360.0))])
        else:
            raw_ball_cands.append([BallCandidate(x_m=30.4, y_m=34.1, confidence=0.75, image_xy=(300.0, 360.0))])

    analysis = TacticalAnalyzer().analyze(
        raw_frame_players=raw_frames,
        raw_ball_pitch=[None] * n,
        raw_ball_image=[None] * n,
        fps=fps,
        raw_ball_candidates=raw_ball_cands,
    )
    assert all(fa.in_possession_team == "A" for fa in analysis.frames)
    assert analysis.frames[18].ball.x_m is not None
    assert abs(analysis.frames[18].ball.x_m - 30.4) < 1.0

    ev_res = TacticalEventsAnalyzer().analyze(analysis, fps=fps)
    assert ev_res.pass_network["team_a"]["total_passes"] == 0
    assert ev_res.pass_network["team_b"]["total_passes"] == 0


def test_ball_trail_breaks_across_jumps_and_frame_gaps() -> None:
    radar_pts = [
        (0, 30.0, 34.0),
        (1, 31.0, 34.0),
        (2, 32.0, 34.0),
        (3, 50.0, 34.0),
        (4, 51.0, 34.0),
        (12, 52.0, 34.0),
        (13, 53.0, 34.0),
    ]
    radar_segs = split_radar_ball_trail(radar_pts, max_frame_gap=5, max_pitch_jump_m=10.0)
    assert len(radar_segs) == 3
    assert len(radar_segs[0]) == 3
    assert len(radar_segs[1]) == 2
    assert len(radar_segs[2]) == 2

    bcast_pts = [
        (0, 200.0, 300.0, 30.0, 34.0),
        (1, 220.0, 300.0, 31.0, 34.0),
        (2, 700.0, 300.0, 32.0, 34.0),
        (3, 710.0, 300.0, 48.0, 34.0),
        (10, 720.0, 300.0, 49.0, 34.0),
    ]
    bcast_segs = split_broadcast_ball_trail(
        bcast_pts,
        frame_width=1280,
        max_frame_gap=5,
        max_pitch_jump_m=10.0,
        max_px_frac=0.25,
    )
    assert len(bcast_segs) == 4
