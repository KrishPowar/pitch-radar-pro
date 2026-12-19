"""Unit tests for PitchRadar Pro core CV mathematics and analytics."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.config import PITCH, THEME
from app.cv.analytics import (
    PlayerFrameState,
    compute_heatmap_grid,
    compute_passing_lanes,
    compute_team_hull,
    compute_track_kinematics,
    compute_voronoi_pitch_control,
    interpolate_ball_trajectory,
)
from app.cv.homography import (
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

    # Center of trapezoid should project inside pitch near horizontal midline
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

    # Ground-truth pan: frame t shifted by (+6, -3) relative to frame t-1
    prev_in = rng.uniform([80, 80], [1200, 640], size=(n_inliers, 2))
    curr_in = prev_in + np.array([6.0, -3.0]) + rng.normal(0.0, 0.25, size=(n_inliers, 2))

    # Wild outliers (moving players / bad tracks)
    prev_out = rng.uniform([80, 80], [1200, 640], size=(n_outliers, 2))
    curr_out = prev_out + rng.uniform(-220.0, 220.0, size=(n_outliers, 2))

    prev_all = np.vstack([prev_in, prev_out])
    curr_all = np.vstack([curr_in, curr_out])

    dH, inlier_count, ratio = estimate_interframe_homography(
        curr_pts=curr_all,
        prev_pts=prev_all,
        frame_shape=(720, 1280),
    )
    assert dH is not None
    assert inlier_count >= 70
    assert ratio >= 0.60

    # Mapping curr -> prev should shift by (-6, +3)
    test_pt = np.array([[640.0, 360.0]])
    warped = project_points(test_pt, dH, clamp=False)[0]
    assert abs(warped[0] - 634.0) < 0.6
    assert abs(warped[1] - 363.0) < 0.6

    # Hard cut / extreme 2.5x zoom explosion must be rejected
    curr_exploded = prev_in * 0.4  # maps to 2.5x scale (det ~ 6.25)
    dH_bad, _, _ = estimate_interframe_homography(
        curr_pts=curr_exploded,
        prev_pts=prev_in,
        frame_shape=(720, 1280),
    )
    assert dH_bad is None


def test_kmeans_grass_masked_clustering_and_majority_voting() -> None:
    """Grass-masked torso extraction isolates jersey hue, K-Means splits 2 teams, voting kills flicker."""
    # Green turf background (BGR: lush football grass)
    frame = np.full((400, 800, 3), (45, 135, 50), dtype=np.uint8)

    samples: list[TorsoSample] = []
    # Draw 4 blue-jersey players (tracks 1..4) and 4 red-jersey players (tracks 5..8)
    for i in range(4):
        x1 = 40 + i * 85
        bbox = np.array([x1, 100, x1 + 50, 240], dtype=np.float32)
        # Jersey torso inside bbox (royal blue in BGR)
        cv2.rectangle(frame, (x1 + 8, 120), (x1 + 42, 185), (215, 70, 25), -1)
        extracted = TeamClassifier.extract_torso_color(frame, bbox)
        assert extracted is not None
        lab, bgr = extracted
        # Blue channel must strongly dominate green turf background
        assert bgr[0] > bgr[1] + 50
        samples.append(TorsoSample(track_id=i + 1, role="player", lab=lab, bgr=bgr))

    for i in range(4):
        x1 = 420 + i * 85
        bbox = np.array([x1, 100, x1 + 50, 240], dtype=np.float32)
        # Jersey torso inside bbox (crimson red in BGR)
        cv2.rectangle(frame, (x1 + 8, 120), (x1 + 42, 185), (30, 35, 225), -1)
        extracted = TeamClassifier.extract_torso_color(frame, bbox)
        assert extracted is not None
        lab, bgr = extracted
        assert bgr[2] > bgr[1] + 50
        samples.append(TorsoSample(track_id=i + 5, role="player", lab=lab, bgr=bgr))

    # Simulate temporal samples for track 1 with 1 noisy wrong-color frame (flicker test)
    blue_lab = samples[0].lab
    blue_bgr = samples[0].bgr
    red_lab = samples[4].lab
    red_bgr = samples[4].bgr
    for _ in range(5):
        samples.append(TorsoSample(track_id=1, role="player", lab=blue_lab, bgr=blue_bgr))
    samples.append(TorsoSample(track_id=1, role="player", lab=red_lab, bgr=red_bgr))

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

    # Edge-case: green away kit should fall back to inner torso rather than returning None
    green_frame = np.full((200, 200, 3), (45, 135, 50), dtype=np.uint8)
    green_extracted = TeamClassifier.extract_torso_color(green_frame, [50, 30, 110, 170])
    assert green_extracted is not None


def test_voronoi_grid_generation_and_edge_cases() -> None:
    """Voronoi produces balanced 50/50 control on symmetric layouts and handles <4 players safely."""
    players = [
        (25.0, 20.0, "team_a"),
        (25.0, 48.0, "team_a"),
        (80.0, 20.0, "team_b"),
        (80.0, 48.0, "team_b"),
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

    # Edge cases: 0 players, 1 player, and 3 collinear players must not raise
    empty_res = compute_voronoi_pitch_control([])
    assert empty_res.team_a_pct == 50.0
    one_res = compute_voronoi_pitch_control([(50.0, 34.0, "team_a")])
    assert one_res.team_a_pct == 100.0
    collinear_res = compute_voronoi_pitch_control(
        [(20.0, 34.0, "team_a"), (52.5, 34.0, "team_b"), (85.0, 34.0, "team_a")]
    )
    assert abs((collinear_res.team_a_pct + collinear_res.team_b_pct) - 100.0) < 0.05


def test_speed_capping_and_savgol_smoothing() -> None:
    """Savitzky-Golay recovers smooth velocity and enforces the 38.0 km/h physical speed ceiling."""
    fps = 25.0
    n = 50
    frames = list(range(n))
    rng = np.random.default_rng(7)

    # 7.0 m/s = 25.2 km/h constant run with slight sensor jitter
    true_x = 10.0 + np.arange(n) * (7.0 / fps)
    noisy_pos = [(float(x + rng.normal(0, 0.04)), float(34.0 + rng.normal(0, 0.04))) for x in true_x]
    _, _, _, spd = compute_track_kinematics(frames, noisy_pos, fps=fps)
    mid_speed = float(np.median(spd[10:40]))
    assert 23.0 <= mid_speed <= 27.5

    # Teleport spike (25m jump in 1 frame -> ~2250 km/h) must be strictly capped
    spike_pos = list(noisy_pos)
    spike_pos[25] = (spike_pos[25][0] + 25.0, spike_pos[25][1])
    _, vx_s, vy_s, spd_s = compute_track_kinematics(frames, spike_pos, fps=fps)
    assert float(np.max(spd_s)) <= THEME.max_player_speed_kmh + 1e-6
    assert float(np.max(np.hypot(vx_s, vy_s) * 3.6)) <= THEME.max_player_speed_kmh + 1e-6


def test_ball_interpolation_and_outlier_rejection() -> None:
    """Ball pipeline rejects isolated teleports and smoothly interpolates occlusion gaps."""
    fps = 25.0
    n = 30
    gt = [(20.0 + i * 0.6, 30.0 + 2.0 * np.sin(i * 0.15)) for i in range(n)]
    raw: list[tuple[float, float] | None] = list(gt)

    # Create a 6-frame occlusion gap
    for i in range(10, 16):
        raw[i] = None
    # Inject a wild isolated teleport outlier (95m away in 1 frame)
    raw[22] = (102.0, 65.0)

    states = interpolate_ball_trajectory(raw, fps=fps)
    assert len(states) == n

    # Occlusion gap must be interpolated closely to ground truth
    for i in range(10, 16):
        assert states[i].valid is True
        assert states[i].interpolated is True
        assert states[i].x_m is not None and states[i].y_m is not None
        err = float(np.hypot(states[i].x_m - gt[i][0], states[i].y_m - gt[i][1]))
        assert err < 1.2

    # Outlier frame 22 must be rejected and replaced by smooth interpolation near gt[22]
    assert states[22].valid is True
    assert states[22].interpolated is True
    assert states[22].x_m is not None and states[22].y_m is not None
    assert float(np.hypot(states[22].x_m - gt[22][0], states[22].y_m - gt[22][1])) < 1.5


def test_team_hull_passing_lanes_and_heatmap() -> None:
    """ConvexHull reports exact 2D area in m^2, passing lanes detect blockers, heatmap normalizes to [0,1]."""
    rect_pts = [(10.0, 10.0), (30.0, 10.0), (30.0, 20.0), (10.0, 20.0), (20.0, 15.0)]
    hull, area = compute_team_hull(rect_pts)
    assert hull is not None and len(hull) == 4
    assert abs(area - 200.0) < 1e-2

    # Passing lane test: carrier at (30,34), open teammate at (48,20), blocked teammate at (48,34)
    dummy_box = np.array([0, 0, 10, 20], dtype=np.float32)
    carrier = PlayerFrameState(1, "team_a", dummy_box, 30.0, 34.0)
    mate_open = PlayerFrameState(2, "team_a", dummy_box, 48.0, 20.0)
    mate_blocked = PlayerFrameState(3, "team_a", dummy_box, 48.0, 34.0)
    blocker = PlayerFrameState(10, "team_b", dummy_box, 39.0, 34.2)

    lanes = compute_passing_lanes(carrier, [carrier, mate_open, mate_blocked, blocker])
    lane_targets = {ln.to_track_id: ln.status for ln in lanes}
    assert lane_targets.get(2) == "open"
    assert 3 not in lane_targets  # blocked by opponent directly in corridor

    hmap = compute_heatmap_grid([(52.5, 34.0), (53.0, 34.5), (52.0, 33.5)])
    arr = np.array(hmap)
    assert arr.shape == (THEME.heatmap_grid_h, THEME.heatmap_grid_w)
    assert 0.99 <= float(np.max(arr)) <= 1.001
    assert float(np.min(arr)) >= 0.0
