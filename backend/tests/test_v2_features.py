from __future__ import annotations

import numpy as np

from app.config import PITCH
from app.cv.analytics import (
    BallFrameState,
    FrameAnalytics,
    OfficialFrameState,
    PlayerFrameState,
    TacticalAnalysisResult,
    VoronoiFrameResult,
    compute_voronoi_pitch_control,
)
from app.cv.homography import compute_homography
from app.cv.tactical_events import (
    OFFSIDE_DISCLAIMER,
    TacticalEventsAnalyzer,
    compute_second_last_defender_x,
    compute_xt_pitch_control,
    count_defenders_bypassed,
    project_offside_line_to_image,
)


def _dummy_box() -> np.ndarray:
    return np.array([100.0, 100.0, 130.0, 180.0], dtype=np.float32)


def test_offside_line_second_last_defender_and_inverse_projection_bounds() -> None:
    box = _dummy_box()
    players = [
        PlayerFrameState(1, "goalkeeper", "B", box, 102.0, 34.0),
        PlayerFrameState(2, "player", "B", box, 84.5, 25.0),
        PlayerFrameState(3, "player", "B", box, 78.0, 42.0),
        PlayerFrameState(10, "player", "A", box, 86.0, 30.0),
    ]
    def_x = compute_second_last_defender_x(players, defending_team="B", defending_goal_on_left=False)
    assert def_x == 84.5

    # When GK pushes upfield ahead of a defender, two deepest players determine the line
    players_gk_out = [
        PlayerFrameState(1, "goalkeeper", "B", box, 72.0, 34.0),
        PlayerFrameState(2, "player", "B", box, 95.0, 25.0),
        PlayerFrameState(3, "player", "B", box, 88.0, 42.0),
    ]
    assert compute_second_last_defender_x(players_gk_out, "B", defending_goal_on_left=False) == 88.0

    # Inverse homography projection must stay strictly inside image frame bounds
    img_pts = [(160.0, 100.0), (1120.0, 100.0), (1240.0, 680.0), (40.0, 680.0)]
    pitch_pts = [(0.0, 0.0), (PITCH.length_m, 0.0), (PITCH.length_m, PITCH.width_m), (0.0, PITCH.width_m)]
    H = compute_homography(img_pts, pitch_pts)
    seg = project_offside_line_to_image(84.5, H, frame_shape=(720, 1280), pitch=PITCH)
    assert seg is not None
    (x0, y0), (x1, y1) = seg
    assert 0 <= x0 < 1280 and 0 <= x1 < 1280
    assert 0 <= y0 < 720 and 0 <= y1 < 720

    # Singular matrix must safely return None instead of crashing
    assert project_offside_line_to_image(84.5, np.zeros((3, 3)), frame_shape=(720, 1280)) is None


def test_xt_pitch_control_weights_central_attacking_zone_over_own_corner() -> None:
    # Equal-area grids: Team A owns opponent central box/Zone 14; Team B owns equal area in its own corner
    grid = np.zeros((80, 120), dtype=np.uint8)
    # Team A attacks right (+x): occupies x in [100..119], y in [30..49] (20x20 = 400 cells in Zone 14 / penalty area)
    grid[30:50, 100:120] = 1
    # Team B attacks left (-x): occupies x in [100..119], y in [0..19] (20x20 = 400 cells in Team B's OWN defensive corner!)
    grid[0:20, 100:120] = 2

    xt_a, xt_b = compute_xt_pitch_control(grid, team_a_attacks_right=True)
    assert xt_a > 85.0
    assert xt_b < 15.0
    assert abs((xt_a + xt_b) - 100.0) < 0.2


def test_pass_detection_defenders_bypassed_press_and_stoppage_ref_dist() -> None:
    assert count_defenders_bypassed(40.0, 68.0, [35.0, 48.0, 56.0, 64.0, 75.0], attacks_right=True) == 3
    assert count_defenders_bypassed(68.0, 40.0, [48.0, 56.0], attacks_right=True) == 0

    fps = 25.0
    box = _dummy_box()
    frames: list[FrameAnalytics] = []

    for f in range(90):
        ts = round(f / fps, 3)
        # Setup: Team A attacks right, Team B attacks left
        if f < 20:
            # Confirmed possession by Team A #1 at x=38m, ball progresses forward to trigger pass
            carrier_id = 1
            ball_x, ball_y, ball_spd = 38.5 + f * 0.15, 34.0, 18.0
            p1 = PlayerFrameState(1, "player", "A", box, 38.0, 34.0, vx_mps=1.0, vy_mps=0.0, speed_kmh=3.6)
            p2 = PlayerFrameState(2, "player", "A", box, 62.0, 32.0, vx_mps=2.0, vy_mps=0.0, speed_kmh=7.2)
            # Offside attacker #3 past second-last defender #12 (at x=76m)
            p3 = PlayerFrameState(3, "player", "A", box, 80.5, 28.0, vx_mps=3.0, vy_mps=0.0, speed_kmh=10.8)
            # Two Team B outfielders between 38m and 62m (will be bypassed!)
            b11 = PlayerFrameState(11, "player", "B", box, 46.0, 30.0, vx_mps=-0.5, vy_mps=0.0, speed_kmh=1.8)
            b12 = PlayerFrameState(12, "player", "B", box, 55.0, 38.0, vx_mps=-0.5, vy_mps=0.0, speed_kmh=1.8)
            b13 = PlayerFrameState(13, "player", "B", box, 76.0, 34.0, vx_mps=0.0, vy_mps=0.0, speed_kmh=0.0)
            b_gk = PlayerFrameState(14, "goalkeeper", "B", box, 100.0, 34.0, vx_mps=0.0, vy_mps=0.0, speed_kmh=0.0)
            a_gk = PlayerFrameState(9, "goalkeeper", "A", box, 5.0, 34.0, vx_mps=0.0, vy_mps=0.0, speed_kmh=0.0)
            players = [a_gk, p1, p2, p3, b11, b12, b13, b_gk]
            in_poss = "A"
        elif f < 55:
            # Confirmed pass received by Team A #2 at x=62m (24m pass, 2 opponents bypassed: #11 & #12)
            # Plus sustained pressing trigger: b11 & b12 close within 3.5m at 4.0 m/s for >0.35s
            carrier_id = 2
            ball_x, ball_y, ball_spd = 62.2, 32.0, 10.0
            p1 = PlayerFrameState(1, "player", "A", box, 42.0, 34.0, vx_mps=1.0, vy_mps=0.0, speed_kmh=3.6)
            p2 = PlayerFrameState(2, "player", "A", box, 62.0, 32.0, vx_mps=0.5, vy_mps=0.0, speed_kmh=1.8)
            p3 = PlayerFrameState(3, "player", "A", box, 74.0, 28.0, vx_mps=1.0, vy_mps=0.0, speed_kmh=3.6)
            b11 = PlayerFrameState(11, "player", "B", box, 58.8, 31.5, vx_mps=4.2, vy_mps=0.6, speed_kmh=15.3)
            b12 = PlayerFrameState(12, "player", "B", box, 65.2, 33.0, vx_mps=-4.0, vy_mps=-1.2, speed_kmh=15.0)
            b13 = PlayerFrameState(13, "player", "B", box, 76.0, 34.0, vx_mps=0.0, vy_mps=0.0, speed_kmh=0.0)
            b_gk = PlayerFrameState(14, "goalkeeper", "B", box, 100.0, 34.0)
            a_gk = PlayerFrameState(9, "goalkeeper", "A", box, 5.0, 34.0)
            players = [a_gk, p1, p2, p3, b11, b12, b13, b_gk]
            in_poss = "A"
        else:
            # Stoppage clash at f >= 60: p2 & b11 converge to 0.9m with abrupt speed drop (20 -> 2 km/h) and stalled ball
            carrier_id = None
            ball_x, ball_y, ball_spd = 62.0, 32.0, 1.0
            spd_now = 22.0 if f < 62 else 2.0
            sep = 3.0 if f < 62 else 0.9
            p1 = PlayerFrameState(1, "player", "A", box, 42.0, 34.0)
            p2 = PlayerFrameState(2, "player", "A", box, 62.0, 32.0, speed_kmh=spd_now)
            p3 = PlayerFrameState(3, "player", "A", box, 74.0, 28.0)
            b11 = PlayerFrameState(11, "player", "B", box, 62.0 + sep, 32.0, speed_kmh=spd_now)
            b12 = PlayerFrameState(12, "player", "B", box, 68.0, 34.0)
            b13 = PlayerFrameState(13, "player", "B", box, 76.0, 34.0)
            b_gk = PlayerFrameState(14, "goalkeeper", "B", box, 100.0, 34.0)
            a_gk = PlayerFrameState(9, "goalkeeper", "A", box, 5.0, 34.0)
            players = [a_gk, p1, p2, p3, b11, b12, b13, b_gk]
            in_poss = "A"

        official = OfficialFrameState(track_id=90, role="referee", frame=f, timestamp_sec=ts, x_m=62.45, y_m=42.0, speed_kmh=5.0, bbox=box)
        vor = compute_voronoi_pitch_control([(p.x_m, p.y_m, p.team) for p in players], grid_w=60, grid_h=40)
        frames.append(
            FrameAnalytics(
                frame_idx=f,
                timestamp_sec=ts,
                players=players,
                officials=[official],
                ball=BallFrameState(valid=True, interpolated=False, x_m=ball_x, y_m=ball_y, speed_kmh=ball_spd),
                voronoi=vor,
                team_a_hull_m=None,
                team_a_hull_area_m2=None,
                team_b_hull_m=None,
                team_b_hull_area_m2=None,
                passing_lanes=[],
                in_possession_team=in_poss,
                ball_carrier_id=carrier_id,
            )
        )

    dummy_analysis = TacticalAnalysisResult(
        frames=frames,
        officials_records=[],
        officials_summary={"referees": 1, "assistant_referees": 0, "total_officials": 1, "staff_filtered": 0, "official_track_ids": [90]},
        sprint_leaderboard=[],
        possession_timeline=[],
        team_a_summary={},
        team_b_summary={},
        heatmaps={},
        passing_lanes_summary={},
        outlier_velocity_samples_rejected=0,
        stitched_tracklets_count=0,
        active_player_tracks_count=8,
        events=[],
    )

    ev_res = TacticalEventsAnalyzer().analyze(dummy_analysis, fps=fps, pitch=PITCH)
    ev_types = {e["event_type"] for e in ev_res.events}

    assert "offside_flag" in ev_types
    offside_ev = next(e for e in ev_res.events if e["event_type"] == "offside_flag")
    assert offside_ev["details"]["disclaimer"] == OFFSIDE_DISCLAIMER

    assert "pass_event" in ev_types
    team_a_net = ev_res.pass_network["team_a"]
    assert team_a_net["total_passes"] == 1
    assert team_a_net["total_defenders_bypassed"] == 2
    assert len(team_a_net["edges"]) == 1
    assert team_a_net["edges"][0]["from_track_id"] == 1
    assert team_a_net["edges"][0]["to_track_id"] == 2

    assert "press_trigger" in ev_types
    assert "stoppage_proximity" in ev_types
    stop_ev = next(e for e in ev_res.events if e["event_type"] == "stoppage_proximity")
    # Clash midpoint is (62.45, 32.0), official at (62.45, 42.0) -> exact ref_dist_m == 10.0m
    assert stop_ev["details"]["ref_dist_m"] == 10.0

    moment_types = {m["moment_type"] for m in ev_res.moments}
    assert "tightest_press" in moment_types
    assert "top_bypass_pass" in moment_types
    assert "stoppage_proximity" in moment_types


def test_reid_histogram_merge_and_cross_team_rejection() -> None:
    import cv2
    from app.cv.reid import CrossExitReIDMatcher, extract_multiband_histogram

    frame = np.full((540, 960, 3), (45, 130, 50), dtype=np.uint8)
    # Draw player jersey (blue top, white shorts) near right edge
    cv2.rectangle(frame, (820, 180), (870, 260), (220, 75, 25), -1)
    cv2.rectangle(frame, (820, 260), (870, 320), (242, 242, 245), -1)
    bbox_exit = np.array([815.0, 165.0, 875.0, 335.0], dtype=np.float32)
    desc = extract_multiband_histogram(frame, bbox_exit)
    assert desc is not None
    assert abs(float(np.linalg.norm(desc)) - 1.0) < 1e-4

    raw_frames: list[list[dict[str, object]]] = [[] for _ in range(120)]
    for f in range(20):
        raw_frames[f].append({"track_id": 1, "role": "player", "team": "A", "bbox": bbox_exit, "x_m": 82.0, "y_m": 20.0})
    # Track 2 re-enters 80 frames later near same edge with matching (role, team) & descriptor -> MUST MERGE
    for f in range(100, 120):
        raw_frames[f].append({"track_id": 2, "role": "player", "team": "A", "bbox": bbox_exit, "x_m": 84.0, "y_m": 21.0})
        # Track 3 has identical descriptor but DIFFERENT team -> MUST NEVER MERGE
        raw_frames[f].append({"track_id": 3, "role": "player", "team": "B", "bbox": bbox_exit, "x_m": 83.0, "y_m": 20.5})
        # Track 4 has identical descriptor & team None but DIFFERENT role (referee) -> MUST NEVER MERGE
        raw_frames[f].append({"track_id": 4, "role": "referee", "team": None, "bbox": bbox_exit, "x_m": 83.0, "y_m": 20.5})

    matcher = CrossExitReIDMatcher(mode="histogram", max_gap_frames=150, min_cosine_sim=0.78)
    remapped, merges = matcher.relink_tracks(
        raw_frame_entities=raw_frames,
        track_descriptors={1: [desc], 2: [desc], 3: [desc], 4: [desc]},
        fps=25.0,
        frame_shape=(540, 960),
    )
    assert merges == 1
    ids_end = {int(r["track_id"]) for r in remapped[110]}
    assert 1 in ids_end
    assert 2 not in ids_end
    assert 3 in ids_end
    assert 4 in ids_end


def test_jersey_ocr_majority_voting_and_fallback() -> None:
    from app.cv.jersey_ocr import JerseyNumberVoter, JerseyOCRRunner

    voter = JerseyNumberVoter(min_confidence=0.65, min_votes=2)
    # Track 10: 2 confident "10" + 1 low-confidence "18" + 1 noisy "7" -> resolves to 10
    voter.add_observation(10, "10", 0.91)
    voter.add_observation(10, "10", 0.84)
    voter.add_observation(10, "18", 0.42)
    voter.add_observation(10, "7", 0.72)
    # Track 11: only 1 observation -> fails min_votes=2 (falls back to #track_id)
    voter.add_observation(11, "9", 0.88)
    # Track 12: invalid number 0 and 150 -> ignored
    voter.add_observation(12, "0", 0.95)
    voter.add_observation(12, "0", 0.95)

    resolved = voter.resolve_numbers()
    assert resolved == {10: 10}
    assert 11 not in resolved
    assert 12 not in resolved

    # Disabled runner must cleanly return empty dict with zero ML dependency overhead
    runner = JerseyOCRRunner(enabled=False)
    assert runner.resolve_all() == {}


def test_pipeline_version_health_and_legacy_telemetry_compatibility(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.schemas import TelemetryExport

    app = create_app(data_dir=tmp_path / "v2_health_data")
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["pipeline_version"] == "2.0"

    # Legacy v1.0 telemetry payload (missing pipeline_version, events, moments, pass_network, officials)
    legacy_payload = {
        "metadata": {
            "width": 1280,
            "height": 720,
            "fps": 25.0,
            "frame_count": 1,
            "duration_sec": 0.04,
            "pitch_length_m": 105.0,
            "pitch_width_m": 68.0,
            "device": "cpu",
            "model_mode": "coco_fallback",
            "model_source": "yolo11m.pt",
            "calibration_mode": "auto",
            "calibration_image_points": [[0, 0], [10, 0], [10, 10], [0, 10]],
            "calibration_pitch_points": [[0, 0], [105, 0], [105, 68], [0, 68]],
            "layers": {
                "voronoi": True,
                "passing_lanes": True,
                "team_hulls": True,
                "speed_tags": True,
                "broadcast_ellipses": True,
                "ball_trail": True,
                "velocity_arrows": True,
            },
        },
        "teams": {
            "team_a": {
                "label": "Team A",
                "color_rgb": [56, 189, 248],
                "color_hex": "#38BDF8",
                "avg_voronoi_control_pct": 52.0,
                "possession_pct": 55.0,
                "avg_compactness_m2": 800.0,
                "total_distance_m": 100.0,
            },
            "team_b": {
                "label": "Team B",
                "color_rgb": [249, 115, 22],
                "color_hex": "#F97316",
                "avg_voronoi_control_pct": 48.0,
                "possession_pct": 45.0,
                "avg_compactness_m2": 820.0,
                "total_distance_m": 95.0,
            },
        },
        "possession_timeline": [
            {
                "timestamp_sec": 0.0,
                "team_a_possession_pct": 55.0,
                "team_b_possession_pct": 45.0,
                "team_a_voronoi_pct": 52.0,
                "team_b_voronoi_pct": 48.0,
                "in_possession_team": "A",
            }
        ],
        "sprint_leaderboard": [],
        "heatmaps": {"grid_w": 2, "grid_h": 2, "team_a": [[0, 0], [0, 0]], "team_b": [[0, 0], [0, 0]], "ball": [[0, 0], [0, 0]]},
        "passing_lanes_summary": {"team_a_open_lanes": 0, "team_b_open_lanes": 0, "team_a_tight_lanes": 0, "team_b_tight_lanes": 0},
        "frames": [
            {
                "frame_idx": 0,
                "timestamp_sec": 0.0,
                "ball": {"valid": False, "interpolated": False, "x_m": None, "y_m": None, "speed_kmh": 0.0},
                "voronoi": {"team_a_pct": 52.0, "team_b_pct": 48.0},
                "players": [],
            }
        ],
    }
    parsed = TelemetryExport.model_validate(legacy_payload)
    assert parsed.events == []
    assert parsed.moments == []
    assert parsed.officials == []
    assert parsed.pass_network is None


def test_pitch_preset_scaling_and_http_400_validation(tmp_path) -> None:
    import pytest
    from fastapi.testclient import TestClient
    from app.config import build_pitch_dimensions, build_pitch_landmarks
    from app.cv.radar_renderer import TacticalRadarRenderer
    from app.cv.team_classifier import TeamClassifier
    from app.main import create_app

    p7 = build_pitch_dimensions("7v7")
    assert (p7.length_m, p7.width_m) == (60.0, 40.0)
    lm7 = build_pitch_landmarks(p7)
    assert lm7["center_spot"] == (30.0, 20.0)
    assert lm7["top_right_corner"] == (60.0, 0.0)

    p5 = build_pitch_dimensions("5v5")
    assert (p5.length_m, p5.width_m) == (40.0, 20.0)
    vor5 = compute_voronoi_pitch_control([(10.0, 10.0, "A"), (30.0, 10.0, "B")], pitch=p5)
    assert abs(vor5.team_a_pct - 50.0) < 2.0

    # Radar renderer initializes and scales cleanly for 5v5 custom geometry
    palette = TeamClassifier().palette
    renderer = TacticalRadarRenderer(palette=palette, output_width=960, radar_panel_height=360, pitch=p5)
    assert renderer.pitch.length_m == 40.0
    assert renderer.pitch.width_m == 20.0

    with pytest.raises(ValueError):
        build_pitch_dimensions("custom", length_m=15.0, width_m=40.0)
    with pytest.raises(ValueError):
        build_pitch_dimensions("custom", length_m=100.0, width_m=100.0)

    app = create_app(data_dir=tmp_path / "pitch_api_data")
    with TestClient(app) as client:
        ok_7v7 = client.get("/api/landmarks?preset=7v7")
        assert ok_7v7.status_code == 200
        assert ok_7v7.json()["length_m"] == 60.0
        assert ok_7v7.json()["width_m"] == 40.0

        bad_len = client.get("/api/landmarks?preset=custom&length_m=12&width_m=40")
        assert bad_len.status_code == 400

        bad_wid = client.get("/api/landmarks?preset=custom&length_m=80&width_m=95")
        assert bad_wid.status_code == 400

        bad_proc = client.post(
            "/api/process/0123456789abcdef0123456789abcdef",
            json={
                "calibration": {"mode": "auto"},
                "pitch_dimensions": {"preset": "custom", "length_m": 150.0, "width_m": 50.0},
            },
        )
        assert bad_proc.status_code == 400


def test_shot_cut_filter_velocity_pitch_control_and_formation_inference() -> None:
    from app.cv.analytics import compute_velocity_pitch_control
    from app.cv.shot_detector import BroadcastShotFilter
    from app.cv.tactical_events import infer_team_formation

    # 1. BroadcastShotFilter flags green wide pitch as tactical and dark/crowd close-up as non-tactical + cut
    sf = BroadcastShotFilter()
    wide_frame = np.full((360, 640, 3), (45, 135, 50), dtype=np.uint8)
    close_up = np.full((360, 640, 3), (30, 32, 165), dtype=np.uint8)
    s1 = sf.evaluate(wide_frame)
    s2 = sf.evaluate(close_up)
    assert s1.is_tactical_wide is True
    assert s1.is_scene_cut is False
    assert s2.is_tactical_wide is False
    assert s2.is_scene_cut is True
    assert sf.scene_cuts_detected == 1
    assert sf.non_tactical_frames == 1

    # 2. Velocity-aware pitch control shifts ownership ahead of a sprinting player
    static_res = compute_velocity_pitch_control([(52.5, 34.0, "A", 0.0, 0.0), (52.5, 34.0, "B", 0.0, 0.0)], grid_w=60, grid_h=40)
    sprint_res = compute_velocity_pitch_control([(48.0, 34.0, "A", 8.0, 0.0), (57.0, 34.0, "B", -1.0, 0.0)], grid_w=60, grid_h=40)
    assert sprint_res.team_a_pct > 50.0
    assert abs((static_res.team_a_pct + static_res.team_b_pct) - 100.0) < 0.1

    # 3. Formation inference detects 4-3-3 when >=9 outfielders visible and returns None on partial view (<9 on 11v11)
    xs_433 = [20.0, 21.0, 20.5, 22.0, 46.0, 47.0, 45.5, 72.0, 74.0, 73.0]
    assert infer_team_formation(xs_433, attacks_right=True) == "4-3-3"
    assert infer_team_formation([20.0, 21.0, 45.0, 46.0, 47.0, 70.0, 72.0], attacks_right=True) is None


def test_canonical_referee_consolidation_formation_presets_and_ball_roi() -> None:
    from app.config import build_pitch_dimensions
    from app.cv.detector import compute_ball_roi_box
    from app.cv.reid import consolidate_referee_tracks
    from app.cv.tactical_events import infer_team_formation

    box = _dummy_box()
    frames: list[list[dict[str, object]]] = [[] for _ in range(180)]
    # Main referee #19 visible frames 0..30 at (50, 34), then occluded, reappears as #102 frames 90..120 at (58, 34)
    for f in range(30):
        frames[f].append({"track_id": 19, "role": "referee", "team": None, "bbox": box, "x_m": 50.0, "y_m": 34.0})
    for f in range(90, 120):
        frames[f].append({"track_id": 102, "role": "referee", "team": None, "bbox": box, "x_m": 58.0, "y_m": 34.0})
        # Simultaneous second referee #200 on the same frames MUST NOT merge
        frames[f].append({"track_id": 200, "role": "referee", "team": None, "bbox": box, "x_m": 60.0, "y_m": 36.0})
        # Assistant referee #300 on touchline MUST stay untouched
        frames[f].append({"track_id": 300, "role": "assistant_referee", "team": None, "bbox": box, "x_m": 55.0, "y_m": -1.5})

    consolidated, ref_merges = consolidate_referee_tracks(frames, fps=25.0, max_gap_frames=300)
    assert ref_merges == 1
    ref_ids_at_100 = {int(r["track_id"]) for r in consolidated[100] if r["role"] == "referee"}
    assert ref_ids_at_100 == {19, 200}
    ar_ids_at_100 = {int(r["track_id"]) for r in consolidated[100] if r["role"] == "assistant_referee"}
    assert ar_ids_at_100 == {300}

    # 5v5 preset allows formation on 4 outfielders while 11v11 requires >=9
    p5 = build_pitch_dimensions("5v5")
    assert infer_team_formation([8.0, 9.0, 26.0, 28.0], attacks_right=True, pitch=p5) == "2-2"
    assert infer_team_formation([20.0, 21.0, 45.0, 46.0, 47.0, 70.0, 72.0, 73.0], attacks_right=True, pitch=PITCH) is None

    # Adaptive ROI box predicts velocity position and stays strictly inside frame bounds
    x1, y1, x2, y2 = compute_ball_roi_box((1250.0, 20.0), (40.0, -30.0), frame_w=1280, frame_h=720, roi_size=384)
    assert (x2 - x1) == 384 and (y2 - y1) == 384
    assert 0 <= x1 and x2 <= 1280 and 0 <= y1 and y2 <= 720


def test_tactical_zones_transitions_and_busquets_positional_lens() -> None:
    from app.config import build_pitch_dimensions
    from app.cv.zones import analyze_busquets_frame, classify_pitch_zone, compute_zone_analytics

    z14 = classify_pitch_zone(78.0, 34.0, attacks_right=True, pitch=PITCH)
    assert z14.code == "Z14"
    assert z14.lane == "Central"
    assert z14.third == "Attacking"

    z14_left = classify_pitch_zone(27.0, 34.0, attacks_right=False, pitch=PITCH)
    assert z14_left.code == "Z14"

    p5 = build_pitch_dimensions("5v5")
    z14_5v5 = classify_pitch_zone(30.0, 10.0, attacks_right=True, pitch=p5)
    assert z14_5v5.code == "Z14"

    box = _dummy_box()
    fps = 25.0
    frames: list[FrameAnalytics] = []
    for f in range(30):
        x_runner = 60.0 if f < 15 else 78.0
        players = [
            PlayerFrameState(1, "player", "A", box, 55.0, 34.0),
            PlayerFrameState(2, "player", "A", box, x_runner, 34.0),
            PlayerFrameState(3, "player", "A", box, 66.0, 20.0),
            PlayerFrameState(4, "player", "A", box, 68.0, 48.0),
            PlayerFrameState(11, "player", "B", box, 62.0, 41.0),
            PlayerFrameState(12, "player", "B", box, 86.0, 22.0),
        ]
        vor = compute_voronoi_pitch_control([(p.x_m, p.y_m, p.team) for p in players], grid_w=40, grid_h=24)
        frames.append(
            FrameAnalytics(
                frame_idx=f,
                timestamp_sec=round(f / fps, 3),
                players=players,
                officials=[],
                ball=BallFrameState(valid=True, interpolated=False, x_m=55.5, y_m=34.0, speed_kmh=5.0),
                voronoi=vor,
                team_a_hull_m=None,
                team_a_hull_area_m2=None,
                team_b_hull_m=None,
                team_b_hull_area_m2=None,
                passing_lanes=[],
                in_possession_team="A",
                ball_carrier_id=1,
            )
        )

    z_summary = compute_zone_analytics(frames, fps=fps, team_a_attacks_right=True, pitch=PITCH)
    assert z_summary["team_a"]["zone14_entries"] == 1
    assert any(tr["track_id"] == 2 and tr["from_zone"] == "Z11" and tr["to_zone"] == "Z14" for tr in z_summary["transitions"])
    assert z_summary["players"]["2"]["zone_path"] == ["Z11", "Z14"]

    busquets = analyze_busquets_frame(frames[25], team_a_attacks_right=True, pitch=PITCH)
    assert len(busquets.cover_shadows) >= 1
    assert any(4 in cs.shadowed_player_ids for cs in busquets.cover_shadows)
    assert len(busquets.free_men) >= 1
    assert busquets.free_men[0].track_id == 2
    assert busquets.free_men[0].zone_code == "Z14"
    assert len(busquets.triangles) == 1
    assert "FREE MAN #2 IN Z14" in busquets.headline


def test_game_review_play_grading_eval_bar_and_domino_chains() -> None:
    from app.cv.game_review import classify_move_grade, compute_game_review
    from app.cv.zones import compute_zone_analytics

    assert classify_move_grade(0.45, 0.0, 2, 5.0, False, False, 14) == ("brilliant", "!!")
    assert classify_move_grade(0.30, 0.10, 1, 6.0, False, False, 11) == ("best", "!")
    assert classify_move_grade(0.02, 0.65, 0, 6.0, False, False, 8) == ("inaccuracy", "?!")
    assert classify_move_grade(-0.70, 0.50, 0, 2.0, True, False, 8) == ("mistake", "?")
    assert classify_move_grade(-0.80, 0.50, 0, 2.0, True, True, 2) == ("blunder", "??")

    box = _dummy_box()
    fps = 25.0
    frames: list[FrameAnalytics] = []
    for f in range(60):
        # Off-ball runner #3 runs from Z11 (60, 34) into Z14 (78, 34) around f=15, dragging defender #11 by 4m
        runner_x = 60.0 if f < 15 else 78.0
        opp_y = 32.0 if f < 15 else 36.5
        players = [
            PlayerFrameState(1, "player", "A", box, 52.0, 34.0),
            PlayerFrameState(2, "player", "A", box, 76.0, 24.0),
            PlayerFrameState(3, "player", "A", box, runner_x, 34.0),
            PlayerFrameState(11, "player", "B", box, 64.0, opp_y),
            PlayerFrameState(12, "player", "B", box, 70.0, 30.0),
        ]
        vor = compute_voronoi_pitch_control([(p.x_m, p.y_m, p.team) for p in players], grid_w=40, grid_h=24)
        bx = 52.5 if f < 35 else 76.0
        by = 34.0 if f < 35 else 24.0
        frames.append(
            FrameAnalytics(
                frame_idx=f,
                timestamp_sec=round(f / fps, 3),
                players=players,
                officials=[],
                ball=BallFrameState(valid=True, interpolated=False, x_m=bx, y_m=by, speed_kmh=18.0),
                voronoi=vor,
                team_a_hull_m=None,
                team_a_hull_area_m2=None,
                team_b_hull_m=None,
                team_b_hull_area_m2=None,
                passing_lanes=[],
                in_possession_team="A",
                ball_carrier_id=1 if f < 35 else 2,
                team_a_xt_pct=52.0 if f < 35 else 68.0,
                team_b_xt_pct=48.0 if f < 35 else 32.0,
            )
        )

    zones_summary = compute_zone_analytics(frames, fps=fps, team_a_attacks_right=True, pitch=PITCH)
    events = [
        {
            "event_type": "pass_event",
            "frame": 35,
            "timestamp_sec": 1.4,
            "details": {
                "team": "A",
                "from_track_id": 1,
                "to_track_id": 2,
                "defenders_bypassed": 2,
                "distance_m": 26.0,
            },
        }
    ]

    review = compute_game_review(
        frames=frames,
        events=events,
        fps=fps,
        team_a_attacks_right=True,
        pitch=PITCH,
        zones_summary=zones_summary,
    )
    assert len(review["eval_timeline"]) > 0
    assert all(-5.0 <= pt["eval_score"] <= 5.0 for pt in review["eval_timeline"])
    assert len(review["graded_plays"]) == 1
    assert review["graded_plays"][0]["grade"] == "brilliant"
    assert review["graded_plays"][0]["symbol"] == "!!"
    assert review["team_a"]["accuracy_pct"] == 100.0
    assert len(review["domino_chains"]) >= 1
    assert review["domino_chains"][0]["runner_track_id"] == 3
    assert len(review["player_impact"]) >= 2


def test_evolution_catalog_statsbomb_normalizer_and_endpoints(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from app.evolution import compare_dynasties, get_evolution_catalog, normalize_statsbomb_events
    from app.main import create_app

    cat = get_evolution_catalog()
    assert len(cat["dynasties"]) == 6
    assert len(cat["era_trends"]) >= 6
    assert len(cat["player_dna"]) == 12
    for dna in cat["player_dna"]:
        policy_sum = sum(dna["action_policy"].values())
        assert abs(policy_sum - 1.0) < 0.02

    cmp_res = compare_dynasties(cat["dynasties"][0], cat["dynasties"][-1])
    assert 15.0 <= cmp_res["similarity_pct"] <= 99.5
    assert len(cmp_res["takeaways"]) >= 1

    sb_events = [
        {"minute": 1, "team": {"name": "Barcelona"}, "type": {"name": "Pass"}, "location": [90.0, 40.0], "pass": {"end_location": [105.0, 40.0]}},
        {"minute": 2, "team": {"name": "Barcelona"}, "type": {"name": "Pass"}, "location": [85.0, 22.0], "pass": {"end_location": [96.0, 38.0]}},
        {"minute": 3, "team": {"name": "Barcelona"}, "type": {"name": "Pressure"}, "location": [70.0, 35.0]},
        {"minute": 4, "team": {"name": "Opponent"}, "type": {"name": "Pass"}, "location": [30.0, 40.0]},
        {"minute": 5, "team": {"name": "Opponent"}, "type": {"name": "Pass"}, "location": [40.0, 30.0]},
    ]
    norm = normalize_statsbomb_events(sb_events, team_name="Barcelona", dynasty_id="sb_test")
    assert norm["id"] == "sb_test"
    assert norm["metrics"]["zone14_share_pct"] > 0.0
    assert norm["metrics"]["half_space_share_pct"] > 0.0
    assert norm["metrics"]["ppda"] >= 4.0

    app = create_app(data_dir=tmp_path / "evo_api_data")
    with TestClient(app) as client:
        r_cat = client.get("/api/evolution/catalog")
        assert r_cat.status_code == 200
        assert len(r_cat.json()["dynasties"]) == 6

        r_cmp = client.get("/api/evolution/compare?a=barca_2011&b=spain_2024")
        assert r_cmp.status_code == 200
        assert "similarity_pct" in r_cmp.json()

        r_bad = client.get("/api/evolution/compare?a=barca_2011&b=unknown_team")
        assert r_bad.status_code == 400


def test_what_if_counterfactual_simulation_and_api_validation(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from app.main import create_app
    from app.what_if import run_what_if_simulation

    sim1 = run_what_if_simulation(
        base_team_id="argentina_2022",
        opponent_id="spain_2024",
        swaps=[{"slot_role": "RW", "player_dna_id": "dybala_2026"}],
        line_shift_m=1.5,
        press_intensity=1.05,
        n_rollouts=300,
    )
    sim2 = run_what_if_simulation(
        base_team_id="argentina_2022",
        opponent_id="spain_2024",
        swaps=[{"slot_role": "RW", "player_dna_id": "dybala_2026"}],
        line_shift_m=1.5,
        press_intensity=1.05,
        n_rollouts=300,
    )
    assert sim1["deltas"] == sim2["deltas"]
    assert len(sim1["replay"]["swapped_markers"]) == 1
    assert len(sim1["replay"]["dragged_defenders"]) == 1
    assert sim1["replay"]["dragged_defenders"][0]["pull_m"] > 0.0
    assert -2.5 <= sim1["deltas"]["eval_delta"] <= 2.5

    app = create_app(data_dir=tmp_path / "whatif_api_data")
    with TestClient(app) as client:
        r_pre = client.get("/api/what-if/presets")
        assert r_pre.status_code == 200
        assert any(p["id"] == "dybala_wc2026_spain" for p in r_pre.json()["presets"])

        r_ok = client.post(
            "/api/what-if/simulate",
            json={
                "base_team_id": "argentina_2022",
                "opponent_id": "spain_2024",
                "swaps": [{"slot_role": "RW", "player_dna_id": "dybala_2026"}],
                "line_shift_m": 1.0,
                "press_intensity": 1.05,
                "n_rollouts": 200,
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["n_rollouts"] == 200

        r_bad_player = client.post(
            "/api/what-if/simulate",
            json={
                "base_team_id": "argentina_2022",
                "opponent_id": "spain_2024",
                "swaps": [{"slot_role": "RW", "player_dna_id": "nonexistent_player"}],
            },
        )
        assert r_bad_player.status_code == 400








