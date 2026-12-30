from __future__ import annotations

import math
from pathlib import Path

from fastapi.testclient import TestClient

from app.harman_curve import (
    COMPETITION_PROFILES,
    evaluate_harman_benchmark,
    gaussian_traffic_utility,
    get_harman_catalog,
    normal_cdf,
    normal_pdf,
    synthesize_ideal_target_curve,
    two_tailed_p_value,
)
from app.main import create_app


def test_true_gaussian_identities_and_bell_curve_properties() -> None:
    assert abs(normal_cdf(0.0) - 0.5) < 1e-6
    assert abs(normal_cdf(1.0) - 0.8413447) < 1e-4
    assert abs(normal_cdf(2.0) - 0.9772499) < 1e-4
    assert abs(normal_cdf(-1.0) - (1.0 - normal_cdf(1.0))) < 1e-6
    assert abs(two_tailed_p_value(1.959964) - 0.05) < 1e-3
    assert abs(normal_pdf(1.5) - normal_pdf(-1.5)) < 1e-9

    # Smooth Gaussian Goldilocks Traffic peaks strictly at mu and drops symmetrically
    peak = gaussian_traffic_utility(70.0, 70.0, 6.0)
    hi = gaussian_traffic_utility(82.0, 70.0, 6.0)
    lo = gaussian_traffic_utility(58.0, 70.0, 6.0)
    assert abs(peak - 100.0) < 1e-6
    assert abs(hi - lo) < 1e-6
    assert hi < peak


def test_ideal_target_curve_varies_by_teams_and_competition_with_dual_sigma() -> None:
    pl_clash = synthesize_ideal_target_curve("liverpool_2020", "mancity_2023", "premier_league")
    laliga_clash = synthesize_ideal_target_curve("barca_2011", "real_2017", "laliga")

    assert len(pl_clash["bands"]) == 6
    assert len(laliga_clash["bands"]) == 6

    pl_tr_mean = sum(b["target_transitionality"] for b in pl_clash["bands"]) / 6.0
    la_tr_mean = sum(b["target_transitionality"] for b in laliga_clash["bands"]) / 6.0
    assert pl_tr_mean > la_tr_mean

    # Transition band sigma should be strictly wider than structured Zone 14 sigma
    assert laliga_clash["bands"][4]["sigma_transitionality"] > laliga_clash["bands"][2]["sigma_traffic"]

    for b in pl_clash["bands"]:
        assert b["corridor_2s_low"] <= b["corridor_low"] < b["target_composite"] < b["corridor_high"] <= b["corridor_2s_high"]
        assert b["sigma_composite"] > 0.0


def test_harman_evaluation_gaussian_stats_and_counterfactual() -> None:
    res = evaluate_harman_benchmark(
        team_a_id="argentina_2022",
        team_b_id="spain_2024",
        competition_id="world_cup_final",
        include_counterfactual=True,
    )
    assert 0.0 <= res["harmonic_score"] <= 100.0
    assert res["counterfactual_score"] is not None
    assert res["counterfactual_score"] > res["harmonic_score"]
    assert res["counterfactual_delta"] > 0.0
    assert res["counterfactual_mean_z"] is not None
    assert len(res["bands"]) == 6
    assert len(res["bell_curve"]) == 71
    # Bell curve symmetry check
    assert abs(res["bell_curve"][0]["density"] - res["bell_curve"][-1]["density"]) < 1e-6

    comp_ch = res["channels"]["composite"]
    assert comp_ch["chi_squared"] >= 0.0
    assert abs(comp_ch["reduced_chi_squared"] - (comp_ch["chi_squared"] / 6.0)) < 0.05
    assert 0.0 <= comp_ch["percentile"] <= 100.0
    assert 0.0 <= comp_ch["p_value"] <= 1.0
    assert all(0.0 <= b["percentile_composite"] <= 100.0 for b in res["bands"])


def test_harman_live_telemetry_extraction_from_frames() -> None:
    frames = []
    for i in range(60):
        t = i * 0.25
        bx = 15.0 + (i / 59.0) * 75.0
        by = 34.0 + (6.0 if i % 2 == 0 else -6.0)
        frames.append(
            {
                "frame_idx": i,
                "timestamp_sec": t,
                "ball": {"valid": True, "interpolated": False, "x_m": bx, "y_m": by, "speed_kmh": 28.0 if i % 5 == 0 else 14.0},
                "players": [
                    {"track_id": 1, "team": "A", "x_m": bx - 1.5, "y_m": by, "speed_kmh": 16.0},
                    {"track_id": 2, "team": "A", "x_m": bx - 10.0, "y_m": 22.0, "speed_kmh": 12.0},
                    {"track_id": 3, "team": "A", "x_m": bx + 8.0, "y_m": 46.0, "speed_kmh": 14.5},
                    {"track_id": 4, "team": "B", "x_m": bx + 2.5, "y_m": by + 1.0, "speed_kmh": 15.5},
                    {"track_id": 5, "team": "B", "x_m": bx + 5.0, "y_m": by - 3.0, "speed_kmh": 13.0},
                    {"track_id": 6, "team": "B", "x_m": bx + 12.0, "y_m": 34.0, "speed_kmh": 11.0},
                ],
            }
        )

    res = evaluate_harman_benchmark(
        team_a_id="barca_2011",
        team_b_id="real_2017",
        competition_id="laliga",
        include_counterfactual=True,
        telemetry={"metadata": {"pitch_length_m": 105.0, "pitch_width_m": 68.0}, "frames": frames},
    )
    assert res["source_mode"] == "live_telemetry"
    assert len(res["timeline"]) >= 10
    assert all(math.isfinite(pt["z_score"]) for pt in res["timeline"])
    assert 0.0 <= res["harmonic_score"] <= 100.0


def test_harman_api_endpoints_and_validation(tmp_path: Path) -> None:
    cat = get_harman_catalog()
    assert len(cat["competitions"]) == len(COMPETITION_PROFILES)
    assert len(cat["presets"]) >= 4

    app = create_app(data_dir=tmp_path / "harman_api_data")
    with TestClient(app) as client:
        r_cat = client.get("/api/harman/catalog")
        assert r_cat.status_code == 200
        assert len(r_cat.json()["bands"]) == 6

        r_ok = client.post(
            "/api/harman/evaluate",
            json={
                "team_a_id": "argentina_2022",
                "team_b_id": "spain_2024",
                "competition_id": "world_cup_final",
                "intensity_delta": 0.15,
                "block_shift_m": 1.5,
                "directness_delta": 0.10,
                "include_counterfactual": True,
            },
        )
        assert r_ok.status_code == 200
        body = r_ok.json()
        assert body["competition"]["id"] == "world_cup_final"
        assert len(body["bands"]) == 6
        assert len(body["bell_curve"]) == 71
        assert "reduced_chi_squared" in body["channels"]["composite"]

        r_bad_team = client.post(
            "/api/harman/evaluate",
            json={"team_a_id": "unknown_fc", "team_b_id": "spain_2024", "competition_id": "laliga"},
        )
        assert r_bad_team.status_code == 400

        r_bad_job = client.post(
            "/api/harman/evaluate",
            json={
                "team_a_id": "barca_2011",
                "team_b_id": "real_2017",
                "competition_id": "laliga",
                "job_id": "../../etc/passwd",
            },
        )
        assert r_bad_job.status_code == 400
