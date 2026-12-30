from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.evolution import DYNASTY_CATALOG

TACTICAL_BANDS: List[Dict[str, str]] = [
    {"id": "build_up", "label": "Build-Up", "sublabel": "Z1–Z6"},
    {"id": "progression", "label": "Progression", "sublabel": "Z7–Z12"},
    {"id": "zone_14", "label": "Zone 14", "sublabel": "Pocket"},
    {"id": "final_third", "label": "Final Third", "sublabel": "Z13–Z18"},
    {"id": "atk_transition", "label": "Atk Trans", "sublabel": "0–5s Win"},
    {"id": "def_transition", "label": "Def Trans", "sublabel": "0–5s Loss"},
]

# Each competition defines empirical per-band means (mu) AND true per-band standard deviations (sigma)
# Tighter sigma in structured positional bands (Build-Up, Zone 14); wider sigma in transition bands.
COMPETITION_PROFILES: List[Dict[str, Any]] = [
    {
        "id": "ucl_knockout",
        "name": "UEFA Champions League Knockout",
        "short_name": "UCL Knockout",
        "description": "High-stakes European knockout rhythm: surgical progression, tight Zone 14 variance, and wide transition tails.",
        "band_curve": {
            "transitionality": [42.0, 56.0, 62.0, 68.0, 84.0, 78.0],
            "tempo": [58.0, 72.0, 76.0, 74.0, 82.0, 68.0],
            "traffic": [38.0, 62.0, 78.0, 76.0, 44.0, 54.0],
        },
        "band_sigma": {
            "transitionality": [6.4, 7.2, 7.6, 8.2, 10.4, 9.8],
            "tempo": [5.8, 6.2, 6.0, 6.8, 8.4, 7.8],
            "traffic": [6.2, 6.8, 5.8, 6.4, 8.8, 8.2],
        },
    },
    {
        "id": "premier_league",
        "name": "Premier League",
        "short_name": "Premier League",
        "description": "Relentless vertical pace, stretched transition lanes, and wider high-tempo dispersion across all thirds.",
        "band_curve": {
            "transitionality": [48.0, 64.0, 68.0, 74.0, 88.0, 82.0],
            "tempo": [60.0, 74.0, 76.0, 78.0, 86.0, 72.0],
            "traffic": [36.0, 56.0, 70.0, 72.0, 40.0, 48.0],
        },
        "band_sigma": {
            "transitionality": [7.2, 8.0, 8.2, 8.8, 11.0, 10.5],
            "tempo": [6.4, 6.8, 6.6, 7.2, 8.8, 8.2],
            "traffic": [6.8, 7.4, 6.6, 7.0, 9.2, 8.6],
        },
    },
    {
        "id": "laliga",
        "name": "LaLiga",
        "short_name": "LaLiga",
        "description": "Positional circulation, compact mid-blocks, and narrow technical variance in Zone 14 orchestration.",
        "band_curve": {
            "transitionality": [36.0, 48.0, 54.0, 60.0, 74.0, 68.0],
            "tempo": [62.0, 76.0, 80.0, 72.0, 74.0, 62.0],
            "traffic": [42.0, 66.0, 82.0, 78.0, 48.0, 58.0],
        },
        "band_sigma": {
            "transitionality": [5.8, 6.6, 7.0, 7.6, 9.6, 9.0],
            "tempo": [5.2, 5.6, 5.4, 6.2, 7.8, 7.4],
            "traffic": [5.6, 6.2, 5.2, 5.8, 8.0, 7.6],
        },
    },
    {
        "id": "world_cup_final",
        "name": "FIFA World Cup Final",
        "short_name": "World Cup Final",
        "description": "Maximum structural discipline and tightest central-block variance punctuated by high-leverage transition spikes.",
        "band_curve": {
            "transitionality": [38.0, 52.0, 58.0, 66.0, 82.0, 76.0],
            "tempo": [54.0, 68.0, 72.0, 70.0, 78.0, 66.0],
            "traffic": [44.0, 68.0, 84.0, 80.0, 46.0, 60.0],
        },
        "band_sigma": {
            "transitionality": [5.6, 6.4, 6.8, 7.4, 9.8, 9.2],
            "tempo": [5.4, 5.8, 5.5, 6.4, 8.0, 7.5],
            "traffic": [5.4, 6.0, 5.0, 5.6, 8.2, 7.8],
        },
    },
    {
        "id": "bundesliga",
        "name": "Bundesliga",
        "short_name": "Bundesliga",
        "description": "Peak counter-pressing volatility, rapid vertical switches, and broadest transition variance.",
        "band_curve": {
            "transitionality": [50.0, 66.0, 70.0, 76.0, 90.0, 86.0],
            "tempo": [58.0, 72.0, 74.0, 76.0, 88.0, 76.0],
            "traffic": [34.0, 54.0, 66.0, 68.0, 38.0, 46.0],
        },
        "band_sigma": {
            "transitionality": [7.5, 8.4, 8.6, 9.2, 11.4, 10.8],
            "tempo": [6.8, 7.2, 7.0, 7.6, 9.2, 8.6],
            "traffic": [7.0, 7.6, 6.8, 7.2, 9.5, 9.0],
        },
    },
]

HARMAN_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "laliga_live_clip",
        "label": "Active Broadcast Clip vs. LaLiga Ideal",
        "team_a_id": "barca_2011",
        "team_b_id": "real_2017",
        "competition_id": "laliga",
        "source_mode": "clip",
        "note": "Benchmarks real CV telemetry from the tracked match sequence against a Gaussian LaLiga Clásico distribution.",
    },
    {
        "id": "wc2026_final",
        "label": "Argentina vs. Spain · World Cup Final",
        "team_a_id": "argentina_2022",
        "team_b_id": "spain_2024",
        "competition_id": "world_cup_final",
        "source_mode": "matchup",
        "note": "Tight Zone 14 variance (σ=5.0) clash with Dybala counterfactual shift pulling tail z-scores into ±1σ.",
    },
    {
        "id": "ucl_clash",
        "label": "2011 Barça vs. 2024 Spain · UCL Knockout",
        "team_a_id": "barca_2011",
        "team_b_id": "spain_2024",
        "competition_id": "ucl_knockout",
        "source_mode": "matchup",
        "note": "Positional mastery meets modern 1v1 verticality under Champions League knockout Gaussian envelopes.",
    },
    {
        "id": "pl_heavyweight",
        "label": "2020 Liverpool vs. 2023 Man City · Premier League",
        "team_a_id": "liverpool_2020",
        "team_b_id": "mancity_2023",
        "competition_id": "premier_league",
        "source_mode": "matchup",
        "note": "Peak Gegenpress transitionality colliding with 3-2-4-1 rest-defense compactness.",
    },
]

# Empirical correlation between Transitionality & Tempo in Gaussian error propagation
RHO_TR_TM = 0.35


def _clamp(val: float, lo: float = 2.0, hi: float = 99.0) -> float:
    return float(max(lo, min(hi, val)))


def normal_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def two_tailed_p_value(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def gaussian_traffic_utility(tf_val: float, tf_mu: float, tf_sigma: float) -> float:
    """Smooth Gaussian bell-curve Goldilocks utility for Traffic centered at the matchup's ideal mu_TF."""
    eff_s = max(5.0, 2.5 * tf_sigma)
    z = (tf_val - tf_mu) / eff_s
    return 100.0 * math.exp(-0.5 * z * z)


def gaussian_composite(tr: float, tm: float, tf: float, tf_mu: float, tf_sigma: float) -> float:
    tf_util = gaussian_traffic_utility(tf, tf_mu, tf_sigma)
    return _clamp(0.36 * tr + 0.38 * tm + 0.26 * tf_util, 8.0, 98.0)


def _sigma_regime(z: float) -> str:
    az = abs(z)
    if az <= 1.0:
        return "±1σ Core (68%)"
    if az <= 2.0:
        return "1–2σ Drift (95%)"
    return ">2σ Tail Anomaly"


def _team_by_id(team_id: str) -> Dict[str, Any]:
    for d in DYNASTY_CATALOG:
        if d["id"] == team_id:
            return d
    raise ValueError(f"Unknown team profile '{team_id}'.")


def _competition_by_id(comp_id: str) -> Dict[str, Any]:
    for c in COMPETITION_PROFILES:
        if c["id"] == comp_id:
            return c
    raise ValueError(f"Unknown competition profile '{comp_id}'.")


def _team_axes(team: Dict[str, Any]) -> Tuple[float, float, float]:
    m = team["metrics"]
    directness = float(m["directness_index"])
    ppda = float(m["ppda"])
    def_line = float(m["def_line_height_m"])
    pass_tempo = float(m["pass_tempo_per_min"])
    half_space = float(m["half_space_share_pct"])
    zone14 = float(m["zone14_share_pct"])
    compactness = float(m["compactness_m2"])
    possession = float(m["possession_pct"])

    tr = _clamp(35.0 + directness * 55.0 + (10.0 - ppda) * 3.2 + (def_line - 44.0) * 1.1, 10.0, 95.0)
    tm = _clamp(28.0 + (pass_tempo - 11.0) * 4.8 + (half_space - 24.0) * 0.9 + (possession - 50.0) * 0.35, 10.0, 95.0)
    tf = _clamp(36.0 + (1480.0 - compactness) * 0.085 + (zone14 - 16.0) * 1.45 + (10.0 - ppda) * 2.1, 10.0, 95.0)
    return tr, tm, tf


def synthesize_ideal_target_curve(
    team_a_id: str,
    team_b_id: str,
    competition_id: str,
) -> Dict[str, Any]:
    team_a = _team_by_id(team_a_id)
    team_b = _team_by_id(team_b_id)
    comp = _competition_by_id(competition_id)

    tr_a, tm_a, tf_a = _team_axes(team_a)
    tr_b, tm_b, tf_b = _team_axes(team_b)

    mean_tr = 0.5 * (tr_a + tr_b)
    mean_tm = 0.5 * (tm_a + tm_b)
    mean_tf = 0.5 * (tf_a + tf_b)

    style_gap_tr = abs(tr_a - tr_b)
    style_gap_tf = abs(tf_a - tf_b)
    clash_tr = style_gap_tr * 0.18 + max(0.0, (mean_tr - 60.0) * 0.15)
    clash_tf = max(0.0, (mean_tf - 58.0) * 0.22) - style_gap_tr * 0.10
    clash_tm = max(0.0, (mean_tm - 60.0) * 0.16)

    comp_mu = comp["band_curve"]
    comp_sd = comp["band_sigma"]

    bands: List[Dict[str, Any]] = []
    for i, meta in enumerate(TACTICAL_BANDS):
        tr_shift = (mean_tr - 62.0) * 0.42 + (clash_tr if i >= 4 else clash_tr * 0.45)
        tm_shift = (mean_tm - 64.0) * 0.44 + (clash_tm if i in (1, 2, 3) else clash_tm * 0.5)
        tf_shift = (mean_tf - 60.0) * 0.46 + (clash_tf if i in (1, 2, 3) else -clash_tf * 0.25)

        mu_tr = round(_clamp(float(comp_mu["transitionality"][i]) + tr_shift, 18.0, 94.0), 1)
        mu_tm = round(_clamp(float(comp_mu["tempo"][i]) + tm_shift, 22.0, 94.0), 1)
        mu_tf = round(_clamp(float(comp_mu["traffic"][i]) + tf_shift, 18.0, 94.0), 1)

        # True variance addition: matchup style contrast slightly widens transition/traffic variance
        sd_tr = round(math.hypot(float(comp_sd["transitionality"][i]), style_gap_tr * (0.14 if i >= 4 else 0.08)), 2)
        sd_tm = round(math.hypot(float(comp_sd["tempo"][i]), abs(tm_a - tm_b) * 0.08), 2)
        sd_tf = round(math.hypot(float(comp_sd["traffic"][i]), style_gap_tf * 0.10), 2)

        # Composite target mean & analytically propagated Gaussian standard deviation
        mu_comp = round(gaussian_composite(mu_tr, mu_tm, mu_tf, mu_tf, sd_tf), 1)
        var_comp = (
            (0.36 * sd_tr) ** 2
            + (0.38 * sd_tm) ** 2
            + (0.26 * sd_tf) ** 2
            + 2.0 * RHO_TR_TM * (0.36 * sd_tr) * (0.38 * sd_tm)
        )
        sd_comp = round(max(3.2, math.sqrt(var_comp)), 2)

        bands.append(
            {
                "band_id": meta["id"],
                "label": meta["label"],
                "sublabel": meta["sublabel"],
                "target_transitionality": mu_tr,
                "target_tempo": mu_tm,
                "target_traffic": mu_tf,
                "target_composite": mu_comp,
                "sigma_transitionality": sd_tr,
                "sigma_tempo": sd_tm,
                "sigma_traffic": sd_tf,
                "sigma_composite": sd_comp,
                "corridor_width": round(sd_comp, 1),
                # ±1σ (68.27%) and ±2σ (95.45%) Gaussian envelopes per channel
                "corridor_low": round(max(2.0, mu_comp - sd_comp), 1),
                "corridor_high": round(min(99.0, mu_comp + sd_comp), 1),
                "corridor_2s_low": round(max(2.0, mu_comp - 2.0 * sd_comp), 1),
                "corridor_2s_high": round(min(99.0, mu_comp + 2.0 * sd_comp), 1),
                "tr_low": round(max(2.0, mu_tr - sd_tr), 1),
                "tr_high": round(min(99.0, mu_tr + sd_tr), 1),
                "tr_2s_low": round(max(2.0, mu_tr - 2.0 * sd_tr), 1),
                "tr_2s_high": round(min(99.0, mu_tr + 2.0 * sd_tr), 1),
                "tm_low": round(max(2.0, mu_tm - sd_tm), 1),
                "tm_high": round(min(99.0, mu_tm + sd_tm), 1),
                "tm_2s_low": round(max(2.0, mu_tm - 2.0 * sd_tm), 1),
                "tm_2s_high": round(min(99.0, mu_tm + 2.0 * sd_tm), 1),
                "tf_low": round(max(2.0, mu_tf - sd_tf), 1),
                "tf_high": round(min(99.0, mu_tf + sd_tf), 1),
                "tf_2s_low": round(max(2.0, mu_tf - 2.0 * sd_tf), 1),
                "tf_2s_high": round(min(99.0, mu_tf + 2.0 * sd_tf), 1),
            }
        )

    return {
        "team_a": {"id": team_a["id"], "name": team_a["name"], "short_name": team_a["short_name"]},
        "team_b": {"id": team_b["id"], "name": team_b["name"], "short_name": team_b["short_name"]},
        "competition": {
            "id": comp["id"],
            "name": comp["name"],
            "short_name": comp["short_name"],
            "description": comp["description"],
        },
        "team_axes": {
            "team_a": {"transitionality": round(tr_a, 1), "tempo": round(tm_a, 1), "traffic": round(tf_a, 1)},
            "team_b": {"transitionality": round(tr_b, 1), "tempo": round(tm_b, 1), "traffic": round(tf_b, 1)},
        },
        "bands": bands,
    }


def _classify_band_for_frame(
    x_m: float,
    y_m: float,
    pitch_l: float,
    pitch_w: float,
    sec_since_flip: float,
    flipped_to_attack: bool,
) -> int:
    if sec_since_flip <= 3.5:
        return 4 if flipped_to_attack else 5
    nx = x_m / max(1.0, pitch_l)
    ny = y_m / max(1.0, pitch_w)
    if 0.62 <= nx <= 0.84 and 0.25 <= ny <= 0.75:
        return 2
    if nx < 0.34:
        return 0
    if nx < 0.68:
        return 1
    return 3


def extract_observed_from_telemetry(
    telemetry: Dict[str, Any],
    ideal_bands: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]]]:
    frames = telemetry.get("frames") or []
    meta = telemetry.get("metadata") or {}
    pitch_dims = meta.get("pitch_dimensions") or telemetry.get("pitch_dimensions") or {}
    pitch_l = float(pitch_dims.get("length_m") or meta.get("pitch_length_m") or 105.0)
    pitch_w = float(pitch_dims.get("width_m") or meta.get("pitch_width_m") or 68.0)

    if not frames:
        fallback = [
            {
                "transitionality": float(b["target_transitionality"]),
                "tempo": float(b["target_tempo"]),
                "traffic": float(b["target_traffic"]),
                "sample_count": 0,
            }
            for b in ideal_bands
        ]
        return fallback, []

    buckets: List[List[Tuple[float, float, float]]] = [[] for _ in range(6)]
    timeline_raw: List[Dict[str, Any]] = []

    prev_owner: Optional[str] = None
    last_flip_t = -99.0
    flipped_to_a = True
    prev_bx: Optional[float] = None
    prev_t: Optional[float] = None

    for f in frames:
        t_sec = float(f.get("timestamp_sec") or 0.0)
        ball = f.get("ball") or {}
        players = f.get("players") or []
        active_players = [p for p in players if p.get("team") in ("A", "B") and p.get("x_m") is not None]

        bx = ball.get("x_m")
        by = ball.get("y_m")
        b_speed = float(ball.get("speed_kmh") or 0.0)

        owner: Optional[str] = None
        nearest_opp_cnt = 0
        mean_player_speed = 0.0
        high_speed_frac = 0.0

        if active_players:
            speeds = [float(p.get("speed_kmh") or 0.0) for p in active_players]
            mean_player_speed = float(np.mean(speeds))
            high_speed_frac = float(np.mean([1.0 if s >= 15.0 else 0.0 for s in speeds]))

        if bx is not None and by is not None and active_players:
            bx_f, by_f = float(bx), float(by)
            dists = [
                (math.hypot(float(p["x_m"]) - bx_f, float(p["y_m"]) - by_f), str(p["team"]))
                for p in active_players
            ]
            dists.sort(key=lambda item: item[0])
            if dists[0][0] <= 5.5:
                owner = dists[0][1]
            if owner is not None and prev_owner is not None and owner != prev_owner:
                last_flip_t = t_sec
                flipped_to_a = owner == "A"
            if owner is not None:
                prev_owner = owner

            opp_team = "B" if (owner or prev_owner or "A") == "A" else "A"
            nearest_opp_cnt = sum(1 for d, tm in dists if tm == opp_team and d <= 9.5)
            close_all_cnt = sum(1 for d, _ in dists if d <= 8.5)
        else:
            bx_f = pitch_l * 0.5
            by_f = pitch_w * 0.5
            close_all_cnt = 2

        vert_vel_mps = 0.0
        if bx is not None and prev_bx is not None and prev_t is not None and t_sec > prev_t:
            vert_vel_mps = abs(bx_f - prev_bx) / max(0.03, t_sec - prev_t)
        if bx is not None:
            prev_bx = bx_f
            prev_t = t_sec

        sec_since_flip = t_sec - last_flip_t
        flip_impulse = 22.0 * math.exp(-max(0.0, sec_since_flip) / 2.2) if last_flip_t >= 0.0 else 0.0

        tr = _clamp(22.0 + min(34.0, b_speed * 0.85) + min(26.0, vert_vel_mps * 2.4) + flip_impulse, 8.0, 96.0)
        tm = _clamp(26.0 + min(36.0, mean_player_speed * 2.5) + high_speed_frac * 24.0 + min(18.0, b_speed * 0.45), 8.0, 96.0)

        hull_tightness = 0.0
        if len(active_players) >= 6:
            xs = [float(p["x_m"]) for p in active_players]
            ys = [float(p["y_m"]) for p in active_players]
            spread_area = max(120.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
            hull_tightness = max(0.0, min(28.0, (2400.0 - spread_area) * 0.015))
        tf = _clamp(24.0 + nearest_opp_cnt * 11.5 + close_all_cnt * 4.5 + hull_tightness, 8.0, 96.0)

        b_idx = _classify_band_for_frame(bx_f, by_f, pitch_l, pitch_w, sec_since_flip, flipped_to_a)
        buckets[b_idx].append((tr, tm, tf))

        ib = ideal_bands[b_idx]
        comp_obs = gaussian_composite(tr, tm, tf, float(ib["target_traffic"]), float(ib["sigma_traffic"]))
        z_t = (comp_obs - float(ib["target_composite"])) / max(1.0, float(ib["sigma_composite"]))
        timeline_raw.append(
            {
                "timestamp_sec": round(t_sec, 2),
                "phase_band": ib["label"],
                "transitionality": round(tr, 1),
                "tempo": round(tm, 1),
                "traffic": round(tf, 1),
                "composite": round(comp_obs, 1),
                "target_composite": float(ib["target_composite"]),
                "corridor_low": float(ib["corridor_low"]),
                "corridor_high": float(ib["corridor_high"]),
                "corridor_2s_low": float(ib["corridor_2s_low"]),
                "corridor_2s_high": float(ib["corridor_2s_high"]),
                "z_score": round(z_t, 2),
            }
        )

    step = max(1, len(timeline_raw) // 40)
    timeline_smooth: List[Dict[str, Any]] = []
    for i in range(0, len(timeline_raw), step):
        chunk = timeline_raw[i : i + step]
        if not chunk:
            continue
        mid = chunk[len(chunk) // 2]
        timeline_smooth.append(
            {
                "timestamp_sec": mid["timestamp_sec"],
                "phase_band": mid["phase_band"],
                "transitionality": round(float(np.mean([c["transitionality"] for c in chunk])), 1),
                "tempo": round(float(np.mean([c["tempo"] for c in chunk])), 1),
                "traffic": round(float(np.mean([c["traffic"] for c in chunk])), 1),
                "composite": round(float(np.mean([c["composite"] for c in chunk])), 1),
                "target_composite": round(float(np.mean([c["target_composite"] for c in chunk])), 1),
                "corridor_low": round(float(np.mean([c["corridor_low"] for c in chunk])), 1),
                "corridor_high": round(float(np.mean([c["corridor_high"] for c in chunk])), 1),
                "corridor_2s_low": round(float(np.mean([c["corridor_2s_low"] for c in chunk])), 1),
                "corridor_2s_high": round(float(np.mean([c["corridor_2s_high"] for c in chunk])), 1),
                "z_score": round(float(np.mean([c["z_score"] for c in chunk])), 2),
            }
        )

    global_tr = float(np.mean([c["transitionality"] for c in timeline_raw]))
    global_tm = float(np.mean([c["tempo"] for c in timeline_raw]))
    global_tf = float(np.mean([c["traffic"] for c in timeline_raw]))

    observed_bands: List[Dict[str, float]] = []
    for idx, b in enumerate(ideal_bands):
        pts = buckets[idx]
        if len(pts) >= 4:
            o_tr = float(np.mean([p[0] for p in pts]))
            o_tm = float(np.mean([p[1] for p in pts]))
            o_tf = float(np.mean([p[2] for p in pts]))
        else:
            # Empirical Bayes shrinkage toward prior mu when band sample count is small
            n_eff = len(pts)
            w_prior = 4.0 / (n_eff + 4.0)
            o_tr = w_prior * float(b["target_transitionality"]) + (1.0 - w_prior) * global_tr
            o_tm = w_prior * float(b["target_tempo"]) + (1.0 - w_prior) * global_tm
            o_tf = w_prior * float(b["target_traffic"]) + (1.0 - w_prior) * global_tf
        observed_bands.append(
            {
                "transitionality": round(_clamp(o_tr, 8.0, 96.0), 1),
                "tempo": round(_clamp(o_tm, 8.0, 96.0), 1),
                "traffic": round(_clamp(o_tf, 8.0, 96.0), 1),
                "sample_count": len(pts),
            }
        )

    return observed_bands, timeline_smooth


def _simulate_matchup_observed(
    ideal_bands: Sequence[Dict[str, Any]],
    team_a_id: str,
    team_b_id: str,
    competition_id: str,
    intensity_delta: float = 0.0,
    block_shift_m: float = 0.0,
    directness_delta: float = 0.0,
) -> List[Dict[str, float]]:
    seed = sum(ord(ch) * (i + 1) for i, ch in enumerate(f"{team_a_id}:{team_b_id}:{competition_id}"))
    rng = np.random.default_rng(seed)

    # Realistic z-scaled distortions around the Gaussian distribution
    base_tr_z = np.array([-0.55, -0.30, 0.55, 0.72, 1.15, 0.88]) + rng.normal(0.0, 0.25, 6)
    base_tm_z = np.array([-1.25, -0.82, -1.55, -0.62, 0.55, -0.45]) + rng.normal(0.0, 0.22, 6)
    base_tf_z = np.array([0.40, 0.95, 2.15, 1.35, -0.48, 0.72]) + rng.normal(0.0, 0.24, 6)

    out: List[Dict[str, float]] = []
    for i, b in enumerate(ideal_bands):
        tr_mod = directness_delta * 18.0 + intensity_delta * 10.0 + block_shift_m * 1.1
        tm_mod = intensity_delta * 14.0 + directness_delta * 6.0 - max(0.0, -block_shift_m) * 1.2
        tf_mod = -block_shift_m * 2.1 - directness_delta * 9.0 + intensity_delta * 4.0

        o_tr = _clamp(float(b["target_transitionality"]) + float(base_tr_z[i]) * float(b["sigma_transitionality"]) + tr_mod, 8.0, 96.0)
        o_tm = _clamp(float(b["target_tempo"]) + float(base_tm_z[i]) * float(b["sigma_tempo"]) + tm_mod, 8.0, 96.0)
        o_tf = _clamp(float(b["target_traffic"]) + float(base_tf_z[i]) * float(b["sigma_traffic"]) + tf_mod, 8.0, 96.0)
        out.append(
            {
                "transitionality": round(o_tr, 1),
                "tempo": round(o_tm, 1),
                "traffic": round(o_tf, 1),
                "sample_count": 30,
            }
        )
    return out


def _apply_counterfactual_tuning(
    observed: Sequence[Dict[str, float]],
    ideal_bands: Sequence[Dict[str, Any]],
) -> List[Dict[str, float]]:
    """Simulates a Zone-14 gravity specialist pulling tail z-scores back toward the Gaussian mean."""
    tuned: List[Dict[str, float]] = []
    zone_pull = [0.25, 0.48, 0.76, 0.60, 0.35, 0.25]
    for i, (obs, ib) in enumerate(zip(observed, ideal_bands)):
        k = zone_pull[i]
        tr = obs["transitionality"] + (float(ib["target_transitionality"]) - obs["transitionality"]) * (k * 0.68)
        tm = obs["tempo"] + (float(ib["target_tempo"]) - obs["tempo"]) * (k * 0.85) + (2.5 if i in (2, 3) else 0.6)
        tf = obs["traffic"] + (float(ib["target_traffic"]) - obs["traffic"]) * (k * 0.88)
        tuned.append(
            {
                "transitionality": round(_clamp(tr, 8.0, 96.0), 1),
                "tempo": round(_clamp(tm, 8.0, 96.0), 1),
                "traffic": round(_clamp(tf, 8.0, 96.0), 1),
                "sample_count": obs.get("sample_count", 0),
            }
        )
    return tuned


def _gaussian_channel_stats(obs: Sequence[float], mu: Sequence[float], sigma: Sequence[float]) -> Dict[str, Any]:
    obs_arr = np.array(obs, dtype=np.float64)
    mu_arr = np.array(mu, dtype=np.float64)
    sd_arr = np.maximum(1.0, np.array(sigma, dtype=np.float64))

    diff = obs_arr - mu_arr
    z_arr = diff / sd_arr
    abs_z = np.abs(z_arr)

    # True Gaussian likelihood per band: exp(-z^2 / 2) in (0, 1]
    likelihoods = np.exp(-0.5 * (z_arr ** 2))
    mean_likelihood = float(np.mean(likelihoods))

    # Z-standardized gradient shape consistency
    z_slope_err = float(np.mean(np.abs(np.diff(z_arr))))
    shape_likelihood = math.exp(-0.22 * (z_slope_err ** 2))

    # Smooth Gaussian adherence score (0-100)
    score = float(np.clip(100.0 * (0.78 * mean_likelihood + 0.22 * shape_likelihood), 0.0, 100.0))

    chi_sq = float(np.sum(z_arr ** 2))
    dof = len(obs_arr)
    reduced_chi_sq = chi_sq / max(1, dof)
    mean_z = float(np.mean(z_arr))
    rms_z = math.sqrt(reduced_chi_sq)
    max_abs_z = float(np.max(abs_z))

    return {
        "score": round(score, 1),
        "rmse": round(float(np.sqrt(np.mean(diff ** 2))), 1),
        "slope_error": round(float(np.mean(np.abs(np.diff(obs_arr) - np.diff(mu_arr)))), 1),
        "mean_bias": round(float(np.mean(diff)), 1),
        "mean_z": round(mean_z, 2),
        "rms_z": round(rms_z, 2),
        "max_abs_z": round(max_abs_z, 2),
        "percentile": round(normal_cdf(mean_z) * 100.0, 1),
        "p_value": round(two_tailed_p_value(rms_z), 4),
        "chi_squared": round(chi_sq, 2),
        "reduced_chi_squared": round(reduced_chi_sq, 2),
        "in_corridor_bands": int(np.sum(abs_z <= 1.0)),
        "in_2sigma_bands": int(np.sum(abs_z <= 2.0)),
        "tail_anomalies": int(np.sum(abs_z > 2.0)),
    }


def _diagnose_band_gaussian(
    label: str,
    z_tr: float,
    z_tm: float,
    z_tf: float,
    z_comp: float,
) -> Tuple[str, str]:
    max_z = max(abs(z_tr), abs(z_tm), abs(z_tf), abs(z_comp))
    if max_z <= 1.0:
        return "Harmonic Lock (±1σ)", f"{label} sits inside the 68% Gaussian core — balanced rhythm & spatial separation."

    if z_tf > 2.0:
        return "2σ Traffic Tail", f"Extreme central congestion ({z_tf:+.2f}σ, P{normal_cdf(z_tf)*100:.0f}) choking {label}; stretch width or add a half-space runner."
    if z_tf > 1.0:
        return "Over-Driven Traffic", f"Elevated spatial density ({z_tf:+.2f}σ) tightening {label}; open passing angles via weak-side switches."
    if z_tf < -2.0:
        return "2σ Open-Block Tail", f"Severe defensive separation ({z_tf:+.2f}σ) leaving {label} dangerously exposed; compress vertical spacing."
    if z_tr > 1.5:
        return "Over-Driven Transition", f"Vertical volatility ({z_tr:+.2f}σ) pushing {label} into end-to-end ping-pong; lock 3-2 rest defense."
    if z_tm < -1.0:
        return "Recessed Tempo", f"Circulation cadence lagging ({z_tm:+.2f}σ, P{normal_cdf(z_tm)*100:.0f}) in {label}; accelerate 1-touch vertical progression."
    if z_tm > 1.5:
        return "Rushed Tempo", f"Forced tempo ({z_tm:+.2f}σ) outpacing support lines in {label}; pause on ball to bait press."
    if z_comp < -1.0:
        return "Recessed Flow", f"{label} sits below the 68% core ({z_comp:+.2f}σ); inject progressive carries or pocket rotations."
    return "Over-Driven Flow", f"{label} running above the 68% core ({z_comp:+.2f}σ); regulate cadence to preserve structural shape."


def _match_signature_gaussian(
    z_tr: float,
    z_tm: float,
    z_tf: float,
    score: float,
    reduced_chi_sq: float,
) -> Tuple[str, str]:
    if score >= 82.0 and reduced_chi_sq <= 0.85:
        return "Reference Gaussian Lock", "Match operates cleanly inside the ±1σ (68%) ideal matchup distribution."
    if z_tf >= 1.1 and z_tm <= -0.6:
        return "Midfield Gridlock / Low-Block Suffocation", f"Positive Traffic tail ({z_tf:+.2f}σ) is compressing Tempo ({z_tm:+.2f}σ) below the 68% core."
    if z_tr >= 1.1:
        return "Transitional Basketball Chaos", f"High Transitionality tail ({z_tr:+.2f}σ) is overpowering structured rest-defense."
    if z_tm <= -1.0:
        return "Sterile Horseshoe Possession", f"Negative Tempo drift ({z_tm:+.2f}σ) sits in the lower tail of the matchup distribution."
    if z_tf <= -1.1:
        return "Stretched Open-Pitch Duel", f"Negative Traffic tail ({z_tf:+.2f}σ) reflects loose blocks and wide transition lanes."
    return "Asymmetric Phase Drift", f"Reduced χ²/df = {reduced_chi_sq:.2f} — select bands drift outside ±1σ; inspect z-scores below."


def _build_bell_curve_samples() -> List[Dict[str, float]]:
    """Standard normal N(0, 1) density curve from -3.5σ to +3.5σ for direct bell-curve visualization."""
    zs = np.linspace(-3.5, 3.5, 71)
    pts: List[Dict[str, float]] = []
    for z in zs:
        zf = float(z)
        d = normal_pdf(zf)
        pts.append(
            {
                "z": round(zf, 2),
                "density": round(d, 4),
                "core_1s": round(d, 4) if abs(zf) <= 1.0 else 0.0,
                "band_2s": round(d, 4) if abs(zf) <= 2.0 else 0.0,
            }
        )
    return pts


def evaluate_harman_benchmark(
    team_a_id: str = "barca_2011",
    team_b_id: str = "real_2017",
    competition_id: str = "laliga",
    intensity_delta: float = 0.0,
    block_shift_m: float = 0.0,
    directness_delta: float = 0.0,
    include_counterfactual: bool = False,
    telemetry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    ideal = synthesize_ideal_target_curve(team_a_id, team_b_id, competition_id)
    ideal_bands = ideal["bands"]

    timeline: List[Dict[str, Any]] = []
    source_used = "matchup_model"
    if telemetry is not None and (telemetry.get("frames") or []):
        observed, timeline = extract_observed_from_telemetry(telemetry, ideal_bands)
        source_used = "live_telemetry"
    else:
        observed = _simulate_matchup_observed(
            ideal_bands,
            team_a_id=team_a_id,
            team_b_id=team_b_id,
            competition_id=competition_id,
            intensity_delta=intensity_delta,
            block_shift_m=block_shift_m,
            directness_delta=directness_delta,
        )

    tuned_obs = _apply_counterfactual_tuning(observed, ideal_bands) if include_counterfactual else None

    obs_tr = [o["transitionality"] for o in observed]
    obs_tm = [o["tempo"] for o in observed]
    obs_tf = [o["traffic"] for o in observed]
    obs_comp = [
        round(
            gaussian_composite(
                o["transitionality"],
                o["tempo"],
                o["traffic"],
                float(b["target_traffic"]),
                float(b["sigma_traffic"]),
            ),
            1,
        )
        for o, b in zip(observed, ideal_bands)
    ]

    mu_tr = [float(b["target_transitionality"]) for b in ideal_bands]
    mu_tm = [float(b["target_tempo"]) for b in ideal_bands]
    mu_tf = [float(b["target_traffic"]) for b in ideal_bands]
    mu_comp = [float(b["target_composite"]) for b in ideal_bands]

    sd_tr = [float(b["sigma_transitionality"]) for b in ideal_bands]
    sd_tm = [float(b["sigma_tempo"]) for b in ideal_bands]
    sd_tf = [float(b["sigma_traffic"]) for b in ideal_bands]
    sd_comp = [float(b["sigma_composite"]) for b in ideal_bands]

    ad_tr = _gaussian_channel_stats(obs_tr, mu_tr, sd_tr)
    ad_tm = _gaussian_channel_stats(obs_tm, mu_tm, sd_tm)
    ad_tf = _gaussian_channel_stats(obs_tf, mu_tf, sd_tf)
    ad_comp = _gaussian_channel_stats(obs_comp, mu_comp, sd_comp)

    harmonic_score = round(
        0.34 * ad_comp["score"] + 0.22 * ad_tr["score"] + 0.22 * ad_tm["score"] + 0.22 * ad_tf["score"],
        1,
    )
    tier = (
        "Reference Grade (±1σ)"
        if harmonic_score >= 82.0
        else "Harmonic Core"
        if harmonic_score >= 70.0
        else "1–2σ Colored Drift"
        if harmonic_score >= 52.0
        else ">2σ Tail Distortion"
    )
    sig_title, sig_summary = _match_signature_gaussian(
        ad_tr["mean_z"], ad_tm["mean_z"], ad_tf["mean_z"], harmonic_score, ad_comp["reduced_chi_squared"]
    )

    counterfactual_score: Optional[float] = None
    counterfactual_mean_z: Optional[float] = None
    tuned_comp: List[Optional[float]] = [None] * 6
    if tuned_obs is not None:
        t_tr = [o["transitionality"] for o in tuned_obs]
        t_tm = [o["tempo"] for o in tuned_obs]
        t_tf = [o["traffic"] for o in tuned_obs]
        t_co = [
            round(
                gaussian_composite(
                    o["transitionality"],
                    o["tempo"],
                    o["traffic"],
                    float(b["target_traffic"]),
                    float(b["sigma_traffic"]),
                ),
                1,
            )
            for o, b in zip(tuned_obs, ideal_bands)
        ]
        tuned_comp = t_co
        c_tr = _gaussian_channel_stats(t_tr, mu_tr, sd_tr)
        c_tm = _gaussian_channel_stats(t_tm, mu_tm, sd_tm)
        c_tf = _gaussian_channel_stats(t_tf, mu_tf, sd_tf)
        c_co = _gaussian_channel_stats(t_co, mu_comp, sd_comp)
        counterfactual_score = round(
            0.34 * c_co["score"] + 0.22 * c_tr["score"] + 0.22 * c_tm["score"] + 0.22 * c_tf["score"],
            1,
        )
        counterfactual_mean_z = c_co["mean_z"]

    merged_bands: List[Dict[str, Any]] = []
    for i, b in enumerate(ideal_bands):
        d_tr = round(obs_tr[i] - mu_tr[i], 1)
        d_tm = round(obs_tm[i] - mu_tm[i], 1)
        d_tf = round(obs_tf[i] - mu_tf[i], 1)
        d_co = round(obs_comp[i] - mu_comp[i], 1)

        z_tr = round(d_tr / max(1.0, sd_tr[i]), 2)
        z_tm = round(d_tm / max(1.0, sd_tm[i]), 2)
        z_tf = round(d_tf / max(1.0, sd_tf[i]), 2)
        z_co = round(d_co / max(1.0, sd_comp[i]), 2)

        status, prescription = _diagnose_band_gaussian(b["label"], z_tr, z_tm, z_tf, z_co)

        row = dict(b)
        row.update(
            {
                "observed_transitionality": obs_tr[i],
                "observed_tempo": obs_tm[i],
                "observed_traffic": obs_tf[i],
                "observed_composite": obs_comp[i],
                "delta_transitionality": d_tr,
                "delta_tempo": d_tm,
                "delta_traffic": d_tf,
                "delta_composite": d_co,
                "z_transitionality": z_tr,
                "z_tempo": z_tm,
                "z_traffic": z_tf,
                "z_composite": z_co,
                "percentile_composite": round(normal_cdf(z_co) * 100.0, 1),
                "percentile_transitionality": round(normal_cdf(z_tr) * 100.0, 1),
                "percentile_tempo": round(normal_cdf(z_tm) * 100.0, 1),
                "percentile_traffic": round(normal_cdf(z_tf) * 100.0, 1),
                "p_value_composite": round(two_tailed_p_value(z_co), 4),
                "sigma_regime": _sigma_regime(z_co),
                "status": status,
                "prescription": prescription,
                "sample_count": observed[i].get("sample_count", 0),
                "tuned_composite": tuned_comp[i],
                "tuned_transitionality": tuned_obs[i]["transitionality"] if tuned_obs else None,
                "tuned_tempo": tuned_obs[i]["tempo"] if tuned_obs else None,
                "tuned_traffic": tuned_obs[i]["traffic"] if tuned_obs else None,
            }
        )
        merged_bands.append(row)

    return {
        "source_mode": source_used,
        "team_a": ideal["team_a"],
        "team_b": ideal["team_b"],
        "competition": ideal["competition"],
        "team_axes": ideal["team_axes"],
        "harmonic_score": harmonic_score,
        "harmonic_tier": tier,
        "counterfactual_score": counterfactual_score,
        "counterfactual_delta": round(counterfactual_score - harmonic_score, 1) if counterfactual_score is not None else None,
        "counterfactual_mean_z": counterfactual_mean_z,
        "signature": {"title": sig_title, "summary": sig_summary},
        "channels": {
            "composite": ad_comp,
            "transitionality": ad_tr,
            "tempo": ad_tm,
            "traffic": ad_tf,
        },
        "bell_curve": _build_bell_curve_samples(),
        "bands": merged_bands,
        "timeline": timeline,
    }


def get_harman_catalog() -> Dict[str, Any]:
    return {
        "competitions": [
            {
                "id": c["id"],
                "name": c["name"],
                "short_name": c["short_name"],
                "description": c["description"],
                "corridor_width": round(float(np.mean(c["band_sigma"]["tempo"])), 1),
            }
            for c in COMPETITION_PROFILES
        ],
        "teams": [
            {
                "id": d["id"],
                "name": d["name"],
                "short_name": d["short_name"],
                "era": d["era"],
                "archetype": d["archetype"],
            }
            for d in DYNASTY_CATALOG
        ],
        "presets": HARMAN_PRESETS,
        "bands": TACTICAL_BANDS,
    }
