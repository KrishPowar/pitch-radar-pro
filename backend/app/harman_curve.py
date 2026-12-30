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

COMPETITION_PROFILES: List[Dict[str, Any]] = [
    {
        "id": "ucl_knockout",
        "name": "UEFA Champions League Knockout",
        "short_name": "UCL Knockout",
        "description": "High-stakes European knockout rhythm: surgical progression, sharp Zone 14 density, and explosive transition windows.",
        "tr_bias": 6.0,
        "tm_bias": 4.5,
        "tf_bias": 5.5,
        "corridor_width": 8.0,
        "band_curve": {
            "transitionality": [42.0, 56.0, 62.0, 68.0, 84.0, 78.0],
            "tempo": [58.0, 72.0, 76.0, 74.0, 82.0, 68.0],
            "traffic": [38.0, 62.0, 78.0, 76.0, 44.0, 54.0],
        },
    },
    {
        "id": "premier_league",
        "name": "Premier League",
        "short_name": "Premier League",
        "description": "Relentless vertical pace, stretched transition lanes, and sustained high-speed running cadence across all thirds.",
        "tr_bias": 9.5,
        "tm_bias": 7.0,
        "tf_bias": 1.5,
        "corridor_width": 8.5,
        "band_curve": {
            "transitionality": [48.0, 64.0, 68.0, 74.0, 88.0, 82.0],
            "tempo": [60.0, 74.0, 76.0, 78.0, 86.0, 72.0],
            "traffic": [36.0, 56.0, 70.0, 72.0, 40.0, 48.0],
        },
    },
    {
        "id": "laliga",
        "name": "LaLiga",
        "short_name": "LaLiga",
        "description": "Positional circulation, compact mid-blocks, and technical half-space/Zone 14 orchestration with controlled transition exposure.",
        "tr_bias": -2.5,
        "tm_bias": 5.5,
        "tf_bias": 7.5,
        "corridor_width": 7.5,
        "band_curve": {
            "transitionality": [36.0, 48.0, 54.0, 60.0, 74.0, 68.0],
            "tempo": [62.0, 76.0, 80.0, 72.0, 74.0, 62.0],
            "traffic": [42.0, 66.0, 82.0, 78.0, 48.0, 58.0],
        },
    },
    {
        "id": "world_cup_final",
        "name": "FIFA World Cup Final",
        "short_name": "World Cup Final",
        "description": "Maximum structural discipline and central density punctuated by decisive, high-leverage counter-attacks.",
        "tr_bias": 2.0,
        "tm_bias": 1.5,
        "tf_bias": 8.5,
        "corridor_width": 7.5,
        "band_curve": {
            "transitionality": [38.0, 52.0, 58.0, 66.0, 82.0, 76.0],
            "tempo": [54.0, 68.0, 72.0, 70.0, 78.0, 66.0],
            "traffic": [44.0, 68.0, 84.0, 80.0, 46.0, 60.0],
        },
    },
    {
        "id": "bundesliga",
        "name": "Bundesliga",
        "short_name": "Bundesliga",
        "description": "Peak counter-pressing volatility, rapid vertical switches, and aggressive ball-loss recovery sprints.",
        "tr_bias": 11.0,
        "tm_bias": 6.5,
        "tf_bias": -2.0,
        "corridor_width": 9.0,
        "band_curve": {
            "transitionality": [50.0, 66.0, 70.0, 76.0, 90.0, 86.0],
            "tempo": [58.0, 72.0, 74.0, 76.0, 88.0, 76.0],
            "traffic": [34.0, 54.0, 66.0, 68.0, 38.0, 46.0],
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
        "note": "Benchmarks real CV telemetry from the tracked match sequence against an ideal LaLiga Clásico target curve.",
    },
    {
        "id": "wc2026_final",
        "label": "Argentina vs. Spain · World Cup Final",
        "team_a_id": "argentina_2022",
        "team_b_id": "spain_2024",
        "competition_id": "world_cup_final",
        "source_mode": "matchup",
        "note": "High-traffic Zone 14 clash with Dybala counterfactual toggle to see how pocket gravity tunes the curve.",
    },
    {
        "id": "ucl_clash",
        "label": "2011 Barça vs. 2024 Spain · UCL Knockout",
        "team_a_id": "barca_2011",
        "team_b_id": "spain_2024",
        "competition_id": "ucl_knockout",
        "source_mode": "matchup",
        "note": "Positional mastery meets modern 1v1 verticality under Champions League knockout target acoustics.",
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


def _clamp(val: float, lo: float = 5.0, hi: float = 98.0) -> float:
    return float(max(lo, min(hi, val)))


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

    tr = _clamp(35.0 + directness * 55.0 + (10.0 - ppda) * 3.2 + (def_line - 44.0) * 1.1)
    tm = _clamp(28.0 + (pass_tempo - 11.0) * 4.8 + (half_space - 24.0) * 0.9 + (possession - 50.0) * 0.35)
    tf = _clamp(36.0 + (1480.0 - compactness) * 0.085 + (zone14 - 16.0) * 1.45 + (10.0 - ppda) * 2.1)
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

    clash_tr = abs(tr_a - tr_b) * 0.18 + max(0.0, (mean_tr - 60.0) * 0.15)
    clash_tf = max(0.0, (mean_tf - 58.0) * 0.22) - abs(tr_a - tr_b) * 0.10
    clash_tm = max(0.0, (mean_tm - 60.0) * 0.16)

    comp_curve = comp["band_curve"]
    base_width = float(comp["corridor_width"])
    band_width_mult = [1.05, 0.92, 0.85, 0.95, 1.15, 1.10]

    bands: List[Dict[str, Any]] = []
    for i, meta in enumerate(TACTICAL_BANDS):
        tr_base = float(comp_curve["transitionality"][i])
        tm_base = float(comp_curve["tempo"][i])
        tf_base = float(comp_curve["traffic"][i])

        tr_shift = (mean_tr - 62.0) * 0.42 + (clash_tr if i >= 4 else clash_tr * 0.45)
        tm_shift = (mean_tm - 64.0) * 0.44 + (clash_tm if i in (1, 2, 3) else clash_tm * 0.5)
        tf_shift = (mean_tf - 60.0) * 0.46 + (clash_tf if i in (1, 2, 3) else -clash_tf * 0.25)

        t_tr = round(_clamp(tr_base + tr_shift, 18.0, 94.0), 1)
        t_tm = round(_clamp(tm_base + tm_shift, 22.0, 94.0), 1)
        t_tf = round(_clamp(tf_base + tf_shift, 18.0, 94.0), 1)

        # Ideal composite balances flow (TR + TM) with optimal spatial tension (inverted excess TF)
        t_comp = round(_clamp(0.36 * t_tr + 0.38 * t_tm + 0.26 * (100.0 - abs(t_tf - 62.0) * 1.15), 20.0, 95.0), 1)
        w = round(base_width * band_width_mult[i], 1)

        bands.append(
            {
                "band_id": meta["id"],
                "label": meta["label"],
                "sublabel": meta["sublabel"],
                "target_transitionality": t_tr,
                "target_tempo": t_tm,
                "target_traffic": t_tf,
                "target_composite": t_comp,
                "corridor_width": w,
                "corridor_low": round(max(5.0, t_comp - w), 1),
                "corridor_high": round(min(98.0, t_comp + w), 1),
                "tr_low": round(max(5.0, t_tr - w), 1),
                "tr_high": round(min(98.0, t_tr + w), 1),
                "tm_low": round(max(5.0, t_tm - w), 1),
                "tm_high": round(min(98.0, t_tm + w), 1),
                "tf_low": round(max(5.0, t_tf - w), 1),
                "tf_high": round(min(98.0, t_tf + w), 1),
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
        return 2  # Zone 14 / Pocket
    if nx < 0.34:
        return 0  # Build-Up
    if nx < 0.68:
        return 1  # Progression
    return 3  # Final Third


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

        # Physical Transitionality (0-100): vertical ball velocity + ball speed + recent possession flip
        tr = _clamp(22.0 + min(34.0, b_speed * 0.85) + min(26.0, vert_vel_mps * 2.4) + flip_impulse)
        # Physical Tempo (0-100): collective running tempo + high-speed fraction + ball circulation motion
        tm = _clamp(26.0 + min(36.0, mean_player_speed * 2.5) + high_speed_frac * 24.0 + min(18.0, b_speed * 0.45))
        # Physical Traffic (0-100): spatial crowding around ball + hull tightness proxy
        hull_tightness = 0.0
        if len(active_players) >= 6:
            xs = [float(p["x_m"]) for p in active_players]
            ys = [float(p["y_m"]) for p in active_players]
            spread_area = max(120.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
            hull_tightness = max(0.0, min(28.0, (2400.0 - spread_area) * 0.015))
        tf = _clamp(24.0 + nearest_opp_cnt * 11.5 + close_all_cnt * 4.5 + hull_tightness)

        b_idx = _classify_band_for_frame(bx_f, by_f, pitch_l, pitch_w, sec_since_flip, flipped_to_a)
        buckets[b_idx].append((tr, tm, tf))

        ib = ideal_bands[b_idx]
        comp_obs = _clamp(0.36 * tr + 0.38 * tm + 0.26 * (100.0 - abs(tf - 62.0) * 1.15), 10.0, 96.0)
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
            }
        )

    # Downsample timeline cleanly to ~1Hz smooth acoustic trace (max 45 points)
    step = max(1, len(timeline_raw) // 40)
    timeline_smooth: List[Dict[str, Any]] = []
    for i in range(0, len(timeline_raw), step):
        chunk = timeline_raw[i : i + step]
        if not chunk:
            continue
        mid = chunk[len(chunk) // 2]
        tr_m = round(float(np.mean([c["transitionality"] for c in chunk])), 1)
        tm_m = round(float(np.mean([c["tempo"] for c in chunk])), 1)
        tf_m = round(float(np.mean([c["traffic"] for c in chunk])), 1)
        co_m = round(float(np.mean([c["composite"] for c in chunk])), 1)
        t_co = round(float(np.mean([c["target_composite"] for c in chunk])), 1)
        c_lo = round(float(np.mean([c["corridor_low"] for c in chunk])), 1)
        c_hi = round(float(np.mean([c["corridor_high"] for c in chunk])), 1)
        timeline_smooth.append(
            {
                "timestamp_sec": mid["timestamp_sec"],
                "phase_band": mid["phase_band"],
                "transitionality": tr_m,
                "tempo": tm_m,
                "traffic": tf_m,
                "composite": co_m,
                "target_composite": t_co,
                "corridor_low": c_lo,
                "corridor_high": c_hi,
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
            # Blend target curve with global clip level when a short clip had sparse frames in one band
            o_tr = 0.55 * float(b["target_transitionality"]) + 0.45 * global_tr
            o_tm = 0.55 * float(b["target_tempo"]) + 0.45 * global_tm
            o_tf = 0.55 * float(b["target_traffic"]) + 0.45 * global_tf
        observed_bands.append(
            {
                "transitionality": round(_clamp(o_tr, 10.0, 96.0), 1),
                "tempo": round(_clamp(o_tm, 10.0, 96.0), 1),
                "traffic": round(_clamp(o_tf, 10.0, 96.0), 1),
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

    # Realistic real-match distortions (e.g. Zone 14 congestion, buildup tempo dip, transition spike)
    base_tr_err = np.array([-3.5, -2.0, 4.5, 6.0, 11.5, 8.5]) + rng.normal(0.0, 2.2, 6)
    base_tm_err = np.array([-7.5, -5.0, -9.5, -4.0, 4.5, -3.0]) + rng.normal(0.0, 2.0, 6)
    base_tf_err = np.array([2.5, 6.5, 13.5, 9.0, -4.0, 5.5]) + rng.normal(0.0, 2.2, 6)

    out: List[Dict[str, float]] = []
    for i, b in enumerate(ideal_bands):
        tr_mod = directness_delta * 18.0 + intensity_delta * 10.0 + block_shift_m * 1.1
        tm_mod = intensity_delta * 14.0 + directness_delta * 6.0 - max(0.0, -block_shift_m) * 1.2
        tf_mod = -block_shift_m * 2.1 - directness_delta * 9.0 + intensity_delta * 4.0

        o_tr = _clamp(float(b["target_transitionality"]) + float(base_tr_err[i]) + tr_mod, 10.0, 96.0)
        o_tm = _clamp(float(b["target_tempo"]) + float(base_tm_err[i]) + tm_mod, 10.0, 96.0)
        o_tf = _clamp(float(b["target_traffic"]) + float(base_tf_err[i]) + tf_mod, 10.0, 96.0)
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
    """Simulates a Zone-14 gravity specialist (e.g. Dybala) pulling traffic & tempo back toward target."""
    tuned: List[Dict[str, float]] = []
    zone_pull = [0.25, 0.45, 0.72, 0.58, 0.35, 0.25]
    for i, (obs, ib) in enumerate(zip(observed, ideal_bands)):
        k = zone_pull[i]
        tr = obs["transitionality"] + (float(ib["target_transitionality"]) - obs["transitionality"]) * (k * 0.65)
        tm = obs["tempo"] + (float(ib["target_tempo"]) - obs["tempo"]) * (k * 0.85) + (3.2 if i in (2, 3) else 0.8)
        tf = obs["traffic"] + (float(ib["target_traffic"]) - obs["traffic"]) * (k * 0.88) - (4.5 if i == 2 else 0.0)
        tuned.append(
            {
                "transitionality": round(_clamp(tr, 10.0, 96.0), 1),
                "tempo": round(_clamp(tm, 10.0, 96.0), 1),
                "traffic": round(_clamp(tf, 10.0, 96.0), 1),
                "sample_count": obs.get("sample_count", 0),
            }
        )
    return tuned


def _channel_adherence(obs: Sequence[float], tgt: Sequence[float], widths: Sequence[float]) -> Dict[str, Any]:
    obs_arr = np.array(obs, dtype=np.float64)
    tgt_arr = np.array(tgt, dtype=np.float64)
    w_arr = np.array(widths, dtype=np.float64)
    diff = obs_arr - tgt_arr
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    slope_err = float(np.mean(np.abs(np.diff(obs_arr) - np.diff(tgt_arr))))
    breach = float(np.mean(np.maximum(0.0, np.abs(diff) - w_arr)))
    score = float(np.clip(100.0 - 1.45 * rmse - 0.70 * slope_err - 1.35 * breach, 0.0, 100.0))
    mean_bias = float(np.mean(diff))
    in_corridor = int(np.sum(np.abs(diff) <= w_arr))
    return {
        "score": round(score, 1),
        "rmse": round(rmse, 1),
        "slope_error": round(slope_err, 1),
        "mean_bias": round(mean_bias, 1),
        "in_corridor_bands": in_corridor,
    }


def _diagnose_band(
    label: str,
    d_tr: float,
    d_tm: float,
    d_tf: float,
    d_comp: float,
    width: float,
) -> Tuple[str, str]:
    if abs(d_comp) <= width and abs(d_tf) <= width + 3.0 and abs(d_tr) <= width + 3.0:
        return "Harmonic Lock", f"{label} sits inside the ideal matchup corridor — balanced rhythm & spatial separation."

    if d_tf > width:
        return "Over-Driven Traffic", f"Spatial congestion (+{d_tf:.1f}) choking {label}; stretch horizontal width or add a half-space third-man run."
    if d_tr > width + 2.0:
        return "Over-Driven Transition", f"Vertical volatility (+{d_tr:.1f}) turning {label} into ping-pong; tighten 3-2 rest defense."
    if d_tm < -width:
        return "Recessed Tempo", f"Ball circulation sluggish ({d_tm:.1f}) in {label}; increase 1-touch vertical progression to break the block."
    if d_tm > width + 2.0:
        return "Rushed Tempo", f"Forced tempo (+{d_tm:.1f}) in {label} outpacing support structure; pause on ball to bait press."
    if d_comp < -width:
        return "Recessed Flow", f"{label} under-performing target energy ({d_comp:.1f}); inject progressive carries or pocket rotations."
    return "Over-Driven Flow", f"{label} running hotter than ideal ({d_comp:+.1f}); regulate cadence to protect structural balance."


def _match_signature(tr_bias: float, tm_bias: float, tf_bias: float, score: float) -> Tuple[str, str]:
    if score >= 84.0:
        return "Reference Harmonic Flow", "Match closely tracks the ideal matchup target curve across phases."
    if tf_bias >= 6.5 and tm_bias <= -3.5:
        return "Midfield Gridlock / Low-Block Suffocation", "Excess central traffic is suppressing circulation tempo below target."
    if tr_bias >= 6.5:
        return "Transitional Basketball Chaos", "End-to-end transition spikes are overpowering structured rest-defense."
    if tm_bias <= -5.5:
        return "Sterile Horseshoe Possession", "Slow build-up cadence falls below the matchup's vertical threat corridor."
    if tf_bias <= -6.0:
        return "Stretched Open-Pitch Duel", "Loose defensive blocks leave below-target traffic and wide transition lanes."
    return "Asymmetric Phase Drift", "Select tactical bands deviate from the ideal corridor — see phase prescriptions below."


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

    widths = [float(b["corridor_width"]) for b in ideal_bands]
    obs_tr = [o["transitionality"] for o in observed]
    obs_tm = [o["tempo"] for o in observed]
    obs_tf = [o["traffic"] for o in observed]
    obs_comp = [
        round(_clamp(0.36 * o["transitionality"] + 0.38 * o["tempo"] + 0.26 * (100.0 - abs(o["traffic"] - 62.0) * 1.15), 10.0, 96.0), 1)
        for o in observed
    ]

    tgt_tr = [float(b["target_transitionality"]) for b in ideal_bands]
    tgt_tm = [float(b["target_tempo"]) for b in ideal_bands]
    tgt_tf = [float(b["target_traffic"]) for b in ideal_bands]
    tgt_comp = [float(b["target_composite"]) for b in ideal_bands]

    ad_tr = _channel_adherence(obs_tr, tgt_tr, widths)
    ad_tm = _channel_adherence(obs_tm, tgt_tm, widths)
    ad_tf = _channel_adherence(obs_tf, tgt_tf, widths)
    ad_comp = _channel_adherence(obs_comp, tgt_comp, widths)

    # Combined Harman Preference Score (weighted across all 3 channels + composite flow shape)
    harmonic_score = round(
        0.34 * ad_comp["score"] + 0.22 * ad_tr["score"] + 0.22 * ad_tm["score"] + 0.22 * ad_tf["score"],
        1,
    )
    tier = (
        "Reference Grade"
        if harmonic_score >= 85.0
        else "Harmonic"
        if harmonic_score >= 74.0
        else "Colored / Imbalanced"
        if harmonic_score >= 60.0
        else "Distorted"
    )
    sig_title, sig_summary = _match_signature(ad_tr["mean_bias"], ad_tm["mean_bias"], ad_tf["mean_bias"], harmonic_score)

    counterfactual_score: Optional[float] = None
    tuned_comp: List[Optional[float]] = [None] * 6
    if tuned_obs is not None:
        t_tr = [o["transitionality"] for o in tuned_obs]
        t_tm = [o["tempo"] for o in tuned_obs]
        t_tf = [o["traffic"] for o in tuned_obs]
        t_co = [
            round(_clamp(0.36 * o["transitionality"] + 0.38 * o["tempo"] + 0.26 * (100.0 - abs(o["traffic"] - 62.0) * 1.15), 10.0, 96.0), 1)
            for o in tuned_obs
        ]
        tuned_comp = t_co
        c_tr = _channel_adherence(t_tr, tgt_tr, widths)
        c_tm = _channel_adherence(t_tm, tgt_tm, widths)
        c_tf = _channel_adherence(t_tf, tgt_tf, widths)
        c_co = _channel_adherence(t_co, tgt_comp, widths)
        counterfactual_score = round(
            0.34 * c_co["score"] + 0.22 * c_tr["score"] + 0.22 * c_tm["score"] + 0.22 * c_tf["score"],
            1,
        )

    merged_bands: List[Dict[str, Any]] = []
    for i, b in enumerate(ideal_bands):
        d_tr = round(obs_tr[i] - tgt_tr[i], 1)
        d_tm = round(obs_tm[i] - tgt_tm[i], 1)
        d_tf = round(obs_tf[i] - tgt_tf[i], 1)
        d_co = round(obs_comp[i] - tgt_comp[i], 1)
        status, prescription = _diagnose_band(b["label"], d_tr, d_tm, d_tf, d_co, widths[i])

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
        "signature": {"title": sig_title, "summary": sig_summary},
        "channels": {
            "composite": ad_comp,
            "transitionality": ad_tr,
            "tempo": ad_tm,
            "traffic": ad_tf,
        },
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
                "corridor_width": c["corridor_width"],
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
