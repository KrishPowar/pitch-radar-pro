from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.config import PITCH
from app.cv.game_review import sample_xt_at_point
from app.cv.zones import COL_EDGES_NORM, ROW_EDGES_NORM, classify_pitch_zone
from app.evolution import DYNASTY_CATALOG, PLAYER_DNA_CATALOG

WHAT_IF_PRESETS: List[Dict[str, object]] = [
    {
        "id": "dybala_wc2026_spain",
        "title": "Dybala in 2026 WC Final vs. Spain",
        "subtitle": "Insert Paulo Dybala (DNA as of 2026-06-01) into Argentina's right half-space against Spain's Euro 2024 high press.",
        "base_team_id": "argentina_2022",
        "opponent_id": "spain_2024",
        "swaps": [{"slot_role": "RW", "player_dna_id": "dybala_2026"}],
        "line_shift_m": 1.5,
        "press_intensity": 1.05,
    },
    {
        "id": "busquets_city_vs_klopp",
        "title": "Prime Busquets (2012) in 2023 Man City vs. Klopp Liverpool",
        "subtitle": "Anchor Man City's 3-2-4-1 box midfield with 2012 Busquets against Liverpool's 51.4m Gegenpress.",
        "base_team_id": "mancity_2023",
        "opponent_id": "liverpool_2020",
        "swaps": [{"slot_role": "LDM", "player_dna_id": "busquets_2012"}],
        "line_shift_m": 0.0,
        "press_intensity": 1.0,
    },
    {
        "id": "mbappe_barca_vs_spain",
        "title": "Mbappé (2026) in 2011 Pep Barça vs. 2024 Spain",
        "subtitle": "Inject Mbappé's direct left-channel pace into Guardiola's 2011 positional machine against Spain's high line.",
        "base_team_id": "barca_2011",
        "opponent_id": "spain_2024",
        "swaps": [{"slot_role": "LW", "player_dna_id": "mbappe_2026"}],
        "line_shift_m": 1.0,
        "press_intensity": 1.1,
    },
    {
        "id": "kdb_arg_vs_real",
        "title": "De Bruyne (2023) + Messi in Argentina vs. 2017 Real Madrid",
        "subtitle": "Pair De Bruyne's right half-space delivery with Messi's Z14 gravity against Zidane's diamond.",
        "base_team_id": "argentina_2022",
        "opponent_id": "real_2017",
        "swaps": [{"slot_role": "RCM", "player_dna_id": "kdb_2023"}],
        "line_shift_m": 2.0,
        "press_intensity": 1.05,
    },
]


def _zone_center_m(zone_code: str) -> Tuple[float, float]:
    try:
        zid = int(zone_code.replace("Z", ""))
    except ValueError:
        zid = 11
    zid = max(1, min(18, zid))
    col = (zid - 1) // 3
    row = (zid - 1) % 3
    cx = 0.5 * (COL_EDGES_NORM[col] + COL_EDGES_NORM[col + 1]) * PITCH.length_m
    cy = 0.5 * (ROW_EDGES_NORM[row] + ROW_EDGES_NORM[row + 1]) * PITCH.width_m
    return (round(cx, 1), round(cy, 1))


def _dna_centroid(dna: Dict[str, object]) -> Tuple[float, float]:
    occ = dna.get("zone_occupancy", {})
    if not isinstance(occ, dict) or not occ:
        return (72.0, 34.0)
    wx, wy, wsum = 0.0, 0.0, 0.0
    for code, w in occ.items():
        cx, cy = _zone_center_m(str(code))
        wf = float(w)
        wx += cx * wf
        wy += cy * wf
        wsum += wf
    if wsum <= 1e-6:
        return (72.0, 34.0)
    return (round(wx / wsum, 1), round(wy / wsum, 1))


def _baseline_policy_for_team(dynasty: Dict[str, object]) -> Dict[str, float]:
    m = dynasty["metrics"]
    assert isinstance(m, dict)
    direct = float(m.get("directness_index", 0.45))
    z14 = float(m.get("zone14_share_pct", 20.0)) / 100.0
    hs = float(m.get("half_space_share_pct", 30.0)) / 100.0
    lb = float(np.clip(0.20 + 0.18 * direct + 0.20 * z14, 0.16, 0.36))
    wp = float(np.clip(0.36 - 0.18 * direct + 0.10 * z14, 0.16, 0.40))
    carry = float(np.clip(0.16 + 0.18 * hs, 0.12, 0.28))
    sw = float(np.clip(0.12 + 0.10 * direct, 0.08, 0.20))
    shot = max(0.05, 1.0 - (lb + wp + carry + sw))
    tot = lb + wp + carry + sw + shot
    return {
        "line_break_pass": lb / tot,
        "wall_pass": wp / tot,
        "progressive_carry": carry / tot,
        "wide_switch": sw / tot,
        "shot": shot / tot,
    }


def _simulate_batch(
    team_dynasty: Dict[str, object],
    opp_dynasty: Dict[str, object],
    swapped_dnas: Sequence[Tuple[str, Dict[str, object]]],
    line_shift_m: float,
    press_intensity: float,
    n_rollouts: int,
    seed: int,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    tm = team_dynasty["metrics"]
    om = opp_dynasty["metrics"]
    assert isinstance(tm, dict) and isinstance(om, dict)

    base_policy = _baseline_policy_for_team(team_dynasty)
    opp_ppda = float(om.get("ppda", 8.0))
    opp_press_pressure = float(np.clip((11.5 - opp_ppda) / 7.5, 0.15, 0.95))
    opp_line_m = float(om.get("def_line_height_m", 46.0))
    own_tempo = float(tm.get("pass_tempo_per_min", 15.5))

    eff_policy = dict(base_policy)
    extra_gravity = 0.0
    avg_press_res = 83.0
    dna_zones_bonus: Dict[str, float] = {}
    swap_centroids: List[Tuple[float, float]] = []

    if swapped_dnas:
        blend = min(0.55, 0.26 * len(swapped_dnas))
        pol_sum = {k: 0.0 for k in base_policy}
        grav_vals: List[float] = []
        pr_vals: List[float] = []
        for _, dna in swapped_dnas:
            ap = dna["action_policy"]
            assert isinstance(ap, dict)
            for k in pol_sum:
                pol_sum[k] += float(ap.get(k, 0.0))
            grav_vals.append(float(dna.get("gravity_m", 2.4)))
            pr_vals.append(float(dna.get("press_resistance", 84.0)))
            swap_centroids.append(_dna_centroid(dna))
            occ = dna.get("zone_occupancy", {})
            if isinstance(occ, dict):
                for zc, zv in occ.items():
                    dna_zones_bonus[str(zc)] = max(dna_zones_bonus.get(str(zc), 0.0), float(zv))

        n_sw = float(len(swapped_dnas))
        for k in eff_policy:
            eff_policy[k] = (1.0 - blend) * base_policy[k] + blend * (pol_sum[k] / n_sw)
        extra_gravity = max(-0.5, float(np.mean(grav_vals)) - 2.3)
        avg_press_res = float(np.mean(pr_vals))

    pol_keys = ["line_break_pass", "wall_pass", "progressive_carry", "wide_switch", "shot"]
    pol_probs = np.array([eff_policy[k] for k in pol_keys], dtype=np.float64)
    pol_probs /= float(np.sum(pol_probs))

    press_res_factor = (avg_press_res - 80.0) / 100.0
    high_line_bonus = max(0.0, (opp_line_m - 46.0) * 0.012) * (1.0 + eff_policy["progressive_carry"] * 1.5)
    tactical_push = float(np.clip(line_shift_m, -6.0, 6.0)) * 0.45
    tactical_press = float(np.clip(press_intensity, 0.7, 1.3))

    total_xt = 0.0
    z14_hits = 0
    hs_hits = 0
    line_breaks = 0
    shots = 0
    turnovers = 0
    total_actions = 0

    for _ in range(n_rollouts):
        x = float(np.clip(rng.normal(44.0 + tactical_push, 8.5), 18.0, 66.0))
        y = float(np.clip(rng.normal(34.0, 14.0), 6.0, 62.0))
        poss_xt = 0.0
        hit_z14 = False
        hit_hs = False

        for step in range(8):
            total_actions += 1
            z_now = classify_pitch_zone(x, y, attacks_right=True, pitch=PITCH)
            if z_now.zone_id == 14:
                hit_z14 = True
            if "Half-Space" in z_now.lane:
                hit_hs = True

            # Bias shot probability slightly when inside attacking third
            step_probs = pol_probs.copy()
            if x < 68.0:
                step_probs[4] *= 0.15
            elif x >= 82.0:
                step_probs[4] *= 2.4
            step_probs /= float(np.sum(step_probs))

            act_idx = int(rng.choice(5, p=step_probs))
            action = pol_keys[act_idx]

            # Gravity opens receiving space -> raises completion & xT gain
            gravity_open_bonus = extra_gravity * 0.045
            if swap_centroids and action in ("line_break_pass", "wall_pass"):
                tcx, tcy = swap_centroids[step % len(swap_centroids)]
                pull_w = 0.38 if action == "wall_pass" else 0.48
                nx = x + pull_w * (tcx - x) + float(rng.normal(4.5, 4.0))
                ny = y + pull_w * (tcy - y) + float(rng.normal(0.0, 5.5))
            elif action == "line_break_pass":
                nx = x + float(rng.normal(14.5 + extra_gravity * 1.4, 4.5))
                ny = y + float(rng.normal(0.0, 8.0))
            elif action == "wall_pass":
                nx = x + float(rng.normal(7.5, 3.0))
                ny = y + float(rng.normal(0.0, 6.0))
            elif action == "progressive_carry":
                nx = x + float(rng.normal(11.0 + (opp_line_m - 46.0) * 0.4, 4.2))
                ny = y + float(rng.normal((34.0 - y) * 0.18, 5.0))
            elif action == "wide_switch":
                nx = x + float(rng.normal(6.5, 4.0))
                ny = (68.0 - y) + float(rng.normal(0.0, 6.0))
            else:
                shots += 1
                shot_xt = sample_xt_at_point(x, y, attacks_right=True, pitch=PITCH) * (1.25 + extra_gravity * 0.08)
                poss_xt += shot_xt
                break

            nx = float(np.clip(nx, 8.0, 102.0))
            ny = float(np.clip(ny, 3.0, 65.0))

            base_comp = (
                0.84
                if action == "wall_pass"
                else 0.78
                if action == "wide_switch"
                else 0.75
                if action == "progressive_carry"
                else 0.69
            )
            comp_prob = float(
                np.clip(
                    base_comp
                    - opp_press_pressure * 0.14
                    + press_res_factor * 0.35
                    + gravity_open_bonus
                    + high_line_bonus
                    + (own_tempo - 15.0) * 0.006,
                    0.35,
                    0.95,
                )
            )

            if float(rng.random()) > comp_prob:
                turnovers += 1
                break

            xt0 = sample_xt_at_point(x, y, attacks_right=True, pitch=PITCH)
            xt1 = sample_xt_at_point(nx, ny, attacks_right=True, pitch=PITCH)
            poss_xt += max(0.0, xt1 - xt0)
            if action == "line_break_pass" and (nx - x) >= 10.0:
                line_breaks += 1

            x, y = nx, ny
            z_new = classify_pitch_zone(x, y, attacks_right=True, pitch=PITCH)
            if z_new.zone_id == 14:
                hit_z14 = True
            if "Half-Space" in z_new.lane:
                hit_hs = True

        # Counter-press recovery bonus from tactical press intensity
        poss_xt *= (0.94 + 0.06 * tactical_press)
        total_xt += poss_xt
        if hit_z14:
            z14_hits += 1
        if hit_hs:
            hs_hits += 1

    scale_10 = 10.0 / float(max(1, n_rollouts))
    xt_per_10 = round(total_xt * scale_10, 3)
    z14_pct = round(100.0 * z14_hits / float(max(1, n_rollouts)), 1)
    hs_pct = round(100.0 * hs_hits / float(max(1, n_rollouts)), 1)
    lb_per_10 = round(line_breaks * scale_10, 2)
    shots_per_10 = round(shots * scale_10, 2)
    retention_pct = round(100.0 * (1.0 - turnovers / float(max(1, total_actions))), 1)

    return {
        "xt_per_10_poss": xt_per_10,
        "zone14_entry_pct": z14_pct,
        "half_space_pct": hs_pct,
        "line_breaks_per_10": lb_per_10,
        "shots_per_10": shots_per_10,
        "press_retention_pct": retention_pct,
    }


def _build_replay_sequence(
    base_dynasty: Dict[str, object],
    opp_dynasty: Dict[str, object],
    swaps: Sequence[Tuple[str, Dict[str, object]]],
    line_shift_m: float,
) -> Dict[str, object]:
    base_players = [dict(p) for p in base_dynasty["phases"]["mid_block"]]  # type: ignore[index]
    opp_players_raw = opp_dynasty["phases"]["high_press"]  # type: ignore[index]
    opp_players = [
        {"role": p["role"], "x_m": round(105.0 - float(p["x_m"]), 1), "y_m": round(68.0 - float(p["y_m"]), 1)}
        for p in opp_players_raw
    ]

    cf_players = [dict(p) for p in base_players]
    swapped_markers: List[Dict[str, object]] = []
    dragged_defenders: List[Dict[str, object]] = []

    for slot_role, dna in swaps:
        cx, cy = _dna_centroid(dna)
        target_idx = next((i for i, p in enumerate(cf_players) if str(p["role"]) == slot_role), None)
        if target_idx is None:
            target_idx = min(len(cf_players) - 1, 9)
        orig_x = float(cf_players[target_idx]["x_m"])
        orig_y = float(cf_players[target_idx]["y_m"])
        new_x = round(float(np.clip(0.35 * orig_x + 0.65 * cx + line_shift_m * 0.6, 15.0, 96.0)), 1)
        new_y = round(float(np.clip(0.35 * orig_y + 0.65 * cy, 6.0, 62.0)), 1)
        cf_players[target_idx] = {"role": str(dna["name"]).split()[-1][:8], "x_m": new_x, "y_m": new_y, "swapped": True}
        grav = float(dna.get("gravity_m", 2.8))
        swapped_markers.append(
            {
                "slot_role": slot_role,
                "player_name": dna["name"],
                "as_of_date": dna["as_of_date"],
                "orig_xy": [orig_x, orig_y],
                "new_xy": [new_x, new_y],
                "gravity_m": grav,
                "primary_zone": str(dna["primary_zones"][0]) if dna.get("primary_zones") else "Z14",
            }
        )

        # Pull nearest opposing outfielder toward the high-gravity creator
        nearest_opp = min(
            opp_players[1:],
            key=lambda o: float(np.hypot(float(o["x_m"]) - new_x, float(o["y_m"]) - new_y)),
        )
        ox, oy = float(nearest_opp["x_m"]), float(nearest_opp["y_m"])
        dist = max(1.0, float(np.hypot(new_x - ox, new_y - oy)))
        pull = min(3.4, max(1.2, grav * 0.65))
        nx = round(float(np.clip(ox + ((new_x - ox) / dist) * pull, 8.0, 98.0)), 1)
        ny = round(float(np.clip(oy + ((new_y - oy) / dist) * pull, 5.0, 63.0)), 1)
        dragged_defenders.append(
            {
                "role": nearest_opp["role"],
                "from_xy": [ox, oy],
                "to_xy": [nx, ny],
                "pull_m": round(pull, 1),
            }
        )

    dm_pt = next((p for p in cf_players if str(p["role"]) in ("DM", "LDM", "LCM")), cf_players[5])
    st_pt = cf_players[-1]
    base_mid = base_players[min(len(base_players) - 1, 7)]
    base_wing = base_players[min(len(base_players) - 1, 10)]

    base_ball_path = [
        [round(float(dm_pt["x_m"]) - 4.0, 1), round(float(dm_pt["y_m"]), 1)],
        [round(float(base_mid["x_m"]), 1), round(float(base_mid["y_m"]), 1)],
        [round(float(base_wing["x_m"]), 1), round(float(base_wing["y_m"]), 1)],
        [round(min(96.0, float(base_wing["x_m"]) + 7.0), 1), round(float(base_wing["y_m"]), 1)],
    ]

    if swapped_markers:
        sw = swapped_markers[0]
        sw_xy = sw["new_xy"]
        cf_ball_path = [
            [round(float(dm_pt["x_m"]) - 4.0, 1), round(float(dm_pt["y_m"]), 1)],
            [round(float(dm_pt["x_m"]) + 6.0, 1), round(float(dm_pt["y_m"]) + 3.0, 1)],
            [float(sw_xy[0]), float(sw_xy[1])],
            [round(min(98.0, max(86.0, float(st_pt["x_m"]) + 4.0)), 1), round(float(st_pt["y_m"]) * 0.6 + 34.0 * 0.4, 1)],
        ]
    else:
        cf_ball_path = base_ball_path

    return {
        "team_players": cf_players,
        "opponent_players": opp_players,
        "swapped_markers": swapped_markers,
        "dragged_defenders": dragged_defenders,
        "baseline_ball_path": base_ball_path,
        "counterfactual_ball_path": cf_ball_path,
    }


def run_what_if_simulation(
    base_team_id: str,
    opponent_id: str,
    swaps: Sequence[Dict[str, str]],
    line_shift_m: float = 0.0,
    press_intensity: float = 1.0,
    n_rollouts: int = 500,
) -> Dict[str, object]:
    dynasty_by_id = {str(d["id"]): d for d in DYNASTY_CATALOG}
    dna_by_id = {str(p["id"]): p for p in PLAYER_DNA_CATALOG}

    if base_team_id not in dynasty_by_id:
        raise ValueError(f"Unknown base_team_id '{base_team_id}'.")
    if opponent_id not in dynasty_by_id:
        raise ValueError(f"Unknown opponent_id '{opponent_id}'.")
    if not (50 <= int(n_rollouts) <= 2000):
        raise ValueError("n_rollouts must be between 50 and 2000.")
    if len(swaps) > 3:
        raise ValueError("At most 3 Fantasy XI player swaps are supported per simulation.")

    resolved_swaps: List[Tuple[str, Dict[str, object]]] = []
    for sw in swaps:
        role = str(sw.get("slot_role", "")).strip()
        pid = str(sw.get("player_dna_id", "")).strip()
        if pid not in dna_by_id:
            raise ValueError(f"Unknown player_dna_id '{pid}'.")
        resolved_swaps.append((role or "RW", dna_by_id[pid]))

    base_dyn = dynasty_by_id[base_team_id]
    opp_dyn = dynasty_by_id[opponent_id]

    seed = abs(hash((base_team_id, opponent_id, tuple((r, d["id"]) for r, d in resolved_swaps)))) % (2**31 - 1)
    baseline = _simulate_batch(base_dyn, opp_dyn, [], 0.0, 1.0, int(n_rollouts), seed=seed)
    counterfactual = _simulate_batch(
        base_dyn,
        opp_dyn,
        resolved_swaps,
        line_shift_m=line_shift_m,
        press_intensity=press_intensity,
        n_rollouts=int(n_rollouts),
        seed=seed,
    )

    d_xt = round(float(counterfactual["xt_per_10_poss"]) - float(baseline["xt_per_10_poss"]), 3)
    d_z14 = round(float(counterfactual["zone14_entry_pct"]) - float(baseline["zone14_entry_pct"]), 1)
    d_hs = round(float(counterfactual["half_space_pct"]) - float(baseline["half_space_pct"]), 1)
    d_lb = round(float(counterfactual["line_breaks_per_10"]) - float(baseline["line_breaks_per_10"]), 2)
    d_ret = round(float(counterfactual["press_retention_pct"]) - float(baseline["press_retention_pct"]), 1)
    d_eval = round(float(np.clip(d_xt * 2.8 + d_lb * 0.25 + d_ret * 0.04, -2.5, 2.5)), 2)
    d_win_pct = round(float(np.clip(d_eval * 5.8, -18.0, 18.0)), 1)

    notes: List[str] = []
    if resolved_swaps:
        names = ", ".join(f"{d['name']} ({d['as_of_date']})" for _, d in resolved_swaps)
        notes.append(f"Injected {names} into {base_dyn['short_name']} vs. {opp_dyn['short_name']}'s {opp_dyn['metrics']['ppda']} PPDA press.")  # type: ignore[index]
    if abs(d_xt) >= 0.02:
        notes.append(f"Expected Threat shifted by {d_xt:+.3f} xT per 10 possessions ({d_eval:+.2f} Eval Bar delta).")
    if abs(d_z14) >= 1.0 or abs(d_hs) >= 1.0:
        notes.append(f"Spatial shift: {d_z14:+.1f}% Zone 14 pocket entries, {d_hs:+.1f}% Half-Space penetration.")
    if abs(d_ret) >= 0.5:
        notes.append(f"Press resistance changed ball retention by {d_ret:+.1f}% ({d_lb:+.2f} line-breaking passes / 10 poss).")

    replay = _build_replay_sequence(base_dyn, opp_dyn, resolved_swaps, line_shift_m=line_shift_m)

    return {
        "base_team": {"id": base_dyn["id"], "name": base_dyn["name"], "short_name": base_dyn["short_name"]},
        "opponent": {"id": opp_dyn["id"], "name": opp_dyn["name"], "short_name": opp_dyn["short_name"]},
        "n_rollouts": int(n_rollouts),
        "swaps": [{"slot_role": r, "player_dna_id": d["id"], "player_name": d["name"], "as_of_date": d["as_of_date"]} for r, d in resolved_swaps],
        "baseline": baseline,
        "counterfactual": counterfactual,
        "deltas": {
            "xt_per_10_poss": d_xt,
            "zone14_entry_pct": d_z14,
            "half_space_pct": d_hs,
            "line_breaks_per_10": d_lb,
            "press_retention_pct": d_ret,
            "eval_delta": d_eval,
            "win_prob_delta_pct": d_win_pct,
        },
        "tactical_report": notes,
        "replay": replay,
    }
