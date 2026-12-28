from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.config import PITCH, FifaPitchDimensions
from app.cv.analytics import FrameAnalytics, PlayerFrameState
from app.cv.tactical_events import XT_GRID_12X8, count_defenders_bypassed
from app.cv.zones import analyze_busquets_frame, classify_pitch_zone

GRADE_WEIGHTS: Dict[str, float] = {
    "brilliant": 100.0,
    "best": 96.0,
    "good": 82.0,
    "inaccuracy": 60.0,
    "mistake": 35.0,
    "blunder": 10.0,
}

GRADE_SYMBOLS: Dict[str, str] = {
    "brilliant": "!!",
    "best": "!",
    "good": "✓",
    "inaccuracy": "?!",
    "mistake": "?",
    "blunder": "??",
}


def sample_xt_at_point(
    x_m: float,
    y_m: float,
    attacks_right: bool,
    pitch: FifaPitchDimensions = PITCH,
) -> float:
    nx = float(np.clip(x_m / max(pitch.length_m, 1.0), 0.0, 0.9999))
    ny = float(np.clip(y_m / max(pitch.width_m, 1.0), 0.0, 0.9999))
    if not attacks_right:
        nx = 1.0 - nx
        ny = 1.0 - ny
    col = min(11, max(0, int(nx * 12)))
    row = min(7, max(0, int(ny * 8)))
    return float(XT_GRID_12X8[row, col])


def compute_frame_eval_score(
    frame: FrameAnalytics,
    team_a_attacks_right: bool = True,
    pitch: FifaPitchDimensions = PITCH,
) -> float:
    xt_delta = (float(frame.team_a_xt_pct) - 50.0) / 22.0

    poss_bonus = 0.0
    ball_xt_bonus = 0.0
    free_man_bonus = 0.0
    pressure_penalty = 0.0

    if frame.ball.valid and frame.ball.x_m is not None and frame.ball.y_m is not None:
        att = frame.in_possession_team
        if att in ("A", "B"):
            sign = 1.0 if att == "A" else -1.0
            att_right = team_a_attacks_right if att == "A" else not team_a_attacks_right
            ball_xt = sample_xt_at_point(frame.ball.x_m, frame.ball.y_m, att_right, pitch=pitch)
            ball_xt_bonus = sign * min(2.2, ball_xt * 9.5)
            poss_bonus = sign * 0.35

            busquets = analyze_busquets_frame(frame, team_a_attacks_right=team_a_attacks_right, pitch=pitch)
            if busquets.free_men:
                top_fm = busquets.free_men[0]
                fm_xt = sample_xt_at_point(top_fm.x_m, top_fm.y_m, att_right, pitch=pitch)
                free_man_bonus = sign * min(1.1, 0.25 + fm_xt * 3.5 + min(top_fm.nearest_opponent_m, 10.0) * 0.04)

            carrier = next((p for p in frame.players if p.track_id == frame.ball_carrier_id), None)
            if carrier is not None:
                opp_team = "B" if att == "A" else "A"
                opps = [p for p in frame.players if p.team == opp_team]
                if opps:
                    nearest_opp = min(float(np.hypot(p.x_m - carrier.x_m, p.y_m - carrier.y_m)) for p in opps)
                    if nearest_opp < 3.0:
                        pressure_penalty = -sign * (3.0 - nearest_opp) * 0.22

    raw = xt_delta + poss_bonus + ball_xt_bonus + free_man_bonus + pressure_penalty
    return float(np.clip(raw, -5.0, 5.0))


def classify_move_grade(
    delta_eval_for_team: float,
    opportunity_cost: float,
    defenders_bypassed: int,
    pressure_m: float,
    is_turnover: bool,
    in_own_third: bool,
    target_zone_id: int,
) -> Tuple[str, str]:
    if is_turnover:
        if in_own_third or delta_eval_for_team <= -1.10:
            return "blunder", GRADE_SYMBOLS["blunder"]
        return "mistake", GRADE_SYMBOLS["mistake"]

    if delta_eval_for_team <= -1.10:
        return "blunder", GRADE_SYMBOLS["blunder"]
    if delta_eval_for_team <= -0.55:
        return "mistake", GRADE_SYMBOLS["mistake"]

    if (
        (defenders_bypassed >= 2 and (target_zone_id in (13, 14, 15, 16, 17, 18) or delta_eval_for_team >= 0.35))
        or (delta_eval_for_team >= 0.70 and pressure_m <= 4.5)
        or delta_eval_for_team >= 0.95
    ):
        return "brilliant", GRADE_SYMBOLS["brilliant"]

    if delta_eval_for_team >= 0.22 and opportunity_cost <= 0.35:
        return "best", GRADE_SYMBOLS["best"]

    if opportunity_cost >= 0.50 and delta_eval_for_team <= 0.12:
        return "inaccuracy", GRADE_SYMBOLS["inaccuracy"]

    if delta_eval_for_team >= 0.0:
        return "good", GRADE_SYMBOLS["good"]

    return "inaccuracy", GRADE_SYMBOLS["inaccuracy"]


def compute_game_review(
    frames: Sequence[FrameAnalytics],
    events: Sequence[Dict[str, object]],
    fps: float,
    team_a_attacks_right: bool = True,
    pitch: FifaPitchDimensions = PITCH,
    zones_summary: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    n_frames = len(frames)
    if n_frames == 0:
        return _empty_game_review()

    fps = max(1.0, float(fps))
    raw_evals = [
        compute_frame_eval_score(fa, team_a_attacks_right=team_a_attacks_right, pitch=pitch)
        for fa in frames
    ]
    smooth_evals: List[float] = []
    ema = raw_evals[0]
    for v in raw_evals:
        ema = 0.22 * v + 0.78 * ema
        smooth_evals.append(round(float(np.clip(ema, -5.0, 5.0)), 2))

    eval_by_frame: Dict[int, float] = {frames[i].frame_idx: smooth_evals[i] for i in range(n_frames)}
    frame_lookup: Dict[int, int] = {frames[i].frame_idx: i for i in range(n_frames)}

    stride = max(1, int(round(fps * 0.25)))
    eval_timeline: List[Dict[str, object]] = []
    win_frames = max(6, int(round(fps * 3.0)))

    for i in range(0, n_frames, stride):
        fa = frames[i]
        w0 = max(0, i - win_frames + 1)
        ball_speeds = [
            frames[k].ball.speed_kmh
            for k in range(w0, i + 1)
            if frames[k].ball.valid and frames[k].ball.speed_kmh > 0.5
        ]
        mean_ball_spd = float(np.mean(ball_speeds)) if ball_speeds else 0.0
        player_speeds = [
            p.speed_kmh for p in fa.players if p.role == "player"
        ]
        mean_pl_spd = float(np.mean(player_speeds)) if player_speeds else 0.0
        tempo_idx = round(float(np.clip(mean_ball_spd * 1.45 + mean_pl_spd * 2.1, 0.0, 100.0)), 1)
        momentum_delta = round(smooth_evals[i] - smooth_evals[w0], 2)
        eval_timeline.append(
            {
                "frame": fa.frame_idx,
                "timestamp_sec": round(fa.timestamp_sec, 2),
                "eval_score": smooth_evals[i],
                "tempo_index": tempo_idx,
                "momentum_delta": momentum_delta,
                "in_possession_team": fa.in_possession_team,
            }
        )

    graded_plays: List[Dict[str, object]] = []
    player_eval_gains: Dict[int, List[float]] = defaultdict(list)
    player_grade_scores: Dict[int, List[float]] = defaultdict(list)
    player_brilliant_best: Dict[int, int] = defaultdict(int)
    player_domino_assists: Dict[int, int] = defaultdict(int)
    player_meta: Dict[int, Tuple[str, Optional[int]]] = {}

    for fa in frames:
        for p in fa.players:
            if p.team in ("A", "B"):
                player_meta[p.track_id] = (p.team, p.jersey_number)

    lookahead = max(3, int(round(fps * 0.8)))

    for ev in events:
        etype = str(ev.get("event_type", ""))
        if etype not in ("pass_event", "progressive_carry"):
            continue
        f_idx = int(ev.get("frame", 0))
        pos_i = frame_lookup.get(f_idx)
        if pos_i is None:
            continue
        fa = frames[pos_i]
        details = ev.get("details", {})
        if not isinstance(details, dict):
            continue

        team = str(details.get("team", fa.in_possession_team or "A"))
        if team not in ("A", "B"):
            continue
        sign = 1.0 if team == "A" else -1.0
        att_right = team_a_attacks_right if team == "A" else not team_a_attacks_right

        before_i = max(0, pos_i - max(2, int(round(fps * 0.35))))
        after_i = min(n_frames - 1, pos_i + lookahead)
        eval_before = smooth_evals[before_i]
        eval_after = smooth_evals[after_i]

        if etype == "pass_event":
            actor_id = int(details.get("from_track_id", 0))
            target_id = int(details.get("to_track_id", 0))
            bypassed = int(details.get("defenders_bypassed", 0))
            from_p = next((p for p in frames[before_i].players if p.track_id == actor_id), None)
            if from_p is None:
                from_p = next((p for p in fa.players if p.track_id == actor_id), None)
            to_p = next((p for p in fa.players if p.track_id == target_id), None)
            start_xy = (from_p.x_m, from_p.y_m) if from_p else (fa.ball.x_m or 52.5, fa.ball.y_m or 34.0)
            end_xy = (to_p.x_m, to_p.y_m) if to_p else (fa.ball.x_m or 52.5, fa.ball.y_m or 34.0)
            action_label = f"Pass #{actor_id} → #{target_id}"
        else:
            actor_id = int(details.get("track_id", 0))
            target_id = actor_id
            bypassed = 1 if float(details.get("gain_m", 0.0)) >= 12.0 else 0
            start_x = float(details.get("start_x_m", fa.ball.x_m or 52.5))
            end_x = float(details.get("end_x_m", fa.ball.x_m or 52.5))
            actor_p = next((p for p in fa.players if p.track_id == actor_id), None)
            ay = actor_p.y_m if actor_p else (fa.ball.y_m or 34.0)
            start_xy = (start_x, ay)
            end_xy = (end_x, ay)
            action_label = f"Carry #{actor_id} (+{float(details.get('gain_m', 0.0)):.1f}m)"

        xt_start = sample_xt_at_point(start_xy[0], start_xy[1], att_right, pitch=pitch)
        xt_end = sample_xt_at_point(end_xy[0], end_xy[1], att_right, pitch=pitch)
        xt_gain = xt_end - xt_start

        raw_delta = sign * (eval_after - eval_before)
        delta_eval_team = round(raw_delta + xt_gain * 5.2 + bypassed * 0.22, 2)

        opp_team = "B" if team == "A" else "A"
        opps = [p for p in frames[before_i].players if p.team == opp_team]
        pressure_m = (
            min(float(np.hypot(o.x_m - start_xy[0], o.y_m - start_xy[1])) for o in opps)
            if opps
            else 10.0
        )

        busquets_before = analyze_busquets_frame(frames[before_i], team_a_attacks_right=team_a_attacks_right, pitch=pitch)
        best_line: Optional[Dict[str, object]] = None
        opportunity_cost = 0.0
        if busquets_before.free_men:
            best_fm = busquets_before.free_men[0]
            if best_fm.track_id != target_id:
                fm_xt = sample_xt_at_point(best_fm.x_m, best_fm.y_m, att_right, pitch=pitch)
                opp_xs = [o.x_m for o in opps if o.role == "player"]
                best_byp = count_defenders_bypassed(start_xy[0], best_fm.x_m, opp_xs, attacks_right=att_right)
                expected_best = round(max(0.15, (fm_xt - xt_start) * 5.2 + best_byp * 0.22 + 0.25), 2)
                opportunity_cost = max(0.0, expected_best - delta_eval_team)
                if opportunity_cost >= 0.30:
                    best_line = {
                        "from_xy": [round(start_xy[0], 1), round(start_xy[1], 1)],
                        "to_xy": [round(best_fm.x_m, 1), round(best_fm.y_m, 1)],
                        "to_track_id": best_fm.track_id,
                        "to_zone": best_fm.zone_code,
                        "to_lane": best_fm.lane,
                        "expected_delta_eval": expected_best,
                    }

        z_start = classify_pitch_zone(start_xy[0], start_xy[1], attacks_right=att_right, pitch=pitch)
        z_end = classify_pitch_zone(end_xy[0], end_xy[1], attacks_right=att_right, pitch=pitch)

        grade, symbol = classify_move_grade(
            delta_eval_for_team=delta_eval_team,
            opportunity_cost=opportunity_cost,
            defenders_bypassed=bypassed,
            pressure_m=pressure_m,
            is_turnover=False,
            in_own_third=z_start.third == "Defensive",
            target_zone_id=z_end.zone_id,
        )

        reason = _build_grade_reason(
            grade=grade,
            bypassed=bypassed,
            z_end_code=z_end.code,
            z_end_lane=z_end.lane,
            xt_gain=xt_gain,
            best_line=best_line,
            is_turnover=False,
        )

        graded_plays.append(
            {
                "id": f"{etype}-{f_idx}-{actor_id}",
                "frame": f_idx,
                "timestamp_sec": round(fa.timestamp_sec, 2),
                "team": team,
                "actor_track_id": actor_id,
                "target_track_id": target_id,
                "action_type": "pass" if etype == "pass_event" else "carry",
                "action_label": action_label,
                "grade": grade,
                "symbol": symbol,
                "delta_eval": delta_eval_team,
                "eval_after": eval_after,
                "xt_gain": round(xt_gain, 3),
                "defenders_bypassed": bypassed,
                "from_xy": [round(start_xy[0], 1), round(start_xy[1], 1)],
                "to_xy": [round(end_xy[0], 1), round(end_xy[1], 1)],
                "from_zone": z_start.code,
                "to_zone": z_end.code,
                "reason": reason,
                "best_line": best_line,
            }
        )

        if actor_id > 0:
            player_eval_gains[actor_id].append(delta_eval_team)
            player_grade_scores[actor_id].append(GRADE_WEIGHTS[grade])
            if grade in ("brilliant", "best"):
                player_brilliant_best[actor_id] += 1

    # Also detect confirmed turnovers (possession flips on confirmed ball touches)
    last_turnover_frame = -999
    prev_poss: Optional[str] = None
    prev_carrier: Optional[int] = None
    prev_xy: Optional[Tuple[float, float]] = None
    min_turnover_gap = max(15, int(round(fps * 2.5)))

    for i, fa in enumerate(frames):
        cur_poss = fa.in_possession_team
        if (
            prev_poss in ("A", "B")
            and cur_poss in ("A", "B")
            and cur_poss != prev_poss
            and fa.ball.valid
            and not fa.ball.interpolated
            and fa.ball.x_m is not None
            and fa.ball.y_m is not None
            and (fa.frame_idx - last_turnover_frame) >= min_turnover_gap
        ):
            last_turnover_frame = fa.frame_idx
            losing_team = prev_poss
            sign = 1.0 if losing_team == "A" else -1.0
            att_right = team_a_attacks_right if losing_team == "A" else not team_a_attacks_right
            loss_xy = prev_xy or (fa.ball.x_m, fa.ball.y_m)
            z_loss = classify_pitch_zone(loss_xy[0], loss_xy[1], attacks_right=att_right, pitch=pitch)
            after_i = min(n_frames - 1, i + lookahead)
            before_i = max(0, i - max(2, int(round(fps * 0.4))))
            delta_eval_team = round(sign * (smooth_evals[after_i] - smooth_evals[before_i]) - 0.55, 2)
            grade, symbol = classify_move_grade(
                delta_eval_for_team=delta_eval_team,
                opportunity_cost=0.6,
                defenders_bypassed=0,
                pressure_m=2.0,
                is_turnover=True,
                in_own_third=z_loss.third == "Defensive",
                target_zone_id=z_loss.zone_id,
            )
            actor_id = prev_carrier or 0
            graded_plays.append(
                {
                    "id": f"turnover-{fa.frame_idx}-{actor_id}",
                    "frame": fa.frame_idx,
                    "timestamp_sec": round(fa.timestamp_sec, 2),
                    "team": losing_team,
                    "actor_track_id": actor_id,
                    "target_track_id": fa.ball_carrier_id or 0,
                    "action_type": "turnover",
                    "action_label": f"Turnover #{actor_id}" if actor_id else f"Team {losing_team} Turnover",
                    "grade": grade,
                    "symbol": symbol,
                    "delta_eval": delta_eval_team,
                    "eval_after": smooth_evals[after_i],
                    "xt_gain": -0.02,
                    "defenders_bypassed": 0,
                    "from_xy": [round(loss_xy[0], 1), round(loss_xy[1], 1)],
                    "to_xy": [round(fa.ball.x_m, 1), round(fa.ball.y_m, 1)],
                    "from_zone": z_loss.code,
                    "to_zone": z_loss.code,
                    "reason": _build_grade_reason(grade, 0, z_loss.code, z_loss.lane, -0.02, None, True),
                    "best_line": None,
                }
            )
            if actor_id > 0:
                player_eval_gains[actor_id].append(delta_eval_team)
                player_grade_scores[actor_id].append(GRADE_WEIGHTS[grade])

        if cur_poss in ("A", "B"):
            prev_poss = cur_poss
            if fa.ball_carrier_id is not None:
                prev_carrier = fa.ball_carrier_id
            if fa.ball.valid and fa.ball.x_m is not None and fa.ball.y_m is not None:
                prev_xy = (fa.ball.x_m, fa.ball.y_m)

    graded_plays.sort(key=lambda g: (int(g["frame"]), str(g["id"])))

    domino_chains = _detect_domino_chains(
        frames=frames,
        graded_plays=graded_plays,
        zones_summary=zones_summary,
        fps=fps,
        player_domino_assists=player_domino_assists,
    )

    team_summaries: Dict[str, Dict[str, object]] = {}
    for t_code in ("A", "B"):
        t_plays = [g for g in graded_plays if g["team"] == t_code]
        counts = {k: 0 for k in GRADE_WEIGHTS}
        for g in t_plays:
            counts[str(g["grade"])] += 1
        acc = (
            round(float(np.mean([GRADE_WEIGHTS[str(g["grade"])] for g in t_plays])), 1)
            if t_plays
            else 78.0
        )
        team_summaries[f"team_{t_code.lower()}"] = {
            "accuracy_pct": acc,
            "total_graded": len(t_plays),
            "counts": counts,
            "avg_delta_eval": round(
                float(np.mean([float(g["delta_eval"]) for g in t_plays])), 2
            )
            if t_plays
            else 0.0,
        }

    impact_rankings: List[Dict[str, object]] = []
    all_impact_ids = set(player_eval_gains.keys()) | set(player_domino_assists.keys())
    for tid in all_impact_ids:
        t_code, jersey = player_meta.get(tid, ("A", None))
        gains = player_eval_gains.get(tid, [])
        g_scores = player_grade_scores.get(tid, [])
        dom_cnt = player_domino_assists.get(tid, 0)
        net_eval = round(sum(gains) + dom_cnt * 0.35, 2)
        acc = round(float(np.mean(g_scores)), 1) if g_scores else 82.0
        impact_rankings.append(
            {
                "track_id": tid,
                "jersey_number": jersey,
                "team": t_code,
                "impact_score": net_eval,
                "accuracy_pct": acc,
                "graded_actions": len(gains),
                "brilliant_or_best": player_brilliant_best.get(tid, 0),
                "offball_dominoes": dom_cnt,
            }
        )
    impact_rankings.sort(key=lambda r: (-float(r["impact_score"]), -int(r["graded_actions"])))

    return {
        "eval_timeline": eval_timeline,
        "graded_plays": graded_plays,
        "domino_chains": domino_chains,
        "player_impact": impact_rankings[:12],
        "team_a": team_summaries["team_a"],
        "team_b": team_summaries["team_b"],
    }


def _detect_domino_chains(
    frames: Sequence[FrameAnalytics],
    graded_plays: Sequence[Dict[str, object]],
    zones_summary: Optional[Dict[str, object]],
    fps: float,
    player_domino_assists: Dict[int, int],
) -> List[Dict[str, object]]:
    transitions = list(zones_summary.get("transitions", [])) if isinstance(zones_summary, dict) else []
    if not transitions or not graded_plays:
        return []

    frame_by_idx: Dict[int, FrameAnalytics] = {fa.frame_idx: fa for fa in frames}
    chains: List[Dict[str, object]] = []
    window_sec = 4.5

    for play in graded_plays:
        if play["action_type"] == "turnover" or float(play["delta_eval"]) < 0.15:
            continue
        p_ts = float(play["timestamp_sec"])
        p_team = str(play["team"])
        p_actor = int(play["actor_track_id"])

        prior_runs = [
            tr
            for tr in transitions
            if str(tr.get("team")) == p_team
            and int(tr.get("track_id", 0)) != p_actor
            and str(tr.get("tag", "")) in ("zone14_entry", "half_space_run", "final_third_entry", "box_entry")
            and 0.3 <= (p_ts - float(tr.get("timestamp_sec", 0.0))) <= window_sec
        ]
        if not prior_runs:
            continue

        run = prior_runs[-1]
        runner_id = int(run["track_id"])
        run_frame = int(run["frame"])
        end_frame = int(play["frame"])

        fa_start = frame_by_idx.get(run_frame)
        fa_end = frame_by_idx.get(end_frame)
        dragged_opp_id: Optional[int] = None
        drag_dist_m = 0.0

        if fa_start is not None and fa_end is not None:
            opp_team = "B" if p_team == "A" else "A"
            runner_start = next((p for p in fa_start.players if p.track_id == runner_id), None)
            if runner_start is not None:
                opps_start = [p for p in fa_start.players if p.team == opp_team and p.role == "player"]
                if opps_start:
                    nearest_opp = min(
                        opps_start,
                        key=lambda o: float(np.hypot(o.x_m - runner_start.x_m, o.y_m - runner_start.y_m)),
                    )
                    opp_end = next((p for p in fa_end.players if p.track_id == nearest_opp.track_id), None)
                    if opp_end is not None:
                        d_move = float(np.hypot(opp_end.x_m - nearest_opp.x_m, opp_end.y_m - nearest_opp.y_m))
                        if d_move >= 1.8:
                            dragged_opp_id = nearest_opp.track_id
                            drag_dist_m = round(d_move, 1)

        player_domino_assists[runner_id] += 1
        steps = [
            f"#{runner_id} off-ball run {run['from_zone']} → {run['to_zone']} ({run['to_lane']})",
            (
                f"Dragged defender #{dragged_opp_id} {drag_dist_m:.1f}m out of shape"
                if dragged_opp_id is not None
                else f"Pinned backline & stretched {run['to_zone']} channel"
            ),
            f"{play['symbol']} {play['action_label']} ({float(play['delta_eval']):+.2f} eval)",
        ]
        chains.append(
            {
                "id": f"domino-{run_frame}-{end_frame}",
                "start_sec": round(float(run["timestamp_sec"]), 2),
                "end_sec": round(p_ts, 2),
                "team": p_team,
                "runner_track_id": runner_id,
                "play_id": play["id"],
                "delta_eval": play["delta_eval"],
                "steps": steps,
            }
        )

    chains.sort(key=lambda c: -float(c["delta_eval"]))
    return chains[:6]


def _build_grade_reason(
    grade: str,
    bypassed: int,
    z_end_code: str,
    z_end_lane: str,
    xt_gain: float,
    best_line: Optional[Dict[str, object]],
    is_turnover: bool,
) -> str:
    if is_turnover:
        return (
            f"Costly turnover in own defensive third ({z_end_code})"
            if grade == "blunder"
            else f"Possession lost under pressure in {z_end_code}"
        )
    if grade == "brilliant":
        if bypassed >= 2:
            return f"Line-breaking play bypassing {bypassed} defenders into {z_end_code} ({z_end_lane})"
        return f"High-value progression into {z_end_code} (+{xt_gain:.3f} xT under pressure)"
    if grade == "best":
        return f"Optimal progression into {z_end_code} ({z_end_lane})"
    if grade == "inaccuracy" and best_line is not None:
        return f"Missed open Free Man #{best_line['to_track_id']} in {best_line['to_zone']} ({best_line['to_lane']})"
    if grade == "mistake":
        return f"Forced progression into pressure in {z_end_code}"
    return f"Controlled tempo retention into {z_end_code}"


def _empty_game_review() -> Dict[str, object]:
    empty_counts = {k: 0 for k in GRADE_WEIGHTS}
    empty_team = {"accuracy_pct": 0.0, "total_graded": 0, "counts": dict(empty_counts), "avg_delta_eval": 0.0}
    return {
        "eval_timeline": [],
        "graded_plays": [],
        "domino_chains": [],
        "player_impact": [],
        "team_a": empty_team,
        "team_b": dict(empty_team),
    }
