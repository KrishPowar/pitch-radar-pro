import {
  BestLineOption,
  DominoChain,
  EvalTimelinePoint,
  FrameTelemetry,
  GameReviewReport,
  GradedPlay,
  PlayGrade,
  PlayerImpactEntry,
  TeamReviewSummary,
  TelemetryExport,
  ZonesSummary,
} from "../api/client";
import {
  analyzeBusquetsFrameClient,
  buildClientZonesSummary,
  classifyPitchZone,
  inferTeamAAttacksRight,
} from "./busquetsZones";

const XT_GRID: number[][] = [
  [0.0063, 0.0078, 0.0101, 0.0124, 0.0148, 0.0177, 0.0213, 0.0258, 0.0329, 0.044, 0.0641, 0.088],
  [0.0075, 0.0094, 0.0119, 0.0142, 0.017, 0.0205, 0.0252, 0.0324, 0.0436, 0.0628, 0.1012, 0.148],
  [0.0088, 0.011, 0.0136, 0.0161, 0.0195, 0.0241, 0.0308, 0.0405, 0.0585, 0.0954, 0.168, 0.254],
  [0.0094, 0.0118, 0.0144, 0.0172, 0.0208, 0.0259, 0.0335, 0.0452, 0.0672, 0.1145, 0.206, 0.312],
  [0.0094, 0.0118, 0.0144, 0.0172, 0.0208, 0.0259, 0.0335, 0.0452, 0.0672, 0.1145, 0.206, 0.312],
  [0.0088, 0.011, 0.0136, 0.0161, 0.0195, 0.0241, 0.0308, 0.0405, 0.0585, 0.0954, 0.168, 0.254],
  [0.0075, 0.0094, 0.0119, 0.0142, 0.017, 0.0205, 0.0252, 0.0324, 0.0436, 0.0628, 0.1012, 0.148],
  [0.0063, 0.0078, 0.0101, 0.0124, 0.0148, 0.0177, 0.0213, 0.0258, 0.0329, 0.044, 0.0641, 0.088],
];

const GRADE_WEIGHTS: Record<PlayGrade, number> = {
  brilliant: 100,
  best: 96,
  good: 82,
  inaccuracy: 60,
  mistake: 35,
  blunder: 10,
};

const GRADE_SYMBOLS: Record<PlayGrade, string> = {
  brilliant: "!!",
  best: "!",
  good: "✓",
  inaccuracy: "?!",
  mistake: "?",
  blunder: "??",
};

function isTeamA(team: string | null | undefined): boolean {
  if (!team) return false;
  const t = team.toLowerCase();
  return t === "a" || t === "team_a";
}

function sampleXt(xM: number, yM: number, attacksRight: boolean, pitchLen: number, pitchWid: number): number {
  let nx = Math.max(0, Math.min(0.9999, xM / Math.max(pitchLen, 1)));
  let ny = Math.max(0, Math.min(0.9999, yM / Math.max(pitchWid, 1)));
  if (!attacksRight) {
    nx = 1 - nx;
    ny = 1 - ny;
  }
  const col = Math.min(11, Math.max(0, Math.floor(nx * 12)));
  const row = Math.min(7, Math.max(0, Math.floor(ny * 8)));
  return XT_GRID[row][col];
}

function countBypassed(fromX: number, toX: number, oppXs: number[], attacksRight: boolean): number {
  const forward = attacksRight ? toX > fromX + 1.5 : toX < fromX - 1.5;
  if (!forward) return 0;
  const lo = Math.min(fromX, toX);
  const hi = Math.max(fromX, toX);
  let cnt = 0;
  for (const ox of oppXs) {
    if (ox > lo && ox < hi) cnt++;
  }
  return cnt;
}

function computeFrameEval(
  fr: FrameTelemetry,
  teamAAttacksRight: boolean,
  pitchLen: number,
  pitchWid: number
): number {
  const xtPctA = fr.xt_control_pct?.team_a_pct ?? fr.voronoi.team_a_pct ?? 50;
  const xtDelta = (xtPctA - 50) / 22;

  let possBonus = 0;
  let ballXtBonus = 0;
  let freeManBonus = 0;
  let pressurePenalty = 0;

  if (fr.ball.valid && fr.ball.x_m !== null && fr.ball.y_m !== null && fr.in_possession_team) {
    const attA = isTeamA(fr.in_possession_team);
    const sign = attA ? 1 : -1;
    const attRight = attA ? teamAAttacksRight : !teamAAttacksRight;
    const ballXt = sampleXt(fr.ball.x_m, fr.ball.y_m, attRight, pitchLen, pitchWid);
    ballXtBonus = sign * Math.min(2.2, ballXt * 9.5);
    possBonus = sign * 0.35;

    const busquets = analyzeBusquetsFrameClient(fr, teamAAttacksRight, pitchLen, pitchWid);
    if (busquets.freeMen.length > 0) {
      const top = busquets.freeMen[0];
      const fmXt = sampleXt(top.xM, top.yM, attRight, pitchLen, pitchWid);
      freeManBonus = sign * Math.min(1.1, 0.25 + fmXt * 3.5 + Math.min(top.nearestOppM, 10) * 0.04);
    }

    const carrier = fr.players.find((p) => p.track_id === fr.ball_carrier_id);
    if (carrier) {
      let nearest = 99;
      for (const p of fr.players) {
        if ((attA && !isTeamA(p.team)) || (!attA && isTeamA(p.team))) {
          const d = Math.hypot(p.x_m - carrier.x_m, p.y_m - carrier.y_m);
          if (d < nearest) nearest = d;
        }
      }
      if (nearest < 3.0) {
        pressurePenalty = -sign * (3.0 - nearest) * 0.22;
      }
    }
  }

  return Math.max(-5, Math.min(5, xtDelta + possBonus + ballXtBonus + freeManBonus + pressurePenalty));
}

function classifyGrade(
  deltaEval: number,
  oppCost: number,
  bypassed: number,
  pressureM: number,
  isTurnover: boolean,
  inOwnThird: boolean,
  targetZoneId: number
): [PlayGrade, string] {
  if (isTurnover) {
    return inOwnThird || deltaEval <= -1.1
      ? ["blunder", GRADE_SYMBOLS.blunder]
      : ["mistake", GRADE_SYMBOLS.mistake];
  }
  if (deltaEval <= -1.1) return ["blunder", GRADE_SYMBOLS.blunder];
  if (deltaEval <= -0.55) return ["mistake", GRADE_SYMBOLS.mistake];
  if (
    (bypassed >= 2 && (targetZoneId >= 13 || deltaEval >= 0.35)) ||
    (deltaEval >= 0.7 && pressureM <= 4.5) ||
    deltaEval >= 0.95
  ) {
    return ["brilliant", GRADE_SYMBOLS.brilliant];
  }
  if (deltaEval >= 0.22 && oppCost <= 0.35) return ["best", GRADE_SYMBOLS.best];
  if (oppCost >= 0.5 && deltaEval <= 0.12) return ["inaccuracy", GRADE_SYMBOLS.inaccuracy];
  if (deltaEval >= 0) return ["good", GRADE_SYMBOLS.good];
  return ["inaccuracy", GRADE_SYMBOLS.inaccuracy];
}

function buildReason(
  grade: PlayGrade,
  bypassed: number,
  zEndCode: string,
  zEndLane: string,
  xtGain: number,
  bestLine: BestLineOption | null,
  isTurnover: boolean
): string {
  if (isTurnover) {
    return grade === "blunder"
      ? `Costly turnover in own defensive third (${zEndCode})`
      : `Possession lost under pressure in ${zEndCode}`;
  }
  if (grade === "brilliant") {
    return bypassed >= 2
      ? `Line-breaking play bypassing ${bypassed} defenders into ${zEndCode} (${zEndLane})`
      : `High-value progression into ${zEndCode} (+${xtGain.toFixed(3)} xT under pressure)`;
  }
  if (grade === "best") return `Optimal progression into ${zEndCode} (${zEndLane})`;
  if (grade === "inaccuracy" && bestLine) {
    return `Missed open Free Man #${bestLine.to_track_id} in ${bestLine.to_zone} (${bestLine.to_lane})`;
  }
  if (grade === "mistake") return `Forced progression into pressure in ${zEndCode}`;
  return `Controlled tempo retention into ${zEndCode}`;
}

export function buildClientGameReview(telemetry: TelemetryExport): GameReviewReport {
  if (telemetry.game_review && telemetry.game_review.eval_timeline?.length) {
    return telemetry.game_review;
  }

  const frames = telemetry.frames;
  if (!frames.length) {
    const emptyCounts: Record<PlayGrade, number> = {
      brilliant: 0,
      best: 0,
      good: 0,
      inaccuracy: 0,
      mistake: 0,
      blunder: 0,
    };
    const emptyTeam: TeamReviewSummary = {
      accuracy_pct: 0,
      total_graded: 0,
      counts: { ...emptyCounts },
      avg_delta_eval: 0,
    };
    return {
      eval_timeline: [],
      graded_plays: [],
      domino_chains: [],
      player_impact: [],
      team_a: emptyTeam,
      team_b: { ...emptyTeam, counts: { ...emptyCounts } },
    };
  }

  const pitchLen = telemetry.metadata.pitch_length_m || 105;
  const pitchWid = telemetry.metadata.pitch_width_m || 68;
  const fps = telemetry.metadata.fps || 25;
  const teamAAttacksRight = inferTeamAAttacksRight(telemetry);
  const zonesSummary: ZonesSummary = buildClientZonesSummary(telemetry, teamAAttacksRight);

  const smoothEvals: number[] = [];
  let ema = computeFrameEval(frames[0], teamAAttacksRight, pitchLen, pitchWid);
  for (let i = 0; i < frames.length; i++) {
    const raw = computeFrameEval(frames[i], teamAAttacksRight, pitchLen, pitchWid);
    ema = 0.22 * raw + 0.78 * ema;
    smoothEvals.push(Number(Math.max(-5, Math.min(5, ema)).toFixed(2)));
  }

  const frameLookup = new Map<number, number>();
  const playerMeta = new Map<number, { team: "A" | "B"; jersey: number | null }>();
  for (let i = 0; i < frames.length; i++) {
    frameLookup.set(frames[i].frame_idx, i);
    for (const p of frames[i].players) {
      if (p.team) {
        playerMeta.set(p.track_id, {
          team: isTeamA(p.team) ? "A" : "B",
          jersey: p.jersey_number ?? null,
        });
      }
    }
  }

  const stride = Math.max(1, Math.round(fps * 0.25));
  const winFrames = Math.max(6, Math.round(fps * 3.0));
  const evalTimeline: EvalTimelinePoint[] = [];

  for (let i = 0; i < frames.length; i += stride) {
    const fa = frames[i];
    const w0 = Math.max(0, i - winFrames + 1);
    let bSum = 0;
    let bCnt = 0;
    for (let k = w0; k <= i; k++) {
      if (frames[k].ball.valid && frames[k].ball.speed_kmh > 0.5) {
        bSum += frames[k].ball.speed_kmh;
        bCnt++;
      }
    }
    const meanBall = bCnt > 0 ? bSum / bCnt : 0;
    const outfield = fa.players.filter((p) => p.role !== "goalkeeper");
    const meanPl = outfield.length
      ? outfield.reduce((acc, p) => acc + p.speed_kmh, 0) / outfield.length
      : 0;
    const tempoIndex = Number(Math.max(0, Math.min(100, meanBall * 1.45 + meanPl * 2.1)).toFixed(1));
    evalTimeline.push({
      frame: fa.frame_idx,
      timestamp_sec: Number(fa.timestamp_sec.toFixed(2)),
      eval_score: smoothEvals[i],
      tempo_index: tempoIndex,
      momentum_delta: Number((smoothEvals[i] - smoothEvals[w0]).toFixed(2)),
      in_possession_team: fa.in_possession_team,
    });
  }

  const gradedPlays: GradedPlay[] = [];
  const playerGains = new Map<number, number[]>();
  const playerGradeScores = new Map<number, number[]>();
  const playerBestCnt = new Map<number, number>();
  const playerDominoCnt = new Map<number, number>();
  const lookahead = Math.max(3, Math.round(fps * 0.8));

  const recordActor = (actorId: number, delta: number, grade: PlayGrade) => {
    if (actorId <= 0) return;
    const gArr = playerGains.get(actorId) ?? [];
    gArr.push(delta);
    playerGains.set(actorId, gArr);
    const sArr = playerGradeScores.get(actorId) ?? [];
    sArr.push(GRADE_WEIGHTS[grade]);
    playerGradeScores.set(actorId, sArr);
    if (grade === "brilliant" || grade === "best") {
      playerBestCnt.set(actorId, (playerBestCnt.get(actorId) ?? 0) + 1);
    }
  };

  for (const ev of telemetry.events ?? []) {
    if (ev.event_type !== "pass_event" && ev.event_type !== "progressive_carry") continue;
    const posI = frameLookup.get(ev.frame);
    if (posI === undefined) continue;
    const fa = frames[posI];
    const d = ev.details ?? {};
    const teamRaw = String(d.team ?? fa.in_possession_team ?? "A");
    const team: "A" | "B" = isTeamA(teamRaw) ? "A" : "B";
    const sign = team === "A" ? 1 : -1;
    const attRight = team === "A" ? teamAAttacksRight : !teamAAttacksRight;

    const beforeI = Math.max(0, posI - Math.max(2, Math.round(fps * 0.35)));
    const afterI = Math.min(frames.length - 1, posI + lookahead);
    const evalBefore = smoothEvals[beforeI];
    const evalAfter = smoothEvals[afterI];

    let actorId = 0;
    let targetId = 0;
    let bypassed = 0;
    let startXY: [number, number] = [fa.ball.x_m ?? 52.5, fa.ball.y_m ?? 34];
    let endXY: [number, number] = [fa.ball.x_m ?? 52.5, fa.ball.y_m ?? 34];
    let actionLabel = "";

    if (ev.event_type === "pass_event") {
      actorId = Number(d.from_track_id ?? 0);
      targetId = Number(d.to_track_id ?? 0);
      bypassed = Number(d.defenders_bypassed ?? 0);
      const fromP =
        frames[beforeI].players.find((p) => p.track_id === actorId) ??
        fa.players.find((p) => p.track_id === actorId);
      const toP = fa.players.find((p) => p.track_id === targetId);
      if (fromP) startXY = [fromP.x_m, fromP.y_m];
      if (toP) endXY = [toP.x_m, toP.y_m];
      actionLabel = `Pass #${actorId} → #${targetId}`;
    } else {
      actorId = Number(d.track_id ?? 0);
      targetId = actorId;
      const gainM = Number(d.gain_m ?? 0);
      bypassed = gainM >= 12 ? 1 : 0;
      const actorP = fa.players.find((p) => p.track_id === actorId);
      const ay = actorP?.y_m ?? fa.ball.y_m ?? 34;
      startXY = [Number(d.start_x_m ?? fa.ball.x_m ?? 52.5), ay];
      endXY = [Number(d.end_x_m ?? fa.ball.x_m ?? 52.5), ay];
      actionLabel = `Carry #${actorId} (+${gainM.toFixed(1)}m)`;
    }

    const xtStart = sampleXt(startXY[0], startXY[1], attRight, pitchLen, pitchWid);
    const xtEnd = sampleXt(endXY[0], endXY[1], attRight, pitchLen, pitchWid);
    const xtGain = xtEnd - xtStart;
    const deltaEval = Number((sign * (evalAfter - evalBefore) + xtGain * 5.2 + bypassed * 0.22).toFixed(2));

    const opps = frames[beforeI].players.filter((p) => (team === "A" ? !isTeamA(p.team) : isTeamA(p.team)));
    let pressureM = 10;
    for (const o of opps) {
      const dd = Math.hypot(o.x_m - startXY[0], o.y_m - startXY[1]);
      if (dd < pressureM) pressureM = dd;
    }

    const busqBefore = analyzeBusquetsFrameClient(frames[beforeI], teamAAttacksRight, pitchLen, pitchWid);
    let bestLine: BestLineOption | null = null;
    let oppCost = 0;
    if (busqBefore.freeMen.length > 0) {
      const fm = busqBefore.freeMen[0];
      if (fm.trackId !== targetId) {
        const fmXt = sampleXt(fm.xM, fm.yM, attRight, pitchLen, pitchWid);
        const oppXs = opps.filter((o) => o.role !== "goalkeeper").map((o) => o.x_m);
        const bestByp = countBypassed(startXY[0], fm.xM, oppXs, attRight);
        const expectedBest = Number(Math.max(0.15, (fmXt - xtStart) * 5.2 + bestByp * 0.22 + 0.25).toFixed(2));
        oppCost = Math.max(0, expectedBest - deltaEval);
        if (oppCost >= 0.3) {
          bestLine = {
            from_xy: [Number(startXY[0].toFixed(1)), Number(startXY[1].toFixed(1))],
            to_xy: [Number(fm.xM.toFixed(1)), Number(fm.yM.toFixed(1))],
            to_track_id: fm.trackId,
            to_zone: fm.zoneCode,
            to_lane: fm.lane,
            expected_delta_eval: expectedBest,
          };
        }
      }
    }

    const zStart = classifyPitchZone(startXY[0], startXY[1], attRight, pitchLen, pitchWid);
    const zEnd = classifyPitchZone(endXY[0], endXY[1], attRight, pitchLen, pitchWid);
    const [grade, symbol] = classifyGrade(
      deltaEval,
      oppCost,
      bypassed,
      pressureM,
      false,
      zStart.third === "Defensive",
      zEnd.zoneId
    );

    gradedPlays.push({
      id: `${ev.event_type}-${ev.frame}-${actorId}`,
      frame: ev.frame,
      timestamp_sec: Number(fa.timestamp_sec.toFixed(2)),
      team,
      actor_track_id: actorId,
      target_track_id: targetId,
      action_type: ev.event_type === "pass_event" ? "pass" : "carry",
      action_label: actionLabel,
      grade,
      symbol,
      delta_eval: deltaEval,
      eval_after: evalAfter,
      xt_gain: Number(xtGain.toFixed(3)),
      defenders_bypassed: bypassed,
      from_xy: [Number(startXY[0].toFixed(1)), Number(startXY[1].toFixed(1))],
      to_xy: [Number(endXY[0].toFixed(1)), Number(endXY[1].toFixed(1))],
      from_zone: zStart.code,
      to_zone: zEnd.code,
      reason: buildReason(grade, bypassed, zEnd.code, zEnd.lane, xtGain, bestLine, false),
      best_line: bestLine,
    });
    recordActor(actorId, deltaEval, grade);
  }

  let lastTurnover = -999;
  let prevPoss: "A" | "B" | null = null;
  let prevCarrier: number | null = null;
  let prevXY: [number, number] | null = null;
  const minTurnoverGap = Math.max(15, Math.round(fps * 2.5));

  for (let i = 0; i < frames.length; i++) {
    const fa = frames[i];
    const curPoss: "A" | "B" | null = fa.in_possession_team
      ? isTeamA(fa.in_possession_team)
        ? "A"
        : "B"
      : null;
    if (
      prevPoss &&
      curPoss &&
      curPoss !== prevPoss &&
      fa.ball.valid &&
      !fa.ball.interpolated &&
      fa.ball.x_m !== null &&
      fa.ball.y_m !== null &&
      fa.frame_idx - lastTurnover >= minTurnoverGap
    ) {
      lastTurnover = fa.frame_idx;
      const losing = prevPoss;
      const sign = losing === "A" ? 1 : -1;
      const attRight = losing === "A" ? teamAAttacksRight : !teamAAttacksRight;
      const lossXY: [number, number] = prevXY ?? [fa.ball.x_m, fa.ball.y_m];
      const zLoss = classifyPitchZone(lossXY[0], lossXY[1], attRight, pitchLen, pitchWid);
      const afterI = Math.min(frames.length - 1, i + lookahead);
      const beforeI = Math.max(0, i - Math.max(2, Math.round(fps * 0.4)));
      const deltaEval = Number((sign * (smoothEvals[afterI] - smoothEvals[beforeI]) - 0.55).toFixed(2));
      const [grade, symbol] = classifyGrade(
        deltaEval,
        0.6,
        0,
        2.0,
        true,
        zLoss.third === "Defensive",
        zLoss.zoneId
      );
      const actorId = prevCarrier ?? 0;
      gradedPlays.push({
        id: `turnover-${fa.frame_idx}-${actorId}`,
        frame: fa.frame_idx,
        timestamp_sec: Number(fa.timestamp_sec.toFixed(2)),
        team: losing,
        actor_track_id: actorId,
        target_track_id: fa.ball_carrier_id ?? 0,
        action_type: "turnover",
        action_label: actorId ? `Turnover #${actorId}` : `Team ${losing} Turnover`,
        grade,
        symbol,
        delta_eval: deltaEval,
        eval_after: smoothEvals[afterI],
        xt_gain: -0.02,
        defenders_bypassed: 0,
        from_xy: [Number(lossXY[0].toFixed(1)), Number(lossXY[1].toFixed(1))],
        to_xy: [Number(fa.ball.x_m.toFixed(1)), Number(fa.ball.y_m.toFixed(1))],
        from_zone: zLoss.code,
        to_zone: zLoss.code,
        reason: buildReason(grade, 0, zLoss.code, zLoss.lane, -0.02, null, true),
        best_line: null,
      });
      recordActor(actorId, deltaEval, grade);
    }

    if (curPoss) {
      prevPoss = curPoss;
      if (fa.ball_carrier_id !== null) prevCarrier = fa.ball_carrier_id;
      if (fa.ball.valid && fa.ball.x_m !== null && fa.ball.y_m !== null) {
        prevXY = [fa.ball.x_m, fa.ball.y_m];
      }
    }
  }

  gradedPlays.sort((a, b) => a.frame - b.frame);

  const dominoChains: DominoChain[] = [];
  const transitions = zonesSummary.transitions ?? [];
  for (const play of gradedPlays) {
    if (play.action_type === "turnover" || play.delta_eval < 0.15) continue;
    const priorRuns = transitions.filter(
      (tr) =>
        tr.team === play.team &&
        tr.track_id !== play.actor_track_id &&
        (tr.tag === "zone14_entry" ||
          tr.tag === "half_space_run" ||
          tr.tag === "final_third_entry" ||
          tr.tag === "box_entry") &&
        play.timestamp_sec - tr.timestamp_sec >= 0.3 &&
        play.timestamp_sec - tr.timestamp_sec <= 4.5
    );
    if (!priorRuns.length) continue;
    const run = priorRuns[priorRuns.length - 1];
    const startIdx = frameLookup.get(run.frame);
    const endIdx = frameLookup.get(play.frame);
    let draggedOpp: number | null = null;
    let dragDist = 0;
    if (startIdx !== undefined && endIdx !== undefined) {
      const fStart = frames[startIdx];
      const fEnd = frames[endIdx];
      const runnerS = fStart.players.find((p) => p.track_id === run.track_id);
      if (runnerS) {
        const opps = fStart.players.filter(
          (p) => p.role !== "goalkeeper" && (play.team === "A" ? !isTeamA(p.team) : isTeamA(p.team))
        );
        if (opps.length) {
          const nearest = opps.reduce((best, o) =>
            Math.hypot(o.x_m - runnerS.x_m, o.y_m - runnerS.y_m) <
            Math.hypot(best.x_m - runnerS.x_m, best.y_m - runnerS.y_m)
              ? o
              : best
          );
          const oppE = fEnd.players.find((p) => p.track_id === nearest.track_id);
          if (oppE) {
            const mv = Math.hypot(oppE.x_m - nearest.x_m, oppE.y_m - nearest.y_m);
            if (mv >= 1.8) {
              draggedOpp = nearest.track_id;
              dragDist = Number(mv.toFixed(1));
            }
          }
        }
      }
    }
    playerDominoCnt.set(run.track_id, (playerDominoCnt.get(run.track_id) ?? 0) + 1);
    dominoChains.push({
      id: `domino-${run.frame}-${play.frame}`,
      start_sec: run.timestamp_sec,
      end_sec: play.timestamp_sec,
      team: play.team,
      runner_track_id: run.track_id,
      play_id: play.id,
      delta_eval: play.delta_eval,
      steps: [
        `#${run.track_id} off-ball run ${run.from_zone} → ${run.to_zone} (${run.to_lane})`,
        draggedOpp !== null
          ? `Dragged defender #${draggedOpp} ${dragDist.toFixed(1)}m out of shape`
          : `Pinned backline & stretched ${run.to_zone} channel`,
        `${play.symbol} ${play.action_label} (${play.delta_eval >= 0 ? "+" : ""}${play.delta_eval.toFixed(2)} eval)`,
      ],
    });
  }
  dominoChains.sort((a, b) => b.delta_eval - a.delta_eval);

  const summarizeTeam = (tCode: "A" | "B"): TeamReviewSummary => {
    const tPlays = gradedPlays.filter((g) => g.team === tCode);
    const counts: Record<PlayGrade, number> = {
      brilliant: 0,
      best: 0,
      good: 0,
      inaccuracy: 0,
      mistake: 0,
      blunder: 0,
    };
    for (const g of tPlays) counts[g.grade] += 1;
    const acc = tPlays.length
      ? Number((tPlays.reduce((s, g) => s + GRADE_WEIGHTS[g.grade], 0) / tPlays.length).toFixed(1))
      : 78.0;
    const avgDelta = tPlays.length
      ? Number((tPlays.reduce((s, g) => s + g.delta_eval, 0) / tPlays.length).toFixed(2))
      : 0;
    return { accuracy_pct: acc, total_graded: tPlays.length, counts, avg_delta_eval: avgDelta };
  };

  const allIds = new Set<number>([...playerGains.keys(), ...playerDominoCnt.keys()]);
  const playerImpact: PlayerImpactEntry[] = [];
  for (const tid of allIds) {
    const meta = playerMeta.get(tid);
    const gains = playerGains.get(tid) ?? [];
    const scores = playerGradeScores.get(tid) ?? [];
    const doms = playerDominoCnt.get(tid) ?? 0;
    const netEval = Number((gains.reduce((a, b) => a + b, 0) + doms * 0.35).toFixed(2));
    const acc = scores.length
      ? Number((scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(1))
      : 82.0;
    playerImpact.push({
      track_id: tid,
      jersey_number: meta?.jersey ?? null,
      team: meta?.team ?? "A",
      impact_score: netEval,
      accuracy_pct: acc,
      graded_actions: gains.length,
      brilliant_or_best: playerBestCnt.get(tid) ?? 0,
      offball_dominoes: doms,
    });
  }
  playerImpact.sort((a, b) => b.impact_score - a.impact_score || b.graded_actions - a.graded_actions);

  return {
    eval_timeline: evalTimeline,
    graded_plays: gradedPlays,
    domino_chains: dominoChains.slice(0, 6),
    player_impact: playerImpact.slice(0, 12),
    team_a: summarizeTeam("A"),
    team_b: summarizeTeam("B"),
  };
}

export function getEvalAtTime(timeline: EvalTimelinePoint[], currentTime: number): number {
  if (!timeline.length) return 0;
  let lo = 0;
  let hi = timeline.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (timeline[mid].timestamp_sec < currentTime) lo = mid + 1;
    else hi = mid;
  }
  if (
    lo > 0 &&
    Math.abs(timeline[lo - 1].timestamp_sec - currentTime) < Math.abs(timeline[lo].timestamp_sec - currentTime)
  ) {
    return timeline[lo - 1].eval_score;
  }
  return timeline[lo].eval_score;
}
