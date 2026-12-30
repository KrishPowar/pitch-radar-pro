import {
  DynastyProfile,
  EvolutionCatalog,
  HarmanBandPoint,
  HarmanChannelScore,
  HarmanCompetitionProfile,
  HarmanEvaluationResult,
  HarmanPreset,
  HarmanTimelinePoint,
  TelemetryExport,
} from "../api/client";

export const TACTICAL_BANDS = [
  { id: "build_up", label: "Build-Up", sublabel: "Z1–Z6" },
  { id: "progression", label: "Progression", sublabel: "Z7–Z12" },
  { id: "zone_14", label: "Zone 14", sublabel: "Pocket" },
  { id: "final_third", label: "Final Third", sublabel: "Z13–Z18" },
  { id: "atk_transition", label: "Atk Trans", sublabel: "0–5s Win" },
  { id: "def_transition", label: "Def Trans", sublabel: "0–5s Loss" },
] as const;

interface CompetitionSpec extends HarmanCompetitionProfile {
  band_curve: {
    transitionality: number[];
    tempo: number[];
    traffic: number[];
  };
}

export const COMPETITION_PROFILES: CompetitionSpec[] = [
  {
    id: "ucl_knockout",
    name: "UEFA Champions League Knockout",
    short_name: "UCL Knockout",
    description:
      "High-stakes European knockout rhythm: surgical progression, sharp Zone 14 density, and explosive transition windows.",
    corridor_width: 8.0,
    band_curve: {
      transitionality: [42, 56, 62, 68, 84, 78],
      tempo: [58, 72, 76, 74, 82, 68],
      traffic: [38, 62, 78, 76, 44, 54],
    },
  },
  {
    id: "premier_league",
    name: "Premier League",
    short_name: "Premier League",
    description:
      "Relentless vertical pace, stretched transition lanes, and sustained high-speed running cadence across all thirds.",
    corridor_width: 8.5,
    band_curve: {
      transitionality: [48, 64, 68, 74, 88, 82],
      tempo: [60, 74, 76, 78, 86, 72],
      traffic: [36, 56, 70, 72, 40, 48],
    },
  },
  {
    id: "laliga",
    name: "LaLiga",
    short_name: "LaLiga",
    description:
      "Positional circulation, compact mid-blocks, and technical half-space/Zone 14 orchestration with controlled transition exposure.",
    corridor_width: 7.5,
    band_curve: {
      transitionality: [36, 48, 54, 60, 74, 68],
      tempo: [62, 76, 80, 72, 74, 62],
      traffic: [42, 66, 82, 78, 48, 58],
    },
  },
  {
    id: "world_cup_final",
    name: "FIFA World Cup Final",
    short_name: "World Cup Final",
    description:
      "Maximum structural discipline and central density punctuated by decisive, high-leverage counter-attacks.",
    corridor_width: 7.5,
    band_curve: {
      transitionality: [38, 52, 58, 66, 82, 76],
      tempo: [54, 68, 72, 70, 78, 66],
      traffic: [44, 68, 84, 80, 46, 60],
    },
  },
  {
    id: "bundesliga",
    name: "Bundesliga",
    short_name: "Bundesliga",
    description:
      "Peak counter-pressing volatility, rapid vertical switches, and aggressive ball-loss recovery sprints.",
    corridor_width: 9.0,
    band_curve: {
      transitionality: [50, 66, 70, 76, 90, 86],
      tempo: [58, 72, 74, 76, 88, 76],
      traffic: [34, 54, 66, 68, 38, 46],
    },
  },
];

export const HARMAN_PRESETS: HarmanPreset[] = [
  {
    id: "laliga_live_clip",
    label: "Active Broadcast Clip vs. LaLiga Ideal",
    team_a_id: "barca_2011",
    team_b_id: "real_2017",
    competition_id: "laliga",
    source_mode: "clip",
    note: "Benchmarks real CV telemetry from the tracked match sequence against an ideal LaLiga Clásico target curve.",
  },
  {
    id: "wc2026_final",
    label: "Argentina vs. Spain · World Cup Final",
    team_a_id: "argentina_2022",
    team_b_id: "spain_2024",
    competition_id: "world_cup_final",
    source_mode: "matchup",
    note: "High-traffic Zone 14 clash with Dybala counterfactual toggle to see how pocket gravity tunes the curve.",
  },
  {
    id: "ucl_clash",
    label: "2011 Barça vs. 2024 Spain · UCL Knockout",
    team_a_id: "barca_2011",
    team_b_id: "spain_2024",
    competition_id: "ucl_knockout",
    source_mode: "matchup",
    note: "Positional mastery meets modern 1v1 verticality under Champions League knockout target acoustics.",
  },
  {
    id: "pl_heavyweight",
    label: "2020 Liverpool vs. 2023 Man City · Premier League",
    team_a_id: "liverpool_2020",
    team_b_id: "mancity_2023",
    competition_id: "premier_league",
    source_mode: "matchup",
    note: "Peak Gegenpress transitionality colliding with 3-2-4-1 rest-defense compactness.",
  },
];

const clamp = (v: number, lo = 5, hi = 98): number => Math.max(lo, Math.min(hi, v));
const round1 = (v: number): number => Math.round(v * 10) / 10;

function compositeFormula(tr: number, tm: number, tf: number): number {
  return clamp(0.36 * tr + 0.38 * tm + 0.26 * (100 - Math.abs(tf - 62) * 1.15), 10, 96);
}

function teamAxes(team: DynastyProfile): { transitionality: number; tempo: number; traffic: number } {
  const m = team.metrics;
  const tr = clamp(
    35 + m.directness_index * 55 + (10 - m.ppda) * 3.2 + (m.def_line_height_m - 44) * 1.1
  );
  const tm = clamp(
    28 + (m.pass_tempo_per_min - 11) * 4.8 + (m.half_space_share_pct - 24) * 0.9 + (m.possession_pct - 50) * 0.35
  );
  const tf = clamp(
    36 + (1480 - m.compactness_m2) * 0.085 + (m.zone14_share_pct - 16) * 1.45 + (10 - m.ppda) * 2.1
  );
  return {
    transitionality: round1(tr),
    tempo: round1(tm),
    traffic: round1(tf),
  };
}

function seededOffset(key: string, idx: number, scale: number): number {
  let h = 2166136261;
  const s = `${key}:${idx}`;
  for (let i = 0; i < s.length; i += 1) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const u = ((h >>> 0) % 10000) / 10000;
  return (u - 0.5) * 2 * scale;
}

function classifyBand(
  xM: number,
  yM: number,
  pitchL: number,
  pitchW: number,
  secSinceFlip: number,
  flippedToA: boolean
): number {
  if (secSinceFlip <= 3.5) {
    return flippedToA ? 4 : 5;
  }
  const nx = xM / Math.max(1, pitchL);
  const ny = yM / Math.max(1, pitchW);
  if (nx >= 0.62 && nx <= 0.84 && ny >= 0.25 && ny <= 0.75) return 2;
  if (nx < 0.34) return 0;
  if (nx < 0.68) return 1;
  return 3;
}

function channelAdherence(obs: number[], tgt: number[], widths: number[]): HarmanChannelScore {
  const n = obs.length;
  let sqSum = 0;
  let biasSum = 0;
  let breachSum = 0;
  let inCorr = 0;
  for (let i = 0; i < n; i += 1) {
    const d = obs[i] - tgt[i];
    sqSum += d * d;
    biasSum += d;
    if (Math.abs(d) <= widths[i]) inCorr += 1;
    breachSum += Math.max(0, Math.abs(d) - widths[i]);
  }
  let slopeSum = 0;
  for (let i = 1; i < n; i += 1) {
    slopeSum += Math.abs(obs[i] - obs[i - 1] - (tgt[i] - tgt[i - 1]));
  }
  const rmse = Math.sqrt(sqSum / n);
  const slopeErr = slopeSum / Math.max(1, n - 1);
  const breach = breachSum / n;
  const score = clamp(100 - 1.45 * rmse - 0.7 * slopeErr - 1.35 * breach, 0, 100);
  return {
    score: round1(score),
    rmse: round1(rmse),
    slope_error: round1(slopeErr),
    mean_bias: round1(biasSum / n),
    in_corridor_bands: inCorr,
  };
}

function diagnoseBand(
  label: string,
  dTr: number,
  dTm: number,
  dTf: number,
  dComp: number,
  width: number
): { status: string; prescription: string } {
  if (Math.abs(dComp) <= width && Math.abs(dTf) <= width + 3 && Math.abs(dTr) <= width + 3) {
    return {
      status: "Harmonic Lock",
      prescription: `${label} sits inside the ideal matchup corridor — balanced rhythm & spatial separation.`,
    };
  }
  if (dTf > width) {
    return {
      status: "Over-Driven Traffic",
      prescription: `Spatial congestion (+${dTf.toFixed(1)}) choking ${label}; stretch horizontal width or add a half-space third-man run.`,
    };
  }
  if (dTr > width + 2) {
    return {
      status: "Over-Driven Transition",
      prescription: `Vertical volatility (+${dTr.toFixed(1)}) turning ${label} into ping-pong; tighten 3-2 rest defense.`,
    };
  }
  if (dTm < -width) {
    return {
      status: "Recessed Tempo",
      prescription: `Ball circulation sluggish (${dTm.toFixed(1)}) in ${label}; increase 1-touch vertical progression to break the block.`,
    };
  }
  if (dTm > width + 2) {
    return {
      status: "Rushed Tempo",
      prescription: `Forced tempo (+${dTm.toFixed(1)}) in ${label} outpacing support structure; pause on ball to bait press.`,
    };
  }
  if (dComp < -width) {
    return {
      status: "Recessed Flow",
      prescription: `${label} under-performing target energy (${dComp.toFixed(1)}); inject progressive carries or pocket rotations.`,
    };
  }
  return {
    status: "Over-Driven Flow",
    prescription: `${label} running hotter than ideal (${dComp >= 0 ? "+" : ""}${dComp.toFixed(1)}); regulate cadence to protect structural balance.`,
  };
}

function matchSignature(
  trBias: number,
  tmBias: number,
  tfBias: number,
  score: number
): { title: string; summary: string } {
  if (score >= 84) {
    return {
      title: "Reference Harmonic Flow",
      summary: "Match closely tracks the ideal matchup target curve across phases.",
    };
  }
  if (tfBias >= 6.5 && tmBias <= -3.5) {
    return {
      title: "Midfield Gridlock / Low-Block Suffocation",
      summary: "Excess central traffic is suppressing circulation tempo below target.",
    };
  }
  if (trBias >= 6.5) {
    return {
      title: "Transitional Basketball Chaos",
      summary: "End-to-end transition spikes are overpowering structured rest-defense.",
    };
  }
  if (tmBias <= -5.5) {
    return {
      title: "Sterile Horseshoe Possession",
      summary: "Slow build-up cadence falls below the matchup's vertical threat corridor.",
    };
  }
  if (tfBias <= -6.0) {
    return {
      title: "Stretched Open-Pitch Duel",
      summary: "Loose defensive blocks leave below-target traffic and wide transition lanes.",
    };
  }
  return {
    title: "Asymmetric Phase Drift",
    summary: "Select tactical bands deviate from the ideal corridor — see phase prescriptions below.",
  };
}

export function evaluateClientHarmanBenchmark(
  catalog: EvolutionCatalog,
  params: {
    team_a_id: string;
    team_b_id: string;
    competition_id: string;
    intensity_delta: number;
    block_shift_m: number;
    directness_delta: number;
    include_counterfactual: boolean;
    telemetry?: TelemetryExport | null;
  }
): HarmanEvaluationResult {
  const teamA = catalog.dynasties.find((d) => d.id === params.team_a_id) ?? catalog.dynasties[0];
  const teamB = catalog.dynasties.find((d) => d.id === params.team_b_id) ?? catalog.dynasties[1] ?? catalog.dynasties[0];
  const comp = COMPETITION_PROFILES.find((c) => c.id === params.competition_id) ?? COMPETITION_PROFILES[0];

  const axesA = teamAxes(teamA);
  const axesB = teamAxes(teamB);

  const meanTr = 0.5 * (axesA.transitionality + axesB.transitionality);
  const meanTm = 0.5 * (axesA.tempo + axesB.tempo);
  const meanTf = 0.5 * (axesA.traffic + axesB.traffic);

  const clashTr = Math.abs(axesA.transitionality - axesB.transitionality) * 0.18 + Math.max(0, (meanTr - 60) * 0.15);
  const clashTf = Math.max(0, (meanTf - 58) * 0.22) - Math.abs(axesA.transitionality - axesB.transitionality) * 0.1;
  const clashTm = Math.max(0, (meanTm - 60) * 0.16);
  const widthMult = [1.05, 0.92, 0.85, 0.95, 1.15, 1.1];

  const idealBands = TACTICAL_BANDS.map((meta, i) => {
    const trShift = (meanTr - 62) * 0.42 + (i >= 4 ? clashTr : clashTr * 0.45);
    const tmShift = (meanTm - 64) * 0.44 + (i >= 1 && i <= 3 ? clashTm : clashTm * 0.5);
    const tfShift = (meanTf - 60) * 0.46 + (i >= 1 && i <= 3 ? clashTf : -clashTf * 0.25);

    const tTr = round1(clamp(comp.band_curve.transitionality[i] + trShift, 18, 94));
    const tTm = round1(clamp(comp.band_curve.tempo[i] + tmShift, 22, 94));
    const tTf = round1(clamp(comp.band_curve.traffic[i] + tfShift, 18, 94));
    const tComp = round1(clamp(compositeFormula(tTr, tTm, tTf), 20, 95));
    const w = round1(comp.corridor_width * widthMult[i]);

    return {
      band_id: meta.id,
      label: meta.label,
      sublabel: meta.sublabel,
      target_transitionality: tTr,
      target_tempo: tTm,
      target_traffic: tTf,
      target_composite: tComp,
      corridor_width: w,
      corridor_low: round1(Math.max(5, tComp - w)),
      corridor_high: round1(Math.min(98, tComp + w)),
      tr_low: round1(Math.max(5, tTr - w)),
      tr_high: round1(Math.min(98, tTr + w)),
      tm_low: round1(Math.max(5, tTm - w)),
      tm_high: round1(Math.min(98, tTm + w)),
      tf_low: round1(Math.max(5, tTf - w)),
      tf_high: round1(Math.min(98, tTf + w)),
    };
  });

  let observed: { transitionality: number; tempo: number; traffic: number; sample_count: number }[] = [];
  const timeline: HarmanTimelinePoint[] = [];
  let sourceMode: "live_telemetry" | "matchup_model" = "matchup_model";

  const frames = params.telemetry?.frames ?? [];
  if (params.telemetry && frames.length > 0) {
    sourceMode = "live_telemetry";
    const pitchL =
      params.telemetry.metadata?.pitch_dimensions?.length_m ??
      params.telemetry.metadata?.pitch_length_m ??
      105;
    const pitchW =
      params.telemetry.metadata?.pitch_dimensions?.width_m ??
      params.telemetry.metadata?.pitch_width_m ??
      68;
    const buckets: { tr: number; tm: number; tf: number }[][] = [[], [], [], [], [], []];
    const rawTimeline: HarmanTimelinePoint[] = [];

    let prevOwner: string | null = null;
    let lastFlipT = -99;
    let flippedToA = true;
    let prevBx: number | null = null;
    let prevT: number | null = null;

    for (const f of frames) {
      const tSec = f.timestamp_sec ?? 0;
      const active = (f.players ?? []).filter((p) => p.team === "A" || p.team === "B");
      let meanSpeed = 0;
      let highFrac = 0;
      if (active.length > 0) {
        let sSum = 0;
        let hi = 0;
        for (const p of active) {
          const sp = p.speed_kmh ?? 0;
          sSum += sp;
          if (sp >= 15) hi += 1;
        }
        meanSpeed = sSum / active.length;
        highFrac = hi / active.length;
      }

      const bx = f.ball?.x_m;
      const by = f.ball?.y_m;
      const bSpeed = f.ball?.speed_kmh ?? 0;

      let bxF = pitchL * 0.5;
      let byF = pitchW * 0.5;
      let owner: string | null = null;
      let nearestOpp = 0;
      let closeAll = 2;

      if (bx !== null && bx !== undefined && by !== null && by !== undefined && active.length > 0) {
        bxF = bx;
        byF = by;
        const dists = active
          .map((p) => ({ d: Math.hypot(p.x_m - bxF, p.y_m - byF), team: p.team }))
          .sort((a, b) => a.d - b.d);
        if (dists[0].d <= 5.5) owner = dists[0].team;
        if (owner && prevOwner && owner !== prevOwner) {
          lastFlipT = tSec;
          flippedToA = owner === "A";
        }
        if (owner) prevOwner = owner;

        const oppTeam = (owner ?? prevOwner ?? "A") === "A" ? "B" : "A";
        nearestOpp = dists.filter((item) => item.team === oppTeam && item.d <= 9.5).length;
        closeAll = dists.filter((item) => item.d <= 8.5).length;
      }

      let vertVel = 0;
      if (bx !== null && bx !== undefined && prevBx !== null && prevT !== null && tSec > prevT) {
        vertVel = Math.abs(bxF - prevBx) / Math.max(0.03, tSec - prevT);
      }
      if (bx !== null && bx !== undefined) {
        prevBx = bxF;
        prevT = tSec;
      }

      const secSinceFlip = tSec - lastFlipT;
      const flipImpulse = lastFlipT >= 0 ? 22 * Math.exp(-Math.max(0, secSinceFlip) / 2.2) : 0;

      const tr = clamp(22 + Math.min(34, bSpeed * 0.85) + Math.min(26, vertVel * 2.4) + flipImpulse);
      const tm = clamp(26 + Math.min(36, meanSpeed * 2.5) + highFrac * 24 + Math.min(18, bSpeed * 0.45));

      let hullTight = 0;
      if (active.length >= 6) {
        let minX = Infinity;
        let maxX = -Infinity;
        let minY = Infinity;
        let maxY = -Infinity;
        for (const p of active) {
          if (p.x_m < minX) minX = p.x_m;
          if (p.x_m > maxX) maxX = p.x_m;
          if (p.y_m < minY) minY = p.y_m;
          if (p.y_m > maxY) maxY = p.y_m;
        }
        const spread = Math.max(120, (maxX - minX) * (maxY - minY));
        hullTight = Math.max(0, Math.min(28, (2400 - spread) * 0.015));
      }
      const tf = clamp(24 + nearestOpp * 11.5 + closeAll * 4.5 + hullTight);

      const bIdx = classifyBand(bxF, byF, pitchL, pitchW, secSinceFlip, flippedToA);
      buckets[bIdx].push({ tr, tm, tf });

      const ib = idealBands[bIdx];
      rawTimeline.push({
        timestamp_sec: Math.round(tSec * 100) / 100,
        phase_band: ib.label,
        transitionality: round1(tr),
        tempo: round1(tm),
        traffic: round1(tf),
        composite: round1(compositeFormula(tr, tm, tf)),
        target_composite: ib.target_composite,
        corridor_low: ib.corridor_low,
        corridor_high: ib.corridor_high,
      });
    }

    const step = Math.max(1, Math.floor(rawTimeline.length / 40));
    for (let i = 0; i < rawTimeline.length; i += step) {
      const chunk = rawTimeline.slice(i, i + step);
      if (chunk.length === 0) continue;
      const mid = chunk[Math.floor(chunk.length / 2)];
      const avg = (fn: (pt: HarmanTimelinePoint) => number) =>
        round1(chunk.reduce((acc, pt) => acc + fn(pt), 0) / chunk.length);
      timeline.push({
        timestamp_sec: mid.timestamp_sec,
        phase_band: mid.phase_band,
        transitionality: avg((p) => p.transitionality),
        tempo: avg((p) => p.tempo),
        traffic: avg((p) => p.traffic),
        composite: avg((p) => p.composite),
        target_composite: avg((p) => p.target_composite),
        corridor_low: avg((p) => p.corridor_low),
        corridor_high: avg((p) => p.corridor_high),
      });
    }

    const gTr = rawTimeline.reduce((a, p) => a + p.transitionality, 0) / Math.max(1, rawTimeline.length);
    const gTm = rawTimeline.reduce((a, p) => a + p.tempo, 0) / Math.max(1, rawTimeline.length);
    const gTf = rawTimeline.reduce((a, p) => a + p.traffic, 0) / Math.max(1, rawTimeline.length);

    observed = idealBands.map((b, idx) => {
      const pts = buckets[idx];
      if (pts.length >= 4) {
        return {
          transitionality: round1(clamp(pts.reduce((a, p) => a + p.tr, 0) / pts.length, 10, 96)),
          tempo: round1(clamp(pts.reduce((a, p) => a + p.tm, 0) / pts.length, 10, 96)),
          traffic: round1(clamp(pts.reduce((a, p) => a + p.tf, 0) / pts.length, 10, 96)),
          sample_count: pts.length,
        };
      }
      return {
        transitionality: round1(clamp(0.55 * b.target_transitionality + 0.45 * gTr, 10, 96)),
        tempo: round1(clamp(0.55 * b.target_tempo + 0.45 * gTm, 10, 96)),
        traffic: round1(clamp(0.55 * b.target_traffic + 0.45 * gTf, 10, 96)),
        sample_count: pts.length,
      };
    });
  } else {
    const key = `${teamA.id}:${teamB.id}:${comp.id}`;
    const baseTrErr = [-3.5, -2.0, 4.5, 6.0, 11.5, 8.5];
    const baseTmErr = [-7.5, -5.0, -9.5, -4.0, 4.5, -3.0];
    const baseTfErr = [2.5, 6.5, 13.5, 9.0, -4.0, 5.5];

    observed = idealBands.map((b, i) => {
      const trMod = params.directness_delta * 18 + params.intensity_delta * 10 + params.block_shift_m * 1.1;
      const tmMod =
        params.intensity_delta * 14 + params.directness_delta * 6 - Math.max(0, -params.block_shift_m) * 1.2;
      const tfMod = -params.block_shift_m * 2.1 - params.directness_delta * 9 + params.intensity_delta * 4;
      return {
        transitionality: round1(clamp(b.target_transitionality + baseTrErr[i] + seededOffset(key, i, 2.5) + trMod, 10, 96)),
        tempo: round1(clamp(b.target_tempo + baseTmErr[i] + seededOffset(key, i + 10, 2.2) + tmMod, 10, 96)),
        traffic: round1(clamp(b.target_traffic + baseTfErr[i] + seededOffset(key, i + 20, 2.5) + tfMod, 10, 96)),
        sample_count: 30,
      };
    });
  }

  const zonePull = [0.25, 0.45, 0.72, 0.58, 0.35, 0.25];
  const tunedObs = params.include_counterfactual
    ? observed.map((o, i) => {
        const ib = idealBands[i];
        const k = zonePull[i];
        return {
          transitionality: round1(clamp(o.transitionality + (ib.target_transitionality - o.transitionality) * k * 0.65, 10, 96)),
          tempo: round1(clamp(o.tempo + (ib.target_tempo - o.tempo) * k * 0.85 + (i === 2 || i === 3 ? 3.2 : 0.8), 10, 96)),
          traffic: round1(clamp(o.traffic + (ib.target_traffic - o.traffic) * k * 0.88 - (i === 2 ? 4.5 : 0), 10, 96)),
        };
      })
    : null;

  const widths = idealBands.map((b) => b.corridor_width);
  const obsTr = observed.map((o) => o.transitionality);
  const obsTm = observed.map((o) => o.tempo);
  const obsTf = observed.map((o) => o.traffic);
  const obsComp = observed.map((o) => round1(compositeFormula(o.transitionality, o.tempo, o.traffic)));

  const tgtTr = idealBands.map((b) => b.target_transitionality);
  const tgtTm = idealBands.map((b) => b.target_tempo);
  const tgtTf = idealBands.map((b) => b.target_traffic);
  const tgtComp = idealBands.map((b) => b.target_composite);

  const adTr = channelAdherence(obsTr, tgtTr, widths);
  const adTm = channelAdherence(obsTm, tgtTm, widths);
  const adTf = channelAdherence(obsTf, tgtTf, widths);
  const adComp = channelAdherence(obsComp, tgtComp, widths);

  const harmonicScore = round1(0.34 * adComp.score + 0.22 * adTr.score + 0.22 * adTm.score + 0.22 * adTf.score);
  const tier =
    harmonicScore >= 85
      ? "Reference Grade"
      : harmonicScore >= 74
      ? "Harmonic"
      : harmonicScore >= 60
      ? "Colored / Imbalanced"
      : "Distorted";

  let cfScore: number | null = null;
  let tunedComp: (number | null)[] = [null, null, null, null, null, null];
  if (tunedObs) {
    const tTr = tunedObs.map((o) => o.transitionality);
    const tTm = tunedObs.map((o) => o.tempo);
    const tTf = tunedObs.map((o) => o.traffic);
    const tCo = tunedObs.map((o) => round1(compositeFormula(o.transitionality, o.tempo, o.traffic)));
    tunedComp = tCo;
    const cTr = channelAdherence(tTr, tgtTr, widths);
    const cTm = channelAdherence(tTm, tgtTm, widths);
    const cTf = channelAdherence(tTf, tgtTf, widths);
    const cCo = channelAdherence(tCo, tgtComp, widths);
    cfScore = round1(0.34 * cCo.score + 0.22 * cTr.score + 0.22 * cTm.score + 0.22 * cTf.score);
  }

  const bands: HarmanBandPoint[] = idealBands.map((b, i) => {
    const dTr = round1(obsTr[i] - tgtTr[i]);
    const dTm = round1(obsTm[i] - tgtTm[i]);
    const dTf = round1(obsTf[i] - tgtTf[i]);
    const dCo = round1(obsComp[i] - tgtComp[i]);
    const diag = diagnoseBand(b.label, dTr, dTm, dTf, dCo, widths[i]);
    return {
      ...b,
      observed_transitionality: obsTr[i],
      observed_tempo: obsTm[i],
      observed_traffic: obsTf[i],
      observed_composite: obsComp[i],
      delta_transitionality: dTr,
      delta_tempo: dTm,
      delta_traffic: dTf,
      delta_composite: dCo,
      status: diag.status,
      prescription: diag.prescription,
      sample_count: observed[i].sample_count,
      tuned_composite: tunedComp[i],
      tuned_transitionality: tunedObs ? tunedObs[i].transitionality : null,
      tuned_tempo: tunedObs ? tunedObs[i].tempo : null,
      tuned_traffic: tunedObs ? tunedObs[i].traffic : null,
    };
  });

  return {
    source_mode: sourceMode,
    team_a: { id: teamA.id, name: teamA.name, short_name: teamA.short_name },
    team_b: { id: teamB.id, name: teamB.name, short_name: teamB.short_name },
    competition: {
      id: comp.id,
      name: comp.name,
      short_name: comp.short_name,
      description: comp.description,
    },
    team_axes: { team_a: axesA, team_b: axesB },
    harmonic_score: harmonicScore,
    harmonic_tier: tier,
    counterfactual_score: cfScore,
    counterfactual_delta: cfScore !== null ? round1(cfScore - harmonicScore) : null,
    signature: matchSignature(adTr.mean_bias, adTm.mean_bias, adTf.mean_bias, harmonicScore),
    channels: {
      composite: adComp,
      transitionality: adTr,
      tempo: adTm,
      traffic: adTf,
    },
    bands,
    timeline,
  };
}
