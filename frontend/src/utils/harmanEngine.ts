import {
  DynastyProfile,
  EvolutionCatalog,
  HarmanBandPoint,
  HarmanBellPoint,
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
  band_sigma: {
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
      "High-stakes European knockout rhythm: surgical progression, tight Zone 14 variance, and wide transition tails.",
    corridor_width: 6.8,
    band_curve: {
      transitionality: [42, 56, 62, 68, 84, 78],
      tempo: [58, 72, 76, 74, 82, 68],
      traffic: [38, 62, 78, 76, 44, 54],
    },
    band_sigma: {
      transitionality: [6.4, 7.2, 7.6, 8.2, 10.4, 9.8],
      tempo: [5.8, 6.2, 6.0, 6.8, 8.4, 7.8],
      traffic: [6.2, 6.8, 5.8, 6.4, 8.8, 8.2],
    },
  },
  {
    id: "premier_league",
    name: "Premier League",
    short_name: "Premier League",
    description:
      "Relentless vertical pace, stretched transition lanes, and wider high-tempo dispersion across all thirds.",
    corridor_width: 7.3,
    band_curve: {
      transitionality: [48, 64, 68, 74, 88, 82],
      tempo: [60, 74, 76, 78, 86, 72],
      traffic: [36, 56, 70, 72, 40, 48],
    },
    band_sigma: {
      transitionality: [7.2, 8.0, 8.2, 8.8, 11.0, 10.5],
      tempo: [6.4, 6.8, 6.6, 7.2, 8.8, 8.2],
      traffic: [6.8, 7.4, 6.6, 7.0, 9.2, 8.6],
    },
  },
  {
    id: "laliga",
    name: "LaLiga",
    short_name: "LaLiga",
    description:
      "Positional circulation, compact mid-blocks, and narrow technical variance in Zone 14 orchestration.",
    corridor_width: 6.3,
    band_curve: {
      transitionality: [36, 48, 54, 60, 74, 68],
      tempo: [62, 76, 80, 72, 74, 62],
      traffic: [42, 66, 82, 78, 48, 58],
    },
    band_sigma: {
      transitionality: [5.8, 6.6, 7.0, 7.6, 9.6, 9.0],
      tempo: [5.2, 5.6, 5.4, 6.2, 7.8, 7.4],
      traffic: [5.6, 6.2, 5.2, 5.8, 8.0, 7.6],
    },
  },
  {
    id: "world_cup_final",
    name: "FIFA World Cup Final",
    short_name: "World Cup Final",
    description:
      "Maximum structural discipline and tightest central-block variance punctuated by high-leverage transition spikes.",
    corridor_width: 6.4,
    band_curve: {
      transitionality: [38, 52, 58, 66, 82, 76],
      tempo: [54, 68, 72, 70, 78, 66],
      traffic: [44, 68, 84, 80, 46, 60],
    },
    band_sigma: {
      transitionality: [5.6, 6.4, 6.8, 7.4, 9.8, 9.2],
      tempo: [5.4, 5.8, 5.5, 6.4, 8.0, 7.5],
      traffic: [5.4, 6.0, 5.0, 5.6, 8.2, 7.8],
    },
  },
  {
    id: "bundesliga",
    name: "Bundesliga",
    short_name: "Bundesliga",
    description:
      "Peak counter-pressing volatility, rapid vertical switches, and broadest transition variance.",
    corridor_width: 7.7,
    band_curve: {
      transitionality: [50, 66, 70, 76, 90, 86],
      tempo: [58, 72, 74, 76, 88, 76],
      traffic: [34, 54, 66, 68, 38, 46],
    },
    band_sigma: {
      transitionality: [7.5, 8.4, 8.6, 9.2, 11.4, 10.8],
      tempo: [6.8, 7.2, 7.0, 7.6, 9.2, 8.6],
      traffic: [7.0, 7.6, 6.8, 7.2, 9.5, 9.0],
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
    note: "Benchmarks real CV telemetry from the tracked match sequence against a Gaussian LaLiga Clásico distribution.",
  },
  {
    id: "wc2026_final",
    label: "Argentina vs. Spain · World Cup Final",
    team_a_id: "argentina_2022",
    team_b_id: "spain_2024",
    competition_id: "world_cup_final",
    source_mode: "matchup",
    note: "Tight Zone 14 variance (σ=5.0) clash with Dybala counterfactual shift pulling tail z-scores into ±1σ.",
  },
  {
    id: "ucl_clash",
    label: "2011 Barça vs. 2024 Spain · UCL Knockout",
    team_a_id: "barca_2011",
    team_b_id: "spain_2024",
    competition_id: "ucl_knockout",
    source_mode: "matchup",
    note: "Positional mastery meets modern 1v1 verticality under Champions League knockout Gaussian envelopes.",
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

const RHO_TR_TM = 0.35;
const clamp = (v: number, lo = 2, hi = 99): number => Math.max(lo, Math.min(hi, v));
const round1 = (v: number): number => Math.round(v * 10) / 10;
const round2 = (v: number): number => Math.round(v * 100) / 100;
const round4 = (v: number): number => Math.round(v * 10000) / 10000;

// Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7)
function erf(x: number): number {
  const sign = x >= 0 ? 1 : -1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

export function normalPdf(z: number): number {
  return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
}

export function normalCdf(z: number): number {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

export function twoTailedPValue(z: number): number {
  return Math.max(0, Math.min(1, 2 * (1 - normalCdf(Math.abs(z)))));
}

function gaussianTrafficUtility(tfVal: number, tfMu: number, tfSigma: number): number {
  const effS = Math.max(5, 2.5 * tfSigma);
  const z = (tfVal - tfMu) / effS;
  return 100 * Math.exp(-0.5 * z * z);
}

function gaussianComposite(tr: number, tm: number, tf: number, tfMu: number, tfSigma: number): number {
  const tfUtil = gaussianTrafficUtility(tf, tfMu, tfSigma);
  return clamp(0.36 * tr + 0.38 * tm + 0.26 * tfUtil, 8, 98);
}

function sigmaRegime(z: number): string {
  const az = Math.abs(z);
  if (az <= 1.0) return "±1σ Core (68%)";
  if (az <= 2.0) return "1–2σ Drift (95%)";
  return ">2σ Tail Anomaly";
}

function teamAxes(team: DynastyProfile): { transitionality: number; tempo: number; traffic: number } {
  const m = team.metrics;
  const tr = clamp(
    35 + m.directness_index * 55 + (10 - m.ppda) * 3.2 + (m.def_line_height_m - 44) * 1.1,
    10,
    95
  );
  const tm = clamp(
    28 + (m.pass_tempo_per_min - 11) * 4.8 + (m.half_space_share_pct - 24) * 0.9 + (m.possession_pct - 50) * 0.35,
    10,
    95
  );
  const tf = clamp(
    36 + (1480 - m.compactness_m2) * 0.085 + (m.zone14_share_pct - 16) * 1.45 + (10 - m.ppda) * 2.1,
    10,
    95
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
  if (secSinceFlip <= 3.5) return flippedToA ? 4 : 5;
  const nx = xM / Math.max(1, pitchL);
  const ny = yM / Math.max(1, pitchW);
  if (nx >= 0.62 && nx <= 0.84 && ny >= 0.25 && ny <= 0.75) return 2;
  if (nx < 0.34) return 0;
  if (nx < 0.68) return 1;
  return 3;
}

function gaussianChannelStats(obs: number[], mu: number[], sigma: number[]): HarmanChannelScore {
  const n = obs.length;
  const zArr: number[] = [];
  let sqDiffSum = 0;
  let biasSum = 0;
  let chiSq = 0;
  let likelihoodSum = 0;
  let in1s = 0;
  let in2s = 0;
  let tails = 0;
  let maxAbsZ = 0;

  for (let i = 0; i < n; i += 1) {
    const d = obs[i] - mu[i];
    const sd = Math.max(1, sigma[i]);
    const z = d / sd;
    const az = Math.abs(z);
    zArr.push(z);
    sqDiffSum += d * d;
    biasSum += d;
    chiSq += z * z;
    likelihoodSum += Math.exp(-0.5 * z * z);
    if (az <= 1.0) in1s += 1;
    if (az <= 2.0) in2s += 1;
    if (az > 2.0) tails += 1;
    if (az > maxAbsZ) maxAbsZ = az;
  }

  let zSlopeSum = 0;
  let rawSlopeSum = 0;
  for (let i = 1; i < n; i += 1) {
    zSlopeSum += Math.abs(zArr[i] - zArr[i - 1]);
    rawSlopeSum += Math.abs(obs[i] - obs[i - 1] - (mu[i] - mu[i - 1]));
  }
  const zSlopeErr = zSlopeSum / Math.max(1, n - 1);
  const meanLikelihood = likelihoodSum / Math.max(1, n);
  const shapeLikelihood = Math.exp(-0.22 * zSlopeErr * zSlopeErr);
  const score = clamp(100 * (0.78 * meanLikelihood + 0.22 * shapeLikelihood), 0, 100);

  const reducedChiSq = chiSq / Math.max(1, n);
  const meanZ = zArr.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const rmsZ = Math.sqrt(reducedChiSq);

  return {
    score: round1(score),
    rmse: round1(Math.sqrt(sqDiffSum / Math.max(1, n))),
    slope_error: round1(rawSlopeSum / Math.max(1, n - 1)),
    mean_bias: round1(biasSum / Math.max(1, n)),
    mean_z: round2(meanZ),
    rms_z: round2(rmsZ),
    max_abs_z: round2(maxAbsZ),
    percentile: round1(normalCdf(meanZ) * 100),
    p_value: round4(twoTailedPValue(rmsZ)),
    chi_squared: round2(chiSq),
    reduced_chi_squared: round2(reducedChiSq),
    in_corridor_bands: in1s,
    in_2sigma_bands: in2s,
    tail_anomalies: tails,
  };
}

function diagnoseBandGaussian(
  label: string,
  zTr: number,
  zTm: number,
  zTf: number,
  zComp: number
): { status: string; prescription: string } {
  const maxZ = Math.max(Math.abs(zTr), Math.abs(zTm), Math.abs(zTf), Math.abs(zComp));
  if (maxZ <= 1.0) {
    return {
      status: "Harmonic Lock (±1σ)",
      prescription: `${label} sits inside the 68% Gaussian core — balanced rhythm & spatial separation.`,
    };
  }
  const fz = (z: number) => `${z >= 0 ? "+" : ""}${z.toFixed(2)}σ`;
  if (zTf > 2.0) {
    return {
      status: "2σ Traffic Tail",
      prescription: `Extreme central congestion (${fz(zTf)}, P${Math.round(normalCdf(zTf) * 100)}) choking ${label}; stretch width or add a half-space runner.`,
    };
  }
  if (zTf > 1.0) {
    return {
      status: "Over-Driven Traffic",
      prescription: `Elevated spatial density (${fz(zTf)}) tightening ${label}; open passing angles via weak-side switches.`,
    };
  }
  if (zTf < -2.0) {
    return {
      status: "2σ Open-Block Tail",
      prescription: `Severe defensive separation (${fz(zTf)}) leaving ${label} dangerously exposed; compress vertical spacing.`,
    };
  }
  if (zTr > 1.5) {
    return {
      status: "Over-Driven Transition",
      prescription: `Vertical volatility (${fz(zTr)}) pushing ${label} into end-to-end ping-pong; lock 3-2 rest defense.`,
    };
  }
  if (zTm < -1.0) {
    return {
      status: "Recessed Tempo",
      prescription: `Circulation cadence lagging (${fz(zTm)}, P${Math.round(normalCdf(zTm) * 100)}) in ${label}; accelerate 1-touch vertical progression.`,
    };
  }
  if (zTm > 1.5) {
    return {
      status: "Rushed Tempo",
      prescription: `Forced tempo (${fz(zTm)}) outpacing support lines in ${label}; pause on ball to bait press.`,
    };
  }
  if (zComp < -1.0) {
    return {
      status: "Recessed Flow",
      prescription: `${label} sits below the 68% core (${fz(zComp)}); inject progressive carries or pocket rotations.`,
    };
  }
  return {
    status: "Over-Driven Flow",
    prescription: `${label} running above the 68% core (${fz(zComp)}); regulate cadence to preserve structural shape.`,
  };
}

function matchSignatureGaussian(
  zTr: number,
  zTm: number,
  zTf: number,
  score: number,
  reducedChiSq: number
): { title: string; summary: string } {
  const fz = (z: number) => `${z >= 0 ? "+" : ""}${z.toFixed(2)}σ`;
  if (score >= 82 && reducedChiSq <= 0.85) {
    return {
      title: "Reference Gaussian Lock",
      summary: "Match operates cleanly inside the ±1σ (68%) ideal matchup distribution.",
    };
  }
  if (zTf >= 1.1 && zTm <= -0.6) {
    return {
      title: "Midfield Gridlock / Low-Block Suffocation",
      summary: `Positive Traffic tail (${fz(zTf)}) is compressing Tempo (${fz(zTm)}) below the 68% core.`,
    };
  }
  if (zTr >= 1.1) {
    return {
      title: "Transitional Basketball Chaos",
      summary: `High Transitionality tail (${fz(zTr)}) is overpowering structured rest-defense.`,
    };
  }
  if (zTm <= -1.0) {
    return {
      title: "Sterile Horseshoe Possession",
      summary: `Negative Tempo drift (${fz(zTm)}) sits in the lower tail of the matchup distribution.`,
    };
  }
  if (zTf <= -1.1) {
    return {
      title: "Stretched Open-Pitch Duel",
      summary: `Negative Traffic tail (${fz(zTf)}) reflects loose blocks and wide transition lanes.`,
    };
  }
  return {
    title: "Asymmetric Phase Drift",
    summary: `Reduced χ²/df = ${reducedChiSq.toFixed(2)} — select bands drift outside ±1σ; inspect z-scores below.`,
  };
}

function buildBellCurveSamples(): HarmanBellPoint[] {
  const pts: HarmanBellPoint[] = [];
  for (let i = 0; i <= 70; i += 1) {
    const z = round2(-3.5 + i * 0.1);
    const d = round4(normalPdf(z));
    pts.push({
      z,
      density: d,
      core_1s: Math.abs(z) <= 1.0 ? d : 0,
      band_2s: Math.abs(z) <= 2.0 ? d : 0,
    });
  }
  return pts;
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
  const teamB =
    catalog.dynasties.find((d) => d.id === params.team_b_id) ??
    catalog.dynasties[1] ??
    catalog.dynasties[0];
  const comp =
    COMPETITION_PROFILES.find((c) => c.id === params.competition_id) ?? COMPETITION_PROFILES[0];

  const axesA = teamAxes(teamA);
  const axesB = teamAxes(teamB);

  const meanTr = 0.5 * (axesA.transitionality + axesB.transitionality);
  const meanTm = 0.5 * (axesA.tempo + axesB.tempo);
  const meanTf = 0.5 * (axesA.traffic + axesB.traffic);

  const styleGapTr = Math.abs(axesA.transitionality - axesB.transitionality);
  const styleGapTf = Math.abs(axesA.traffic - axesB.traffic);
  const clashTr = styleGapTr * 0.18 + Math.max(0, (meanTr - 60) * 0.15);
  const clashTf = Math.max(0, (meanTf - 58) * 0.22) - styleGapTr * 0.1;
  const clashTm = Math.max(0, (meanTm - 60) * 0.16);

  const idealBands = TACTICAL_BANDS.map((meta, i) => {
    const trShift = (meanTr - 62) * 0.42 + (i >= 4 ? clashTr : clashTr * 0.45);
    const tmShift = (meanTm - 64) * 0.44 + (i >= 1 && i <= 3 ? clashTm : clashTm * 0.5);
    const tfShift = (meanTf - 60) * 0.46 + (i >= 1 && i <= 3 ? clashTf : -clashTf * 0.25);

    const muTr = round1(clamp(comp.band_curve.transitionality[i] + trShift, 18, 94));
    const muTm = round1(clamp(comp.band_curve.tempo[i] + tmShift, 22, 94));
    const muTf = round1(clamp(comp.band_curve.traffic[i] + tfShift, 18, 94));

    const sdTr = round2(Math.hypot(comp.band_sigma.transitionality[i], styleGapTr * (i >= 4 ? 0.14 : 0.08)));
    const sdTm = round2(Math.hypot(comp.band_sigma.tempo[i], Math.abs(axesA.tempo - axesB.tempo) * 0.08));
    const sdTf = round2(Math.hypot(comp.band_sigma.traffic[i], styleGapTf * 0.1));

    const muComp = round1(gaussianComposite(muTr, muTm, muTf, muTf, sdTf));
    const varComp =
      (0.36 * sdTr) ** 2 +
      (0.38 * sdTm) ** 2 +
      (0.26 * sdTf) ** 2 +
      2 * RHO_TR_TM * (0.36 * sdTr) * (0.38 * sdTm);
    const sdComp = round2(Math.max(3.2, Math.sqrt(varComp)));

    return {
      band_id: meta.id,
      label: meta.label,
      sublabel: meta.sublabel,
      target_transitionality: muTr,
      target_tempo: muTm,
      target_traffic: muTf,
      target_composite: muComp,
      sigma_transitionality: sdTr,
      sigma_tempo: sdTm,
      sigma_traffic: sdTf,
      sigma_composite: sdComp,
      corridor_width: round1(sdComp),
      corridor_low: round1(Math.max(2, muComp - sdComp)),
      corridor_high: round1(Math.min(99, muComp + sdComp)),
      corridor_2s_low: round1(Math.max(2, muComp - 2 * sdComp)),
      corridor_2s_high: round1(Math.min(99, muComp + 2 * sdComp)),
      tr_low: round1(Math.max(2, muTr - sdTr)),
      tr_high: round1(Math.min(99, muTr + sdTr)),
      tr_2s_low: round1(Math.max(2, muTr - 2 * sdTr)),
      tr_2s_high: round1(Math.min(99, muTr + 2 * sdTr)),
      tm_low: round1(Math.max(2, muTm - sdTm)),
      tm_high: round1(Math.min(99, muTm + sdTm)),
      tm_2s_low: round1(Math.max(2, muTm - 2 * sdTm)),
      tm_2s_high: round1(Math.min(99, muTm + 2 * sdTm)),
      tf_low: round1(Math.max(2, muTf - sdTf)),
      tf_high: round1(Math.min(99, muTf + sdTf)),
      tf_2s_low: round1(Math.max(2, muTf - 2 * sdTf)),
      tf_2s_high: round1(Math.min(99, muTf + 2 * sdTf)),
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

      const tr = clamp(22 + Math.min(34, bSpeed * 0.85) + Math.min(26, vertVel * 2.4) + flipImpulse, 8, 96);
      const tm = clamp(26 + Math.min(36, meanSpeed * 2.5) + highFrac * 24 + Math.min(18, bSpeed * 0.45), 8, 96);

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
      const tf = clamp(24 + nearestOpp * 11.5 + closeAll * 4.5 + hullTight, 8, 96);

      const bIdx = classifyBand(bxF, byF, pitchL, pitchW, secSinceFlip, flippedToA);
      buckets[bIdx].push({ tr, tm, tf });

      const ib = idealBands[bIdx];
      const compObs = gaussianComposite(tr, tm, tf, ib.target_traffic, ib.sigma_traffic);
      const zT = (compObs - ib.target_composite) / Math.max(1, ib.sigma_composite);

      rawTimeline.push({
        timestamp_sec: round2(tSec),
        phase_band: ib.label,
        transitionality: round1(tr),
        tempo: round1(tm),
        traffic: round1(tf),
        composite: round1(compObs),
        target_composite: ib.target_composite,
        corridor_low: ib.corridor_low,
        corridor_high: ib.corridor_high,
        corridor_2s_low: ib.corridor_2s_low,
        corridor_2s_high: ib.corridor_2s_high,
        z_score: round2(zT),
      });
    }

    const step = Math.max(1, Math.floor(rawTimeline.length / 40));
    for (let i = 0; i < rawTimeline.length; i += step) {
      const chunk = rawTimeline.slice(i, i + step);
      if (chunk.length === 0) continue;
      const mid = chunk[Math.floor(chunk.length / 2)];
      const avg1 = (fn: (pt: HarmanTimelinePoint) => number) =>
        round1(chunk.reduce((acc, pt) => acc + fn(pt), 0) / chunk.length);
      const avg2 = (fn: (pt: HarmanTimelinePoint) => number) =>
        round2(chunk.reduce((acc, pt) => acc + fn(pt), 0) / chunk.length);
      timeline.push({
        timestamp_sec: mid.timestamp_sec,
        phase_band: mid.phase_band,
        transitionality: avg1((p) => p.transitionality),
        tempo: avg1((p) => p.tempo),
        traffic: avg1((p) => p.traffic),
        composite: avg1((p) => p.composite),
        target_composite: avg1((p) => p.target_composite),
        corridor_low: avg1((p) => p.corridor_low),
        corridor_high: avg1((p) => p.corridor_high),
        corridor_2s_low: avg1((p) => p.corridor_2s_low),
        corridor_2s_high: avg1((p) => p.corridor_2s_high),
        z_score: avg2((p) => p.z_score),
      });
    }

    const gTr = rawTimeline.reduce((a, p) => a + p.transitionality, 0) / Math.max(1, rawTimeline.length);
    const gTm = rawTimeline.reduce((a, p) => a + p.tempo, 0) / Math.max(1, rawTimeline.length);
    const gTf = rawTimeline.reduce((a, p) => a + p.traffic, 0) / Math.max(1, rawTimeline.length);

    observed = idealBands.map((b, idx) => {
      const pts = buckets[idx];
      if (pts.length >= 4) {
        return {
          transitionality: round1(clamp(pts.reduce((a, p) => a + p.tr, 0) / pts.length, 8, 96)),
          tempo: round1(clamp(pts.reduce((a, p) => a + p.tm, 0) / pts.length, 8, 96)),
          traffic: round1(clamp(pts.reduce((a, p) => a + p.tf, 0) / pts.length, 8, 96)),
          sample_count: pts.length,
        };
      }
      const wPrior = 4 / (pts.length + 4);
      return {
        transitionality: round1(clamp(wPrior * b.target_transitionality + (1 - wPrior) * gTr, 8, 96)),
        tempo: round1(clamp(wPrior * b.target_tempo + (1 - wPrior) * gTm, 8, 96)),
        traffic: round1(clamp(wPrior * b.target_traffic + (1 - wPrior) * gTf, 8, 96)),
        sample_count: pts.length,
      };
    });
  } else {
    const key = `${teamA.id}:${teamB.id}:${comp.id}`;
    const baseTrZ = [-0.55, -0.3, 0.55, 0.72, 1.15, 0.88];
    const baseTmZ = [-1.25, -0.82, -1.55, -0.62, 0.55, -0.45];
    const baseTfZ = [0.4, 0.95, 2.15, 1.35, -0.48, 0.72];

    observed = idealBands.map((b, i) => {
      const trMod = params.directness_delta * 18 + params.intensity_delta * 10 + params.block_shift_m * 1.1;
      const tmMod =
        params.intensity_delta * 14 + params.directness_delta * 6 - Math.max(0, -params.block_shift_m) * 1.2;
      const tfMod = -params.block_shift_m * 2.1 - params.directness_delta * 9 + params.intensity_delta * 4;
      return {
        transitionality: round1(
          clamp(b.target_transitionality + (baseTrZ[i] + seededOffset(key, i, 0.25)) * b.sigma_transitionality + trMod, 8, 96)
        ),
        tempo: round1(
          clamp(b.target_tempo + (baseTmZ[i] + seededOffset(key, i + 10, 0.22)) * b.sigma_tempo + tmMod, 8, 96)
        ),
        traffic: round1(
          clamp(b.target_traffic + (baseTfZ[i] + seededOffset(key, i + 20, 0.24)) * b.sigma_traffic + tfMod, 8, 96)
        ),
        sample_count: 30,
      };
    });
  }

  const zonePull = [0.25, 0.48, 0.76, 0.6, 0.35, 0.25];
  const tunedObs = params.include_counterfactual
    ? observed.map((o, i) => {
        const ib = idealBands[i];
        const k = zonePull[i];
        return {
          transitionality: round1(clamp(o.transitionality + (ib.target_transitionality - o.transitionality) * k * 0.68, 8, 96)),
          tempo: round1(clamp(o.tempo + (ib.target_tempo - o.tempo) * k * 0.85 + (i === 2 || i === 3 ? 2.5 : 0.6), 8, 96)),
          traffic: round1(clamp(o.traffic + (ib.target_traffic - o.traffic) * k * 0.88, 8, 96)),
        };
      })
    : null;

  const obsTr = observed.map((o) => o.transitionality);
  const obsTm = observed.map((o) => o.tempo);
  const obsTf = observed.map((o) => o.traffic);
  const obsComp = observed.map((o, i) =>
    round1(gaussianComposite(o.transitionality, o.tempo, o.traffic, idealBands[i].target_traffic, idealBands[i].sigma_traffic))
  );

  const muTr = idealBands.map((b) => b.target_transitionality);
  const muTm = idealBands.map((b) => b.target_tempo);
  const muTf = idealBands.map((b) => b.target_traffic);
  const muComp = idealBands.map((b) => b.target_composite);

  const sdTr = idealBands.map((b) => b.sigma_transitionality);
  const sdTm = idealBands.map((b) => b.sigma_tempo);
  const sdTf = idealBands.map((b) => b.sigma_traffic);
  const sdComp = idealBands.map((b) => b.sigma_composite);

  const adTr = gaussianChannelStats(obsTr, muTr, sdTr);
  const adTm = gaussianChannelStats(obsTm, muTm, sdTm);
  const adTf = gaussianChannelStats(obsTf, muTf, sdTf);
  const adComp = gaussianChannelStats(obsComp, muComp, sdComp);

  const harmonicScore = round1(0.34 * adComp.score + 0.22 * adTr.score + 0.22 * adTm.score + 0.22 * adTf.score);
  const tier =
    harmonicScore >= 82
      ? "Reference Grade (±1σ)"
      : harmonicScore >= 70
      ? "Harmonic Core"
      : harmonicScore >= 52
      ? "1–2σ Colored Drift"
      : ">2σ Tail Distortion";

  let cfScore: number | null = null;
  let cfMeanZ: number | null = null;
  let tunedComp: (number | null)[] = [null, null, null, null, null, null];
  if (tunedObs) {
    const tTr = tunedObs.map((o) => o.transitionality);
    const tTm = tunedObs.map((o) => o.tempo);
    const tTf = tunedObs.map((o) => o.traffic);
    const tCo = tunedObs.map((o, i) =>
      round1(gaussianComposite(o.transitionality, o.tempo, o.traffic, idealBands[i].target_traffic, idealBands[i].sigma_traffic))
    );
    tunedComp = tCo;
    const cTr = gaussianChannelStats(tTr, muTr, sdTr);
    const cTm = gaussianChannelStats(tTm, muTm, sdTm);
    const cTf = gaussianChannelStats(tTf, muTf, sdTf);
    const cCo = gaussianChannelStats(tCo, muComp, sdComp);
    cfScore = round1(0.34 * cCo.score + 0.22 * cTr.score + 0.22 * cTm.score + 0.22 * cTf.score);
    cfMeanZ = cCo.mean_z;
  }

  const bands: HarmanBandPoint[] = idealBands.map((b, i) => {
    const dTr = round1(obsTr[i] - muTr[i]);
    const dTm = round1(obsTm[i] - muTm[i]);
    const dTf = round1(obsTf[i] - muTf[i]);
    const dCo = round1(obsComp[i] - muComp[i]);

    const zTr = round2(dTr / Math.max(1, sdTr[i]));
    const zTm = round2(dTm / Math.max(1, sdTm[i]));
    const zTf = round2(dTf / Math.max(1, sdTf[i]));
    const zCo = round2(dCo / Math.max(1, sdComp[i]));

    const diag = diagnoseBandGaussian(b.label, zTr, zTm, zTf, zCo);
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
      z_transitionality: zTr,
      z_tempo: zTm,
      z_traffic: zTf,
      z_composite: zCo,
      percentile_composite: round1(normalCdf(zCo) * 100),
      percentile_transitionality: round1(normalCdf(zTr) * 100),
      percentile_tempo: round1(normalCdf(zTm) * 100),
      percentile_traffic: round1(normalCdf(zTf) * 100),
      p_value_composite: round4(twoTailedPValue(zCo)),
      sigma_regime: sigmaRegime(zCo),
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
    counterfactual_mean_z: cfMeanZ,
    signature: matchSignatureGaussian(adTr.mean_z, adTm.mean_z, adTf.mean_z, harmonicScore, adComp.reduced_chi_squared),
    channels: {
      composite: adComp,
      transitionality: adTr,
      tempo: adTm,
      traffic: adTf,
    },
    bell_curve: buildBellCurveSamples(),
    bands,
    timeline,
  };
}
