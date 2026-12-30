import {
  DynastyProfile,
  EvolutionCatalog,
  PlayerDnaProfile,
  WhatIfPreset,
  WhatIfReplay,
  WhatIfRolloutMetrics,
  WhatIfSimulationResult,
  WhatIfSwapInput,
} from "../api/client";
import { COL_EDGES_NORM, ROW_EDGES_NORM, classifyPitchZone } from "./busquetsZones";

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

export const DEFAULT_WHAT_IF_PRESETS: WhatIfPreset[] = [
  {
    id: "dybala_wc2026_spain",
    title: "Dybala in 2026 WC Final vs. Spain",
    subtitle:
      "Insert Paulo Dybala (DNA as of 2026-06-01) into Argentina's right half-space against Spain's Euro 2024 high press.",
    base_team_id: "argentina_2022",
    opponent_id: "spain_2024",
    swaps: [{ slot_role: "RW", player_dna_id: "dybala_2026" }],
    line_shift_m: 1.5,
    press_intensity: 1.05,
  },
  {
    id: "busquets_city_vs_klopp",
    title: "Prime Busquets (2012) in 2023 Man City vs. Klopp Liverpool",
    subtitle: "Anchor Man City's 3-2-4-1 box midfield with 2012 Busquets against Liverpool's 51.4m Gegenpress.",
    base_team_id: "mancity_2023",
    opponent_id: "liverpool_2020",
    swaps: [{ slot_role: "LDM", player_dna_id: "busquets_2012" }],
    line_shift_m: 0.0,
    press_intensity: 1.0,
  },
  {
    id: "mbappe_barca_vs_spain",
    title: "Mbappé (2026) in 2011 Pep Barça vs. 2024 Spain",
    subtitle: "Inject Mbappé's direct left-channel pace into Guardiola's 2011 positional machine against Spain's high line.",
    base_team_id: "barca_2011",
    opponent_id: "spain_2024",
    swaps: [{ slot_role: "LW", player_dna_id: "mbappe_2026" }],
    line_shift_m: 1.0,
    press_intensity: 1.1,
  },
  {
    id: "kdb_arg_vs_real",
    title: "De Bruyne (2023) + Messi in Argentina vs. 2017 Real Madrid",
    subtitle: "Pair De Bruyne's right half-space delivery with Messi's Z14 gravity against Zidane's diamond.",
    base_team_id: "argentina_2022",
    opponent_id: "real_2017",
    swaps: [{ slot_role: "RCM", player_dna_id: "kdb_2023" }],
    line_shift_m: 2.0,
    press_intensity: 1.05,
  },
];

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNorm(rng: () => number, mean: number, sd: number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * sd;
}

function hashSeed(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h) || 42;
}

function sampleXt(xM: number, yM: number): number {
  const nx = Math.max(0, Math.min(0.9999, xM / 105));
  const ny = Math.max(0, Math.min(0.9999, yM / 68));
  const col = Math.min(11, Math.max(0, Math.floor(nx * 12)));
  const row = Math.min(7, Math.max(0, Math.floor(ny * 8)));
  return XT_GRID[row][col];
}

function zoneCenterM(code: string): [number, number] {
  const zid = Math.max(1, Math.min(18, parseInt(code.replace("Z", ""), 10) || 11));
  const col = Math.floor((zid - 1) / 3);
  const row = (zid - 1) % 3;
  return [
    Number((0.5 * (COL_EDGES_NORM[col] + COL_EDGES_NORM[col + 1]) * 105).toFixed(1)),
    Number((0.5 * (ROW_EDGES_NORM[row] + ROW_EDGES_NORM[row + 1]) * 68).toFixed(1)),
  ];
}

function dnaCentroid(dna: PlayerDnaProfile): [number, number] {
  let wx = 0;
  let wy = 0;
  let wsum = 0;
  for (const [code, w] of Object.entries(dna.zone_occupancy)) {
    const [cx, cy] = zoneCenterM(code);
    wx += cx * w;
    wy += cy * w;
    wsum += w;
  }
  if (wsum <= 1e-6) return [72, 34];
  return [Number((wx / wsum).toFixed(1)), Number((wy / wsum).toFixed(1))];
}

function baselinePolicy(d: DynastyProfile): number[] {
  const dir = d.metrics.directness_index;
  const z14 = d.metrics.zone14_share_pct / 100;
  const hs = d.metrics.half_space_share_pct / 100;
  const lb = Math.max(0.16, Math.min(0.36, 0.2 + 0.18 * dir + 0.2 * z14));
  const wp = Math.max(0.16, Math.min(0.4, 0.36 - 0.18 * dir + 0.1 * z14));
  const ca = Math.max(0.12, Math.min(0.28, 0.16 + 0.18 * hs));
  const sw = Math.max(0.08, Math.min(0.2, 0.12 + 0.1 * dir));
  const sh = Math.max(0.05, 1 - (lb + wp + ca + sw));
  const tot = lb + wp + ca + sw + sh;
  return [lb / tot, wp / tot, ca / tot, sw / tot, sh / tot];
}

function simulateBatch(
  team: DynastyProfile,
  opp: DynastyProfile,
  swaps: { role: string; dna: PlayerDnaProfile }[],
  lineShiftM: number,
  pressIntensity: number,
  nRollouts: number,
  seed: number
): WhatIfRolloutMetrics {
  const rng = mulberry32(seed);
  const basePol = baselinePolicy(team);
  const effPol = [...basePol];
  const oppPress = Math.max(0.15, Math.min(0.95, (11.5 - opp.metrics.ppda) / 7.5));
  const oppLine = opp.metrics.def_line_height_m;
  const ownTempo = team.metrics.pass_tempo_per_min;

  let extraGravity = 0;
  let avgPressRes = 83;
  const centroids: [number, number][] = [];

  if (swaps.length > 0) {
    const blend = Math.min(0.55, 0.26 * swaps.length);
    const sumPol = [0, 0, 0, 0, 0];
    let gravSum = 0;
    let prSum = 0;
    for (const sw of swaps) {
      const ap = sw.dna.action_policy;
      sumPol[0] += ap.line_break_pass;
      sumPol[1] += ap.wall_pass;
      sumPol[2] += ap.progressive_carry;
      sumPol[3] += ap.wide_switch;
      sumPol[4] += ap.shot;
      gravSum += sw.dna.gravity_m;
      prSum += sw.dna.press_resistance;
      centroids.push(dnaCentroid(sw.dna));
    }
    for (let i = 0; i < 5; i++) {
      effPol[i] = (1 - blend) * basePol[i] + blend * (sumPol[i] / swaps.length);
    }
    extraGravity = Math.max(-0.5, gravSum / swaps.length - 2.3);
    avgPressRes = prSum / swaps.length;
  }

  const prFactor = (avgPressRes - 80) / 100;
  const highLineBonus = Math.max(0, (oppLine - 46) * 0.012) * (1 + effPol[2] * 1.5);
  const tacPush = Math.max(-6, Math.min(6, lineShiftM)) * 0.45;
  const tacPress = Math.max(0.7, Math.min(1.3, pressIntensity));

  let totalXt = 0;
  let z14Hits = 0;
  let hsHits = 0;
  let lineBreaks = 0;
  let shots = 0;
  let turnovers = 0;
  let totalActions = 0;

  for (let r = 0; r < nRollouts; r++) {
    let x = Math.max(18, Math.min(66, randNorm(rng, 44 + tacPush, 8.5)));
    let y = Math.max(6, Math.min(62, randNorm(rng, 34, 14)));
    let possXt = 0;
    let hitZ14 = false;
    let hitHs = false;

    for (let step = 0; step < 8; step++) {
      totalActions++;
      const zNow = classifyPitchZone(x, y, true, 105, 68);
      if (zNow.zoneId === 14) hitZ14 = true;
      if (zNow.lane.includes("Half-Space")) hitHs = true;

      const sp = [...effPol];
      if (x < 68) sp[4] *= 0.15;
      else if (x >= 82) sp[4] *= 2.4;
      const spSum = sp.reduce((a, b) => a + b, 0);
      let u = rng() * spSum;
      let act = 4;
      for (let i = 0; i < 5; i++) {
        u -= sp[i];
        if (u <= 0) {
          act = i;
          break;
        }
      }

      if (act === 4) {
        shots++;
        possXt += sampleXt(x, y) * (1.25 + extraGravity * 0.08);
        break;
      }

      let nx = x;
      let ny = y;
      if (centroids.length > 0 && (act === 0 || act === 1)) {
        const [tcx, tcy] = centroids[step % centroids.length];
        const pw = act === 1 ? 0.38 : 0.48;
        nx = x + pw * (tcx - x) + randNorm(rng, 4.5, 4.0);
        ny = y + pw * (tcy - y) + randNorm(rng, 0, 5.5);
      } else if (act === 0) {
        nx = x + randNorm(rng, 14.5 + extraGravity * 1.4, 4.5);
        ny = y + randNorm(rng, 0, 8.0);
      } else if (act === 1) {
        nx = x + randNorm(rng, 7.5, 3.0);
        ny = y + randNorm(rng, 0, 6.0);
      } else if (act === 2) {
        nx = x + randNorm(rng, 11.0 + (oppLine - 46) * 0.4, 4.2);
        ny = y + randNorm(rng, (34 - y) * 0.18, 5.0);
      } else {
        nx = x + randNorm(rng, 6.5, 4.0);
        ny = 68 - y + randNorm(rng, 0, 6.0);
      }

      nx = Math.max(8, Math.min(102, nx));
      ny = Math.max(3, Math.min(65, ny));

      const baseComp = act === 1 ? 0.84 : act === 3 ? 0.78 : act === 2 ? 0.75 : 0.69;
      const compProb = Math.max(
        0.35,
        Math.min(
          0.95,
          baseComp - oppPress * 0.14 + prFactor * 0.35 + extraGravity * 0.045 + highLineBonus + (ownTempo - 15) * 0.006
        )
      );

      if (rng() > compProb) {
        turnovers++;
        break;
      }

      possXt += Math.max(0, sampleXt(nx, ny) - sampleXt(x, y));
      if (act === 0 && nx - x >= 10) lineBreaks++;
      x = nx;
      y = ny;

      const zNew = classifyPitchZone(x, y, true, 105, 68);
      if (zNew.zoneId === 14) hitZ14 = true;
      if (zNew.lane.includes("Half-Space")) hitHs = true;
    }

    totalXt += possXt * (0.94 + 0.06 * tacPress);
    if (hitZ14) z14Hits++;
    if (hitHs) hsHits++;
  }

  const s10 = 10 / Math.max(1, nRollouts);
  return {
    xt_per_10_poss: Number((totalXt * s10).toFixed(3)),
    zone14_entry_pct: Number(((100 * z14Hits) / Math.max(1, nRollouts)).toFixed(1)),
    half_space_pct: Number(((100 * hsHits) / Math.max(1, nRollouts)).toFixed(1)),
    line_breaks_per_10: Number((lineBreaks * s10).toFixed(2)),
    shots_per_10: Number((shots * s10).toFixed(2)),
    press_retention_pct: Number((100 * (1 - turnovers / Math.max(1, totalActions))).toFixed(1)),
  };
}

function buildReplay(
  baseTeam: DynastyProfile,
  oppTeam: DynastyProfile,
  swaps: { role: string; dna: PlayerDnaProfile }[],
  lineShiftM: number
): WhatIfReplay {
  const basePlayers = baseTeam.phases.mid_block.map((p) => ({ ...p }));
  const oppPlayers = oppTeam.phases.high_press.map((p) => ({
    role: p.role,
    x_m: Number((105 - p.x_m).toFixed(1)),
    y_m: Number((68 - p.y_m).toFixed(1)),
  }));
  const cfPlayers: { role: string; x_m: number; y_m: number; swapped?: boolean }[] = basePlayers.map((p) => ({
    ...p,
  }));

  const swappedMarkers: WhatIfReplay["swapped_markers"] = [];
  const draggedDefenders: WhatIfReplay["dragged_defenders"] = [];

  for (const sw of swaps) {
    const [cx, cy] = dnaCentroid(sw.dna);
    let idx = cfPlayers.findIndex((p) => p.role === sw.role);
    if (idx < 0) idx = Math.min(cfPlayers.length - 1, 9);
    const origX = cfPlayers[idx].x_m;
    const origY = cfPlayers[idx].y_m;
    const newX = Number(Math.max(15, Math.min(96, 0.35 * origX + 0.65 * cx + lineShiftM * 0.6)).toFixed(1));
    const newY = Number(Math.max(6, Math.min(62, 0.35 * origY + 0.65 * cy)).toFixed(1));
    const last = sw.dna.name.split(" ").slice(-1)[0].slice(0, 8);
    cfPlayers[idx] = { role: last, x_m: newX, y_m: newY, swapped: true };
    swappedMarkers.push({
      slot_role: sw.role,
      player_name: sw.dna.name,
      as_of_date: sw.dna.as_of_date,
      orig_xy: [origX, origY],
      new_xy: [newX, newY],
      gravity_m: sw.dna.gravity_m,
      primary_zone: sw.dna.primary_zones[0] ?? "Z14",
    });

    const outfieldOpp = oppPlayers.slice(1);
    const nearest = outfieldOpp.reduce((best, o) =>
      Math.hypot(o.x_m - newX, o.y_m - newY) < Math.hypot(best.x_m - newX, best.y_m - newY) ? o : best
    );
    const dist = Math.max(1, Math.hypot(newX - nearest.x_m, newY - nearest.y_m));
    const pull = Math.min(3.4, Math.max(1.2, sw.dna.gravity_m * 0.65));
    draggedDefenders.push({
      role: nearest.role,
      from_xy: [nearest.x_m, nearest.y_m],
      to_xy: [
        Number(Math.max(8, Math.min(98, nearest.x_m + ((newX - nearest.x_m) / dist) * pull)).toFixed(1)),
        Number(Math.max(5, Math.min(63, nearest.y_m + ((newY - nearest.y_m) / dist) * pull)).toFixed(1)),
      ],
      pull_m: Number(pull.toFixed(1)),
    });
  }

  const dm = cfPlayers.find((p) => ["DM", "LDM", "LCM"].includes(p.role)) ?? cfPlayers[5];
  const st = cfPlayers[cfPlayers.length - 1];
  const bMid = basePlayers[Math.min(basePlayers.length - 1, 7)];
  const bWing = basePlayers[Math.min(basePlayers.length - 1, 10)];

  const basePath: [number, number][] = [
    [Number((dm.x_m - 4).toFixed(1)), dm.y_m],
    [bMid.x_m, bMid.y_m],
    [bWing.x_m, bWing.y_m],
    [Number(Math.min(96, bWing.x_m + 7).toFixed(1)), bWing.y_m],
  ];

  const cfPath: [number, number][] = swappedMarkers.length
    ? [
        [Number((dm.x_m - 4).toFixed(1)), dm.y_m],
        [Number((dm.x_m + 6).toFixed(1)), Number((dm.y_m + 3).toFixed(1))],
        swappedMarkers[0].new_xy,
        [
          Number(Math.min(98, Math.max(86, st.x_m + 4)).toFixed(1)),
          Number((st.y_m * 0.6 + 34 * 0.4).toFixed(1)),
        ],
      ]
    : basePath;

  return {
    team_players: cfPlayers,
    opponent_players: oppPlayers,
    swapped_markers: swappedMarkers,
    dragged_defenders: draggedDefenders,
    baseline_ball_path: basePath,
    counterfactual_ball_path: cfPath,
  };
}

export function runClientWhatIfSimulation(
  catalog: EvolutionCatalog,
  params: {
    base_team_id: string;
    opponent_id: string;
    swaps: WhatIfSwapInput[];
    line_shift_m: number;
    press_intensity: number;
    n_rollouts?: number;
  }
): WhatIfSimulationResult {
  const baseTeam = catalog.dynasties.find((d) => d.id === params.base_team_id) ?? catalog.dynasties[0];
  const oppTeam = catalog.dynasties.find((d) => d.id === params.opponent_id) ?? catalog.dynasties[5] ?? catalog.dynasties[1];
  const nRollouts = params.n_rollouts ?? 500;

  const resolved = params.swaps
    .map((sw) => {
      const dna = catalog.player_dna.find((p) => p.id === sw.player_dna_id);
      return dna ? { role: sw.slot_role, dna } : null;
    })
    .filter((x): x is { role: string; dna: PlayerDnaProfile } => x !== null)
    .slice(0, 3);

  const seed = hashSeed(`${baseTeam.id}|${oppTeam.id}|${resolved.map((s) => `${s.role}:${s.dna.id}`).join(",")}`);
  const baseline = simulateBatch(baseTeam, oppTeam, [], 0, 1, nRollouts, seed);
  const counterfactual = simulateBatch(
    baseTeam,
    oppTeam,
    resolved,
    params.line_shift_m,
    params.press_intensity,
    nRollouts,
    seed
  );

  const dXt = Number((counterfactual.xt_per_10_poss - baseline.xt_per_10_poss).toFixed(3));
  const dZ14 = Number((counterfactual.zone14_entry_pct - baseline.zone14_entry_pct).toFixed(1));
  const dHs = Number((counterfactual.half_space_pct - baseline.half_space_pct).toFixed(1));
  const dLb = Number((counterfactual.line_breaks_per_10 - baseline.line_breaks_per_10).toFixed(2));
  const dRet = Number((counterfactual.press_retention_pct - baseline.press_retention_pct).toFixed(1));
  const dEval = Number(Math.max(-2.5, Math.min(2.5, dXt * 2.8 + dLb * 0.25 + dRet * 0.04)).toFixed(2));
  const dWin = Number(Math.max(-18, Math.min(18, dEval * 5.8)).toFixed(1));

  const notes: string[] = [];
  if (resolved.length > 0) {
    notes.push(
      `Injected ${resolved.map((s) => `${s.dna.name} (${s.dna.as_of_date})`).join(", ")} into ${baseTeam.short_name} vs. ${oppTeam.short_name}'s ${oppTeam.metrics.ppda} PPDA press.`
    );
  }
  if (Math.abs(dXt) >= 0.02) {
    notes.push(`Expected Threat shifted by ${dXt >= 0 ? "+" : ""}${dXt.toFixed(3)} xT per 10 possessions (${dEval >= 0 ? "+" : ""}${dEval.toFixed(2)} Eval Bar delta).`);
  }
  if (Math.abs(dZ14) >= 1.0 || Math.abs(dHs) >= 1.0) {
    notes.push(`Spatial shift: ${dZ14 >= 0 ? "+" : ""}${dZ14.toFixed(1)}% Zone 14 pocket entries, ${dHs >= 0 ? "+" : ""}${dHs.toFixed(1)}% Half-Space penetration.`);
  }
  if (Math.abs(dRet) >= 0.5) {
    notes.push(`Press resistance shifted ball retention by ${dRet >= 0 ? "+" : ""}${dRet.toFixed(1)}% (${dLb >= 0 ? "+" : ""}${dLb.toFixed(2)} line-breaking passes / 10 poss).`);
  }

  return {
    base_team: { id: baseTeam.id, name: baseTeam.name, short_name: baseTeam.short_name },
    opponent: { id: oppTeam.id, name: oppTeam.name, short_name: oppTeam.short_name },
    n_rollouts: nRollouts,
    swaps: resolved.map((s) => ({
      slot_role: s.role,
      player_dna_id: s.dna.id,
      player_name: s.dna.name,
      as_of_date: s.dna.as_of_date,
    })),
    baseline,
    counterfactual,
    deltas: {
      xt_per_10_poss: dXt,
      zone14_entry_pct: dZ14,
      half_space_pct: dHs,
      line_breaks_per_10: dLb,
      press_retention_pct: dRet,
      eval_delta: dEval,
      win_prob_delta_pct: dWin,
    },
    tactical_report: notes,
    replay: buildReplay(baseTeam, oppTeam, resolved, params.line_shift_m),
  };
}
