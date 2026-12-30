import React, { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Pause, Play } from "lucide-react";
import {
  DynastyMetrics,
  DynastyPhasePlayer,
  DynastyProfile,
  EvolutionCatalog,
  JobStatusResponse,
  PlayerDnaProfile,
  TelemetryExport,
  fetchDemoTelemetry,
  fetchEvolutionCatalog,
  fetchTelemetry,
} from "../api/client";
import { COL_EDGES_NORM, ROW_EDGES_NORM, classifyPitchZone, inferTeamAAttacksRight } from "../utils/busquetsZones";

interface EvolutionExplorerProps {
  backendOnline: boolean;
  dashboardMode: "demo" | "live";
  activeJob?: JobStatusResponse | null;
}

type PhaseKey = "build_up" | "mid_block" | "high_press" | "final_third";
type TrendMetricKey = "def_line_height_m" | "compactness_m2" | "half_space_pct" | "ppda";

const TEAM_A_COLOR = "#38BDF8";
const TEAM_B_COLOR = "#F97316";
const EMERALD = "#22C55E";

const PHASE_LIST: { id: PhaseKey; label: string }[] = [
  { id: "build_up", label: "Build-Up" },
  { id: "mid_block", label: "Mid-Block" },
  { id: "high_press", label: "High Press" },
  { id: "final_third", label: "Final Third" },
];

const TREND_OPTIONS: { key: TrendMetricKey; label: string; unit: string; color: string; desc: string }[] = [
  {
    key: "def_line_height_m",
    label: "Defensive Line Height",
    unit: "m",
    color: TEAM_A_COLOR,
    desc: "Elite defensive lines pushed +10.4m higher from 2010 to 2024 to compress midfield space",
  },
  {
    key: "compactness_m2",
    label: "Compactness Hull Area",
    unit: " m²",
    color: EMERALD,
    desc: "Outfield team convex hull tightened by ~28% (1,580 m² → 1,135 m²) to choke central lanes",
  },
  {
    key: "half_space_pct",
    label: "Half-Space Penetration",
    unit: "%",
    color: TEAM_B_COLOR,
    desc: "Modern positional play shifted creation from pure touchline crosses into Left/Right Half-Spaces",
  },
  {
    key: "ppda",
    label: "Pressing Intensity (PPDA)",
    unit: "",
    color: "#E5E7EB",
    desc: "Passes allowed per defensive action dropped from 11.4 → 6.4 (lower = fiercer high press)",
  },
];

function convexHull(pts: [number, number][]): [number, number][] | null {
  if (pts.length < 3) return null;
  const sorted = [...pts].sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const cross = (o: [number, number], a: [number, number], b: [number, number]) =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: [number, number][] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: [number, number][] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

function buildClipDynasty(telemetry: TelemetryExport, teamKey: "team_a" | "team_b"): DynastyProfile {
  const tCode = teamKey === "team_a" ? "A" : "B";
  const tInfo = telemetry.teams[teamKey];
  const pLen = telemetry.metadata.pitch_length_m || 105;
  const pWid = telemetry.metadata.pitch_width_m || 68;
  const durMin = Math.max(0.2, (telemetry.metadata.duration_sec || 30) / 60);
  const attRightA = inferTeamAAttacksRight(telemetry);
  const attRight = tCode === "A" ? attRightA : !attRightA;

  const avgByTrack = new Map<number, { sx: number; sy: number; n: number }>();
  const zoneCounts = new Map<string, number>();
  let z14 = 0;
  let hs = 0;
  let tot = 0;

  for (const fr of telemetry.frames) {
    for (const p of fr.players) {
      const isA = p.team?.toLowerCase() === "a" || p.team?.toLowerCase() === "team_a";
      if ((tCode === "A" && !isA) || (tCode === "B" && isA)) continue;
      const cur = avgByTrack.get(p.track_id) ?? { sx: 0, sy: 0, n: 0 };
      cur.sx += p.x_m;
      cur.sy += p.y_m;
      cur.n += 1;
      avgByTrack.set(p.track_id, cur);

      const z = classifyPitchZone(p.x_m, p.y_m, attRight, pLen, pWid);
      zoneCounts.set(z.code, (zoneCounts.get(z.code) ?? 0) + 1);
      tot++;
      if (z.zoneId === 14) z14++;
      if (z.lane.includes("Half-Space")) hs++;
    }
  }

  const topPlayers: DynastyPhasePlayer[] = Array.from(avgByTrack.entries())
    .sort((a, b) => b[1].n - a[1].n)
    .slice(0, 11)
    .map(([tid, acc]) => {
      const rawX = (acc.sx / acc.n) * (105 / pLen);
      const rawY = (acc.sy / acc.n) * (68 / pWid);
      return {
        role: `#${tid}`,
        x_m: Number((attRight ? rawX : 105 - rawX).toFixed(1)),
        y_m: Number((attRight ? rawY : 68 - rawY).toFixed(1)),
      };
    });

  const shift = (dx: number, sq: number): DynastyPhasePlayer[] => {
    const cx = topPlayers.length
      ? topPlayers.reduce((s, p) => s + p.x_m, 0) / topPlayers.length
      : 52.5;
    return topPlayers.map((p) => ({
      role: p.role,
      x_m: Number(Math.max(4, Math.min(101, cx + (p.x_m - cx) * sq + dx)).toFixed(1)),
      y_m: p.y_m,
    }));
  };

  const maxZ = Math.max(1, ...Array.from(zoneCounts.values()));
  const zoneWeights: Record<string, number> = {};
  Array.from(zoneCounts.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 6)
    .forEach(([k, v]) => {
      zoneWeights[k] = Number((v / maxZ).toFixed(2));
    });

  const passes = telemetry.pass_network?.[teamKey]?.total_passes ?? 0;
  const defLine = tInfo.avg_def_line_height_m ?? 46.5;
  const comp = tInfo.avg_compactness_m2 ?? 1380;

  return {
    id: `live_${teamKey}`,
    name: `Current Clip — Team ${tCode}`,
    short_name: `Live Clip ${tCode}`,
    era: "Live Clip",
    year: 2026,
    manager: "PitchRadar CV Pipeline",
    archetype: `Extracted Broadcast Shape (${tInfo.formation_hint ?? "Adaptive"})`,
    formation: tInfo.formation_hint ?? "Adaptive",
    source: "Live PitchRadar Pro CV telemetry",
    accent_hex: tCode === "A" ? TEAM_A_COLOR : TEAM_B_COLOR,
    metrics: {
      def_line_height_m: Number(defLine.toFixed(1)),
      compactness_m2: Number(comp.toFixed(0)),
      zone14_share_pct: Number(((100 * z14) / Math.max(1, tot)).toFixed(1)),
      half_space_share_pct: Number(((100 * hs) / Math.max(1, tot)).toFixed(1)),
      pass_tempo_per_min: Number((passes / durMin).toFixed(1)),
      ppda: 8.2,
      possession_pct: Number(tInfo.possession_pct.toFixed(1)),
      directness_index: 0.48,
    },
    zone_weights: zoneWeights,
    phases: {
      build_up: shift(-10, 1.05),
      mid_block: topPlayers,
      high_press: shift(8, 0.9),
      final_third: shift(12, 0.85),
    },
    signature_traits: [
      `Computed live from ${telemetry.frames.length} tracked broadcast frames`,
      `Possession ${tInfo.possession_pct.toFixed(1)}% · Compactness ${comp.toFixed(0)} m²`,
    ],
  };
}

function normalizeAxis(m: DynastyMetrics) {
  return [
    { axis: "High Line", val: Math.max(0, Math.min(100, ((m.def_line_height_m - 35) / 22) * 100)) },
    { axis: "Compactness", val: Math.max(0, Math.min(100, (1 - (m.compactness_m2 - 950) / 800) * 100)) },
    { axis: "Zone 14", val: Math.max(0, Math.min(100, (m.zone14_share_pct / 28) * 100)) },
    { axis: "Half-Spaces", val: Math.max(0, Math.min(100, (m.half_space_share_pct / 40) * 100)) },
    { axis: "Pass Tempo", val: Math.max(0, Math.min(100, (m.pass_tempo_per_min / 20) * 100)) },
    { axis: "Pressing", val: Math.max(0, Math.min(100, (1 - (m.ppda - 4.5) / 10) * 100)) },
  ];
}

function computeSimilarity(a: DynastyMetrics, b: DynastyMetrics): number {
  const va = normalizeAxis(a).map((x) => x.val / 100);
  const vb = normalizeAxis(b).map((x) => x.val / 100);
  let sumSq = 0;
  for (let i = 0; i < va.length; i++) sumSq += (va[i] - vb[i]) ** 2;
  return Number(Math.max(15, Math.min(99.5, 100 * Math.exp(-1.1 * Math.sqrt(sumSq)))).toFixed(1));
}

export const EvolutionExplorer: React.FC<EvolutionExplorerProps> = ({
  backendOnline,
  dashboardMode,
  activeJob,
}) => {
  const [catalog, setCatalog] = useState<EvolutionCatalog | null>(null);
  const [clipTelemetry, setClipTelemetry] = useState<TelemetryExport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [dynastyAId, setDynastyAId] = useState<string>("barca_2011");
  const [dynastyBId, setDynastyBId] = useState<string>("spain_2024");
  const [phase, setPhase] = useState<PhaseKey>("mid_block");
  const [isCycling, setIsCycling] = useState<boolean>(false);
  const [trendKey, setTrendKey] = useState<TrendMetricKey>("def_line_height_m");
  const [playerAId, setPlayerAId] = useState<string>("dybala_2026");
  const [playerBId, setPlayerBId] = useState<string>("pedri_2024");

  useEffect(() => {
    let alive = true;
    setLoading(true);
    Promise.all([
      fetchEvolutionCatalog(backendOnline),
      dashboardMode === "live" && activeJob
        ? fetchTelemetry(activeJob.job_id).catch(() => null)
        : fetchDemoTelemetry().catch(() => null),
    ])
      .then(([cat, tel]) => {
        if (!alive) return;
        setCatalog(cat);
        setClipTelemetry(tel);
      })
      .catch((err) => {
        if (alive) setError(err instanceof Error ? err.message : "Failed to load evolution catalog.");
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [backendOnline, dashboardMode, activeJob]);

  useEffect(() => {
    if (!isCycling) return;
    const order: PhaseKey[] = ["build_up", "mid_block", "high_press", "final_third"];
    const timer = window.setInterval(() => {
      setPhase((prev) => order[(order.indexOf(prev) + 1) % order.length]);
    }, 1800);
    return () => window.clearInterval(timer);
  }, [isCycling]);

  const allDynasties: DynastyProfile[] = useMemo(() => {
    if (!catalog) return [];
    const list = [...catalog.dynasties];
    if (clipTelemetry && clipTelemetry.frames.length > 0) {
      list.push(buildClipDynasty(clipTelemetry, "team_a"));
      list.push(buildClipDynasty(clipTelemetry, "team_b"));
    }
    return list;
  }, [catalog, clipTelemetry]);

  const dynastyA = useMemo(
    () => allDynasties.find((d) => d.id === dynastyAId) ?? allDynasties[0] ?? null,
    [allDynasties, dynastyAId]
  );
  const dynastyB = useMemo(
    () => allDynasties.find((d) => d.id === dynastyBId) ?? allDynasties[5] ?? allDynasties[1] ?? null,
    [allDynasties, dynastyBId]
  );

  const playerA: PlayerDnaProfile | null = useMemo(
    () => catalog?.player_dna.find((p) => p.id === playerAId) ?? catalog?.player_dna[0] ?? null,
    [catalog, playerAId]
  );
  const playerB: PlayerDnaProfile | null = useMemo(
    () => catalog?.player_dna.find((p) => p.id === playerBId) ?? catalog?.player_dna[1] ?? null,
    [catalog, playerBId]
  );

  const radarData = useMemo(() => {
    if (!dynastyA || !dynastyB) return [];
    const aAxes = normalizeAxis(dynastyA.metrics);
    const bAxes = normalizeAxis(dynastyB.metrics);
    return aAxes.map((item, idx) => ({
      axis: item.axis,
      A: Number(item.val.toFixed(1)),
      B: Number(bAxes[idx].val.toFixed(1)),
    }));
  }, [dynastyA, dynastyB]);

  const similarityPct = useMemo(
    () => (dynastyA && dynastyB ? computeSimilarity(dynastyA.metrics, dynastyB.metrics) : 0),
    [dynastyA, dynastyB]
  );

  const activeTrend = TREND_OPTIONS.find((t) => t.key === trendKey) ?? TREND_OPTIONS[0];

  if (loading) {
    return (
      <div className="rounded-lg border border-[#23262B] bg-[#141619] p-12 text-center font-mono text-xs text-[#6B7280]">
        Loading Dynasty Evolution &amp; Player DNA catalog...
      </div>
    );
  }

  if (error || !catalog || !dynastyA || !dynastyB) {
    return (
      <div className="rounded-lg border border-[#23262B] bg-[#141619] p-8 text-center text-xs text-red-300">
        {error ?? "Evolution catalog unavailable."}
      </div>
    );
  }

  const ptsA = dynastyA.phases[phase] ?? dynastyA.phases.mid_block;
  const ptsB = dynastyB.phases[phase] ?? dynastyB.phases.mid_block;
  const hullA = convexHull(ptsA.slice(1).map((p) => [p.x_m, p.y_m]));
  const hullB = convexHull(ptsB.slice(1).map((p) => [p.x_m, p.y_m]));

  const deltaLine = dynastyB.metrics.def_line_height_m - dynastyA.metrics.def_line_height_m;
  const deltaComp = dynastyB.metrics.compactness_m2 - dynastyA.metrics.compactness_m2;
  const deltaHs = dynastyB.metrics.half_space_share_pct - dynastyA.metrics.half_space_share_pct;
  const deltaPpda = dynastyB.metrics.ppda - dynastyA.metrics.ppda;

  const actionKeys: { key: keyof PlayerDnaProfile["action_policy"]; label: string }[] = [
    { key: "line_break_pass", label: "Line-Break Pass" },
    { key: "wall_pass", label: "1-Touch Wall Pass" },
    { key: "progressive_carry", label: "Progressive Carry" },
    { key: "wide_switch", label: "Wide Switch" },
    { key: "shot", label: "Shot" },
  ];

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#23262B] pb-5">
        <div>
          <div className="font-mono text-[11px] uppercase tracking-wider text-[#6B7280]">
            v3.5 · Tactical Evolution &amp; Player DNA Studio
          </div>
          <h1 className="mt-1 text-xl font-semibold tracking-tight text-[#F3F4F6] sm:text-2xl">
            Dynasty Ghost Comparator &amp; Time-Stamped Player DNA
          </h1>
          <p className="mt-1 text-xs text-[#9CA3AF]">
            Compare how iconic teams compressed space from 2010 → 2024, overlay your own live clip against dynasties, and inspect Player DNA policies ready for counterfactual simulation.
          </p>
        </div>
        <span className="rounded border border-[#23262B] bg-[#141619] px-2.5 py-1 font-mono text-[11px] text-[#9CA3AF]">
          Unified 105×68m Schema · StatsBomb + PitchRadar CV
        </span>
      </div>

      {/* Section 1: Animated Dynasty Ghost Overlay Pitch + Tactical Fingerprint Radar */}
      <section className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <label className="flex items-center gap-2 font-mono text-xs">
              <span className="h-2.5 w-2.5 rounded-full bg-[#38BDF8]" />
              <select
                value={dynastyA.id}
                onChange={(e) => setDynastyAId(e.target.value)}
                className="rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1.5 text-xs text-[#F3F4F6] focus:border-[#38BDF8] focus:outline-none"
              >
                {allDynasties.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.short_name} ({d.formation})
                  </option>
                ))}
              </select>
            </label>
            <span className="font-mono text-xs text-[#6B7280]">vs</span>
            <label className="flex items-center gap-2 font-mono text-xs">
              <span className="h-2.5 w-2.5 rounded-full bg-[#F97316]" />
              <select
                value={dynastyB.id}
                onChange={(e) => setDynastyBId(e.target.value)}
                className="rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1.5 text-xs text-[#F3F4F6] focus:border-[#F97316] focus:outline-none"
              >
                {allDynasties.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.short_name} ({d.formation})
                  </option>
                ))}
              </select>
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-md border border-[#23262B] bg-[#0D0E10] p-0.5 font-mono text-[11px]">
              {PHASE_LIST.map((ph) => (
                <button
                  key={ph.id}
                  type="button"
                  onClick={() => {
                    setIsCycling(false);
                    setPhase(ph.id);
                  }}
                  className={`rounded px-2.5 py-1 transition ${
                    phase === ph.id
                      ? "bg-[#23262B] text-[#F3F4F6]"
                      : "text-[#6B7280] hover:text-[#9CA3AF]"
                  }`}
                >
                  {ph.label}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => setIsCycling((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1 font-mono text-[11px] text-[#F3F4F6] transition hover:border-[#353A42]"
            >
              {isCycling ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
              {isCycling ? "Pause" : "Morph Phases"}
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Ghost Overlay 2D Pitch */}
          <div className="lg:col-span-7">
            <div className="relative overflow-hidden rounded-md border border-[#23262B] bg-[#101713]">
              <div className="relative w-full" style={{ aspectRatio: "105 / 68" }}>
                <svg viewBox="0 0 105 68" className="absolute inset-0 h-full w-full">
                  {Array.from({ length: 12 }).map((_, i) => (
                    <rect
                      key={i}
                      x={i * (105 / 12)}
                      y={0}
                      width={105 / 12 + 0.05}
                      height={68}
                      fill={i % 2 === 0 ? "#111A14" : "#141F18"}
                    />
                  ))}
                  <g stroke="rgba(229,231,235,0.34)" strokeWidth={0.32} fill="none">
                    <rect x={0.4} y={0.4} width={104.2} height={67.2} />
                    <line x1={52.5} y1={0.4} x2={52.5} y2={67.6} />
                    <circle cx={52.5} cy={34} r={9.15} />
                    <rect x={0.4} y={13.84} width={16.5} height={40.32} />
                    <rect x={88.1} y={13.84} width={16.5} height={40.32} />
                  </g>

                  {/* Defensive Line Markers */}
                  <line
                    x1={dynastyA.metrics.def_line_height_m}
                    y1={0}
                    x2={dynastyA.metrics.def_line_height_m}
                    y2={68}
                    stroke={TEAM_A_COLOR}
                    strokeOpacity={0.55}
                    strokeWidth={0.35}
                    strokeDasharray="1.5 1.3"
                  />
                  <line
                    x1={dynastyB.metrics.def_line_height_m}
                    y1={0}
                    x2={dynastyB.metrics.def_line_height_m}
                    y2={68}
                    stroke={TEAM_B_COLOR}
                    strokeOpacity={0.55}
                    strokeWidth={0.35}
                    strokeDasharray="1.5 1.3"
                  />

                  {/* Compactness Hulls */}
                  {hullA && (
                    <polygon
                      points={hullA.map(([x, y]) => `${x},${y}`).join(" ")}
                      fill="rgba(56,189,248,0.12)"
                      stroke={TEAM_A_COLOR}
                      strokeOpacity={0.7}
                      strokeWidth={0.4}
                    />
                  )}
                  {hullB && (
                    <polygon
                      points={hullB.map(([x, y]) => `${x},${y}`).join(" ")}
                      fill="rgba(249,115,22,0.12)"
                      stroke={TEAM_B_COLOR}
                      strokeOpacity={0.7}
                      strokeWidth={0.4}
                    />
                  )}

                  {/* Ghost Team A Nodes */}
                  {ptsA.map((p, idx) => (
                    <g
                      key={`ga-${idx}`}
                      style={{ transform: `translate(${p.x_m}px, ${p.y_m}px)`, transition: "transform 450ms ease" }}
                    >
                      <circle cx={0} cy={0} r={1.85} fill={TEAM_A_COLOR} stroke="#0D0E10" strokeWidth={0.32} />
                      <text
                        x={0}
                        y={0}
                        textAnchor="middle"
                        dominantBaseline="central"
                        fill="#0D0E10"
                        fontSize={1.25}
                        fontWeight="800"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {p.role.slice(0, 3)}
                      </text>
                    </g>
                  ))}

                  {/* Ghost Team B Nodes */}
                  {ptsB.map((p, idx) => (
                    <g
                      key={`gb-${idx}`}
                      style={{ transform: `translate(${p.x_m}px, ${p.y_m}px)`, transition: "transform 450ms ease" }}
                    >
                      <circle
                        cx={0}
                        cy={0}
                        r={1.85}
                        fill="#0D0E10"
                        stroke={TEAM_B_COLOR}
                        strokeWidth={0.55}
                      />
                      <text
                        x={0}
                        y={0}
                        textAnchor="middle"
                        dominantBaseline="central"
                        fill={TEAM_B_COLOR}
                        fontSize={1.25}
                        fontWeight="800"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {p.role.slice(0, 3)}
                      </text>
                    </g>
                  ))}

                  <text x={3} y={4} fill="rgba(229,231,235,0.45)" fontSize={1.9} fontFamily="JetBrains Mono, monospace">
                    ATTACKING DIRECTION → ({phase.replace("_", " ").toUpperCase()})
                  </text>
                </svg>
              </div>
            </div>

            {/* Compact Delta Strip */}
            <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums sm:grid-cols-4">
              {[
                {
                  lbl: "Def Line",
                  a: `${dynastyA.metrics.def_line_height_m.toFixed(1)}m`,
                  b: `${dynastyB.metrics.def_line_height_m.toFixed(1)}m`,
                  delta: `${deltaLine >= 0 ? "+" : ""}${deltaLine.toFixed(1)}m`,
                },
                {
                  lbl: "Compactness",
                  a: `${dynastyA.metrics.compactness_m2.toFixed(0)}m²`,
                  b: `${dynastyB.metrics.compactness_m2.toFixed(0)}m²`,
                  delta: `${deltaComp >= 0 ? "+" : ""}${deltaComp.toFixed(0)}m²`,
                },
                {
                  lbl: "Half-Space",
                  a: `${dynastyA.metrics.half_space_share_pct.toFixed(1)}%`,
                  b: `${dynastyB.metrics.half_space_share_pct.toFixed(1)}%`,
                  delta: `${deltaHs >= 0 ? "+" : ""}${deltaHs.toFixed(1)}%`,
                },
                {
                  lbl: "PPDA Press",
                  a: dynastyA.metrics.ppda.toFixed(1),
                  b: dynastyB.metrics.ppda.toFixed(1),
                  delta: `${deltaPpda >= 0 ? "+" : ""}${deltaPpda.toFixed(1)}`,
                },
              ].map((m) => (
                <div key={m.lbl} className="rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-2">
                  <div className="text-[10px] uppercase text-[#6B7280]">{m.lbl}</div>
                  <div className="mt-1 flex items-center justify-between text-xs">
                    <span className="text-[#38BDF8]">{m.a}</span>
                    <span className="text-[#F97316]">{m.b}</span>
                  </div>
                  <div className="mt-0.5 text-[10px] text-[#9CA3AF]">Δ {m.delta}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Radar Fingerprint & Traits */}
          <div className="flex flex-col justify-between gap-4 lg:col-span-5">
            <div className="rounded-md border border-[#23262B] bg-[#0D0E10] p-4">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs font-semibold text-[#F3F4F6]">
                  Tactical Fingerprint
                </span>
                <span className="rounded border border-[#23262B] bg-[#141619] px-2 py-0.5 font-mono text-[11px] tabular-nums text-[#22C55E]">
                  {similarityPct.toFixed(1)}% Similarity
                </span>
              </div>
              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <RadarChart data={radarData}>
                    <PolarGrid stroke="#23262B" />
                    <PolarAngleAxis
                      dataKey="axis"
                      tick={{ fill: "#9CA3AF", fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                    />
                    <Radar
                      name={dynastyA.short_name}
                      dataKey="A"
                      stroke={TEAM_A_COLOR}
                      fill={TEAM_A_COLOR}
                      fillOpacity={0.18}
                      strokeWidth={1.8}
                      isAnimationActive={false}
                    />
                    <Radar
                      name={dynastyB.short_name}
                      dataKey="B"
                      stroke={TEAM_B_COLOR}
                      fill={TEAM_B_COLOR}
                      fillOpacity={0.16}
                      strokeWidth={1.8}
                      isAnimationActive={false}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0D0E10",
                        borderColor: "#23262B",
                        fontSize: "11px",
                        fontFamily: "JetBrains Mono, monospace",
                      }}
                    />
                  </RadarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-1">
              {[
                { d: dynastyA, col: TEAM_A_COLOR },
                { d: dynastyB, col: TEAM_B_COLOR },
              ].map(({ d, col }) => (
                <div key={d.id} className="rounded-md border border-[#23262B] bg-[#0D0E10] p-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold" style={{ color: col }}>
                      {d.name}
                    </span>
                    <span className="font-mono text-[10px] text-[#6B7280]">{d.manager}</span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#9CA3AF]">{d.archetype}</div>
                  <ul className="mt-2 space-y-1 text-[11px] text-[#D1D5DB]">
                    {d.signature_traits.slice(0, 2).map((tr, i) => (
                      <li key={i}>• {tr}</li>
                    ))}
                  </ul>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Section 2: 15-Year Football Evolution Trends */}
      <section className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-[#F3F4F6]">
              15-Year Tactical Evolution (2010 → 2024)
            </h2>
            <p className="mt-0.5 text-xs text-[#6B7280]">{activeTrend.desc}</p>
          </div>
          <div className="inline-flex flex-wrap rounded-md border border-[#23262B] bg-[#0D0E10] p-0.5 font-mono text-[11px]">
            {TREND_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => setTrendKey(opt.key)}
                className={`rounded px-2.5 py-1 transition ${
                  trendKey === opt.key
                    ? "bg-[#23262B] text-[#F3F4F6]"
                    : "text-[#6B7280] hover:text-[#9CA3AF]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="h-52 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={catalog.era_trends} margin={{ top: 8, right: 12, left: -6, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1F2228" vertical={false} />
              <XAxis
                dataKey="era"
                stroke="#6B7280"
                tickLine={false}
                axisLine={{ stroke: "#23262B" }}
                tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
              />
              <YAxis
                stroke="#6B7280"
                tickLine={false}
                axisLine={false}
                tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                domain={["auto", "auto"]}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: "#0D0E10",
                  borderColor: "#23262B",
                  fontSize: "11px",
                  fontFamily: "JetBrains Mono, monospace",
                }}
              />
              <Area
                type="monotone"
                dataKey={activeTrend.key}
                name={activeTrend.label}
                stroke={activeTrend.color}
                strokeWidth={2}
                fill={activeTrend.color}
                fillOpacity={0.14}
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Section 3: Time-Stamped Player Tendency DNA (Foundation for v4.0 What-If Simulator) */}
      {playerA && playerB && (
        <section className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-[#23262B] pb-4">
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-[#F3F4F6]">
                  Time-Stamped Player Tendency DNA
                </h2>
                <span className="rounded border border-[#22C55E]/40 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[10px] text-[#22C55E]">
                  v4.0 What-If Ready
                </span>
              </div>
              <p className="mt-0.5 text-xs text-[#6B7280]">
                Real spatial gravity &amp; action-tendency policy P(action | pocket) frozen up to each player&apos;s cutoff date
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <select
                value={playerA.id}
                onChange={(e) => setPlayerAId(e.target.value)}
                className="rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1.5 text-xs text-[#38BDF8] focus:outline-none"
              >
                {catalog.player_dna.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} (as of {p.as_of_date})
                  </option>
                ))}
              </select>
              <span className="text-[#6B7280]">vs</span>
              <select
                value={playerB.id}
                onChange={(e) => setPlayerBId(e.target.value)}
                className="rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1.5 text-xs text-[#F97316] focus:outline-none"
              >
                {catalog.player_dna.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name} (as of {p.as_of_date})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* 18-Zone Spatial Gravity Pitch for Primary Player */}
            <div className="lg:col-span-6">
              <div className="mb-2 flex items-center justify-between font-mono text-[11px]">
                <span className="text-[#38BDF8]">{playerA.name} · 18-Zone Gravity Map</span>
                <span className="text-[#9CA3AF]">
                  Pull +{playerA.gravity_m.toFixed(1)}m · Press Res {playerA.press_resistance}/100
                </span>
              </div>
              <div className="relative overflow-hidden rounded-md border border-[#23262B] bg-[#101713]">
                <div className="relative w-full" style={{ aspectRatio: "105 / 68" }}>
                  <svg viewBox="0 0 105 68" className="absolute inset-0 h-full w-full">
                    <rect x={0} y={0} width={105} height={68} fill="#111A14" />
                    {Array.from({ length: 6 }).map((_, col) =>
                      Array.from({ length: 3 }).map((__, row) => {
                        const zid = col * 3 + row + 1;
                        const code = `Z${zid}`;
                        const wA = playerA.zone_occupancy[code] ?? 0;
                        const wB = playerB.zone_occupancy[code] ?? 0;
                        const rx = COL_EDGES_NORM[col] * 105;
                        const ry = ROW_EDGES_NORM[row] * 68;
                        const rw = (COL_EDGES_NORM[col + 1] - COL_EDGES_NORM[col]) * 105;
                        const rh = (ROW_EDGES_NORM[row + 1] - ROW_EDGES_NORM[row]) * 68;
                        return (
                          <g key={code}>
                            {wA > 0 && (
                              <rect
                                x={rx}
                                y={ry}
                                width={rw}
                                height={rh}
                                fill={`rgba(56,189,248,${(0.12 + wA * 0.42).toFixed(2)})`}
                              />
                            )}
                            {wB > 0 && (
                              <rect
                                x={rx + 0.6}
                                y={ry + 0.6}
                                width={rw - 1.2}
                                height={rh - 1.2}
                                fill="none"
                                stroke={TEAM_B_COLOR}
                                strokeOpacity={0.25 + wB * 0.55}
                                strokeWidth={0.45}
                              />
                            )}
                            <text
                              x={rx + rw / 2}
                              y={ry + rh / 2}
                              textAnchor="middle"
                              dominantBaseline="central"
                              fill={wA > 0.5 ? "#F3F4F6" : "rgba(229,231,235,0.32)"}
                              fontSize={zid === 14 ? 2.2 : 1.75}
                              fontWeight={wA > 0.5 ? "700" : "500"}
                              fontFamily="JetBrains Mono, monospace"
                            >
                              {code}
                            </text>
                          </g>
                        );
                      })
                    )}
                    <g stroke="rgba(229,231,235,0.34)" strokeWidth={0.3} fill="none">
                      <rect x={0.4} y={0.4} width={104.2} height={67.2} />
                      <line x1={52.5} y1={0.4} x2={52.5} y2={67.6} />
                      <circle cx={52.5} cy={34} r={9.15} />
                      <rect x={0.4} y={13.84} width={16.5} height={40.32} />
                      <rect x={88.1} y={13.84} width={16.5} height={40.32} />
                    </g>
                  </svg>
                </div>
              </div>
              <div className="mt-2 font-mono text-[10px] text-[#6B7280]">
                Blue fill = {playerA.name} occupancy · Orange outline = {playerB.name} occupancy
              </div>
            </div>

            {/* Action Policy Comparison & Counterfactual Hook */}
            <div className="flex flex-col justify-between gap-4 lg:col-span-6">
              <div className="rounded-md border border-[#23262B] bg-[#0D0E10] p-4">
                <div className="mb-3 flex items-center justify-between font-mono text-[11px]">
                  <span className="font-semibold text-[#F3F4F6]">Action Tendency Policy P(action | pocket)</span>
                  <span className="text-[#6B7280]">Real-match priors</span>
                </div>
                <div className="space-y-2.5 font-mono text-[11px] tabular-nums">
                  {actionKeys.map((act) => {
                    const pA = Math.round(playerA.action_policy[act.key] * 100);
                    const pB = Math.round(playerB.action_policy[act.key] * 100);
                    return (
                      <div key={act.key}>
                        <div className="mb-1 flex items-center justify-between text-[#9CA3AF]">
                          <span>{act.label}</span>
                          <span>
                            <span className="text-[#38BDF8]">{pA}%</span>
                            <span className="mx-1.5 text-[#6B7280]">/</span>
                            <span className="text-[#F97316]">{pB}%</span>
                          </span>
                        </div>
                        <div className="space-y-1">
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1C1F24]">
                            <div
                              className="h-full rounded-full"
                              style={{ width: `${Math.min(100, pA * 2)}%`, backgroundColor: TEAM_A_COLOR }}
                            />
                          </div>
                          <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1C1F24]">
                            <div
                              className="h-full rounded-full"
                              style={{ width: `${Math.min(100, pB * 2)}%`, backgroundColor: TEAM_B_COLOR }}
                            />
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="rounded-md border border-[#23262B] bg-[#0D0E10] p-4">
                <div className="flex items-center justify-between font-mono text-[11px]">
                  <span className="font-semibold text-[#38BDF8]">
                    {playerA.name} · {playerA.role}
                  </span>
                  <span className="text-[#6B7280]">Cutoff {playerA.as_of_date}</span>
                </div>
                <p className="mt-1.5 text-xs leading-relaxed text-[#D1D5DB]">{playerA.signature_summary}</p>
                <div className="mt-2.5 rounded border border-[#22C55E]/30 bg-[#22C55E]/5 px-3 py-2 text-[11px] text-[#D1D5DB]">
                  <span className="font-mono font-semibold text-[#22C55E]">WHAT-IF HOOK: </span>
                  {playerA.what_if_hook}
                </div>
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
