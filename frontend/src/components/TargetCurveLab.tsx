import React, { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { RotateCcw } from "lucide-react";
import {
  EvolutionCatalog,
  HarmanEvaluationResult,
  HarmanPreset,
  JobStatusResponse,
  TelemetryExport,
  evaluateHarmanApi,
  fetchDemoTelemetry,
  fetchEvolutionCatalog,
  fetchTelemetry,
} from "../api/client";
import {
  COMPETITION_PROFILES,
  HARMAN_PRESETS,
  evaluateClientHarmanBenchmark,
} from "../utils/harmanEngine";

interface TargetCurveLabProps {
  backendOnline: boolean;
  dashboardMode: "demo" | "live";
  activeJob?: JobStatusResponse | null;
}

type ChannelKey = "composite" | "transitionality" | "tempo" | "traffic";
type DomainMode = "spectrum" | "timeline";

const SKY = "#38BDF8";
const VERMILION = "#F97316";
const EMERALD = "#22C55E";
const VIOLET = "#A78BFA";
const TARGET_SILVER = "#E5E7EB";

const CHANNEL_META: Record<
  ChannelKey,
  { label: string; short: string; color: string; desc: string }
> = {
  composite: {
    label: "Composite Harman",
    short: "Composite",
    color: SKY,
    desc: "Gaussian-propagated flow balancing Transitionality, Tempo, and bell-curve Traffic utility.",
  },
  transitionality: {
    label: "Transitionality",
    short: "TR",
    color: SKY,
    desc: "Phase-shift volatility: vertical ball speed, possession flips, and counter-press acceleration.",
  },
  tempo: {
    label: "Tempo",
    short: "TM",
    color: VIOLET,
    desc: "Circulation rhythm: player speed cadence, high-intensity bursts, and zone progression.",
  },
  traffic: {
    label: "Traffic",
    short: "TF",
    color: VERMILION,
    desc: "Spatial congestion: defender density around ball carrier, cover shadows, and hull compression.",
  },
};

const formatZ = (z: number): string => `${z >= 0 ? "+" : ""}${z.toFixed(2)}σ`;

export const TargetCurveLab: React.FC<TargetCurveLabProps> = ({
  backendOnline,
  dashboardMode,
  activeJob,
}) => {
  const [catalog, setCatalog] = useState<EvolutionCatalog | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryExport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [sourceMode, setSourceMode] = useState<"clip" | "matchup">("clip");
  const [teamAId, setTeamAId] = useState<string>("barca_2011");
  const [teamBId, setTeamBId] = useState<string>("real_2017");
  const [competitionId, setCompetitionId] = useState<string>("laliga");

  const [intensityDelta, setIntensityDelta] = useState<number>(0);
  const [blockShiftM, setBlockShiftM] = useState<number>(0);
  const [directnessDelta, setDirectnessDelta] = useState<number>(0);
  const [includeCounterfactual, setIncludeCounterfactual] = useState<boolean>(true);

  const [channel, setChannel] = useState<ChannelKey>("composite");
  const [domain, setDomain] = useState<DomainMode>("spectrum");
  const [evalResult, setEvalResult] = useState<HarmanEvaluationResult | null>(null);
  const [syncingApi, setSyncingApi] = useState<boolean>(false);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    const loadTelemetry =
      dashboardMode === "live" && activeJob?.job_id
        ? fetchTelemetry(activeJob.job_id).catch(() => fetchDemoTelemetry())
        : fetchDemoTelemetry();

    Promise.all([fetchEvolutionCatalog(backendOnline), loadTelemetry])
      .then(([cat, tel]) => {
        if (!alive) return;
        setCatalog(cat);
        setTelemetry(tel);
      })
      .catch((err) => {
        if (alive) {
          setError(err instanceof Error ? err.message : "Failed to initialize Target Curve engine.");
        }
      })
      .finally(() => {
        if (alive) setLoading(false);
      });

    return () => {
      alive = false;
    };
  }, [backendOnline, dashboardMode, activeJob?.job_id]);

  useEffect(() => {
    if (!catalog) return;
    let alive = true;

    const useClipTelemetry = sourceMode === "clip" ? telemetry : null;
    const localRes = evaluateClientHarmanBenchmark(catalog, {
      team_a_id: teamAId,
      team_b_id: teamBId,
      competition_id: competitionId,
      intensity_delta: intensityDelta,
      block_shift_m: blockShiftM,
      directness_delta: directnessDelta,
      include_counterfactual: includeCounterfactual,
      telemetry: useClipTelemetry,
    });
    setEvalResult(localRes);

    const canSyncServer =
      backendOnline && (sourceMode === "matchup" || (dashboardMode === "live" && Boolean(activeJob?.job_id)));
    if (canSyncServer) {
      setSyncingApi(true);
      evaluateHarmanApi({
        team_a_id: teamAId,
        team_b_id: teamBId,
        competition_id: competitionId,
        intensity_delta: intensityDelta,
        block_shift_m: blockShiftM,
        directness_delta: directnessDelta,
        include_counterfactual: includeCounterfactual,
        job_id: sourceMode === "clip" && dashboardMode === "live" ? activeJob?.job_id ?? null : null,
      })
        .then((apiRes) => {
          if (alive && apiRes.bell_curve && apiRes.channels?.composite?.mean_z !== undefined) {
            setEvalResult(apiRes);
          }
        })
        .catch(() => {
          // Keep instant client-side Gaussian evaluation cleanly
        })
        .finally(() => {
          if (alive) setSyncingApi(false);
        });
    }

    return () => {
      alive = false;
    };
  }, [
    catalog,
    telemetry,
    backendOnline,
    dashboardMode,
    activeJob?.job_id,
    sourceMode,
    teamAId,
    teamBId,
    competitionId,
    intensityDelta,
    blockShiftM,
    directnessDelta,
    includeCounterfactual,
  ]);

  const applyPreset = (p: HarmanPreset) => {
    setSourceMode(p.source_mode);
    setTeamAId(p.team_a_id);
    setTeamBId(p.team_b_id);
    setCompetitionId(p.competition_id);
    setIntensityDelta(0);
    setBlockShiftM(0);
    setDirectnessDelta(0);
    if (p.source_mode === "matchup") {
      setDomain("spectrum");
    }
  };

  const resetTuning = () => {
    setIntensityDelta(0);
    setBlockShiftM(0);
    setDirectnessDelta(0);
  };

  const spectrumChartData = useMemo(() => {
    if (!evalResult) return [];
    return evalResult.bands.map((b) => {
      if (channel === "transitionality") {
        return {
          name: b.label,
          corridor2s: [b.tr_2s_low, b.tr_2s_high],
          corridor: [b.tr_low, b.tr_high],
          target: b.target_transitionality,
          sigma: b.sigma_transitionality,
          observed: b.observed_transitionality,
          tuned: b.tuned_transitionality,
          z: b.z_transitionality,
          pctl: b.percentile_transitionality,
        };
      }
      if (channel === "tempo") {
        return {
          name: b.label,
          corridor2s: [b.tm_2s_low, b.tm_2s_high],
          corridor: [b.tm_low, b.tm_high],
          target: b.target_tempo,
          sigma: b.sigma_tempo,
          observed: b.observed_tempo,
          tuned: b.tuned_tempo,
          z: b.z_tempo,
          pctl: b.percentile_tempo,
        };
      }
      if (channel === "traffic") {
        return {
          name: b.label,
          corridor2s: [b.tf_2s_low, b.tf_2s_high],
          corridor: [b.tf_low, b.tf_high],
          target: b.target_traffic,
          sigma: b.sigma_traffic,
          observed: b.observed_traffic,
          tuned: b.tuned_traffic,
          z: b.z_traffic,
          pctl: b.percentile_traffic,
        };
      }
      return {
        name: b.label,
        corridor2s: [b.corridor_2s_low, b.corridor_2s_high],
        corridor: [b.corridor_low, b.corridor_high],
        target: b.target_composite,
        sigma: b.sigma_composite,
        observed: b.observed_composite,
        tuned: b.tuned_composite,
        z: b.z_composite,
        pctl: b.percentile_composite,
      };
    });
  }, [evalResult, channel]);

  const timelineChartData = useMemo(() => {
    if (!evalResult || evalResult.timeline.length === 0) return [];
    return evalResult.timeline.map((pt) => {
      const obsVal =
        channel === "transitionality"
          ? pt.transitionality
          : channel === "tempo"
          ? pt.tempo
          : channel === "traffic"
          ? pt.traffic
          : pt.composite;
      return {
        name: `${pt.timestamp_sec.toFixed(1)}s`,
        phase_band: pt.phase_band,
        corridor2s: [pt.corridor_2s_low, pt.corridor_2s_high],
        corridor: [pt.corridor_low, pt.corridor_high],
        target: pt.target_composite,
        observed: obsVal,
        z: pt.z_score,
      };
    });
  }, [evalResult, channel]);

  const miniChannels = useMemo(() => {
    if (!evalResult) return [];
    return [
      {
        key: "transitionality" as const,
        title: "Transitionality",
        color: SKY,
        score: evalResult.channels.transitionality,
        data: evalResult.bands.map((b) => ({
          name: b.label.split(" ")[0],
          corridor2s: [b.tr_2s_low, b.tr_2s_high],
          corridor: [b.tr_low, b.tr_high],
          target: b.target_transitionality,
          observed: b.observed_transitionality,
        })),
      },
      {
        key: "tempo" as const,
        title: "Tempo",
        color: VIOLET,
        score: evalResult.channels.tempo,
        data: evalResult.bands.map((b) => ({
          name: b.label.split(" ")[0],
          corridor2s: [b.tm_2s_low, b.tm_2s_high],
          corridor: [b.tm_low, b.tm_high],
          target: b.target_tempo,
          observed: b.observed_tempo,
        })),
      },
      {
        key: "traffic" as const,
        title: "Traffic",
        color: VERMILION,
        score: evalResult.channels.traffic,
        data: evalResult.bands.map((b) => ({
          name: b.label.split(" ")[0],
          corridor2s: [b.tf_2s_low, b.tf_2s_high],
          corridor: [b.tf_low, b.tf_high],
          target: b.target_traffic,
          observed: b.observed_traffic,
        })),
      },
    ];
  }, [evalResult]);

  if (loading) {
    return (
      <div className="border border-[#23262B] bg-[#141619] p-8 text-center font-mono text-xs text-[#9CA3AF]">
        Computing Gaussian Target Curve &amp; loading match telemetry...
      </div>
    );
  }

  if (error || !catalog || !evalResult) {
    return (
      <div className="border border-[#23262B] bg-[#141619] p-6 text-xs text-[#F97316]">
        {error ?? "Unable to load Tactical Target Curve Engine."}
      </div>
    );
  }

  const activeMeta = CHANNEL_META[channel];
  const activeChannelStats = evalResult.channels[channel];
  const hasTimeline = evalResult.timeline.length > 0;
  const activeDomain: DomainMode = domain === "timeline" && hasTimeline ? "timeline" : "spectrum";
  const clampedBellZ = Math.max(-3.4, Math.min(3.4, activeChannelStats.mean_z));
  const clampedTunedZ =
    channel === "composite" && evalResult.counterfactual_mean_z !== null
      ? Math.max(-3.4, Math.min(3.4, evalResult.counterfactual_mean_z))
      : null;

  const statusTone = (status: string): string => {
    if (status.includes("±1σ") || status === "Harmonic Lock") return "text-[#22C55E]";
    if (status.includes("2σ") || status.startsWith("Over-Driven") || status === "Rushed Tempo")
      return "text-[#F97316]";
    return "text-[#38BDF8]";
  };

  const zTone = (z: number): string => {
    const az = Math.abs(z);
    if (az <= 1.0) return "text-[#22C55E]";
    if (az <= 2.0) return "text-[#38BDF8]";
    return "text-[#F97316]";
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 border-b border-[#23262B] pb-5 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-wider text-[#6B7280]">
            v5.1 · Gaussian-Harman Tactical Benchmark Engine
          </p>
          <h1 className="mt-1 text-xl font-semibold tracking-tight text-[#F3F4F6] sm:text-2xl">
            Tactical Target Curve
          </h1>
          <p className="mt-1 max-w-3xl text-xs leading-relaxed text-[#9CA3AF]">
            Models <span className="text-[#F3F4F6]">Transitionality</span>,{" "}
            <span className="text-[#F3F4F6]">Tempo</span>, and{" "}
            <span className="text-[#F3F4F6]">Traffic</span> as per-band Normal distributions{" "}
            <span className="font-mono text-[#F3F4F6]">𝒩(μ, σ²)</span> conditioned on both teams and competition — grading every phase by true{" "}
            <span className="font-mono text-[#F3F4F6]">z-score</span>, Gaussian likelihood,{" "}
            <span className="font-mono text-[#F3F4F6]">±1σ / ±2σ</span> envelopes, and{" "}
            <span className="font-mono text-[#F3F4F6]">χ²/df</span>.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span className="border border-[#23262B] bg-[#141619] px-2.5 py-1 text-[#9CA3AF]">
            Source:{" "}
            <span className="text-[#F3F4F6]">
              {evalResult.source_mode === "live_telemetry" ? "Active Clip Telemetry" : "Matchup Model"}
            </span>
          </span>
          {syncingApi && (
            <span className="border border-[#23262B] bg-[#141619] px-2.5 py-1 text-[#38BDF8]">
              Syncing API...
            </span>
          )}
        </div>
      </div>

      {/* Presets Strip */}
      <div className="flex flex-wrap items-center gap-2">
        {HARMAN_PRESETS.map((p) => {
          const isSel =
            sourceMode === p.source_mode &&
            teamAId === p.team_a_id &&
            teamBId === p.team_b_id &&
            competitionId === p.competition_id;
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => applyPreset(p)}
              className={`border px-3 py-1.5 text-left text-xs transition ${
                isSel
                  ? "border-[#38BDF8] bg-[#141619] text-[#F3F4F6]"
                  : "border-[#23262B] bg-[#0D0E10] text-[#9CA3AF] hover:border-[#374151] hover:text-[#F3F4F6]"
              }`}
            >
              {p.label}
            </button>
          );
        })}
      </div>

      {/* Benchmark Configurator */}
      <div className="grid grid-cols-1 gap-4 border border-[#23262B] bg-[#141619] p-4 lg:grid-cols-12">
        <div className="lg:col-span-3">
          <label className="block font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
            Observed Source
          </label>
          <div className="mt-1.5 grid grid-cols-2 border border-[#23262B] bg-[#0D0E10] p-0.5 text-[11px]">
            <button
              type="button"
              onClick={() => setSourceMode("clip")}
              className={`py-1.5 font-medium transition ${
                sourceMode === "clip" ? "bg-[#1F2228] text-[#F3F4F6]" : "text-[#6B7280] hover:text-[#9CA3AF]"
              }`}
            >
              Active Clip
            </button>
            <button
              type="button"
              onClick={() => {
                setSourceMode("matchup");
                setDomain("spectrum");
              }}
              className={`py-1.5 font-medium transition ${
                sourceMode === "matchup" ? "bg-[#1F2228] text-[#F3F4F6]" : "text-[#6B7280] hover:text-[#9CA3AF]"
              }`}
            >
              Matchup Sim
            </button>
          </div>
        </div>

        <div className="lg:col-span-3">
          <label
            htmlFor="harman-team-a"
            className="block font-mono text-[10px] uppercase tracking-wider text-[#6B7280]"
          >
            Team A Reference DNA
          </label>
          <select
            id="harman-team-a"
            value={teamAId}
            onChange={(e) => setTeamAId(e.target.value)}
            className="mt-1.5 w-full border border-[#23262B] bg-[#0D0E10] px-2.5 py-2 text-xs text-[#F3F4F6] focus:border-[#38BDF8] focus:outline-none"
          >
            {catalog.dynasties.map((d) => (
              <option key={d.id} value={d.id}>
                {d.short_name} ({d.formation})
              </option>
            ))}
          </select>
        </div>

        <div className="lg:col-span-3">
          <label
            htmlFor="harman-team-b"
            className="block font-mono text-[10px] uppercase tracking-wider text-[#6B7280]"
          >
            Team B Opponent DNA
          </label>
          <select
            id="harman-team-b"
            value={teamBId}
            onChange={(e) => setTeamBId(e.target.value)}
            className="mt-1.5 w-full border border-[#23262B] bg-[#0D0E10] px-2.5 py-2 text-xs text-[#F3F4F6] focus:border-[#38BDF8] focus:outline-none"
          >
            {catalog.dynasties.map((d) => (
              <option key={d.id} value={d.id}>
                {d.short_name} ({d.formation})
              </option>
            ))}
          </select>
        </div>

        <div className="lg:col-span-3">
          <label
            htmlFor="harman-comp"
            className="block font-mono text-[10px] uppercase tracking-wider text-[#6B7280]"
          >
            Competition Distribution
          </label>
          <select
            id="harman-comp"
            value={competitionId}
            onChange={(e) => setCompetitionId(e.target.value)}
            className="mt-1.5 w-full border border-[#23262B] bg-[#0D0E10] px-2.5 py-2 text-xs text-[#F3F4F6] focus:border-[#38BDF8] focus:outline-none"
          >
            {COMPETITION_PROFILES.map((c) => (
              <option key={c.id} value={c.id}>
                {c.short_name}
              </option>
            ))}
          </select>
        </div>

        {/* Counterfactual Tuning Toggle + Sliders */}
        <div className="flex flex-col gap-3 border-t border-[#23262B] pt-3 lg:col-span-12 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-4">
            <label className="flex cursor-pointer items-center gap-2 text-xs text-[#F3F4F6]">
              <input
                type="checkbox"
                checked={includeCounterfactual}
                onChange={(e) => setIncludeCounterfactual(e.target.checked)}
                className="h-3.5 w-3.5 accent-[#22C55E]"
              />
              <span>Overlay Zone 14 Gravity Tuning (v4 Counterfactual Shift)</span>
            </label>
            <span className="font-mono text-[11px] text-[#6B7280]">
              {evalResult.competition.description}
            </span>
          </div>

          {sourceMode === "matchup" && (
            <button
              type="button"
              onClick={resetTuning}
              className="inline-flex items-center gap-1.5 self-start border border-[#23262B] px-2.5 py-1 font-mono text-[11px] text-[#9CA3AF] transition hover:text-[#F3F4F6]"
            >
              <RotateCcw className="h-3 w-3" />
              Reset Match Sliders
            </button>
          )}
        </div>

        {sourceMode === "matchup" && (
          <div className="grid grid-cols-1 gap-4 border-t border-[#23262B] pt-3 sm:grid-cols-3 lg:col-span-12">
            <div>
              <div className="flex justify-between font-mono text-[11px]">
                <span className="text-[#9CA3AF]">Pressing Intensity</span>
                <span className="tabular-nums text-[#F3F4F6]">
                  {intensityDelta >= 0 ? "+" : ""}
                  {Math.round(intensityDelta * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={-0.6}
                max={0.6}
                step={0.05}
                value={intensityDelta}
                onChange={(e) => setIntensityDelta(Number(e.target.value))}
                className="mt-1.5 w-full accent-[#38BDF8]"
              />
            </div>

            <div>
              <div className="flex justify-between font-mono text-[11px]">
                <span className="text-[#9CA3AF]">Defensive Block Shift</span>
                <span className="tabular-nums text-[#F3F4F6]">
                  {blockShiftM >= 0 ? "+" : ""}
                  {blockShiftM.toFixed(1)} m
                </span>
              </div>
              <input
                type="range"
                min={-5}
                max={5}
                step={0.5}
                value={blockShiftM}
                onChange={(e) => setBlockShiftM(Number(e.target.value))}
                className="mt-1.5 w-full accent-[#F97316]"
              />
            </div>

            <div>
              <div className="flex justify-between font-mono text-[11px]">
                <span className="text-[#9CA3AF]">Vertical Directness</span>
                <span className="tabular-nums text-[#F3F4F6]">
                  {directnessDelta >= 0 ? "+" : ""}
                  {Math.round(directnessDelta * 100)}%
                </span>
              </div>
              <input
                type="range"
                min={-0.6}
                max={0.6}
                step={0.05}
                value={directnessDelta}
                onChange={(e) => setDirectnessDelta(Number(e.target.value))}
                className="mt-1.5 w-full accent-[#22C55E]"
              />
            </div>
          </div>
        )}
      </div>

      {/* Editorial 4-Column Gaussian KPI Strip */}
      <div className="grid grid-cols-2 border-y border-[#23262B] sm:grid-cols-4">
        <div className="border-b border-r border-[#23262B] px-4 py-4 sm:border-b-0">
          <div className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
            Gaussian Harmonic Rating
          </div>
          <div className="mt-1 flex flex-wrap items-baseline gap-2 font-mono tabular-nums">
            <span className="text-2xl font-semibold text-[#F3F4F6]">
              {evalResult.harmonic_score.toFixed(1)}
            </span>
            <span className="text-xs text-[#6B7280]">/ 100</span>
            {evalResult.counterfactual_delta !== null && (
              <span className="text-xs text-[#22C55E]">
                ({evalResult.counterfactual_delta >= 0 ? "+" : ""}
                {evalResult.counterfactual_delta.toFixed(1)} tuned)
              </span>
            )}
          </div>
          <div className="mt-1 font-mono text-[11px] text-[#9CA3AF]">
            {evalResult.harmonic_tier} · χ²/df {evalResult.channels.composite.reduced_chi_squared.toFixed(2)}
          </div>
        </div>

        <div className="border-b border-[#23262B] px-4 py-4 sm:border-b-0 sm:border-r">
          <div className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
            Transitionality Fit
          </div>
          <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
            <span className="text-2xl font-semibold text-[#38BDF8]">
              {evalResult.channels.transitionality.score.toFixed(1)}
            </span>
            <span className="text-xs text-[#9CA3AF]">
              z̄ {formatZ(evalResult.channels.transitionality.mean_z)}
            </span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-[#6B7280]">
            P{evalResult.channels.transitionality.percentile.toFixed(0)} ·{" "}
            {evalResult.channels.transitionality.in_corridor_bands}/6 in ±1σ
          </div>
        </div>

        <div className="border-r border-[#23262B] px-4 py-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
            Tempo Fit
          </div>
          <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
            <span className="text-2xl font-semibold text-[#A78BFA]">
              {evalResult.channels.tempo.score.toFixed(1)}
            </span>
            <span className="text-xs text-[#9CA3AF]">
              z̄ {formatZ(evalResult.channels.tempo.mean_z)}
            </span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-[#6B7280]">
            P{evalResult.channels.tempo.percentile.toFixed(0)} ·{" "}
            {evalResult.channels.tempo.in_corridor_bands}/6 in ±1σ
          </div>
        </div>

        <div className="px-4 py-4">
          <div className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
            Traffic Fit
          </div>
          <div className="mt-1 flex items-baseline gap-2 font-mono tabular-nums">
            <span className="text-2xl font-semibold text-[#F97316]">
              {evalResult.channels.traffic.score.toFixed(1)}
            </span>
            <span className="text-xs text-[#9CA3AF]">
              z̄ {formatZ(evalResult.channels.traffic.mean_z)}
            </span>
          </div>
          <div className="mt-1 font-mono text-[11px] text-[#6B7280]">
            P{evalResult.channels.traffic.percentile.toFixed(0)} ·{" "}
            {evalResult.channels.traffic.tail_anomalies > 0
              ? `${evalResult.channels.traffic.tail_anomalies} >2σ tail`
              : `${evalResult.channels.traffic.in_corridor_bands}/6 in ±1σ`}
          </div>
        </div>
      </div>

      {/* Match Acoustic Signature Banner */}
      <div className="flex flex-col gap-2 border border-[#23262B] bg-[#141619] px-4 py-3 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <span className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
            Gaussian Match Signature ·{" "}
          </span>
          <span className="text-xs font-semibold text-[#F3F4F6]">{evalResult.signature.title}</span>
          <p className="mt-0.5 text-xs text-[#9CA3AF]">{evalResult.signature.summary}</p>
        </div>
        <div className="font-mono text-[11px] tabular-nums text-[#9CA3AF]">
          {evalResult.team_a.short_name} vs. {evalResult.team_b.short_name} ·{" "}
          <span className="text-[#F3F4F6]">{evalResult.competition.short_name}</span>
        </div>
      </div>

      {/* Hero Dual-Sigma Harman Chart + Live Standard Normal Bell Curve */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="border border-[#23262B] bg-[#141619] p-4 sm:p-5 lg:col-span-8">
          <div className="flex flex-col gap-3 border-b border-[#23262B] pb-4 md:flex-row md:items-center md:justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[#F3F4F6]">
                {activeMeta.label} Response vs. Gaussian Target Envelopes
              </h2>
              <p className="mt-0.5 text-xs text-[#9CA3AF]">{activeMeta.desc}</p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="flex border border-[#23262B] bg-[#0D0E10] p-0.5 text-[11px]">
                {(["composite", "transitionality", "tempo", "traffic"] as ChannelKey[]).map((key) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setChannel(key)}
                    className={`px-2.5 py-1 font-medium transition ${
                      channel === key
                        ? "bg-[#1F2228] text-[#F3F4F6]"
                        : "text-[#6B7280] hover:text-[#9CA3AF]"
                    }`}
                  >
                    {CHANNEL_META[key].short}
                  </button>
                ))}
              </div>

              {hasTimeline && (
                <div className="flex border border-[#23262B] bg-[#0D0E10] p-0.5 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setDomain("spectrum")}
                    className={`px-2.5 py-1 font-medium transition ${
                      activeDomain === "spectrum"
                        ? "bg-[#1F2228] text-[#F3F4F6]"
                        : "text-[#6B7280] hover:text-[#9CA3AF]"
                    }`}
                  >
                    6-Band Spectrum
                  </button>
                  <button
                    type="button"
                    onClick={() => setDomain("timeline")}
                    className={`px-2.5 py-1 font-medium transition ${
                      activeDomain === "timeline"
                        ? "bg-[#1F2228] text-[#F3F4F6]"
                        : "text-[#6B7280] hover:text-[#9CA3AF]"
                    }`}
                  >
                    Clip Timeline (s)
                  </button>
                </div>
              )}
            </div>
          </div>

          {/* Dual-Sigma Legend */}
          <div className="mt-3 flex flex-wrap items-center gap-4 font-mono text-[11px] text-[#9CA3AF]">
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-4 border border-[#374151] bg-[#38BDF8]/10" />
              ±2σ (95%)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-2.5 w-4 border border-[#22C55E]/40 bg-[#22C55E]/20" />
              ±1σ (68% Core)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-0.5 w-4 border-t-2 border-dashed border-[#E5E7EB]" />
              Ideal Mean (μ)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="inline-block h-0.5 w-4" style={{ backgroundColor: activeMeta.color }} />
              Observed
            </span>
            {includeCounterfactual && activeDomain === "spectrum" && (
              <span className="flex items-center gap-1.5">
                <span className="inline-block h-0.5 w-4 bg-[#22C55E]" />
                Tuned ({evalResult.counterfactual_score?.toFixed(1)})
              </span>
            )}
          </div>

          <div className="mt-4 h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart
                data={activeDomain === "spectrum" ? spectrumChartData : timelineChartData}
                margin={{ top: 12, right: 28, left: -10, bottom: 8 }}
              >
                <CartesianGrid stroke="#1F2228" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="name"
                  stroke="#6B7280"
                  padding={{ left: 20, right: 24 }}
                  minTickGap={28}
                  tick={{ fill: "#9CA3AF", fontSize: 11, fontFamily: "JetBrains Mono, monospace" }}
                  tickLine={false}
                  axisLine={{ stroke: "#23262B" }}
                />
                <YAxis
                  domain={[5, 100]}
                  ticks={[20, 40, 60, 80, 100]}
                  stroke="#6B7280"
                  tick={{ fill: "#9CA3AF", fontSize: 11, fontFamily: "JetBrains Mono, monospace" }}
                  tickLine={false}
                  axisLine={{ stroke: "#23262B" }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0D0E10",
                    border: "1px solid #23262B",
                    borderRadius: 0,
                    fontFamily: "JetBrains Mono, monospace",
                    fontSize: "11px",
                    color: "#F3F4F6",
                  }}
                  formatter={(value: unknown, name: string) => {
                    if (Array.isArray(value) && value.length === 2) {
                      return [
                        `${value[0]} – ${value[1]}`,
                        name === "corridor2s" ? "±2σ (95% Band)" : "±1σ (68% Core)",
                      ];
                    }
                    const num = typeof value === "number" ? value.toFixed(1) : String(value ?? "");
                    if (name === "target") return [num, "Ideal Mean (μ)"];
                    if (name === "observed") return [num, "Observed"];
                    if (name === "tuned") return [num, "Tuned (Zone 14)"];
                    return [num, name];
                  }}
                />

                {/* Outer ±2σ (95.45%) Gaussian Band */}
                <Area
                  type="monotone"
                  dataKey="corridor2s"
                  stroke="none"
                  fill={SKY}
                  fillOpacity={0.07}
                  isAnimationActive={false}
                />

                {/* Inner ±1σ (68.27%) Bell Core */}
                <Area
                  type="monotone"
                  dataKey="corridor"
                  stroke="none"
                  fill={EMERALD}
                  fillOpacity={0.14}
                  isAnimationActive={false}
                />

                {/* Ideal Target Mean μ */}
                <Line
                  type="monotone"
                  dataKey="target"
                  stroke={TARGET_SILVER}
                  strokeWidth={1.75}
                  strokeDasharray="5 4"
                  dot={{ r: 3, fill: "#0D0E10", stroke: TARGET_SILVER, strokeWidth: 1.5 }}
                  isAnimationActive={false}
                />

                {/* Observed Match Response */}
                <Line
                  type="monotone"
                  dataKey="observed"
                  stroke={activeMeta.color}
                  strokeWidth={2.4}
                  dot={
                    activeDomain === "spectrum"
                      ? { r: 4, fill: activeMeta.color, stroke: "#0D0E10", strokeWidth: 1.5 }
                      : false
                  }
                  activeDot={{ r: 5 }}
                  isAnimationActive={false}
                />

                {/* Counterfactual Tuned Response */}
                {includeCounterfactual && activeDomain === "spectrum" && (
                  <Line
                    type="monotone"
                    dataKey="tuned"
                    stroke={EMERALD}
                    strokeWidth={1.8}
                    dot={{ r: 3, fill: EMERALD, stroke: "#0D0E10", strokeWidth: 1 }}
                    isAnimationActive={false}
                  />
                )}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Live Standard Normal Bell Curve Distribution Panel N(0, 1) */}
        <div className="flex flex-col justify-between border border-[#23262B] bg-[#141619] p-4 sm:p-5 lg:col-span-4">
          <div>
            <div className="border-b border-[#23262B] pb-3">
              <div className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
                Standard Normal Distribution · 𝒩(0, 1)
              </div>
              <h2 className="mt-1 text-sm font-semibold text-[#F3F4F6]">
                {activeMeta.short} Bell Curve Position
              </h2>
              <p className="mt-0.5 text-[11px] text-[#9CA3AF]">
                Where this match lands on the matchup&apos;s empirical bell curve (68–95–99.7 rule).
              </p>
            </div>

            <div className="mt-4 h-[210px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={evalResult.bell_curve}
                  margin={{ top: 16, right: 12, left: -24, bottom: 4 }}
                >
                  <CartesianGrid stroke="#1F2228" strokeDasharray="2 2" vertical={false} />
                  <XAxis
                    dataKey="z"
                    type="number"
                    domain={[-3.5, 3.5]}
                    ticks={[-3, -2, -1, 0, 1, 2, 3]}
                    tickFormatter={(v: number) => (v === 0 ? "μ" : `${v > 0 ? "+" : ""}${v}σ`)}
                    tick={{ fill: "#9CA3AF", fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                    tickLine={false}
                    axisLine={{ stroke: "#23262B" }}
                  />
                  <YAxis hide domain={[0, 0.45]} />
                  <Area
                    type="monotone"
                    dataKey="band_2s"
                    stroke="none"
                    fill={SKY}
                    fillOpacity={0.12}
                    isAnimationActive={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="core_1s"
                    stroke="none"
                    fill={EMERALD}
                    fillOpacity={0.22}
                    isAnimationActive={false}
                  />
                  <Area
                    type="monotone"
                    dataKey="density"
                    stroke="#9CA3AF"
                    strokeWidth={1.5}
                    fill="none"
                    isAnimationActive={false}
                  />
                  <ReferenceLine x={0} stroke="#4B5563" strokeDasharray="3 3" />
                  <ReferenceLine
                    x={clampedBellZ}
                    stroke={activeMeta.color}
                    strokeWidth={2}
                    label={{
                      value: `Obs ${formatZ(activeChannelStats.mean_z)}`,
                      position: "top",
                      fill: activeMeta.color,
                      fontSize: 10,
                      fontFamily: "JetBrains Mono, monospace",
                    }}
                  />
                  {includeCounterfactual && clampedTunedZ !== null && (
                    <ReferenceLine
                      x={clampedTunedZ}
                      stroke={EMERALD}
                      strokeWidth={1.8}
                      strokeDasharray="4 2"
                    />
                  )}
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Exact Gaussian Statistics Readout */}
          <div className="mt-4 grid grid-cols-2 gap-px border border-[#23262B] bg-[#23262B] font-mono text-[11px] tabular-nums">
            <div className="bg-[#0D0E10] p-2.5">
              <div className="text-[10px] uppercase text-[#6B7280]">Mean Z-Score</div>
              <div className={`mt-0.5 text-sm font-semibold ${zTone(activeChannelStats.mean_z)}`}>
                {formatZ(activeChannelStats.mean_z)}
              </div>
            </div>
            <div className="bg-[#0D0E10] p-2.5">
              <div className="text-[10px] uppercase text-[#6B7280]">Percentile (Φ)</div>
              <div className="mt-0.5 text-sm font-semibold text-[#F3F4F6]">
                P{activeChannelStats.percentile.toFixed(1)}
              </div>
            </div>
            <div className="bg-[#0D0E10] p-2.5">
              <div className="text-[10px] uppercase text-[#6B7280]">RMS Z · Max |z|</div>
              <div className="mt-0.5 text-xs text-[#F3F4F6]">
                {activeChannelStats.rms_z.toFixed(2)}σ · {activeChannelStats.max_abs_z.toFixed(2)}σ
              </div>
            </div>
            <div className="bg-[#0D0E10] p-2.5">
              <div className="text-[10px] uppercase text-[#6B7280]">χ²/df · Two-Tail p</div>
              <div className="mt-0.5 text-xs text-[#F3F4F6]">
                {activeChannelStats.reduced_chi_squared.toFixed(2)} · p={activeChannelStats.p_value.toFixed(3)}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 3-Channel Synchronized Mini Gaussian Harman Curves */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {miniChannels.map((mc) => {
          const isActive = channel === mc.key;
          return (
            <button
              key={mc.key}
              type="button"
              onClick={() => setChannel(mc.key)}
              className={`border bg-[#141619] p-4 text-left transition ${
                isActive ? "border-[#38BDF8]" : "border-[#23262B] hover:border-[#374151]"
              }`}
            >
              <div className="flex items-baseline justify-between">
                <span className="text-xs font-semibold text-[#F3F4F6]">{mc.title}</span>
                <span className="font-mono text-xs tabular-nums text-[#9CA3AF]">
                  <span style={{ color: mc.color }}>{mc.score.score.toFixed(1)}</span> ·{" "}
                  {formatZ(mc.score.mean_z)} · P{mc.score.percentile.toFixed(0)}
                </span>
              </div>
              <div className="mt-2 h-[120px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={mc.data} margin={{ top: 6, right: 12, left: -24, bottom: 0 }}>
                    <CartesianGrid stroke="#1F2228" strokeDasharray="2 2" vertical={false} />
                    <XAxis
                      dataKey="name"
                      padding={{ left: 10, right: 12 }}
                      tick={{ fill: "#6B7280", fontSize: 9, fontFamily: "JetBrains Mono, monospace" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <YAxis
                      domain={[5, 100]}
                      tick={{ fill: "#6B7280", fontSize: 9, fontFamily: "JetBrains Mono, monospace" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <Area
                      type="monotone"
                      dataKey="corridor2s"
                      stroke="none"
                      fill={SKY}
                      fillOpacity={0.07}
                      isAnimationActive={false}
                    />
                    <Area
                      type="monotone"
                      dataKey="corridor"
                      stroke="none"
                      fill={EMERALD}
                      fillOpacity={0.14}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="target"
                      stroke="#9CA3AF"
                      strokeWidth={1.2}
                      strokeDasharray="3 3"
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="observed"
                      stroke={mc.color}
                      strokeWidth={1.8}
                      dot={false}
                      isAnimationActive={false}
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </button>
          );
        })}
      </div>

      {/* Phase-by-Phase Gaussian Diagnostics Table */}
      <div className="border border-[#23262B] bg-[#141619]">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#23262B] px-4 py-3">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[#F3F4F6]">
              Phase-Band Z-Scores, Percentiles &amp; Tactical Prescriptions
            </h3>
            <p className="mt-0.5 text-[11px] text-[#6B7280]">
              Every band is standardized by its own matchup-conditioned σ (68% inside ±1σ, 95% inside ±2σ, &gt;2σ = statistical tail anomaly).
            </p>
          </div>
          <span className="font-mono text-[11px] tabular-nums text-[#6B7280]">
            χ² = {evalResult.channels.composite.chi_squared.toFixed(2)} (df=6) · RMS z ={" "}
            {evalResult.channels.composite.rms_z.toFixed(2)}σ
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#23262B] font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
                <th className="px-4 py-2.5">Phase Band</th>
                <th className="px-3 py-2.5 text-right">Obs / μ ± σ</th>
                <th className="px-3 py-2.5 text-right">z-TR</th>
                <th className="px-3 py-2.5 text-right">z-TM</th>
                <th className="px-3 py-2.5 text-right">z-TF</th>
                <th className="px-3 py-2.5 text-right">Pctl</th>
                <th className="px-3 py-2.5">Status</th>
                <th className="px-4 py-2.5">Tactical Prescription</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1F2228]">
              {evalResult.bands.map((b) => (
                <tr key={b.band_id} className="transition hover:bg-[#191C21]">
                  <td className="whitespace-nowrap px-4 py-2.5">
                    <div className="font-medium text-[#F3F4F6]">{b.label}</div>
                    <div className="font-mono text-[10px] text-[#6B7280]">{b.sublabel}</div>
                  </td>
                  <td className="whitespace-nowrap px-3 py-2.5 text-right font-mono tabular-nums text-[#F3F4F6]">
                    {b.observed_composite.toFixed(1)}{" "}
                    <span className="text-[#6B7280]">
                      / {b.target_composite.toFixed(1)} ± {b.sigma_composite.toFixed(1)}
                    </span>
                  </td>
                  <td className={`whitespace-nowrap px-3 py-2.5 text-right font-mono tabular-nums ${zTone(b.z_transitionality)}`}>
                    {formatZ(b.z_transitionality)}
                  </td>
                  <td className={`whitespace-nowrap px-3 py-2.5 text-right font-mono tabular-nums ${zTone(b.z_tempo)}`}>
                    {formatZ(b.z_tempo)}
                  </td>
                  <td className={`whitespace-nowrap px-3 py-2.5 text-right font-mono tabular-nums ${zTone(b.z_traffic)}`}>
                    {formatZ(b.z_traffic)}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2.5 text-right font-mono tabular-nums text-[#9CA3AF]">
                    P{b.percentile_composite.toFixed(0)}
                  </td>
                  <td className={`whitespace-nowrap px-3 py-2.5 font-mono text-[11px] ${statusTone(b.status)}`}>
                    {b.status}
                  </td>
                  <td className="px-4 py-2.5 text-[11px] leading-relaxed text-[#9CA3AF]">
                    {b.prescription}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
