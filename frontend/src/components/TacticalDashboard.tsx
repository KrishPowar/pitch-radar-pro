import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  AlertTriangle,
  Camera,
  ChevronLeft,
  ChevronRight,
  Download,
  FileJson,
  RotateCcw,
} from "lucide-react";
import { LiveTacticalRadar } from "./LiveTacticalRadar";
import { TacticalCardExporter } from "./TacticalCardExporter";
import { TacticalGameReview } from "./TacticalGameReview";
import { buildClientGameReview, getEvalAtTime } from "../utils/gameReview";
import {
  GradedPlay,
  JobStatusResponse,
  PassNetworkEdge,
  PassNetworkNode,
  TeamPassNetwork,
  TelemetryExport,
  fetchDemoTelemetry,
  fetchTelemetry,
  getDemoTelemetryUrl,
  getDemoVideoUrl,
  getTelemetryDownloadUrl,
  getVideoUrl,
} from "../api/client";

interface TacticalDashboardProps {
  mode: "live" | "demo";
  job?: JobStatusResponse;
  onStartNewAnalysis: () => void;
  onReconfigureJob?: () => void;
}

type HeatmapMode = "team_a" | "team_b" | "ball";
type SpatialViewMode = "heatmap" | "pass_network";
type ControlMetric = "territory" | "xt";
type TimelineMetric = "voronoi" | "xt" | "possession";

function isTeamACode(team: string | null | undefined): boolean {
  if (!team) return false;
  const t = team.toLowerCase();
  return t === "a" || t === "team_a";
}

// Editorial team palette: crisp Sky Slate vs Warm Vermilion
const TEAM_A_COLOR = "#38BDF8";
const TEAM_B_COLOR = "#F97316";
const TEAM_A_RGB: [number, number, number] = [56, 189, 248];
const TEAM_B_RGB: [number, number, number] = [249, 115, 22];

function intensityToRgba(v: number, rgb?: [number, number, number]): [number, number, number, number] {
  if (v < 0.05) return [0, 0, 0, 0];
  const c = Math.min(1, Math.max(0, v));
  const t = Math.pow(c, 0.82);
  if (rgb) {
    const r = Math.round(rgb[0] * (1 - 0.32 * t) + 245 * (0.32 * t));
    const g = Math.round(rgb[1] * (1 - 0.25 * t) + 245 * (0.25 * t));
    const b = Math.round(rgb[2] * (1 - 0.25 * t) + 245 * (0.25 * t));
    const a = Math.round(Math.min(215, 34 + 175 * t));
    return [r, g, b, a];
  }
  const r = Math.round(Math.min(255, c * 2.1 * 255));
  const g = Math.round(c < 0.5 ? c * 2 * 210 : (1 - (c - 0.5) * 1.4) * 210);
  const b = Math.round(Math.max(0, (1 - c * 2.2) * 220));
  const a = Math.round(Math.min(215, 38 + 175 * c));
  return [r, g, b, a];
}

interface PitchHeatmapCanvasProps {
  grid: number[][];
  rgb?: [number, number, number];
  pitchLengthM?: number;
  pitchWidthM?: number;
}

const PitchHeatmapCanvas: React.FC<PitchHeatmapCanvasProps> = ({
  grid,
  rgb,
  pitchLengthM = 105,
  pitchWidthM = 68,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sx = pitchLengthM / 105;
  const sy = pitchWidthM / 68;
  const sMin = Math.min(sx, sy);
  const penL = 16.5 * sx;
  const penW = 40.32 * sy;
  const penY = (pitchWidthM - penW) / 2;
  const gaL = 5.5 * sx;
  const gaW = 18.32 * sy;
  const gaY = (pitchWidthM - gaW) / 2;
  const spotX = 11.0 * sx;
  const cR = 9.15 * sMin;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !grid.length || !grid[0]?.length) return;
    const gh = grid.length;
    const gw = grid[0].length;
    canvas.width = gw;
    canvas.height = gh;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imgData = ctx.createImageData(gw, gh);
    const data = imgData.data;
    for (let y = 0; y < gh; y++) {
      const row = grid[y];
      for (let x = 0; x < gw; x++) {
        const [r, g, b, a] = intensityToRgba(row[x] ?? 0, rgb);
        const idx = (y * gw + x) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = a;
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [grid, rgb]);

  return (
    <div className="relative overflow-hidden rounded-md border border-[#23262B] bg-[#101713]">
      <div
        className="relative w-full"
        style={{ aspectRatio: `${pitchLengthM} / ${pitchWidthM}` }}
      >
        <svg viewBox={`0 0 ${pitchLengthM} ${pitchWidthM}`} className="absolute inset-0 h-full w-full">
          {Array.from({ length: 12 }).map((_, i) => (
            <rect
              key={i}
              x={i * (pitchLengthM / 12)}
              y={0}
              width={pitchLengthM / 12 + 0.05}
              height={pitchWidthM}
              fill={i % 2 === 0 ? "#111A14" : "#141F18"}
            />
          ))}
        </svg>

        <canvas
          ref={canvasRef}
          className="absolute inset-0 h-full w-full opacity-90"
          style={{ filter: "blur(6px)" }}
        />

        <svg
          viewBox={`0 0 ${pitchLengthM} ${pitchWidthM}`}
          className="pointer-events-none absolute inset-0 h-full w-full"
        >
          <g
            stroke="rgba(229,231,235,0.42)"
            strokeWidth={Math.max(0.24, pitchLengthM * 0.0036)}
            fill="none"
          >
            <rect x={0.4} y={0.4} width={pitchLengthM - 0.8} height={pitchWidthM - 0.8} />
            <line x1={pitchLengthM / 2} y1={0.4} x2={pitchLengthM / 2} y2={pitchWidthM - 0.4} />
            <circle cx={pitchLengthM / 2} cy={pitchWidthM / 2} r={cR} />
            <circle
              cx={pitchLengthM / 2}
              cy={pitchWidthM / 2}
              r={Math.max(0.3, pitchLengthM * 0.004)}
              fill="rgba(229,231,235,0.55)"
            />
            <rect x={0.4} y={penY} width={penL} height={penW} />
            <rect x={pitchLengthM - penL - 0.4} y={penY} width={penL} height={penW} />
            <rect x={0.4} y={gaY} width={gaL} height={gaW} />
            <rect x={pitchLengthM - gaL - 0.4} y={gaY} width={gaL} height={gaW} />
            <circle
              cx={spotX}
              cy={pitchWidthM / 2}
              r={Math.max(0.25, pitchLengthM * 0.0035)}
              fill="rgba(229,231,235,0.55)"
            />
            <circle
              cx={pitchLengthM - spotX}
              cy={pitchWidthM / 2}
              r={Math.max(0.25, pitchLengthM * 0.0035)}
              fill="rgba(229,231,235,0.55)"
            />
          </g>
        </svg>
      </div>
    </div>
  );
};

interface CustomTooltipProps {
  active?: boolean;
  label?: string | number;
  payload?: { name?: string; value?: number; color?: string }[];
  unit: string;
}

const EditorialTooltip: React.FC<CustomTooltipProps> = ({ active, label, payload, unit }) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-md border border-[#23262B] bg-[#0D0E10] px-3 py-2 font-mono text-[11px] text-[#F3F4F6]">
      <div className="mb-1 border-b border-[#23262B] pb-1 text-[#9CA3AF]">t = {label}s</div>
      <div className="space-y-1">
        {payload.map((entry, idx) => (
          <div key={idx} className="flex items-center justify-between gap-4 tabular-nums">
            <span className="flex items-center gap-1.5 text-[#9CA3AF]">
              <span
                className="inline-block h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: entry.color }}
              />
              {entry.name}
            </span>
            <span className="font-medium text-[#F3F4F6]">
              {typeof entry.value === "number" ? entry.value.toFixed(1) : entry.value}
              {unit}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};

export const TacticalDashboard: React.FC<TacticalDashboardProps> = ({
  mode,
  job,
  onStartNewAnalysis,
  onReconfigureJob,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryExport | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [playbackRate, setPlaybackRate] = useState<number>(1);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [heatmapMode, setHeatmapMode] = useState<HeatmapMode>("team_a");
  const [spatialView, setSpatialView] = useState<SpatialViewMode>("heatmap");
  const [controlMetric, setControlMetric] = useState<ControlMetric>("territory");
  const [timelineMetric, setTimelineMetric] = useState<TimelineMetric>("voronoi");
  const [hoveredEdge, setHoveredEdge] = useState<PassNetworkEdge | null>(null);
  const [hoveredNode, setHoveredNode] = useState<PassNetworkNode | null>(null);
  const [cardExporterOpen, setCardExporterOpen] = useState(false);
  const [selectedGradedPlay, setSelectedGradedPlay] = useState<GradedPlay | null>(null);

  const videoSrc =
    mode === "live" && job ? getVideoUrl(job.job_id, false) : getDemoVideoUrl();
  const downloadVideoHref =
    mode === "live" && job ? getVideoUrl(job.job_id, true) : getDemoVideoUrl();
  const downloadTelemetryHref =
    mode === "live" && job ? getTelemetryDownloadUrl(job.job_id) : getDemoTelemetryUrl();

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);

    const loader =
      mode === "live" && job ? fetchTelemetry(job.job_id) : fetchDemoTelemetry();

    loader
      .then((data) => {
        if (active) setTelemetry(data);
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Unable to load match telemetry.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [mode, job]);

  const durationSec = telemetry?.metadata.duration_sec ?? job?.video_meta.duration_sec ?? 0;
  const fps = telemetry?.metadata.fps ?? job?.video_meta.fps ?? 30;
  const matchTitle =
    mode === "demo"
      ? "Broadcast Match Sequence — Interactive Showcase"
      : job?.video_meta.filename ?? "Match Analysis";

  const handleSpeedChange = (rate: number) => {
    setPlaybackRate(rate);
    if (videoRef.current) {
      videoRef.current.playbackRate = rate;
    }
  };

  const stepFrame = (deltaFrames: number) => {
    const vid = videoRef.current;
    if (!vid) return;
    vid.pause();
    vid.currentTime = Math.max(0, Math.min(vid.duration || 0, vid.currentTime + deltaFrames / fps));
  };

  const seekToTimestamp = (tsSec: number) => {
    const vid = videoRef.current;
    if (!vid || !Number.isFinite(tsSec)) return;
    vid.currentTime = Math.max(0, Math.min(vid.duration || tsSec, tsSec));
  };

  const gameReview = useMemo(
    () => (telemetry ? buildClientGameReview(telemetry) : null),
    [telemetry]
  );

  const liveEvalScore = useMemo(
    () => (gameReview ? getEvalAtTime(gameReview.eval_timeline, currentTime) : 0),
    [gameReview, currentTime]
  );

  const speedTimeline = useMemo(() => {
    if (!telemetry) return [];
    const stride = Math.max(1, Math.round(fps * 0.25));
    return telemetry.frames
      .filter((_, idx) => idx % stride === 0 || idx === telemetry.frames.length - 1)
      .map((f) => {
        const speeds = f.players.map((p) => p.speed_kmh);
        const peak = speeds.length ? Math.max(...speeds) : 0;
        const avg = speeds.length ? speeds.reduce((a, b) => a + b, 0) / speeds.length : 0;
        return {
          timestamp_sec: Number(f.timestamp_sec.toFixed(1)),
          peak_speed_kmh: Number(peak.toFixed(1)),
          avg_speed_kmh: Number(avg.toFixed(1)),
        };
      });
  }, [telemetry, fps]);

  const topSprinter = telemetry?.sprint_leaderboard[0] ?? null;
  const totalOpenLanes = telemetry
    ? telemetry.passing_lanes_summary.team_a_open_lanes +
      telemetry.passing_lanes_summary.team_b_open_lanes
    : 0;
  const hullA = telemetry?.teams.team_a.avg_compactness_m2 ?? null;
  const hullB = telemetry?.teams.team_b.avg_compactness_m2 ?? null;
  const avgCompactness =
    hullA !== null && hullB !== null
      ? Math.round((hullA + hullB) / 2)
      : hullA !== null
      ? Math.round(hullA)
      : hullB !== null
      ? Math.round(hullB)
      : null;
  const officialsSummary = telemetry?.metadata.officials_summary;
  const calibrationWarning = telemetry?.metadata.calibration_warning ?? null;
  const isLegacyTelemetry = Boolean(
    telemetry &&
      (telemetry.metadata.pipeline_version !== "2.0" ||
        !telemetry.events ||
        !telemetry.officials)
  );
  const pitchLengthM = telemetry?.metadata.pitch_length_m ?? 105;
  const pitchWidthM = telemetry?.metadata.pitch_width_m ?? 68;
  const moments = telemetry?.moments ?? [];
  const tacticalEvents = (telemetry?.events ?? []).filter(
    (ev) => ev.event_type !== "pass_event"
  );
  const hasXtData =
    telemetry?.teams.team_a.avg_xt_control_pct !== undefined &&
    telemetry?.teams.team_b.avg_xt_control_pct !== undefined;
  const activeControlA =
    controlMetric === "xt" && hasXtData
      ? telemetry!.teams.team_a.avg_xt_control_pct!
      : telemetry?.teams.team_a.avg_voronoi_control_pct ?? 50;
  const activeControlB =
    controlMetric === "xt" && hasXtData
      ? telemetry!.teams.team_b.avg_xt_control_pct!
      : telemetry?.teams.team_b.avg_voronoi_control_pct ?? 50;

  const activePassNetwork: TeamPassNetwork | null =
    telemetry?.pass_network
      ? heatmapMode === "team_b"
        ? telemetry.pass_network.team_b
        : telemetry.pass_network.team_a
      : null;

  return (
    <div className="space-y-8">
      {/* Editorial Match Header */}
      <div className="flex flex-col justify-between gap-4 border-b border-[#23262B] pb-5 md:flex-row md:items-end">
        <div>
          <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.12em] text-[#6B7280]">
            <span>{mode === "demo" ? "Featured Showcase" : "Post-Match Report"}</span>
            <span>·</span>
            <span className="tabular-nums">
              {durationSec > 0 ? `${durationSec.toFixed(1)}s` : "—"} · {fps.toFixed(0)} fps ·{" "}
              {telemetry?.metadata.pitch_dimensions?.preset
                ? `${telemetry.metadata.pitch_dimensions.preset.toUpperCase()} `
                : "FIFA "}
              {pitchLengthM.toFixed(0)}×{pitchWidthM.toFixed(0)}m
            </span>
          </div>
          <h1 className="mt-1.5 text-xl font-semibold tracking-tight text-[#F3F4F6] sm:text-2xl">
            {matchTitle}
          </h1>
          {telemetry && (
            <p className="mt-1 font-mono text-xs text-[#9CA3AF]">
              Model: {telemetry.metadata.model_source} · Calibration: {telemetry.metadata.calibration_mode} homography
              {officialsSummary ? ` · Officials tracked: ${officialsSummary.total_officials}` : ""}
              {telemetry.metadata.reid_merges ? ` · Re-ID merges: ${telemetry.metadata.reid_merges}` : ""}
              {isLegacyTelemetry ? " · Legacy telemetry snapshot" : ` · v${telemetry.metadata.pipeline_version}`}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {mode === "live" && onReconfigureJob && (
            <button
              type="button"
              onClick={onReconfigureJob}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#23262B] bg-[#141619] px-3 py-1.5 text-xs font-medium text-[#9CA3AF] transition hover:border-[#353A42] hover:text-[#F3F4F6]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Re-run Layers
            </button>
          )}

          <a
            href={downloadTelemetryHref}
            download={mode === "demo" ? "pitchradar_laliga_telemetry.json" : true}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#23262B] bg-[#141619] px-3 py-1.5 text-xs font-medium text-[#F3F4F6] transition hover:bg-[#1A1D22]"
          >
            <FileJson className="h-3.5 w-3.5 text-[#9CA3AF]" />
            Export JSON
          </a>

          <a
            href={downloadVideoHref}
            download={mode === "demo" ? "pitchradar_match_radar.mp4" : true}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#F3F4F6] px-3.5 py-1.5 text-xs font-semibold text-[#0D0E10] transition hover:bg-white"
          >
            <Download className="h-3.5 w-3.5" />
            Download MP4
          </a>

          {mode === "live" && (
            <button
              type="button"
              onClick={onStartNewAnalysis}
              className="inline-flex items-center rounded-md border border-[#23262B] px-3 py-1.5 text-xs font-medium text-[#9CA3AF] transition hover:bg-[#1A1D22] hover:text-[#F3F4F6]"
            >
              New Clip
            </button>
          )}
        </div>
      </div>

      {/* Synchronized Split-Screen Video Player */}
      <section className="overflow-hidden rounded-lg border border-[#23262B] bg-[#141619]">
        <div className="bg-black">
          <video
            ref={videoRef}
            key={videoSrc}
            src={videoSrc}
            controls
            playsInline
            preload="metadata"
            onTimeUpdate={(e) => setCurrentTime(Number(e.currentTarget.currentTime.toFixed(2)))}
            className="mx-auto max-h-[660px] w-full bg-black object-contain"
          />
        </div>

        {/* Minimal Precision Transport Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[#23262B] bg-[#141619] px-4 py-2.5 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2 font-mono">
              <span className="text-[11px] uppercase tracking-wider text-[#6B7280]">Clock</span>
              <span className="text-[#F3F4F6] tabular-nums">
                {currentTime.toFixed(2)}s
              </span>
              <span className="text-[#6B7280] tabular-nums">/ {durationSec.toFixed(2)}s</span>
            </div>

            <div className="flex items-center border-l border-[#23262B] pl-3">
              <button
                type="button"
                onClick={() => stepFrame(-1)}
                className="inline-flex items-center gap-0.5 rounded-l border border-[#23262B] bg-[#0D0E10] px-2 py-1 font-mono text-[11px] text-[#9CA3AF] transition hover:text-[#F3F4F6]"
              >
                <ChevronLeft className="h-3 w-3" />
                1f
              </button>
              <button
                type="button"
                onClick={() => stepFrame(1)}
                className="-ml-px inline-flex items-center gap-0.5 rounded-r border border-[#23262B] bg-[#0D0E10] px-2 py-1 font-mono text-[11px] text-[#9CA3AF] transition hover:text-[#F3F4F6]"
              >
                1f
                <ChevronRight className="h-3 w-3" />
              </button>
            </div>
          </div>

          <div className="flex items-center gap-1">
            <span className="mr-1.5 font-mono text-[11px] uppercase tracking-wider text-[#6B7280]">
              Rate
            </span>
            {[0.25, 0.5, 1, 1.5].map((rate) => (
              <button
                key={rate}
                type="button"
                onClick={() => handleSpeedChange(rate)}
                className={`rounded px-2 py-1 font-mono text-[11px] tabular-nums transition ${
                  playbackRate === rate
                    ? "bg-[#23262B] font-medium text-[#F3F4F6]"
                    : "text-[#6B7280] hover:text-[#F3F4F6]"
                }`}
              >
                {rate}×
              </button>
            ))}

            {telemetry && (
              <button
                type="button"
                onClick={() => {
                  videoRef.current?.pause();
                  setCardExporterOpen(true);
                }}
                className="ml-2 inline-flex items-center gap-1.5 rounded border border-[#23262B] bg-[#0D0E10] px-2.5 py-1 font-mono text-[11px] text-[#D1D5DB] transition hover:border-[#353A42] hover:text-[#F3F4F6]"
              >
                <Camera className="h-3 w-3" />
                Export Card
              </button>
            )}
          </div>
        </div>

        {moments.length > 0 && durationSec > 0 && (
          <div className="border-t border-[#23262B] bg-[#0D0E10] px-4 py-3">
            <div className="relative mb-2.5 h-2 w-full rounded-full bg-[#1C1F24]">
              <div
                className="h-full rounded-full bg-[#38BDF8]/50"
                style={{ width: `${Math.min(100, (currentTime / durationSec) * 100)}%` }}
              />
              {moments.map((m, idx) => {
                const pct = Math.min(100, Math.max(0, (m.timestamp_sec / durationSec) * 100));
                const tickColor =
                  m.team === "A"
                    ? TEAM_A_COLOR
                    : m.team === "B"
                    ? TEAM_B_COLOR
                    : "#9CA3AF";
                return (
                  <button
                    key={`${m.moment_type}-${idx}`}
                    type="button"
                    title={`${m.label} (${m.timestamp_sec.toFixed(1)}s) — ${m.metric_text}`}
                    aria-label={`Jump to ${m.label} at ${m.timestamp_sec.toFixed(1)} seconds`}
                    onClick={() => seekToTimestamp(Math.max(0, m.timestamp_sec - 1.5))}
                    style={{ left: `${pct}%`, backgroundColor: tickColor }}
                    className="absolute top-1/2 h-3.5 w-[2px] -translate-x-1/2 -translate-y-1/2 transition-transform hover:scale-y-125 focus:outline-none focus:ring-1 focus:ring-[#F3F4F6]"
                  />
                );
              })}
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
                Moments
              </span>
              {moments.map((m, idx) => (
                <button
                  key={`chip-${m.moment_type}-${idx}`}
                  type="button"
                  onClick={() => seekToTimestamp(Math.max(0, m.timestamp_sec - 1.5))}
                  className="inline-flex items-center gap-1.5 rounded border border-[#23262B] bg-[#141619] px-2 py-1 font-mono text-[11px] tabular-nums text-[#D1D5DB] transition hover:border-[#353A42] hover:text-[#F3F4F6] focus:outline-none focus:ring-1 focus:ring-[#38BDF8]"
                >
                  <span className="text-[#6B7280]">{m.timestamp_sec.toFixed(1)}s</span>
                  <span className="font-sans text-[11px] font-medium text-[#F3F4F6]">{m.label}</span>
                  <span className="text-[10px] text-[#9CA3AF]">{m.metric_text}</span>
                </button>
              ))}
            </div>
          </div>
        )}
      </section>

      {loading && (
        <div className="border-y border-[#23262B] py-10 text-center font-mono text-xs text-[#6B7280]">
          Loading telemetry dataset...
        </div>
      )}

      {error && (
        <div className="rounded-md border border-red-900/60 bg-red-950/30 px-4 py-3 text-xs text-red-200">
          {error}
        </div>
      )}

      {calibrationWarning && (
        <div className="flex items-start gap-2.5 rounded-md border border-[#23262B] bg-[#141619] px-4 py-3 text-xs text-[#9CA3AF]">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#F97316]" />
          <span>{calibrationWarning}</span>
        </div>
      )}

      {telemetry && (
        <>
          {/* Editorial KPI Strip — 4 Borderless-Feel Columns Divided by Hairlines */}
          <section className="grid grid-cols-2 divide-y divide-[#23262B] border-y border-[#23262B] lg:grid-cols-4 lg:divide-x lg:divide-y-0">
            {/* Stat 1: Pitch Control (Territory % | xT-Weighted %) */}
            <div className="py-5 pr-4 lg:pr-6">
              <div className="flex items-center justify-between gap-2">
                <div className="text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
                  {controlMetric === "xt" && hasXtData ? "xT Pitch Control" : "Voronoi Territory"}
                </div>
                {hasXtData && (
                  <div className="inline-flex rounded border border-[#23262B] bg-[#0D0E10] p-0.5 font-mono text-[10px]">
                    <button
                      type="button"
                      onClick={() => {
                        setControlMetric("territory");
                        if (timelineMetric === "xt") setTimelineMetric("voronoi");
                      }}
                      className={`rounded px-1.5 py-0.5 transition ${
                        controlMetric === "territory"
                          ? "bg-[#23262B] text-[#F3F4F6]"
                          : "text-[#6B7280] hover:text-[#9CA3AF]"
                      }`}
                    >
                      Territory %
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setControlMetric("xt");
                        setTimelineMetric("xt");
                      }}
                      className={`rounded px-1.5 py-0.5 transition ${
                        controlMetric === "xt"
                          ? "bg-[#23262B] text-[#F3F4F6]"
                          : "text-[#6B7280] hover:text-[#9CA3AF]"
                      }`}
                    >
                      xT-Weighted %
                    </button>
                  </div>
                )}
              </div>
              <div className="mt-2 flex items-baseline gap-2.5 font-mono tabular-nums">
                <span className="text-2xl font-semibold text-[#38BDF8]">
                  {activeControlA.toFixed(1)}%
                </span>
                <span className="text-xs text-[#6B7280]">/</span>
                <span className="text-2xl font-semibold text-[#F97316]">
                  {activeControlB.toFixed(1)}%
                </span>
              </div>
              <div className="mt-2.5 flex h-1 overflow-hidden rounded-full bg-[#23262B]">
                <div
                  style={{
                    width: `${activeControlA}%`,
                    backgroundColor: TEAM_A_COLOR,
                  }}
                />
                <div
                  style={{
                    width: `${activeControlB}%`,
                    backgroundColor: TEAM_B_COLOR,
                  }}
                />
              </div>
              <div className="mt-2 font-mono text-[11px] text-[#6B7280] tabular-nums">
                Possession A {telemetry.teams.team_a.possession_pct.toFixed(0)}% · B{" "}
                {telemetry.teams.team_b.possession_pct.toFixed(0)}%
              </div>
            </div>

            {/* Stat 2: Peak Sprint */}
            <div className="py-5 pl-4 lg:px-6">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
                Peak Sprint Speed
              </div>
              <div className="mt-2 flex items-baseline gap-1.5 font-mono tabular-nums">
                <span className="text-2xl font-semibold text-[#F3F4F6]">
                  {topSprinter ? topSprinter.max_speed_kmh.toFixed(1) : "0.0"}
                </span>
                <span className="text-xs text-[#6B7280]">km/h</span>
              </div>
              <div className="mt-2.5 font-mono text-[11px] text-[#9CA3AF] tabular-nums">
                {topSprinter ? (
                  <>
                    {topSprinter.jersey_number != null
                      ? `Jersey #${topSprinter.jersey_number}`
                      : `Track #${topSprinter.track_id}`}{" "}
                    ({isTeamACode(topSprinter.team) ? "Team A" : "Team B"}) ·{" "}
                    {topSprinter.total_distance_m.toFixed(1)} m
                  </>
                ) : (
                  "No tracks detected"
                )}
              </div>
            </div>

            {/* Stat 3: Open Passing Lanes */}
            <div className="py-5 pr-4 lg:px-6">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
                Open Passing Lanes
              </div>
              <div className="mt-2 flex items-baseline gap-1.5 font-mono tabular-nums">
                <span className="text-2xl font-semibold text-[#22C55E]">{totalOpenLanes}</span>
                <span className="text-xs text-[#6B7280]">corridors</span>
              </div>
              <div className="mt-2.5 font-mono text-[11px] text-[#9CA3AF] tabular-nums">
                Team A {telemetry.passing_lanes_summary.team_a_open_lanes} · Team B{" "}
                {telemetry.passing_lanes_summary.team_b_open_lanes}
              </div>
            </div>

            {/* Stat 4: Team Compactness */}
            <div className="py-5 pl-4 lg:pl-6">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
                Avg Compactness Hull
              </div>
              <div className="mt-2 flex items-baseline gap-1.5 font-mono tabular-nums">
                {avgCompactness !== null ? (
                  <>
                    <span className="text-2xl font-semibold text-[#F3F4F6]">
                      {avgCompactness.toLocaleString()}
                    </span>
                    <span className="text-xs text-[#6B7280]">m²</span>
                  </>
                ) : (
                  <span className="text-lg font-medium text-[#9CA3AF]">Partial view</span>
                )}
              </div>
              <div className="mt-2.5 font-mono text-[11px] text-[#9CA3AF] tabular-nums">
                A {hullA !== null ? `${hullA.toFixed(0)} m²` : "Partial"} · B{" "}
                {hullB !== null ? `${hullB.toFixed(0)} m²` : "Partial"}
                {(telemetry.teams.team_a.formation_hint || telemetry.teams.team_b.formation_hint) && (
                  <span className="text-[#6B7280]">
                    {" "}
                    · {telemetry.teams.team_a.formation_hint ?? "Partial"} /{" "}
                    {telemetry.teams.team_b.formation_hint ?? "Partial"}
                  </span>
                )}
              </div>
            </div>
          </section>

          <LiveTacticalRadar
            telemetry={telemetry}
            currentTime={currentTime}
            onSeek={seekToTimestamp}
            liveEvalScore={liveEvalScore}
            activeGradedPlay={selectedGradedPlay}
          />

          {gameReview && (
            <TacticalGameReview
              review={gameReview}
              currentTime={currentTime}
              selectedPlayId={selectedGradedPlay?.id ?? null}
              onSelectPlay={setSelectedGradedPlay}
              onSeek={seekToTimestamp}
            />
          )}

          {/* Timelines Row */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Voronoi Pitch Control / 5s Rolling Possession Timeline */}
            <div className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F4F6]">
                    {timelineMetric === "voronoi"
                      ? "Spatial Pitch Control Timeline"
                      : timelineMetric === "xt"
                      ? "xT-Weighted Threat Control Timeline"
                      : "5s Rolling Possession Timeline"}
                  </h2>
                  <p className="mt-0.5 text-xs text-[#6B7280]">
                    Click any timestamp to seek the video playhead
                  </p>
                </div>
                <div className="inline-flex rounded-md border border-[#23262B] bg-[#0D0E10] p-0.5 text-[11px]">
                  <button
                    type="button"
                    onClick={() => setTimelineMetric("voronoi")}
                    className={`rounded px-2 py-0.5 font-medium transition ${
                      timelineMetric === "voronoi"
                        ? "bg-[#23262B] text-[#F3F4F6]"
                        : "text-[#6B7280] hover:text-[#9CA3AF]"
                    }`}
                  >
                    Territory
                  </button>
                  {hasXtData && (
                    <button
                      type="button"
                      onClick={() => setTimelineMetric("xt")}
                      className={`rounded px-2 py-0.5 font-medium transition ${
                        timelineMetric === "xt"
                          ? "bg-[#23262B] text-[#F3F4F6]"
                          : "text-[#6B7280] hover:text-[#9CA3AF]"
                      }`}
                    >
                      xT
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setTimelineMetric("possession")}
                    className={`rounded px-2 py-0.5 font-medium transition ${
                      timelineMetric === "possession"
                        ? "bg-[#23262B] text-[#F3F4F6]"
                        : "text-[#6B7280] hover:text-[#9CA3AF]"
                    }`}
                  >
                    Possession
                  </button>
                </div>
              </div>

              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={telemetry.possession_timeline}
                    margin={{ top: 6, right: 6, left: -12, bottom: 0 }}
                    onClick={(state) => {
                      const lbl = state?.activeLabel;
                      if (typeof lbl === "number" || typeof lbl === "string") {
                        seekToTimestamp(Number(lbl));
                      }
                    }}
                  >
                    <defs>
                      <linearGradient id="edTeamA" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor={TEAM_A_COLOR} stopOpacity={0.18} />
                        <stop offset="100%" stopColor={TEAM_A_COLOR} stopOpacity={0.0} />
                      </linearGradient>
                      <linearGradient id="edTeamB" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor={TEAM_B_COLOR} stopOpacity={0.16} />
                        <stop offset="100%" stopColor={TEAM_B_COLOR} stopOpacity={0.0} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2228" vertical={false} />
                    <XAxis
                      dataKey="timestamp_sec"
                      stroke="#6B7280"
                      tickLine={false}
                      axisLine={{ stroke: "#23262B" }}
                      tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                      tickFormatter={(v: number) => `${v}s`}
                    />
                    <YAxis
                      domain={[0, 100]}
                      stroke="#6B7280"
                      tickLine={false}
                      axisLine={false}
                      tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                      tickFormatter={(v: number) => `${v}%`}
                    />
                    <Tooltip content={<EditorialTooltip unit="%" />} />
                    <ReferenceLine x={Number(currentTime.toFixed(1))} stroke="#9CA3AF" strokeDasharray="3 3" />
                    <Area
                      type="monotone"
                      dataKey={
                        timelineMetric === "voronoi"
                          ? "team_a_voronoi_pct"
                          : timelineMetric === "xt"
                          ? "team_a_xt_pct"
                          : "team_a_possession_pct"
                      }
                      name="Team A"
                      stroke={TEAM_A_COLOR}
                      strokeWidth={1.5}
                      fill="url(#edTeamA)"
                      isAnimationActive={false}
                    />
                    <Area
                      type="monotone"
                      dataKey={
                        timelineMetric === "voronoi"
                          ? "team_b_voronoi_pct"
                          : timelineMetric === "xt"
                          ? "team_b_xt_pct"
                          : "team_b_possession_pct"
                      }
                      name="Team B"
                      stroke={TEAM_B_COLOR}
                      strokeWidth={1.5}
                      fill="url(#edTeamB)"
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Match Speed & Tempo Timeline */}
            <div className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
              <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F4F6]">
                    Match Speed &amp; Tempo
                  </h2>
                  <p className="mt-0.5 text-xs text-[#6B7280]">
                    Savitzky-Golay smoothed active player speed (km/h)
                  </p>
                </div>
                <div className="flex items-center gap-3 font-mono text-[11px]">
                  <span className="flex items-center gap-1.5 text-[#9CA3AF]">
                    <span className="h-2 w-2 rounded-full bg-[#F97316]" />
                    Peak
                  </span>
                  <span className="flex items-center gap-1.5 text-[#9CA3AF]">
                    <span className="h-2 w-2 rounded-full bg-[#22C55E]" />
                    Mean
                  </span>
                </div>
              </div>

              <div className="h-56 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={speedTimeline}
                    margin={{ top: 6, right: 6, left: -12, bottom: 0 }}
                    onClick={(state) => {
                      const lbl = state?.activeLabel;
                      if (typeof lbl === "number" || typeof lbl === "string") {
                        seekToTimestamp(Number(lbl));
                      }
                    }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#1F2228" vertical={false} />
                    <XAxis
                      dataKey="timestamp_sec"
                      stroke="#6B7280"
                      tickLine={false}
                      axisLine={{ stroke: "#23262B" }}
                      tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                      tickFormatter={(v: number) => `${v}s`}
                    />
                    <YAxis
                      domain={[0, 40]}
                      stroke="#6B7280"
                      tickLine={false}
                      axisLine={false}
                      tick={{ fontSize: 10, fontFamily: "JetBrains Mono, monospace" }}
                      tickFormatter={(v: number) => `${v} km/h`}
                      width={52}
                    />
                    <Tooltip content={<EditorialTooltip unit=" km/h" />} />
                    <ReferenceLine y={25.2} stroke="#6B7280" strokeDasharray="3 3" />
                    <Line
                      type="monotone"
                      dataKey="peak_speed_kmh"
                      name="Peak"
                      stroke={TEAM_B_COLOR}
                      strokeWidth={1.5}
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="avg_speed_kmh"
                      name="Mean"
                      stroke="#22C55E"
                      strokeWidth={1.5}
                      dot={false}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Bottom Row: Heatmap + Financial-Terminal Sprint Leaderboard */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Tactical Occupancy Heatmap / Pass Network */}
            <div className="rounded-lg border border-[#23262B] bg-[#141619] p-5 lg:col-span-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-sm font-semibold text-[#F3F4F6]">
                      {spatialView === "heatmap" ? "Tactical Occupancy Heatmap" : "Pass Network & Pack Rating"}
                    </h2>
                    <div className="inline-flex rounded border border-[#23262B] bg-[#0D0E10] p-0.5 text-[10px] font-mono">
                      <button
                        type="button"
                        onClick={() => setSpatialView("heatmap")}
                        className={`rounded px-1.5 py-0.5 transition ${
                          spatialView === "heatmap"
                            ? "bg-[#23262B] text-[#F3F4F6]"
                            : "text-[#6B7280] hover:text-[#9CA3AF]"
                        }`}
                      >
                        Heatmap
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setSpatialView("pass_network");
                          if (heatmapMode === "ball") setHeatmapMode("team_a");
                        }}
                        className={`rounded px-1.5 py-0.5 transition ${
                          spatialView === "pass_network"
                            ? "bg-[#23262B] text-[#F3F4F6]"
                            : "text-[#6B7280] hover:text-[#9CA3AF]"
                        }`}
                      >
                        Pass Network
                      </button>
                    </div>
                  </div>
                  <p className="mt-0.5 font-mono text-[11px] text-[#6B7280]">
                    {spatialView === "heatmap"
                      ? `${telemetry.heatmaps.grid_w}×${telemetry.heatmaps.grid_h} bins · σ = 1.4`
                      : activePassNetwork
                      ? `${activePassNetwork.total_passes} passes · ${activePassNetwork.total_defenders_bypassed} defenders bypassed`
                      : "Confirmed pass graph unavailable in this snapshot"}
                  </p>
                </div>

                <div className="inline-flex rounded-md border border-[#23262B] bg-[#0D0E10] p-0.5 text-xs">
                  {(
                    [
                      { id: "team_a", label: "Team A", color: TEAM_A_COLOR },
                      { id: "team_b", label: "Team B", color: TEAM_B_COLOR },
                      ...(spatialView === "heatmap"
                        ? [{ id: "ball" as const, label: "Ball", color: "#EAB308" }]
                        : []),
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setHeatmapMode(tab.id)}
                      className={`inline-flex items-center gap-1.5 rounded px-2.5 py-1 text-xs font-medium transition ${
                        heatmapMode === tab.id
                          ? "bg-[#23262B] text-[#F3F4F6]"
                          : "text-[#6B7280] hover:text-[#9CA3AF]"
                      }`}
                    >
                      <span
                        className="h-1.5 w-1.5 rounded-full"
                        style={{ backgroundColor: tab.color }}
                      />
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>

              {spatialView === "heatmap" ? (
                <PitchHeatmapCanvas
                  grid={
                    heatmapMode === "team_a"
                      ? telemetry.heatmaps.team_a
                      : heatmapMode === "team_b"
                      ? telemetry.heatmaps.team_b
                      : telemetry.heatmaps.ball
                  }
                  rgb={
                    heatmapMode === "team_a"
                      ? TEAM_A_RGB
                      : heatmapMode === "team_b"
                      ? TEAM_B_RGB
                      : undefined
                  }
                  pitchLengthM={pitchLengthM}
                  pitchWidthM={pitchWidthM}
                />
              ) : (
                <div className="relative overflow-hidden rounded-md border border-[#23262B] bg-[#0E1410] p-2">
                  {activePassNetwork && activePassNetwork.nodes.length > 0 ? (
                    <>
                      <svg
                        viewBox={`-4 -4 ${pitchLengthM + 8} ${pitchWidthM + 8}`}
                        className="block h-auto w-full"
                      >
                        <rect x={0} y={0} width={pitchLengthM} height={pitchWidthM} fill="#101812" />
                        <g stroke="rgba(229,231,235,0.28)" strokeWidth={0.35} fill="none">
                          <rect x={0} y={0} width={pitchLengthM} height={pitchWidthM} />
                          <line x1={pitchLengthM / 2} y1={0} x2={pitchLengthM / 2} y2={pitchWidthM} />
                          <circle cx={pitchLengthM / 2} cy={pitchWidthM / 2} r={Math.min(9.15, pitchWidthM * 0.14)} />
                        </g>
                        {activePassNetwork.edges.map((edge, idx) => {
                          const fromNode = activePassNetwork.nodes.find((n) => n.track_id === edge.from_track_id);
                          const toNode = activePassNetwork.nodes.find((n) => n.track_id === edge.to_track_id);
                          if (!fromNode || !toNode) return null;
                          const accent = heatmapMode === "team_b" ? TEAM_B_COLOR : TEAM_A_COLOR;
                          const isHovered =
                            hoveredEdge?.from_track_id === edge.from_track_id &&
                            hoveredEdge?.to_track_id === edge.to_track_id;
                          return (
                            <line
                              key={`e-${idx}`}
                              x1={fromNode.mean_x_m}
                              y1={fromNode.mean_y_m}
                              x2={toNode.mean_x_m}
                              y2={toNode.mean_y_m}
                              stroke={isHovered ? "#F3F4F6" : accent}
                              strokeOpacity={isHovered ? 0.95 : Math.min(0.85, 0.35 + edge.pass_count * 0.14)}
                              strokeWidth={Math.min(2.2, 0.45 + edge.pass_count * 0.3)}
                              onMouseEnter={() => {
                                setHoveredEdge(edge);
                                setHoveredNode(null);
                              }}
                              onMouseLeave={() => setHoveredEdge(null)}
                              className="cursor-pointer"
                            />
                          );
                        })}
                        {activePassNetwork.nodes.map((node) => {
                          const accent = heatmapMode === "team_b" ? TEAM_B_COLOR : TEAM_A_COLOR;
                          const r = Math.min(3.8, 1.8 + node.involvement_count * 0.28);
                          const lbl = node.jersey_number ? `${node.jersey_number}` : `${node.track_id}`;
                          return (
                            <g
                              key={`n-${node.track_id}`}
                              onMouseEnter={() => {
                                setHoveredNode(node);
                                setHoveredEdge(null);
                              }}
                              onMouseLeave={() => setHoveredNode(null)}
                              className="cursor-pointer"
                            >
                              <circle
                                cx={node.mean_x_m}
                                cy={node.mean_y_m}
                                r={r}
                                fill="#0D0E10"
                                stroke={accent}
                                strokeWidth={0.55}
                              />
                              <text
                                x={node.mean_x_m}
                                y={node.mean_y_m}
                                textAnchor="middle"
                                dominantBaseline="central"
                                fill="#F3F4F6"
                                fontSize={2.1}
                                fontFamily="JetBrains Mono, monospace"
                              >
                                {lbl}
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                      <div className="mt-2 flex min-h-[24px] items-center justify-between border-t border-[#1D2420] pt-2 font-mono text-[11px] tabular-nums text-[#9CA3AF]">
                        {hoveredEdge ? (
                          <span>
                            #{hoveredEdge.from_track_id} → #{hoveredEdge.to_track_id} · {hoveredEdge.pass_count}{" "}
                            pass{hoveredEdge.pass_count > 1 ? "es" : ""} · avg{" "}
                            {hoveredEdge.avg_defenders_bypassed.toFixed(1)} bypassed
                          </span>
                        ) : hoveredNode ? (
                          <span>
                            Node #{hoveredNode.jersey_number ?? hoveredNode.track_id} ·{" "}
                            {hoveredNode.involvement_count} involvements · ({hoveredNode.mean_x_m.toFixed(1)}m,{" "}
                            {hoveredNode.mean_y_m.toFixed(1)}m)
                          </span>
                        ) : (
                          <span>Hover any node or pass vector to inspect bypassed defenders</span>
                        )}
                      </div>
                    </>
                  ) : (
                    <div className="flex h-52 items-center justify-center font-mono text-xs text-[#6B7280]">
                      No confirmed pass links detected for {heatmapMode === "team_b" ? "Team B" : "Team A"} in this clip.
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* Financial-Terminal Sprint Leaderboard */}
            <div className="flex flex-col rounded-lg border border-[#23262B] bg-[#141619] p-5 lg:col-span-6">
              <div className="mb-4 flex items-baseline justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F4F6]">
                    Sprint &amp; Work-Rate Leaderboard
                  </h2>
                  <p className="mt-0.5 text-xs text-[#6B7280]">
                    Sustained 0.4s peak speeds (glitch-filtered, 36.5 km/h cap · officials excluded)
                  </p>
                </div>
                <span className="font-mono text-[11px] text-[#6B7280] tabular-nums">
                  {telemetry.sprint_leaderboard.length} active players
                </span>
              </div>

              {telemetry.sprint_leaderboard.length === 0 ? (
                <div className="flex flex-1 items-center justify-center rounded-md border border-[#23262B] bg-[#0D0E10] py-12 font-mono text-xs text-[#6B7280]">
                  No sprint telemetry recorded for this clip.
                </div>
              ) : (
                <div className="max-h-[340px] flex-1 overflow-auto rounded-md border border-[#23262B]">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="sticky top-0 z-10 border-b border-[#23262B] bg-[#0D0E10] font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
                      <tr>
                        <th className="px-3 py-2.5 font-medium">Track</th>
                        <th className="px-3 py-2.5 font-medium">Peak Speed</th>
                        <th className="px-3 py-2.5 text-right font-medium">Avg</th>
                        <th className="px-3 py-2.5 text-right font-medium">Dist</th>
                        <th className="px-3 py-2.5 text-right font-medium">Sprints</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1D2025] font-mono tabular-nums">
                      {telemetry.sprint_leaderboard.slice(0, 15).map((row) => {
                        const isTeamA = isTeamACode(row.team);
                        const barPct = Math.min(100, (row.max_speed_kmh / 36.5) * 100);
                        return (
                          <tr
                            key={row.track_id}
                            className="transition-colors hover:bg-[#1A1D22]"
                          >
                            <td className="whitespace-nowrap px-3 py-2.5">
                              <span className="inline-flex items-center gap-2">
                                <span
                                  className="h-2 w-0.5 rounded-full"
                                  style={{
                                    backgroundColor: isTeamA ? TEAM_A_COLOR : TEAM_B_COLOR,
                                  }}
                                />
                                <span className="font-medium text-[#F3F4F6]">
                                  #{String(row.jersey_number ?? row.track_id).padStart(2, "0")}
                                </span>
                                <span className="font-sans text-[11px] text-[#6B7280]">
                                  {row.role === "goalkeeper" ? "GK" : isTeamA ? "A" : "B"}
                                </span>
                              </span>
                            </td>
                            <td className="px-3 py-2.5">
                              <div className="flex items-center gap-2.5">
                                <span className="w-14 text-right font-medium text-[#F3F4F6]">
                                  {row.max_speed_kmh.toFixed(1)}
                                </span>
                                <div className="hidden h-1.5 w-20 overflow-hidden rounded-full bg-[#23262B] sm:block">
                                  <div
                                    className="h-full rounded-full"
                                    style={{
                                      width: `${barPct}%`,
                                      backgroundColor: isTeamA ? TEAM_A_COLOR : TEAM_B_COLOR,
                                    }}
                                  />
                                </div>
                              </div>
                            </td>
                            <td className="whitespace-nowrap px-3 py-2.5 text-right text-[#9CA3AF]">
                              {row.avg_speed_kmh.toFixed(1)}
                            </td>
                            <td className="whitespace-nowrap px-3 py-2.5 text-right text-[#9CA3AF]">
                              {row.total_distance_m.toFixed(1)}m
                            </td>
                            <td className="whitespace-nowrap px-3 py-2.5 text-right text-[#22C55E]">
                              {row.sprint_count}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </section>

          {tacticalEvents.length > 0 && (
            <section className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
              <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F4F6]">Tactical Events Log</h2>
                  <p className="mt-0.5 text-xs text-[#6B7280]">
                    Analytical geometry triggers (offside flags are positional indicators, not VAR rulings)
                  </p>
                </div>
                <span className="font-mono text-[11px] text-[#6B7280] tabular-nums">
                  {tacticalEvents.length} events
                </span>
              </div>
              <div className="divide-y divide-[#1D2025] rounded-md border border-[#23262B] bg-[#0D0E10]">
                {tacticalEvents.slice(0, 10).map((ev, idx) => {
                  const d = ev.details;
                  const summary =
                    ev.event_type === "offside_flag"
                      ? `Team ${String(d.team ?? "?")} #${String(d.attacker_track_id ?? "?")} past def line (${String(d.def_line_x_m ?? "?")}m, +${String(d.margin_m ?? "?")}m) · Positional indicator`
                      : ev.event_type === "press_trigger"
                      ? `Team ${String(d.pressing_team ?? "?")} press (${String(d.presser_count ?? 2)} pressers, min ${String(d.min_dist_m ?? "?")}m)`
                      : ev.event_type === "stoppage_proximity"
                      ? `Clash #${String(d.player_a_track_id ?? "?")} vs #${String(d.player_b_track_id ?? "?")} (${String(d.separation_m ?? "?")}m) · ${
                          d.ref_dist_m != null ? `Ref ${String(d.ref_dist_m)}m` : "Ref out of frame"
                        }`
                      : ev.event_type === "progressive_carry"
                      ? `Team ${String(d.team ?? "?")} #${String(d.track_id ?? "?")} carried +${String(d.gain_m ?? "?")}m (${String(d.start_x_m ?? "?")}m → ${String(d.end_x_m ?? "?")}m)`
                      : ev.event_type;
                  return (
                    <button
                      key={`ev-${ev.frame}-${idx}`}
                      type="button"
                      onClick={() => seekToTimestamp(Math.max(0, ev.timestamp_sec - 1.5))}
                      className="flex w-full items-center justify-between gap-3 px-3.5 py-2.5 text-left text-xs transition hover:bg-[#141619]"
                    >
                      <div className="flex items-center gap-3">
                        <span className="font-mono text-[11px] tabular-nums text-[#38BDF8]">
                          {ev.timestamp_sec.toFixed(1)}s
                        </span>
                        <span className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
                          {ev.event_type.replace("_", " ")}
                        </span>
                        <span className="text-[#D1D5DB]">{summary}</span>
                      </div>
                      <span className="font-mono text-[10px] text-[#6B7280]">Seek →</span>
                    </button>
                  );
                })}
              </div>
            </section>
          )}
        </>
      )}

      {telemetry && (
        <TacticalCardExporter
          open={cardExporterOpen}
          onClose={() => setCardExporterOpen(false)}
          videoElement={videoRef.current}
          telemetry={telemetry}
          currentTime={currentTime}
          matchTitle={matchTitle}
        />
      )}
    </div>
  );
};
