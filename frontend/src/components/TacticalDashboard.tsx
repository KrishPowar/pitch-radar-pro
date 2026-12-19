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
  ChevronLeft,
  ChevronRight,
  Download,
  FileJson,
  RotateCcw,
} from "lucide-react";
import {
  JobStatusResponse,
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
}

const PitchHeatmapCanvas: React.FC<PitchHeatmapCanvasProps> = ({ grid, rgb }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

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
      <div className="relative aspect-[105/68] w-full">
        {/* Matte Mowed FIFA Pitch Base */}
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
        </svg>

        <canvas
          ref={canvasRef}
          className="absolute inset-0 h-full w-full opacity-90"
          style={{ filter: "blur(6px)" }}
        />

        {/* Hairline Regulation Markings */}
        <svg viewBox="0 0 105 68" className="pointer-events-none absolute inset-0 h-full w-full">
          <g stroke="rgba(229,231,235,0.42)" strokeWidth={0.38} fill="none">
            <rect x={0.4} y={0.4} width={104.2} height={67.2} />
            <line x1={52.5} y1={0.4} x2={52.5} y2={67.6} />
            <circle cx={52.5} cy={34} r={9.15} />
            <circle cx={52.5} cy={34} r={0.45} fill="rgba(229,231,235,0.55)" />
            <rect x={0.4} y={13.84} width={16.1} height={40.32} />
            <rect x={88.5} y={13.84} width={16.1} height={40.32} />
            <rect x={0.4} y={24.84} width={5.1} height={18.32} />
            <rect x={99.5} y={24.84} width={5.1} height={18.32} />
            <circle cx={11} cy={34} r={0.38} fill="rgba(229,231,235,0.55)" />
            <circle cx={94} cy={34} r={0.38} fill="rgba(229,231,235,0.55)" />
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
      ? "LaLiga Broadcast Sequence — Interactive Match Showcase"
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
  const avgCompactness = telemetry
    ? Math.round(
        (telemetry.teams.team_a.avg_compactness_m2 + telemetry.teams.team_b.avg_compactness_m2) / 2
      )
    : 0;

  return (
    <div className="space-y-8">
      {/* Editorial Match Header */}
      <div className="flex flex-col justify-between gap-4 border-b border-[#23262B] pb-5 md:flex-row md:items-end">
        <div>
          <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.12em] text-[#6B7280]">
            <span>{mode === "demo" ? "Featured Showcase" : "Post-Match Report"}</span>
            <span>·</span>
            <span className="tabular-nums">
              {durationSec > 0 ? `${durationSec.toFixed(1)}s` : "—"} · {fps.toFixed(0)} fps · FIFA 105×68m
            </span>
          </div>
          <h1 className="mt-1.5 text-xl font-semibold tracking-tight text-[#F3F4F6] sm:text-2xl">
            {matchTitle}
          </h1>
          {telemetry && (
            <p className="mt-1 font-mono text-xs text-[#9CA3AF]">
              Model: {telemetry.metadata.model_source} · Calibration: {telemetry.metadata.calibration_mode} homography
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
          </div>
        </div>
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

      {telemetry && (
        <>
          {/* Editorial KPI Strip — 4 Borderless-Feel Columns Divided by Hairlines */}
          <section className="grid grid-cols-2 divide-y divide-[#23262B] border-y border-[#23262B] lg:grid-cols-4 lg:divide-x lg:divide-y-0">
            {/* Stat 1: Pitch Control */}
            <div className="py-5 pr-4 lg:pr-6">
              <div className="text-[11px] font-medium uppercase tracking-wider text-[#6B7280]">
                Voronoi Pitch Control
              </div>
              <div className="mt-2 flex items-baseline gap-2.5 font-mono tabular-nums">
                <span className="text-2xl font-semibold text-[#38BDF8]">
                  {telemetry.teams.team_a.avg_voronoi_control_pct.toFixed(1)}%
                </span>
                <span className="text-xs text-[#6B7280]">/</span>
                <span className="text-2xl font-semibold text-[#F97316]">
                  {telemetry.teams.team_b.avg_voronoi_control_pct.toFixed(1)}%
                </span>
              </div>
              <div className="mt-2.5 flex h-1 overflow-hidden rounded-full bg-[#23262B]">
                <div
                  style={{
                    width: `${telemetry.teams.team_a.avg_voronoi_control_pct}%`,
                    backgroundColor: TEAM_A_COLOR,
                  }}
                />
                <div
                  style={{
                    width: `${telemetry.teams.team_b.avg_voronoi_control_pct}%`,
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
                    Track #{topSprinter.track_id} ({topSprinter.team === "team_a" ? "Team A" : "Team B"}) ·{" "}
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
                <span className="text-2xl font-semibold text-[#F3F4F6]">
                  {avgCompactness.toLocaleString()}
                </span>
                <span className="text-xs text-[#6B7280]">m²</span>
              </div>
              <div className="mt-2.5 font-mono text-[11px] text-[#9CA3AF] tabular-nums">
                A {telemetry.teams.team_a.avg_compactness_m2.toFixed(0)} m² · B{" "}
                {telemetry.teams.team_b.avg_compactness_m2.toFixed(0)} m²
              </div>
            </div>
          </section>

          {/* Timelines Row */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            {/* Voronoi Pitch Control Timeline */}
            <div className="rounded-lg border border-[#23262B] bg-[#141619] p-5">
              <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F4F6]">
                    Spatial Pitch Control Timeline
                  </h2>
                  <p className="mt-0.5 text-xs text-[#6B7280]">
                    Click any timestamp to seek the video playhead
                  </p>
                </div>
                <div className="flex items-center gap-3 font-mono text-[11px]">
                  <span className="flex items-center gap-1.5 text-[#9CA3AF]">
                    <span className="h-2 w-2 rounded-full bg-[#38BDF8]" />
                    Team A
                  </span>
                  <span className="flex items-center gap-1.5 text-[#9CA3AF]">
                    <span className="h-2 w-2 rounded-full bg-[#F97316]" />
                    Team B
                  </span>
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
                      dataKey="team_a_voronoi_pct"
                      name="Team A"
                      stroke={TEAM_A_COLOR}
                      strokeWidth={1.5}
                      fill="url(#edTeamA)"
                      isAnimationActive={false}
                    />
                    <Area
                      type="monotone"
                      dataKey="team_b_voronoi_pct"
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
            {/* Tactical Occupancy Heatmap */}
            <div className="rounded-lg border border-[#23262B] bg-[#141619] p-5 lg:col-span-6">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F4F6]">
                    Tactical Occupancy Heatmap
                  </h2>
                  <p className="mt-0.5 font-mono text-[11px] text-[#6B7280]">
                    {telemetry.heatmaps.grid_w}×{telemetry.heatmaps.grid_h} bins · σ = 1.4
                  </p>
                </div>

                <div className="inline-flex rounded-md border border-[#23262B] bg-[#0D0E10] p-0.5 text-xs">
                  {(
                    [
                      { id: "team_a", label: "Team A", color: TEAM_A_COLOR },
                      { id: "team_b", label: "Team B", color: TEAM_B_COLOR },
                      { id: "ball", label: "Ball", color: "#EAB308" },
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
              />
            </div>

            {/* Financial-Terminal Sprint Leaderboard */}
            <div className="flex flex-col rounded-lg border border-[#23262B] bg-[#141619] p-5 lg:col-span-6">
              <div className="mb-4 flex items-baseline justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-[#F3F4F6]">
                    Sprint &amp; Work-Rate Leaderboard
                  </h2>
                  <p className="mt-0.5 text-xs text-[#6B7280]">
                    Top tracked players by peak speed (physical cap 38.0 km/h)
                  </p>
                </div>
                <span className="font-mono text-[11px] text-[#6B7280] tabular-nums">
                  {telemetry.sprint_leaderboard.length} tracks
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
                        const isTeamA = row.team === "team_a";
                        const barPct = Math.min(100, (row.max_speed_kmh / 38) * 100);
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
                                  #{String(row.track_id).padStart(2, "0")}
                                </span>
                                <span className="font-sans text-[11px] text-[#6B7280]">
                                  {isTeamA ? "A" : "B"}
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
        </>
      )}
    </div>
  );
};
