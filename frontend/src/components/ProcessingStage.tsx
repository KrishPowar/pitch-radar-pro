import React, { useEffect, useState } from "react";
import { AlertTriangle, Check, Loader2, RotateCcw } from "lucide-react";
import { JobStatusResponse, PipelineStage, fetchJobStatus } from "../api/client";

interface ProcessingStageProps {
  jobId: string;
  initialStatus: JobStatusResponse;
  cudaAvailable?: boolean;
  onCompleted: (finalStatus: JobStatusResponse) => void;
  onBackToConfigure: () => void;
}

function formatCpuEstimate(durationSec: number): string {
  const lowSec = Math.max(15, Math.round(durationSec * 6));
  const highSec = Math.max(30, Math.round(durationSec * 10));
  if (highSec < 90) {
    return `~${lowSec}–${highSec}s`;
  }
  const lowMin = Math.max(1, Math.floor(lowSec / 60));
  const highMin = Math.max(lowMin + 1, Math.ceil(highSec / 60));
  return `~${lowMin}–${highMin} min`;
}

const ORDERED_STAGES: { id: PipelineStage; label: string }[] = [
  { id: "detection", label: "YOLO + ByteTrack" },
  { id: "team_classification", label: "Team K-Means" },
  { id: "analytics", label: "Tactical Analytics" },
  { id: "rendering", label: "Split-Screen Render" },
  { id: "encoding", label: "H.264 Export" },
  { id: "done", label: "Complete" },
];

function stageRank(stage: PipelineStage): number {
  if (stage === "idle" || stage === "queued") return -1;
  if (stage === "homography") return 0;
  return ORDERED_STAGES.findIndex((s) => s.id === stage);
}

function formatEta(seconds: number | null): string {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) return "—";
  if (seconds < 1) return "< 1s";
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
}

export const ProcessingStage: React.FC<ProcessingStageProps> = ({
  jobId,
  initialStatus,
  cudaAvailable = false,
  onCompleted,
  onBackToConfigure,
}) => {
  const [status, setStatus] = useState<JobStatusResponse>(initialStatus);
  const [pollError, setPollError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let timerId: number | undefined;

    const poll = async () => {
      try {
        const latest = await fetchJobStatus(jobId);
        if (cancelled) return;
        setStatus(latest);
        setPollError(null);
        if (latest.status === "completed") {
          onCompleted(latest);
          return;
        }
        if (latest.status === "failed") return;
      } catch (err) {
        if (!cancelled) {
          setPollError(err instanceof Error ? err.message : "Lost connection to backend.");
        }
      }
      if (!cancelled) timerId = window.setTimeout(poll, 750);
    };

    poll();
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [jobId, onCompleted]);

  const currentRank = stageRank(status.stage);
  const isFailed = status.status === "failed";

  return (
    <div className="mx-auto max-w-3xl rounded-lg border border-[#23262B] bg-[#141619] p-6">
      <div className="flex flex-wrap items-baseline justify-between gap-4">
        <div>
          <p className="font-mono text-[11px] uppercase tracking-[0.12em] text-[#6B7280]">
            {isFailed ? "Execution Halted" : "Pipeline Running"}
          </p>
          <h2 className="mt-1 text-lg font-semibold text-[#F3F4F6]">
            {status.video_meta.filename}
          </h2>
        </div>
        <div className="font-mono text-2xl font-semibold text-[#F3F4F6] tabular-nums">
          {status.progress_pct.toFixed(1)}%
        </div>
      </div>

      <div className="mt-4 h-1.5 overflow-hidden rounded-full bg-[#23262B]">
        <div
          className={`h-full transition-all duration-300 ${isFailed ? "bg-red-500" : "bg-[#38BDF8]"}`}
          style={{ width: `${Math.max(2, Math.min(100, status.progress_pct))}%` }}
        />
      </div>

      {!cudaAvailable && !isFailed && (
        <p className="mt-2.5 font-mono text-[11px] tabular-nums text-[#6B7280]">
          Hosted CPU processing for {status.video_meta.duration_sec.toFixed(1)}s footage typically takes{" "}
          {formatCpuEstimate(status.video_meta.duration_sec)}.
        </p>
      )}

      {/* Monospace Metrics */}
      <div className="mt-5 grid grid-cols-3 divide-x divide-[#23262B] border-y border-[#23262B] py-3.5 font-mono tabular-nums">
        <div className="pr-4">
          <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Frames</div>
          <div className="mt-1 text-sm text-[#F3F4F6]">
            {status.current_frame} / {status.total_frames}
          </div>
        </div>
        <div className="px-4">
          <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Throughput</div>
          <div className="mt-1 text-sm text-[#F3F4F6]">
            {status.fps_processing > 0 ? `${status.fps_processing.toFixed(1)} fps` : "Warming up"}
          </div>
        </div>
        <div className="pl-4">
          <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">ETA</div>
          <div className="mt-1 text-sm text-[#F3F4F6]">{formatEta(status.eta_seconds)}</div>
        </div>
      </div>

      {/* Stage List */}
      <div className="mt-5 grid grid-cols-2 gap-2 sm:grid-cols-3">
        {ORDERED_STAGES.map((s, idx) => {
          const isDone = !isFailed && (currentRank > idx || status.status === "completed");
          const isActive = !isFailed && currentRank === idx && status.status !== "completed";
          return (
            <div
              key={s.id}
              className={`flex items-center justify-between rounded-md border px-3 py-2 text-xs ${
                isDone
                  ? "border-[#23262B] bg-[#0D0E10] text-[#F3F4F6]"
                  : isActive
                  ? "border-[#38BDF8]/60 bg-[#0D0E10] text-[#F3F4F6]"
                  : "border-[#23262B] bg-[#0D0E10]/40 text-[#6B7280]"
              }`}
            >
              <span>{s.label}</span>
              {isDone ? (
                <Check className="h-3.5 w-3.5 text-[#22C55E]" />
              ) : isActive ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-[#38BDF8]" />
              ) : (
                <span className="font-mono text-[10px]">0{idx + 1}</span>
              )}
            </div>
          );
        })}
      </div>

      {(isFailed || pollError) && (
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-md border border-red-900/60 bg-red-950/30 px-4 py-3 text-xs text-red-200">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
            <span>{status.error_message || pollError}</span>
          </div>
          <button
            type="button"
            onClick={onBackToConfigure}
            className="inline-flex items-center gap-1 rounded border border-red-800 px-3 py-1 text-xs font-medium text-red-100 hover:bg-red-900/40"
          >
            <RotateCcw className="h-3 w-3" />
            Back to Calibration
          </button>
        </div>
      )}
    </div>
  );
};
