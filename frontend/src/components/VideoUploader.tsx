import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  ArrowLeft,
  ArrowUpRight,
  Film,
  RefreshCw,
  Terminal,
  Trash2,
  UploadCloud,
} from "lucide-react";
import {
  JobStatusResponse,
  PitchDimensionsConfig,
  PitchPreset,
  UploadResponse,
  deleteJob,
  uploadVideo,
} from "../api/client";

interface VideoUploaderProps {
  backendOnline: boolean;
  cudaAvailable?: boolean;
  checkingBackend?: boolean;
  configuredApiBase?: string;
  onRetryConnection?: () => void;
  onUploaded: (response: UploadResponse) => void;
  onReturnToShowcase: () => void;
  recentJobs: JobStatusResponse[];
  onOpenCompletedJob: (job: JobStatusResponse) => void;
  onRefreshJobs: () => void;
  pitchDimensions?: PitchDimensionsConfig;
  onPitchDimensionsChange?: (next: PitchDimensionsConfig) => void;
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

interface LocalPreviewMeta {
  url: string;
  name: string;
  sizeMb: number;
  durationSec: number | null;
  width: number | null;
  height: number | null;
}

export const VideoUploader: React.FC<VideoUploaderProps> = ({
  backendOnline,
  cudaAvailable = false,
  checkingBackend = false,
  configuredApiBase = "",
  onRetryConnection,
  onUploaded,
  onReturnToShowcase,
  recentJobs,
  onOpenCompletedJob,
  onRefreshJobs,
  pitchDimensions,
  onPitchDimensionsChange,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<LocalPreviewMeta | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    return () => {
      if (preview?.url) URL.revokeObjectURL(preview.url);
    };
  }, [preview?.url]);

  // Honest notice when running on GitHub Pages or while a remote free-tier container wakes up
  if (!backendOnline) {
    const hasRemoteBackend = configuredApiBase.length > 0;
    return (
      <div className="mx-auto max-w-2xl rounded-lg border border-[#23262B] bg-[#141619] p-7">
        <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-[0.12em] text-[#6B7280]">
          <Terminal className="h-3.5 w-3.5" />
          <span>{hasRemoteBackend ? "Remote CV Engine" : "Static Showcase Mode"}</span>
        </div>
        <h2 className="mt-2 text-lg font-semibold text-[#F3F4F6]">
          {hasRemoteBackend
            ? checkingBackend
              ? "Connecting to live FastAPI inference server..."
              : "Live inference backend is currently waking up or unreachable"
            : "Live GPU inference runs locally or via self-hosted FastAPI"}
        </h2>
        <p className="mt-2 text-sm leading-relaxed text-[#9CA3AF]">
          {hasRemoteBackend
            ? "Free-tier cloud containers spin down after inactivity and take ~15–30 seconds to wake. Retry below, or explore the pre-computed LaLiga Match Showcase right away."
            : "GitHub Pages serves the interactive Match Showcase statically without a server-side GPU. To upload and analyze your own 15–30 second broadcast clips with YOLOv11, ByteTrack, and RANSAC homography, start the local stack in two commands:"}
        </p>

        {!hasRemoteBackend && (
          <div className="mt-5 space-y-2 rounded-md border border-[#23262B] bg-[#0D0E10] p-4 font-mono text-xs text-[#D1D5DB]">
            <div>
              <span className="text-[#6B7280]"># 1. Start FastAPI CV engine</span>
            </div>
            <div>cd backend &amp;&amp; uvicorn app.main:app --port 8000</div>
            <div className="pt-2">
              <span className="text-[#6B7280]"># 2. Start React telemetry client</span>
            </div>
            <div>cd frontend &amp;&amp; npm run dev</div>
          </div>
        )}

        <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-[#23262B] pt-5">
          <div className="flex flex-wrap items-center gap-2">
            {hasRemoteBackend && onRetryConnection && (
              <button
                type="button"
                disabled={checkingBackend}
                onClick={onRetryConnection}
                className="inline-flex items-center gap-1.5 rounded-md bg-[#F3F4F6] px-4 py-2 text-xs font-semibold text-[#0D0E10] transition hover:bg-white disabled:opacity-60"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${checkingBackend ? "animate-spin" : ""}`} />
                {checkingBackend ? "Checking..." : "Retry Connection"}
              </button>
            )}
            <button
              type="button"
              onClick={onReturnToShowcase}
              className={`inline-flex items-center gap-1.5 rounded-md px-4 py-2 text-xs font-semibold transition ${
                hasRemoteBackend
                  ? "border border-[#23262B] bg-[#0D0E10] text-[#F3F4F6] hover:bg-[#1A1D22]"
                  : "bg-[#F3F4F6] text-[#0D0E10] hover:bg-white"
              }`}
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Return to Interactive Match Showcase
            </button>
          </div>

          <a
            href="https://github.com/KrishPowar/pitch-radar-pro"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs font-medium text-[#9CA3AF] transition hover:text-[#F3F4F6]"
          >
            View 2-command setup on GitHub
            <ArrowUpRight className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>
    );
  }

  const handleSelectFile = (file: File) => {
    setError(null);
    const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
    if (!["mp4", "mov", "avi", "mkv", "webm", "m4v"].includes(ext)) {
      setError("Unsupported file format. Upload MP4, MOV, MKV, WebM, or AVI.");
      return;
    }
    if (file.size > 50 * 1024 * 1024) {
      setError("File exceeds the 50 MB upload limit.");
      return;
    }

    if (preview?.url) URL.revokeObjectURL(preview.url);
    const objectUrl = URL.createObjectURL(file);
    setSelectedFile(file);
    setPreview({
      url: objectUrl,
      name: file.name,
      sizeMb: Number((file.size / (1024 * 1024)).toFixed(2)),
      durationSec: null,
      width: null,
      height: null,
    });
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleSelectFile(file);
  };

  const handleUploadSubmit = async () => {
    if (!selectedFile) return;
    setUploading(true);
    setUploadPct(0);
    setError(null);
    try {
      const response = await uploadVideo(selectedFile, setUploadPct);
      onUploaded(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteJob = async (jobId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await deleteJob(jobId);
      onRefreshJobs();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete job.");
    }
  };

  const completedJobs = recentJobs.filter((j) => j.status === "completed");

  return (
    <div className="space-y-8">
      <div className="rounded-lg border border-[#23262B] bg-[#141619] p-6">
        <div className="mb-5 flex flex-wrap items-baseline justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-[#F3F4F6]">Upload Broadcast Clip</h2>
            <p className="mt-0.5 text-xs text-[#9CA3AF]">
              15–30 second wide tactical angle recommended. Hard limits: 50 MB max size, 60s max duration.
            </p>
            {!cudaAvailable && (
              <p className="mt-1 font-mono text-[11px] tabular-nums text-[#6B7280]">
                {preview?.durationSec
                  ? `Estimated hosted CPU runtime for this ${preview.durationSec.toFixed(1)}s clip: ${formatCpuEstimate(preview.durationSec)}.`
                  : "CPU processing takes roughly 1–2 min for a 15s clip (longer clips scale up to ~4–6 min)."}
              </p>
            )}
          </div>
          <span className="font-mono text-[11px] text-[#6B7280]">
            MP4 / MOV / MKV · Magic-byte verified
          </span>
        </div>

        {pitchDimensions && onPitchDimensionsChange && (
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#23262B] bg-[#0D0E10] px-3.5 py-2 text-xs">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[#6B7280]">
              Pitch Preset
            </span>
            <div className="flex flex-wrap items-center gap-1">
              {(
                [
                  { id: "11v11", l: 105, w: 68, label: "11v11 (105×68m)" },
                  { id: "7v7", l: 60, w: 40, label: "7v7 (60×40m)" },
                  { id: "5v5", l: 40, w: 20, label: "5v5 (40×20m)" },
                  { id: "custom", l: pitchDimensions.length_m, w: pitchDimensions.width_m, label: "Custom" },
                ] as { id: PitchPreset; l: number; w: number; label: string }[]
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onPitchDimensionsChange({ preset: opt.id, length_m: opt.l, width_m: opt.w })}
                  className={`rounded px-2 py-0.5 font-mono text-[11px] transition ${
                    pitchDimensions.preset === opt.id
                      ? "bg-[#23262B] text-[#F3F4F6]"
                      : "text-[#6B7280] hover:text-[#9CA3AF]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        )}

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => !uploading && inputRef.current?.click()}
          className={`cursor-pointer rounded-md border border-dashed px-6 py-12 text-center transition ${
            isDragging
              ? "border-[#38BDF8] bg-[#38BDF8]/5"
              : "border-[#2F333B] bg-[#0D0E10] hover:border-[#4B5563]"
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept="video/mp4,video/quicktime,video/x-matroska,video/webm,.mp4,.mov,.avi,.mkv"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) handleSelectFile(f);
            }}
          />
          <UploadCloud className="mx-auto h-7 w-7 text-[#6B7280]" />
          <p className="mt-3 text-sm font-medium text-[#F3F4F6]">
            Drop a broadcast clip here, or{" "}
            <span className="underline decoration-[#6B7280] underline-offset-4">select a file</span>
          </p>
          <p className="mt-1 font-mono text-[11px] text-[#6B7280]">
            Frame 1 is extracted automatically for homography calibration · Auto-purged after 60 min
          </p>
        </div>

        {preview && (
          <div className="mt-5 grid grid-cols-1 gap-5 rounded-md border border-[#23262B] bg-[#0D0E10] p-4 lg:grid-cols-12">
            <div className="overflow-hidden rounded border border-[#23262B] bg-black lg:col-span-5">
              <video
                src={preview.url}
                controls
                muted
                playsInline
                onLoadedMetadata={(e) => {
                  const vid = e.currentTarget;
                  setPreview((prev) =>
                    prev
                      ? {
                          ...prev,
                          durationSec: Number(vid.duration.toFixed(1)),
                          width: vid.videoWidth,
                          height: vid.videoHeight,
                        }
                      : prev
                  );
                }}
                className="h-44 w-full object-contain"
              />
            </div>

            <div className="flex flex-col justify-between lg:col-span-7">
              <div>
                <div className="flex items-center gap-2">
                  <Film className="h-4 w-4 text-[#9CA3AF]" />
                  <span className="truncate text-sm font-medium text-[#F3F4F6]">{preview.name}</span>
                </div>

                <div className="mt-4 grid grid-cols-3 divide-x divide-[#23262B] border-y border-[#23262B] py-3 font-mono tabular-nums">
                  <div className="pr-3">
                    <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Resolution</div>
                    <div className="mt-1 text-sm text-[#F3F4F6]">
                      {preview.width && preview.height ? `${preview.width}×${preview.height}` : "—"}
                    </div>
                  </div>
                  <div className="px-3">
                    <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Duration</div>
                    <div className="mt-1 text-sm text-[#F3F4F6]">
                      {preview.durationSec !== null ? `${preview.durationSec}s` : "—"}
                    </div>
                  </div>
                  <div className="pl-3">
                    <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Size</div>
                    <div className="mt-1 text-sm text-[#F3F4F6]">{preview.sizeMb} MB</div>
                  </div>
                </div>
              </div>

              <div className="mt-4 space-y-3">
                {uploading && (
                  <div>
                    <div className="mb-1 flex justify-between font-mono text-[11px] text-[#9CA3AF] tabular-nums">
                      <span>Uploading &amp; verifying signature...</span>
                      <span>{uploadPct}%</span>
                    </div>
                    <div className="h-1 overflow-hidden rounded-full bg-[#23262B]">
                      <div
                        className="h-full bg-[#38BDF8] transition-all duration-150"
                        style={{ width: `${uploadPct}%` }}
                      />
                    </div>
                  </div>
                )}

                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    disabled={uploading}
                    onClick={() => {
                      setSelectedFile(null);
                      setPreview(null);
                      setError(null);
                    }}
                    className="rounded-md border border-[#23262B] px-3.5 py-1.5 text-xs font-medium text-[#9CA3AF] transition hover:text-[#F3F4F6] disabled:opacity-50"
                  >
                    Clear
                  </button>
                  <button
                    type="button"
                    disabled={uploading}
                    onClick={handleUploadSubmit}
                    className="rounded-md bg-[#F3F4F6] px-4 py-1.5 text-xs font-semibold text-[#0D0E10] transition hover:bg-white disabled:opacity-60"
                  >
                    {uploading ? "Uploading..." : "Extract Frame 1 & Continue"}
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

        {error && (
          <div className="mt-4 flex items-center gap-2 rounded-md border border-red-900/60 bg-red-950/30 px-3.5 py-2.5 text-xs text-red-200">
            <AlertCircle className="h-4 w-4 shrink-0 text-red-400" />
            <span>{error}</span>
          </div>
        )}
      </div>

      {completedJobs.length > 0 && (
        <div>
          <h3 className="mb-3 text-xs font-semibold uppercase tracking-wider text-[#6B7280]">
            Recent Local Analyses
          </h3>
          <div className="divide-y divide-[#23262B] overflow-hidden rounded-lg border border-[#23262B] bg-[#141619]">
            {completedJobs.slice(0, 6).map((job) => (
              <div
                key={job.job_id}
                onClick={() => onOpenCompletedJob(job)}
                className="flex cursor-pointer items-center justify-between px-4 py-3 transition hover:bg-[#1A1D22]"
              >
                <div className="min-w-0 pr-4">
                  <div className="truncate text-sm font-medium text-[#F3F4F6]">
                    {job.video_meta.filename}
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-[#6B7280] tabular-nums">
                    {job.video_meta.width}×{job.video_meta.height} · {job.video_meta.duration_sec.toFixed(1)}s ·{" "}
                    {job.video_meta.fps.toFixed(0)} fps
                  </div>
                </div>
                <button
                  type="button"
                  title="Delete analysis"
                  onClick={(e) => handleDeleteJob(job.job_id, e)}
                  className="rounded p-1.5 text-[#6B7280] transition hover:bg-[#23262B] hover:text-red-400"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
