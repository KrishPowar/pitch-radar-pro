import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle, ArrowLeft } from "lucide-react";
import {
  API_BASE,
  CalibrationConfig,
  HealthResponse,
  JobStatusResponse,
  PitchDimensionsConfig,
  RenderLayerConfig,
  UploadResponse,
  fetchHealth,
  fetchJobs,
  shouldProbeLiveBackend,
  startProcessing,
} from "./api/client";
import { EvolutionExplorer } from "./components/EvolutionExplorer";
import { LayerToggles } from "./components/LayerToggles";
import { Methodology } from "./components/Methodology";
import { PitchCalibrator } from "./components/PitchCalibrator";
import { ProcessingStage } from "./components/ProcessingStage";
import { TacticalDashboard } from "./components/TacticalDashboard";
import { TargetCurveLab } from "./components/TargetCurveLab";
import { VideoUploader } from "./components/VideoUploader";
import { WhatIfLab } from "./components/WhatIfLab";

type NavTab = "analysis" | "evolution" | "whatif" | "target" | "upload" | "methodology";
type UploadFlowStep = "select" | "configure" | "processing";

const DEFAULT_LAYERS: RenderLayerConfig = {
  voronoi: true,
  passing_lanes: true,
  team_hulls: true,
  speed_tags: true,
  broadcast_ellipses: true,
  ball_trail: true,
  velocity_arrows: true,
  officials: false,
  offside_line: false,
  tactical_zones: false,
  busquets_lens: false,
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTab>("analysis");
  const [uploadStep, setUploadStep] = useState<UploadFlowStep>("select");

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [checkingBackend, setCheckingBackend] = useState<boolean>(false);
  const [recentJobs, setRecentJobs] = useState<JobStatusResponse[]>([]);

  const [uploadedJob, setUploadedJob] = useState<UploadResponse | null>(null);
  const [activeJobStatus, setActiveJobStatus] = useState<JobStatusResponse | null>(null);
  const [dashboardMode, setDashboardMode] = useState<"demo" | "live">("demo");

  const [calibration, setCalibration] = useState<CalibrationConfig>({
    mode: "auto",
    image_points: [],
    pitch_points: [],
  });
  const [pitchDimensions, setPitchDimensions] = useState<PitchDimensionsConfig>({
    preset: "11v11",
    length_m: 105,
    width_m: 68,
  });
  const [layers, setLayers] = useState<RenderLayerConfig>(DEFAULT_LAYERS);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);

  const loadJobs = useCallback(() => {
    fetchJobs()
      .then(setRecentJobs)
      .catch(() => {
        // Silent in offline/showcase mode
      });
  }, []);

  const probeBackend = useCallback(() => {
    if (!shouldProbeLiveBackend()) {
      setBackendOnline(false);
      setCheckingBackend(false);
      return;
    }

    setCheckingBackend(true);
    const timeoutMs = API_BASE.length > 0 ? 8000 : 1200;
    fetchHealth(timeoutMs)
      .then((res) => {
        setHealth(res);
        setBackendOnline(true);
        loadJobs();
      })
      .catch(() => {
        setBackendOnline(false);
        setDashboardMode("demo");
      })
      .finally(() => {
        setCheckingBackend(false);
      });
  }, [loadJobs]);

  useEffect(() => {
    probeBackend();
  }, [probeBackend]);

  const handleUploaded = (res: UploadResponse) => {
    setUploadedJob(res);
    setCalibration({
      mode: "auto",
      image_points: res.suggested_calibration.image_points,
      pitch_points: res.suggested_calibration.pitch_points,
    });
    setStartError(null);
    setUploadStep("configure");
  };

  const handleLaunchPipeline = async () => {
    if (!uploadedJob) return;
    if (
      calibration.mode === "manual" &&
      (calibration.image_points.length < 4 || calibration.pitch_points.length < 4)
    ) {
      setStartError(
        "Manual calibration requires 4 paired landmarks, or choose Skip / Auto-Estimate."
      );
      return;
    }

    if (
      pitchDimensions.length_m < 20 ||
      pitchDimensions.length_m > 120 ||
      pitchDimensions.width_m < 15 ||
      pitchDimensions.width_m > 90
    ) {
      setStartError("Custom pitch bounds must satisfy length 20–120m and width 15–90m.");
      return;
    }

    setStarting(true);
    setStartError(null);
    try {
      const statusRes = await startProcessing(uploadedJob.job_id, {
        calibration,
        layers,
        pitch_dimensions: pitchDimensions,
      });
      setActiveJobStatus(statusRes);
      setUploadStep("processing");
    } catch (err) {
      setStartError(err instanceof Error ? err.message : "Failed to start processing.");
    } finally {
      setStarting(false);
    }
  };

  const handleCompleted = useCallback(
    (finalStatus: JobStatusResponse) => {
      setActiveJobStatus(finalStatus);
      setDashboardMode("live");
      setUploadStep("select");
      setActiveTab("analysis");
      loadJobs();
    },
    [loadJobs]
  );

  const handleOpenCompletedJob = (job: JobStatusResponse) => {
    setActiveJobStatus(job);
    setUploadedJob({
      job_id: job.job_id,
      status: job.status,
      video_meta: job.video_meta,
      preview_frame_url: job.preview_frame_url,
      suggested_calibration: { mode: "auto", image_points: [], pitch_points: [] },
    });
    setDashboardMode("live");
    setActiveTab("analysis");
  };

  const navItems: { id: NavTab; label: string }[] = [
    { id: "analysis", label: "Match Analysis" },
    { id: "evolution", label: "Evolution & DNA" },
    { id: "whatif", label: "What-If Lab" },
    { id: "target", label: "Target Curve" },
    { id: "upload", label: "Upload Clip" },
    { id: "methodology", label: "Methodology" },
  ];

  return (
    <div className="min-h-screen bg-[#0D0E10] text-[#F3F4F6]">
      {/* Understated Editorial Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-[#23262B] bg-[#0D0E10]">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
          {/* Left: Clean Wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab("analysis")}
            className="text-sm font-semibold tracking-tight text-[#F3F4F6] transition hover:text-white"
          >
            PitchRadar
          </button>

          {/* Center: Desktop Text Tabs */}
          <nav className="hidden h-full items-center gap-6 sm:flex">
            {navItems.map((tab) => {
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  className={`relative flex h-full items-center text-xs font-medium transition ${
                    isActive ? "text-[#F3F4F6]" : "text-[#6B7280] hover:text-[#9CA3AF]"
                  }`}
                >
                  {tab.label}
                  {isActive && (
                    <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[#F3F4F6]" />
                  )}
                </button>
              );
            })}
          </nav>

          {/* Right: Minimal Status Indicator */}
          <div className="flex items-center gap-2 font-mono text-[11px] text-[#9CA3AF]">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                backendOnline
                  ? "bg-[#22C55E]"
                  : checkingBackend
                  ? "bg-[#F97316]"
                  : "bg-[#38BDF8]"
              }`}
            />
            <span>
              {backendOnline && health
                ? health.cuda_available
                  ? `Live · ${health.gpu_name ?? "CUDA"}`
                  : `Live · ${health.device.toUpperCase()}`
                : checkingBackend
                ? "Waking Engine..."
                : "Interactive Showcase"}
            </span>
          </div>
        </div>

        {/* Mobile Tab Strip */}
        <nav className="flex overflow-x-auto border-t border-[#23262B] px-3 sm:hidden">
          {navItems.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`relative shrink-0 px-3 py-2.5 text-center text-xs font-medium whitespace-nowrap ${
                  isActive ? "text-[#F3F4F6]" : "text-[#6B7280]"
                }`}
              >
                {tab.label}
                {isActive && (
                  <span className="absolute bottom-0 left-2 right-2 h-[2px] bg-[#F3F4F6]" />
                )}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Main Editorial Container */}
      <main className="mx-auto max-w-7xl px-4 py-7 sm:px-6 sm:py-9">
        {activeTab === "analysis" && (
          <TacticalDashboard
            mode={dashboardMode}
            job={dashboardMode === "live" && activeJobStatus ? activeJobStatus : undefined}
            onStartNewAnalysis={() => {
              setUploadStep("select");
              setActiveTab("upload");
            }}
            onReconfigureJob={
              dashboardMode === "live" && uploadedJob
                ? () => {
                    setUploadStep("configure");
                    setActiveTab("upload");
                  }
                : undefined
            }
          />
        )}

        {activeTab === "evolution" && (
          <EvolutionExplorer
            backendOnline={backendOnline}
            dashboardMode={dashboardMode}
            activeJob={dashboardMode === "live" ? activeJobStatus : null}
          />
        )}

        {activeTab === "whatif" && <WhatIfLab backendOnline={backendOnline} />}

        {activeTab === "target" && (
          <TargetCurveLab
            backendOnline={backendOnline}
            dashboardMode={dashboardMode}
            activeJob={dashboardMode === "live" ? activeJobStatus : null}
          />
        )}

        {activeTab === "upload" && (
          <>
            {uploadStep === "select" && (
              <VideoUploader
                backendOnline={backendOnline}
                cudaAvailable={Boolean(health?.cuda_available)}
                checkingBackend={checkingBackend}
                configuredApiBase={API_BASE}
                onRetryConnection={probeBackend}
                onUploaded={handleUploaded}
                onReturnToShowcase={() => {
                  setDashboardMode("demo");
                  setActiveTab("analysis");
                }}
                recentJobs={recentJobs}
                onOpenCompletedJob={handleOpenCompletedJob}
                onRefreshJobs={loadJobs}
                pitchDimensions={pitchDimensions}
                onPitchDimensionsChange={setPitchDimensions}
              />
            )}

            {uploadStep === "configure" && uploadedJob && (
              <div className="space-y-6">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => setUploadStep("select")}
                    className="inline-flex items-center gap-1.5 text-xs font-medium text-[#9CA3AF] transition hover:text-[#F3F4F6]"
                  >
                    <ArrowLeft className="h-3.5 w-3.5" />
                    Choose another clip
                  </button>
                  <span className="font-mono text-xs text-[#6B7280] tabular-nums">
                    {uploadedJob.video_meta.filename} · {uploadedJob.video_meta.width}×
                    {uploadedJob.video_meta.height} · {uploadedJob.video_meta.duration_sec.toFixed(1)}s
                  </span>
                </div>

                <PitchCalibrator
                  jobId={uploadedJob.job_id}
                  videoMeta={uploadedJob.video_meta}
                  suggestedCalibration={uploadedJob.suggested_calibration}
                  calibration={calibration}
                  onChange={setCalibration}
                  pitchDimensions={pitchDimensions}
                  onPitchDimensionsChange={setPitchDimensions}
                />

                <LayerToggles layers={layers} onChange={setLayers} />

                {startError && (
                  <div className="flex items-center gap-2 rounded-md border border-red-900/60 bg-red-950/30 px-3.5 py-2.5 text-xs text-red-200">
                    <AlertCircle className="h-4 w-4 shrink-0 text-red-400" />
                    <span>{startError}</span>
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-3">
                  {!health?.cuda_available ? (
                    <span className="font-mono text-[11px] tabular-nums text-[#6B7280]">
                      Hosted CPU estimate for {uploadedJob.video_meta.duration_sec.toFixed(1)}s clip:{" "}
                      {(() => {
                        const lo = Math.max(15, Math.round(uploadedJob.video_meta.duration_sec * 6));
                        const hi = Math.max(30, Math.round(uploadedJob.video_meta.duration_sec * 10));
                        return hi < 90
                          ? `~${lo}–${hi}s`
                          : `~${Math.max(1, Math.floor(lo / 60))}–${Math.max(2, Math.ceil(hi / 60))} min`;
                      })()}
                    </span>
                  ) : (
                    <span />
                  )}
                  <button
                    type="button"
                    disabled={starting}
                    onClick={handleLaunchPipeline}
                    className="rounded-md bg-[#F3F4F6] px-5 py-2.5 text-xs font-semibold text-[#0D0E10] transition hover:bg-white disabled:opacity-60"
                  >
                    {starting ? "Starting Pipeline..." : "Run Tactical Analysis"}
                  </button>
                </div>
              </div>
            )}

            {uploadStep === "processing" && activeJobStatus && (
              <ProcessingStage
                jobId={activeJobStatus.job_id}
                initialStatus={activeJobStatus}
                cudaAvailable={Boolean(health?.cuda_available)}
                onCompleted={handleCompleted}
                onBackToConfigure={() => setUploadStep("configure")}
              />
            )}
          </>
        )}

        {activeTab === "methodology" && <Methodology />}
      </main>
    </div>
  );
};

export default App;
