import React, { useEffect, useState } from "react";
import { ArrowUpRight, ShieldCheck } from "lucide-react";
import { BenchmarkReport, fetchDemoBenchmark } from "../api/client";

const PIPELINE_STAGES = [
  {
    index: "01",
    title: "Object Detection & Multi-Object Tracking",
    stack: "YOLOv11m · ByteTrack",
    summary:
      "Detects players, goalkeepers, referees, and the ball per frame with dual-mode class mapping (SoccerNet fine-tuned weights or zero-config COCO fallback) and associates persistent IDs via ByteTrack.",
  },
  {
    index: "02",
    title: "First-Class Role & Jersey Separation",
    stack: "HSV Mask · CIE-Lab K-Means · Role Isolation",
    summary:
      "Classifies detections into player, goalkeeper, referee, assistant_referee, and staff using CIE-Lab centroid distance and pitch-boundary gating. Officials persist in a dedicated telemetry layer (ready for offside_check and foul_proximity hooks) while staying strictly excluded from team math.",
  },
  {
    index: "03",
    title: "Pitch-Line Re-Anchored Homography",
    stack: "4-Pt DLT · HoughLinesP · Lucas-Kanade · RANSAC",
    summary:
      "Maps broadcast coordinates onto a 105×68m FIFA pitch. Moving boxes are masked out while static pitch-line keypoints and goal-line boundaries periodically re-anchor Lucas-Kanade optical flow under RANSAC determinant, perspective-skew, and residual guards.",
  },
  {
    index: "04",
    title: "Glitch-Free Kinematics & Spatial Control",
    stack: "Tracklet Stitch · SavGol 36.5 km/h · Voronoi",
    summary:
      "Stitches short-gap ByteTrack fragments, rejects single-frame velocity/acceleration glitches before smoothing, enforces sustained 0.4s sprint bouts, computes confirmed-ball cumulative & 5s rolling possession, and guards outfield ConvexHull compactness (>= 5 outfield players).",
  },
  {
    index: "05",
    title: "Game Review, Dynasty DNA & Counterfactual Lab",
    stack: "Eval Bar · Domino Chains · 500x Monte Carlo",
    summary:
      "Grades plays from Brilliant (!!) to Blunder (??) against an optimal-line engine, traces off-ball domino chains, compares historical tactical shapes, and simulates paired counterfactual player swaps (e.g. Zone 14 gravity shifts).",
  },
  {
    index: "06",
    title: "Tactical Target Curve (Football Harman Engine)",
    stack: "Transitionality · Tempo · Traffic · ±1σ Corridor",
    summary:
      "Synthesizes a dynamic ideal match response curve from both teams' tactical DNA and competition context across 6 match-phase bands, then scores real clip telemetry or matchup simulations for Harmonic Adherence, RMSE, and phase-band distortion.",
  },
];

const SECURITY_CONTROLS = [
  "Magic-byte header verification (MP4/MOV ftyp, MKV/WebM EBML, RIFF AVI) blocks spoofed file extensions before disk write.",
  "Strict 50 MB upload ceiling and 60-second duration cap enforced during chunked streaming and OpenCV probing.",
  "UUID4-only isolated storage paths and strict regex job-ID validation eliminate path traversal vectors.",
  "Sliding-window IP rate limiting on upload and processing routes, env-configured CORS allowlists, CSP, and security response headers.",
  "Automatic 60-minute background TTL sweeper purges uploaded user clips and artifacts for privacy.",
];

export const Methodology: React.FC = () => {
  const [benchmark, setBenchmark] = useState<BenchmarkReport | null>(null);

  useEffect(() => {
    let active = true;
    fetchDemoBenchmark().then((data) => {
      if (active) setBenchmark(data);
    });
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="space-y-10">
      {/* Editorial Intro */}
      <section className="border-b border-[#23262B] pb-8">
        <p className="font-mono text-xs uppercase tracking-[0.14em] text-[#6B7280]">
          Architecture &amp; Mathematical Specification
        </p>
        <h1 className="mt-2 max-w-3xl text-2xl font-semibold tracking-tight text-[#F3F4F6] sm:text-3xl">
          How PitchRadar converts single-camera broadcast television into metric FIFA tactical telemetry.
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-[#9CA3AF]">
          Built as a two-pass computer vision pipeline in Python (OpenCV, PyTorch, Ultralytics, SciPy)
          coupled to a hardened FastAPI backend and a static-capable React telemetry interface.
        </p>
      </section>

      {/* Four-Stage CV Breakdown */}
      <section>
        <div className="mb-5 flex items-baseline justify-between">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-[#9CA3AF]">
            Computer Vision Pipeline
          </h2>
          <span className="font-mono text-xs text-[#6B7280]">FIFA 105.0m × 68.0m</span>
        </div>

        <div className="grid grid-cols-1 gap-px overflow-hidden rounded-lg border border-[#23262B] bg-[#23262B] md:grid-cols-2">
          {PIPELINE_STAGES.map((stage) => (
            <div key={stage.index} className="bg-[#141619] p-6">
              <div className="flex items-center justify-between">
                <span className="font-mono text-xs text-[#38BDF8]">{stage.index}</span>
                <span className="font-mono text-[11px] text-[#6B7280]">{stage.stack}</span>
              </div>
              <h3 className="mt-3 text-base font-semibold text-[#F3F4F6]">{stage.title}</h3>
              <p className="mt-2 text-sm leading-relaxed text-[#9CA3AF]">{stage.summary}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Evaluation & Latency Benchmark */}
      {benchmark && (
        <section className="rounded-lg border border-[#23262B] bg-[#141619] p-6">
          <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wider text-[#F3F4F6]">
                Evaluation &amp; Latency Benchmark
              </h2>
              <p className="mt-1 font-mono text-xs text-[#9CA3AF]">
                {benchmark.hardware} · {benchmark.model_source} · Re-ID: {benchmark.reid_mode} · v
                {benchmark.pipeline_version}
              </p>
            </div>
            <span className="font-mono text-xs tabular-nums text-[#38BDF8]">
              {benchmark.throughput_fps.toFixed(2)} FPS ({benchmark.total_ms_per_frame.toFixed(1)} ms/frame)
            </span>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="overflow-x-auto rounded-md border border-[#23262B] bg-[#0D0E10] lg:col-span-7">
              <table className="w-full border-collapse text-left font-mono text-xs tabular-nums">
                <thead className="border-b border-[#23262B] text-[10px] uppercase tracking-wider text-[#6B7280]">
                  <tr>
                    <th className="px-3.5 py-2.5 font-medium">Pipeline Stage</th>
                    <th className="px-3.5 py-2.5 text-right font-medium">Latency (ms/frame)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1D2025]">
                  {Object.entries(benchmark.stages_ms_per_frame).map(([stage, ms]) => (
                    <tr key={stage}>
                      <td className="px-3.5 py-2 text-[#D1D5DB]">{stage.replace("_", " / ")}</td>
                      <td className="px-3.5 py-2 text-right text-[#F3F4F6]">{ms.toFixed(2)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-[#23262B] bg-[#23262B] font-mono tabular-nums lg:col-span-5">
              <div className="bg-[#0D0E10] p-3.5">
                <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Active IDs</div>
                <div className="mt-1 text-base font-semibold text-[#F3F4F6]">
                  {benchmark.quality_metrics.active_player_ids}
                </div>
              </div>
              <div className="bg-[#0D0E10] p-3.5">
                <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Re-ID Merges</div>
                <div className="mt-1 text-base font-semibold text-[#38BDF8]">
                  {benchmark.quality_metrics.reid_merges}
                </div>
              </div>
              <div className="bg-[#0D0E10] p-3.5">
                <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Ball Coverage</div>
                <div className="mt-1 text-base font-semibold text-[#22C55E]">
                  {benchmark.quality_metrics.ball_coverage_pct.toFixed(1)}%
                </div>
              </div>
              <div className="bg-[#0D0E10] p-3.5">
                <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Homog. Residual</div>
                <div className="mt-1 text-base font-semibold text-[#F3F4F6]">
                  {benchmark.quality_metrics.mean_homography_residual_px.toFixed(2)} px
                </div>
              </div>
              <div className="bg-[#0D0E10] p-3.5">
                <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">Glitches Rejected</div>
                <div className="mt-1 flex items-baseline gap-1.5">
                  <span className="text-base font-semibold text-[#F97316]">
                    {benchmark.quality_metrics.rejected_velocity_outliers}
                  </span>
                  {benchmark.quality_metrics.outlier_rejection_pct !== undefined && (
                    <span className="text-[10px] text-[#6B7280]">
                      ({benchmark.quality_metrics.outlier_rejection_pct.toFixed(1)}%)
                    </span>
                  )}
                </div>
              </div>
              <div className="bg-[#0D0E10] p-3.5">
                <div className="text-[10px] uppercase tracking-wider text-[#6B7280]">
                  {benchmark.peak_vram_mb !== null ? "Peak VRAM / RSS" : "Peak Process RSS"}
                </div>
                <div className="mt-1 text-base font-semibold text-[#F3F4F6]">
                  {benchmark.peak_vram_mb !== null
                    ? `${benchmark.peak_vram_mb.toFixed(0)} MB VRAM`
                    : benchmark.peak_rss_mb !== undefined
                    ? `${benchmark.peak_rss_mb.toFixed(0)} MB`
                    : benchmark.peak_ram_mb !== undefined
                    ? `${benchmark.peak_ram_mb.toFixed(0)} MB`
                    : "—"}
                </div>
                {benchmark.peak_python_heap_mb !== undefined && (
                  <div className="mt-0.5 text-[10px] text-[#6B7280]">
                    {benchmark.peak_vram_mb !== null && benchmark.peak_rss_mb !== undefined
                      ? `RSS ${benchmark.peak_rss_mb.toFixed(0)} MB · `
                      : ""}
                    Python heap {benchmark.peak_python_heap_mb.toFixed(1)} MB
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Video Encoding & Security Hardening */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-lg border border-[#23262B] bg-[#141619] p-6 lg:col-span-7">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[#22C55E]" />
            <h2 className="text-sm font-semibold uppercase tracking-wider text-[#F3F4F6]">
              Security &amp; User Safety Architecture
            </h2>
          </div>
          <ul className="mt-4 space-y-3">
            {SECURITY_CONTROLS.map((item, idx) => (
              <li key={idx} className="flex gap-3 text-sm leading-relaxed text-[#9CA3AF]">
                <span className="mt-1 font-mono text-xs text-[#6B7280]">
                  0{idx + 1}
                </span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="flex flex-col justify-between rounded-lg border border-[#23262B] bg-[#141619] p-6 lg:col-span-5">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-[#F3F4F6]">
              Self-Hosted GPU Execution
            </h2>
            <p className="mt-2 text-sm leading-relaxed text-[#9CA3AF]">
              The live GitHub Pages deployment serves a pre-computed LaLiga broadcast showcase for
              instant zero-latency exploration. To process your own clips with CUDA FP16 inference,
              clone the repository and start the backend and Vite client locally:
            </p>
            <div className="mt-4 space-y-2 rounded-md border border-[#23262B] bg-[#0D0E10] p-3.5 font-mono text-xs text-[#D1D5DB]">
              <div>
                <span className="text-[#6B7280]">$ </span>uvicorn app.main:app --port 8000
              </div>
              <div>
                <span className="text-[#6B7280]">$ </span>npm --prefix frontend run dev
              </div>
            </div>
          </div>

          <div className="mt-6 flex items-center justify-between border-t border-[#23262B] pt-4 text-xs text-[#9CA3AF]">
            <span className="font-mono">H.264 · yuv420p · +faststart</span>
            <a
              href="https://github.com/KrishPowar/pitch-radar-pro"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 font-medium text-[#F3F4F6] transition hover:text-[#38BDF8]"
            >
              View Source on GitHub
              <ArrowUpRight className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>
      </section>
    </div>
  );
};
