import React from "react";
import { ArrowUpRight, ShieldCheck } from "lucide-react";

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
    title: "Grass-Masked Jersey Clustering",
    stack: "HSV Mask · CIE-Lab K-Means · Majority Vote",
    summary:
      "Extracts inner torso crops (18–56% height, 24–76% width), strips green turf pixels in HSV with an automatic green-kit fallback, clusters jerseys in perceptually uniform CIE-Lab space, and applies cumulative per-track majority voting to eliminate flicker.",
  },
  {
    index: "03",
    title: "Camera Homography & Pan/Zoom Tracking",
    stack: "4-Pt DLT · Lucas-Kanade · RANSAC · EMA",
    summary:
      "Maps broadcast pixel coordinates onto a regulation 105×68m FIFA pitch. Moving player boxes are masked out before tracking static stadium features with forward-backward Lucas-Kanade optical flow, guarded by RANSAC inlier/determinant/cut filters and projective-safe corner EMA smoothing.",
  },
  {
    index: "04",
    title: "Spatial Control & Kinematic Telemetry",
    stack: "cKDTree Voronoi · ConvexHull · Savitzky-Golay",
    summary:
      "Computes vectorized 210×136 Voronoi territorial pitch control, clipped Voronoi ridges, outfield compactness hulls (m²), line-of-sight passing corridors, cubic-spline ball gap interpolation, and Savitzky-Golay velocities physically capped at 38.0 km/h.",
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
