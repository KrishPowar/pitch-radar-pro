# PitchRadar Pro — Broadcast-Grade Football Tactical Intelligence Platform

[![Live Interactive Demo](https://img.shields.io/badge/Live%20App-krishpowar.github.io%2Fpitch--radar--pro-22C55E?style=flat-square)](https://krishpowar.github.io/pitch-radar-pro/)
[![Live CV API](https://img.shields.io/badge/Live%20API-Hugging%20Face%20Spaces-38BDF8?style=flat-square)](https://krishpowar-pitch-radar-pro-api.hf.space/api/health)
[![License: MIT](https://img.shields.io/badge/License-MIT-9CA3AF?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)](backend/requirements.txt)
[![React 18 + TypeScript](https://img.shields.io/badge/Frontend-React%2018%20%2B%20TypeScript-61DAFB?style=flat-square)](frontend/package.json)

**PitchRadar Pro** is an end-to-end computer vision and full-stack analytics platform that transforms raw single-camera football broadcast footage into:
1. A **synchronized split-screen H.264 MP4** — Top: broadcast footage with perspective ground ellipses, speed badges, velocity vectors, and ball trail; Bottom: anti-aliased 2D regulation FIFA (`105m × 68m`) Tactical Radar with **Voronoi Pitch Control**, team compactness hulls, dynamic passing lanes, and live telemetry HUD.
2. An **editorial Post-Match Tactical Dashboard** with frame-stepping HTML5 playback, click-to-seek Voronoi & Speed timelines, interactive 2D Occupancy Heatmaps, Sprint Leaderboards, and exportable JSON telemetry.

> **[Open Live Interactive App → https://krishpowar.github.io/pitch-radar-pro/](https://krishpowar.github.io/pitch-radar-pro/)**
>
> *[Live FastAPI CV Engine Health Check](https://krishpowar-pitch-radar-pro-api.hf.space/api/health) · [Hugging Face Space](https://huggingface.co/spaces/Krishpowar/pitch-radar-pro-api)*

![PitchRadar Pro — Live Split-Screen Tactical Radar](docs/preview_hero.png)

![PitchRadar Pro — Post-Match Tactical Telemetry Dashboard](docs/preview_analytics.png)

---

## Live Production Stack

| Layer | Deployment | Details |
|---|---|---|
| **Frontend UI** | [GitHub Pages](https://krishpowar.github.io/pitch-radar-pro/) | React 18, TypeScript, Vite, Tailwind CSS, Recharts, bundled LaLiga showcase + live API auto-detection |
| **CV & REST API** | [Hugging Face Spaces](https://huggingface.co/spaces/Krishpowar/pitch-radar-pro-api) | FastAPI, YOLOv11m, ByteTrack, OpenCV, SciPy, scikit-learn, `imageio-ffmpeg` H.264 encoder |
| **CI/CD** | [GitHub Actions](.github/workflows/deploy.yml) | Automated `tsc --noEmit`, Vite production bundle, and Pages deployment on every push to `main` |

---

## System Architecture

```mermaid
flowchart LR
    A[Broadcast MP4/MOV] --> B[FastAPI /api/upload\nMagic-Byte Check + Frame 1 Preview]
    B --> C[React PitchCalibrator\n4-pt Manual or Auto-Estimate]
    C --> D[Pass 1: YOLOv11 + ByteTrack\n+ Masked LK Optical Flow Homography]
    D --> E[HSV Grass-Masked Torso\nCIE-Lab K-Means + Majority Voting]
    E --> F[Tactical Analytics\nBall Spline, SavGol Speed, Voronoi, Hulls, Lanes]
    F --> G[Pass 2: Broadcast Annotator\n+ 2D FIFA Radar + H.264 FFmpeg Pipe]
    G --> H[Split-Screen MP4 + telemetry.json]
    H --> I[React TacticalDashboard\nHTML5 Player + Recharts + Heatmaps]
```

### Repository Layout
```text
pitch-radar-pro/
├── backend/
│   ├── Dockerfile                   # Non-root production container (HF Spaces / Render / Railway)
│   ├── app/
│   │   ├── main.py                  # Hardened FastAPI server, CORS, HTTP Range video & telemetry routes
│   │   ├── security.py              # Magic-byte validator, UUID path-traversal guards, IP rate limiter
│   │   ├── config.py                # .env settings, FIFA 105m x 68m constants, broadcast themes
│   │   ├── schemas.py               # Strict Pydantic v2 contracts
│   │   ├── jobs.py                  # Thread-safe async JobManager + 60-min privacy TTL sweeper
│   │   └── cv/
│   │       ├── detector.py          # Dual-mode YOLO (SoccerNet / COCO) + ByteTrack
│   │       ├── team_classifier.py   # HSV grass-masked torso crops + CIE-Lab K-Means + voting
│   │       ├── homography.py        # 4-pt / Auto-Estimate + Lucas-Kanade + RANSAC + EMA
│   │       ├── analytics.py         # Ball interpolation, SavGol speed, Voronoi, hulls, lanes, heatmaps
│   │       ├── broadcast_annotator.py # TV ground ellipses, velocity arrows, speed pills, ball trail
│   │       ├── radar_renderer.py    # 2D FIFA radar, translucent Voronoi, HUD, split-screen compositor
│   │       └── pipeline.py          # Two-pass CV orchestrator + libx264 yuv420p FFmpeg writer
│   ├── tests/
│   │   ├── test_cv_math.py          # Homography, RANSAC, K-Means, Voronoi, speed & ball unit tests
│   │   ├── test_e2e_synthetic.py    # 3-second synthetic match full pipeline & H.264 verification
│   │   ├── test_api_integration.py  # FastAPI upload -> process -> poll -> MP4/JSON integration tests
│   │   └── test_security.py         # Magic-byte, 50 MB / 60s cap, traversal, rate-limit & TTL tests
│   └── requirements.txt
├── frontend/
│   ├── public/demo/                 # Pre-computed LaLiga split-screen showcase (MP4 + telemetry.json)
│   ├── src/
│   │   ├── App.tsx                  # Editorial 3-tab shell (Match Analysis, Upload Clip, Methodology)
│   │   ├── api/client.ts            # Strictly typed API + static showcase client
│   │   └── components/
│   │       ├── TacticalDashboard.tsx # Split-screen player, KPI strip, Recharts, Heatmaps, Leaderboard
│   │       ├── VideoUploader.tsx    # Drag-and-drop MP4/MOV upload + cold-start retry handling
│   │       ├── PitchCalibrator.tsx  # Frame 1 <-> 2D FIFA Pitch 4-pt mapper + Auto-Estimate
│   │       ├── LayerToggles.tsx     # Interactive tactical overlay switches
│   │       ├── ProcessingStage.tsx  # Live progress stepper, processing FPS & ETA
│   │       └── Methodology.tsx      # Technical CV math & security architecture view
│   └── package.json
├── deploy/hf-space/                 # Hugging Face ZeroGPU Gradio-FastAPI production entrypoint
├── .github/workflows/deploy.yml     # Automated GitHub Pages CI/CD pipeline
├── docker-compose.yml               # Local containerized backend stack
└── render.yaml                      # Render Standard 2GB+ blueprint
```

---

## Computer Vision & Tactical Math Breakdown

### 1. Homography & Projective-Safe Camera Pan/Zoom Tracking (`homography.py`)
- **Initial Mapping ($H_0$):** Maps 4 Frame 1 pixel coordinates $(u_i, v_i)$ to FIFA pitch coordinates $(X_i, Y_i) \in [0, 105] \times [0, 68]\text{ m}$ via DLT/RANSAC after validating non-collinearity (convex hull area check) and matrix conditioning.
- **Masked Lucas-Kanade Optical Flow:** Dilated player and ball bounding boxes (plus the top 6% broadcast scoreboard) are masked out before detecting Shi-Tomasi static corners (`cv2.goodFeaturesToTrack`). Corners are tracked via pyramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`) with a forward-backward consistency filter ($\|p_{t-1} - \hat{p}_{t-1}\|_2 < 1.5\text{ px}$).
- **RANSAC Outlier & Cut Rejection:** Inter-frame warp $\Delta H_{t \to t-1}$ is estimated via `cv2.findHomography(..., cv2.RANSAC, 2.5)` and accepted only when inliers $\ge 12$, inlier ratio $\ge 0.35$, scale determinant $\det(\Delta H_{1:2, 1:2}) \in [0.85, 1.18]$, and max corner displacement $\le 80\text{ px/frame}$.
- **Projective-Safe EMA Smoothing:** Projects the 4 image corners into pitch space via $H_{\text{raw}, t} = H_{t-1}\Delta H$, applies EMA smoothing ($\alpha = 0.25$) in pitch-corner space, and re-solves `cv2.getPerspectiveTransform` to prevent projective shear artifacts.

### 2. HSV Grass-Masked Jersey K-Means & Temporal Majority Voting (`team_classifier.py`)
- Extracts the inner torso crop (`vertical 18%–56%`, `horizontal 24%–76%`), strips green turf pixels in HSV (`H ∈ [32, 90], S ≥ 40, V ≥ 35`) with an automatic inner-core fallback for green away kits, clusters jerseys in perceptually uniform **CIE-Lab** space via 2-cluster **K-Means**, and enforces cumulative per-track **temporal majority voting** so team colors never flicker.

### 3. Voronoi Pitch Control, Convex Hulls & Kinematics (`analytics.py`)
- **Voronoi Pitch Control:** Vectorized `210 × 136` FIFA pitch grid via `scipy.spatial.cKDTree` (`< 1 ms/frame`) paired with `scipy.spatial.Voronoi` augmented by 4 far dummy points (eliminating Qhull degeneracy on `< 4` or collinear players) and Liang-Barsky pitch clipping.
- **Compactness & Passing Lanes:** Outfield team area in $\text{m}^2$ via `scipy.spatial.ConvexHull.volume`; line-of-sight passing corridors scored by perpendicular opponent clearance.
- **Savitzky-Golay Velocity & Ball Interpolation:** Adaptive Savitzky-Golay velocity smoothing (`window <= 11`, hard cap at `38.0 km/h`) and teleport-rejected clamped `CubicSpline` ball gap interpolation.

### 4. Browser & LinkedIn H.264 Encoding (`pipeline.py`)
All split-screen frames are enforced to even dimensions and piped directly as raw `bgr24` bytes into bundled `ffmpeg` (`imageio-ffmpeg`) using:
```text
-c:v libx264 -pix_fmt yuv420p -movflags +faststart -crf 20 -preset medium
```

---

## Security Architecture

- **Magic-Byte Upload Verification (`security.py`):** Validates binary file headers before disk write (`ftyp` ISO BMFF for MP4/MOV/M4V, EBML `\x1a\x45\xdf\xa3` for MKV/WebM, `RIFF....AVI ` for AVI).
- **Hard Resource Limits:** Enforces a **50 MB** streaming upload cap (`413`) and **60-second** maximum clip duration (`400` + immediate disk purge).
- **Path Traversal Protection:** User filenames never touch disk; uploads are stored strictly under server-generated `uuid4` directories with regex-validated `job_id`s and `is_relative_to(data_dir)` assertions.
- **Rate Limiting, Headers & Privacy Cleanup:** Sliding-window IP rate limiter (`5 uploads/hr`, `10 processes/hr` → `429` + `Retry-After`), env-configured `ALLOWED_ORIGINS` CORS, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` on `/api/*`, frontend Content-Security-Policy, masked HTTP `500` errors, and a **60-minute background TTL sweeper**.

---

## Local Quick Start

### 1. Backend (Python 3.10+)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

#### Optional: NVIDIA CUDA GPU + FP16 Acceleration
```powershell
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

#### Optional: Local GPU ML Extensions (`requirements-ml.txt`)
The hosted CPU backend uses only the lean `backend/requirements.txt` (`REID_MODE=histogram`, `DETECTOR_MODE=coco`, `ENABLE_JERSEY_OCR=false`). To unlock optional deep Re-ID embeddings and Jersey OCR on a local CUDA machine:
```powershell
pip install -r requirements-ml.txt
```
Set in `backend/.env`:
```env
DETECTOR_MODE=football_custom
DETECTOR_MODEL_PATH=weights/soccernet_players_ball.pt
PITCH_KEYPOINT_MODEL_PATH=weights/soccernet_pitch_keypoints.pt
REID_MODE=deep
ENABLE_JERSEY_OCR=true
```
`detector.py` routes `DETECTOR_MODE` / `DETECTOR_MODEL_PATH` directly into `resolve_class_role_map()` so native `player`/`goalkeeper`/`referee`/`assistant_referee`/`ball` weights drop in cleanly (`.pt` weights stay gitignored).

---

## Evaluation & Latency Benchmark (v2.0)

Reproducible CLI (`backend/scripts/benchmark.py`) measuring per-stage latency, memory, and tracking/homography quality (supports optional `--gt-mot` CSV for IDF1 / ID-switch evaluation):
```powershell
cd backend
.\.venv\Scripts\python.exe scripts\benchmark.py --input path\to\clip.mp4
```

**Measured Reference Run — CPU (`Intel64`, `yolo11m.pt` @ `BALL_IMGSZ=960` + `384px` adaptive ball ROI, `REID_MODE=histogram`, `ENABLE_JERSEY_OCR=false`, real 34.6s `1298×702 @ 30 fps` broadcast clip, 1,038 frames):**

| Stage | Latency (ms/frame) | Quality / Resource Metric | Value |
|---|---:|---|---:|
| Decode | `1.76 ms` | Throughput | `2.16 FPS` (`463.3 ms/f`) |
| Detect + ByteTrack + Adaptive Ball ROI | `331.48 ms` | Ball Coverage | `93.3%` |
| Homography + Pitch-Line Re-Anchor | `31.53 ms` | Mean Homography Residual | `0.095 px` (`91.3%` conf) |
| Clustering (HSV + CIE-Lab K-Means) | `6.62 ms` | Active IDs / Re-ID Merges | `24` / `40` |
| Cross-Exit Histogram Re-ID + Ref Consolidation | `4.01 ms` | Rejected Velocity Glitches | `1,586` (`7.2%`) |
| Analytics (Kinematics + Velocity Pitch Control) | `16.31 ms` | Peak Process RSS | `1,026.9 MB` (`206.1 MB` Python heap) |
| Tactical Events (Offside, xT, Passes, Carries) | `1.90 ms` | Peak VRAM | `N/A (CPU)` |
| Render + H.264 FFmpeg Encode | `51.27 ms` | Pipeline Version | `2.0` |

### 2. Frontend (Node 18+)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173`.

---

## Verification & Test Suite

```powershell
# Backend CV math, synthetic 3s E2E, FastAPI integration & security tests (17 tests)
cd backend
.\.venv\Scripts\pytest.exe

# Frontend strict TypeScript check, audit & production build
cd frontend
npm audit
npx tsc --noEmit
npm run build
```

---

## License

Released under the [MIT License](LICENSE).
