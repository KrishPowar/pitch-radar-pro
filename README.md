# PitchRadar Pro — Broadcast-Grade Football Tactical Intelligence Platform

**PitchRadar Pro** transforms any 15–30 second broadcast football clip into:
1. A **synchronized split-screen H.264 MP4** (Top: TV broadcast footage with ground perspective ellipses, speed badges, velocity vectors, and glowing ball trail; Bottom: anti-aliased 2D FIFA regulation Tactical Radar with **Voronoi Pitch Control**, team compactness hulls, dynamic passing lanes, and live telemetry HUD).
2. An **interactive Post-Match Tactical Dashboard** featuring a frame-stepping HTML5 video player, KPI stat cards, click-to-seek Recharts Possession & Speed timelines, interactive 2D Pitch Occupancy Heatmaps, Sprint Leaderboards, and exportable JSON telemetry.

---

## Architecture Overview

```mermaid
flowchart LR
    A[Broadcast MP4/MOV] --> B[FastAPI /api/upload\nFrame 1 Preview + Auto-Calib]
    B --> C[React PitchCalibrator\n4-pt Manual or Auto-Estimate]
    C --> D[Pass 1: YOLO + ByteTrack\n+ Masked LK Optical Flow Homography]
    D --> E[HSV Grass-Masked Torso\nCIE-Lab K-Means + Majority Voting]
    E --> F[Tactical Analytics\nBall Spline, SavGol Speed, Voronoi, Hulls, Lanes]
    F --> G[Pass 2: Broadcast Annotator\n+ 2D FIFA Radar + H.264 FFmpeg Pipe]
    G --> H[Split-Screen MP4 + telemetry.json]
    H --> I[React TacticalDashboard\nHTML5 Player + Recharts + Heatmaps]
```

### Project Layout
```text
pitch-radar-pro/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI server, CORS, HTTP Range video & telemetry routes
│   │   ├── config.py                # .env settings, FIFA 105m x 68m constants, broadcast themes
│   │   ├── schemas.py               # Strict Pydantic v2 contracts
│   │   ├── jobs.py                  # Thread-safe async JobManager + GPU serialization lock
│   │   └── cv/
│   │       ├── detector.py          # Dual-mode YOLO (SoccerNet / COCO) + ByteTrack
│   │       ├── team_classifier.py   # HSV grass-masked torso crops + CIE-Lab K-Means + voting
│   │       ├── homography.py        # 4-pt / Auto-Estimate + Lucas-Kanade + RANSAC + EMA
│   │       ├── analytics.py         # Ball interpolation, SavGol speed, Voronoi, hulls, lanes, heatmaps
│   │       ├── broadcast_annotator.py # TV ground ellipses, velocity arrows, speed pills, ball trail
│   │       ├── radar_renderer.py    # 2D FIFA radar, translucent Voronoi, HUD, split-screen compositor
│   │       └── pipeline.py          # Two-pass CV orchestrator + libx264 yuv420p FFmpeg writer
│   ├── tests/
│   │   ├── test_cv_math.py          # Unit tests for homography, RANSAC, K-Means, Voronoi, speed, ball
│   │   ├── test_e2e_synthetic.py    # 3-second synthetic match full pipeline & H.264 verification
│   │   └── test_api_integration.py  # FastAPI upload -> process -> poll -> MP4/JSON integration tests
│   ├── requirements.txt
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── App.tsx                  # 4-stage workflow shell
    │   ├── api/client.ts            # Strictly typed API client
    │   └── components/
    │       ├── VideoUploader.tsx    # Drag-and-drop MP4/MOV uploader + metadata preview
    │       ├── PitchCalibrator.tsx  # Frame 1 <-> 2D FIFA Pitch 4-pt mapper + Auto-Estimate
    │       ├── LayerToggles.tsx     # Interactive tactical overlay switches
    │       ├── ProcessingStage.tsx  # Live progress stepper, processing FPS & ETA
    │       └── TacticalDashboard.tsx # Split-screen player, KPIs, Recharts, Heatmaps, MP4 download
    └── package.json
```

---

## Quick Start (Local Development)

### 1. Backend Setup (Python 3.10+)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

#### Optional: Enable NVIDIA CUDA GPU + FP16 Acceleration
Default PyPI installs CPU PyTorch. If you have an NVIDIA GPU (e.g. RTX 4050/4060/4090), run this one-liner inside the activated `.venv` to unlock automatic CUDA + FP16 half-precision inference:
```powershell
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```
Verify GPU auto-detection via `GET /api/health` (`"cuda_available": true, "half_precision": true`).

#### Start the FastAPI Server
```powershell
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

### 2. Frontend Setup (Node 18+)
```powershell
cd frontend
npm install
npm run dev
```
Open **`http://localhost:5173`** in your browser. Vite proxies `/api/*` directly to `http://127.0.0.1:8000`.

---

## Pro Model Drop-In Guide (Roboflow / SoccerNet Weights)

PitchRadar Pro runs **out of the box** by automatically downloading `yolo11m.pt` (falling back to `yolov8m.pt`) in COCO fallback mode (`person` + `sports ball`).

To upgrade to broadcast-tuned football weights (separate `player`, `goalkeeper`, `referee`, and small-ball detection plus automatic pitch keypoints):
1. Export your fine-tuned YOLOv8/YOLO11 `.pt` weights from Roboflow Universe (e.g., Football Players Detection / SoccerNet Pitch Keypoints).
2. Place the `.pt` files inside `backend/weights/` and set them in `backend/.env`:
```env
PLAYER_MODEL_PATH=weights/soccernet_players_ball.pt
PITCH_KEYPOINT_MODEL_PATH=weights/soccernet_pitch_keypoints.pt
```
3. Restart Uvicorn. `detector.py` automatically inspects `model.names` and switches from `coco_fallback` to `soccernet` mode (`player`, `goalkeeper`, `referee`, `ball`) with zero code changes.

---

## Computer Vision & Tactical Math Breakdown

### 1. Homography & Projective-Safe Camera Pan/Zoom Tracking (`homography.py`)
- **Initial Mapping ($H_0$):** Maps 4 Frame 1 pixel coordinates $(u_i, v_i)$ to FIFA regulation pitch coordinates $(X_i, Y_i) \in [0, 105] \times [0, 68]\text{ m}$ via DLT/RANSAC after validating non-collinearity (convex hull area check) and matrix conditioning.
- **Masked Lucas-Kanade Optical Flow:** Dilated player and ball bounding boxes (plus the top 6% broadcast scoreboard) are masked out before detecting Shi-Tomasi static background corners (`cv2.goodFeaturesToTrack`). Corners are tracked across consecutive frames via pyramidal Lucas-Kanade (`cv2.calcOpticalFlowPyrLK`) with a forward-backward consistency filter ($\|p_{t-1} - \hat{p}_{t-1}\|_2 < 1.5\text{ px}$).
- **RANSAC Outlier & Cut Rejection:** Inter-frame camera motion $\Delta H_{t \to t-1}$ is estimated via `cv2.findHomography(..., cv2.RANSAC, 2.5)` and accepted only when:
  - Inliers $\ge 12$ and inlier ratio $\ge 0.35$
  - Scale determinant $\det(\Delta H_{1:2, 1:2}) \in [0.85, 1.18]$ (rejects zoom explosions / reflections)
  - Max corner displacement $\le 80\text{ px/frame}$ (rejects hard broadcast camera cuts & replays)
- **Projective-Safe EMA Smoothing:** Instead of naively averaging raw matrix entries (which introduces projective shear), the 4 image corners are projected into pitch space through $H_{\text{raw}, t} = H_{t-1}\Delta H$, smoothed via EMA ($\alpha = 0.25$), and re-solved with `cv2.getPerspectiveTransform` to guarantee a valid homography every frame.

### 2. HSV Grass-Masked Jersey K-Means & Temporal Majority Voting (`team_classifier.py`)
- Extracts the inner torso crop (`vertical 18%–56%`, `horizontal 24%–76%`) to exclude head, shorts, and peripheral grass.
- Masks out green turf in OpenCV HSV (`H ∈ [32, 90], S ≥ 40, V ≥ 35`) while preserving white kits and falling back to an inner core if $>90\%$ is masked (handles green away kits).
- Converts surviving pixels to perceptually uniform **CIE-Lab** space, fits 2-cluster **K-Means** across the clip, and applies **cumulative temporal majority voting** per ByteTrack `track_id` so jersey assignments never flicker.

### 3. Voronoi Pitch Control & Team Compactness Hulls (`analytics.py`)
- Evaluates territorial ownership over a vectorized `210 × 136` FIFA pitch grid using `scipy.spatial.cKDTree` (`< 1 ms/frame`) to compute exact Team A vs. Team B Pitch Control %.
- Generates crisp Voronoi boundary ridges via `scipy.spatial.Voronoi` augmented with 4 far dummy points (eliminating Qhull failures when $<4$ players are visible or collinear) and clips every ridge cleanly to $[0, 105] \times [0, 68]\text{ m}$ using Liang-Barsky clipping.
- Computes outfield **Team Compactness** area in $\text{m}^2$ via `scipy.spatial.ConvexHull.volume` (2D polygon area).

### 4. Savitzky-Golay Speed Kinematics & Ball Trajectory Interpolation (`analytics.py`)
- Player pitch trajectories are smoothed with an adaptive Savitzky-Golay filter (`window <= 11, polyorder = 2`), differentiated into $(v_x, v_y)$, and physically capped at `38.0 km/h` to eliminate foot-box jitter spikes.
- Ball detections reject isolated teleport false positives ($> 38\text{ m/s}$ unconfirmed jumps) and bridge occlusion gaps using clamped `scipy.interpolate.CubicSpline` ($\le 15$ frames) or linear interpolation.

### 5. Guaranteed Browser & LinkedIn H.264 Playback (`pipeline.py`)
All split-screen frames are enforced to even dimensions and piped directly as raw `bgr24` bytes into bundled `ffmpeg` (`imageio-ffmpeg`) with:
```text
-c:v libx264 -pix_fmt yuv420p -movflags +faststart -crf 20 -preset medium
```
ensuring instant web scrubbing (`HTTP 206 Range`), native HTML5 `<video>` playback across every browser, and crisp LinkedIn uploads.

---

## REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Compute device, CUDA/FP16 status, active model & FFmpeg readiness |
| `GET` | `/api/landmarks` | FIFA 105m × 68m named calibration landmarks |
| `POST` | `/api/upload` | Upload MP4/MOV clip, extract Frame 1 preview JPEG & auto-calibration |
| `POST` | `/api/process/{job_id}` | Start async CV pipeline with calibration & layer toggles |
| `GET` | `/api/status/{job_id}` | Poll stage progress (`0–100%`), current frame, FPS, ETA & output URLs |
| `GET` | `/api/jobs` | List recent jobs |
| `DELETE` | `/api/jobs/{job_id}` | Delete job & disk artifacts |
| `GET` | `/api/jobs/{job_id}/preview` | Frame 1 JPEG for interactive calibration |
| `GET` | `/api/jobs/{job_id}/video` | Stream H.264 split-screen MP4 (`?download=1` forces attachment) |
| `GET` | `/api/jobs/{job_id}/telemetry` | Full post-match telemetry JSON (`?download=1` forces download) |

---

## Security Architecture

PitchRadar Pro is hardened for safe public deployment across both frontend and backend layers:

- **Magic-Byte Upload Verification (`backend/app/security.py`):** Every uploaded stream is inspected at the binary header level before writing to disk (`ftyp` ISO BMFF for MP4/MOV/M4V, EBML `\x1a\x45\xdf\xa3` for MKV/WebM, `RIFF....AVI ` for AVI). Spoofed extensions (e.g., HTML/scripts renamed to `.mp4`) are rejected with HTTP `400`.
- **Resource & DoS Guardrails:** Enforces a hard **50 MB** streaming upload ceiling (`413 Payload Too Large`) and a **60-second** maximum clip duration (`400 Bad Request` + immediate disk purge).
- **Path Traversal Prevention:** User filenames never touch disk. Uploads are stored strictly under server-generated `uuid4` directories inside an isolated `data/` root, every `{job_id}` route enforces `^[a-f0-9]{12,32}$`, and every file read/delete verifies `resolved_path.is_relative_to(data_dir)`.
- **IP Rate Limiting:** Thread-safe sliding-window rate limiter caps `POST /api/upload` (`5/hr` per IP) and `POST /api/process/{job_id}` (`10/hr` per IP), returning `429 Too Many Requests` + `Retry-After`.
- **Headers, CORS & Safe Errors:** Explicit env-configured `ALLOWED_ORIGINS` CORS allowlist, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, strict frontend Content-Security-Policy (no `unsafe-eval`, no `dangerouslySetInnerHTML`), masked HTTP `500` responses (zero traceback leakage), and an automatic **60-minute background TTL cleaner** that purges uploaded clips and job artifacts.

---

## Live Deployment on GitHub Pages (3 Steps)

PitchRadar Pro bundles an **Interactive Match Showcase** (`frontend/public/demo/match_radar.mp4` + `telemetry.json`) so visitors on GitHub Pages can scrub the split-screen LaLiga tactical radar, explore Voronoi timelines, inspect occupancy heatmaps, and sort the sprint leaderboard with **zero backend required** and zero console errors.

1. **Push this repository to GitHub** on the `main` branch (`git init && git add . && git commit -m "Initial PitchRadar Pro release" && git push -u origin main`).
2. **Enable GitHub Pages via Actions:** Open your repository on GitHub → **Settings → Pages → Build and deployment → Source → select `GitHub Actions`**.
3. **Automatic Deploy:** `.github/workflows/deploy.yml` runs `npm ci`, `npx tsc --noEmit`, builds with `VITE_BASE_PATH=/pitch-radar-pro/`, and publishes `frontend/dist` to `https://<your-username>.github.io/pitch-radar-pro/`. *(If your repo uses a different name, update `VITE_BASE_PATH` in `.github/workflows/deploy.yml` to `/<repo-name>/`.)*

---

## Deploying the Live Backend (Free 16 GB RAM on Hugging Face Spaces)

Because PyTorch + YOLOv11m + OpenCV require ~1.5 GB RAM (exceeding 512 MB free tiers on Render/Fly), **Hugging Face Spaces (Docker SDK, free `cpu-basic`: 16 GB RAM, 2 vCPU)** is the recommended free host:

1. **Create a Space:** Go to [huggingface.co/new-space](https://huggingface.co/new-space), name it `pitch-radar-pro-api`, select **Docker → Blank**, Visibility **Public**, and create the Space.
2. **Push the Backend in One Command:**
   ```powershell
   .\deploy\sync-hf-space.ps1 -SpaceRepoUrl "https://huggingface.co/spaces/<your-hf-username>/pitch-radar-pro-api"
   ```
   Wait ~3 minutes for Hugging Face to build `backend/Dockerfile` (which pre-bakes `yolo11m.pt` and exposes `/api/health` on port `7860`). Your live API base URL will be:
   `https://<your-hf-username>-pitch-radar-pro-api.hf.space`
3. **Connect GitHub Pages to Your Live Backend:**
   - Open your GitHub repo → **Settings → Secrets and variables → Actions → Variables → New repository variable**.
   - Name: `VITE_API_BASE_URL` · Value: `https://<your-hf-username>-pitch-radar-pro-api.hf.space`
   - Go to **Actions → Deploy PitchRadar Pro to GitHub Pages → Run workflow** (`main`).
   - Your live GitHub Pages site will automatically switch from `Interactive Showcase` to `Live · CPU` and unlock live clip uploads directly in the browser.

*(A `render.yaml` Blueprint for Render Standard 2GB+ and `docker-compose.yml` for self-hosted VPS/GPU servers are also included.)*

---

## Verification & Test Suite

```powershell
# Backend CV math, synthetic 3s E2E, FastAPI integration, and security tests
cd backend
.\.venv\Scripts\pytest.exe

# Frontend strict TypeScript check, security audit & Vite production bundle
cd frontend
npm audit
npx tsc --noEmit
npm run build
```
