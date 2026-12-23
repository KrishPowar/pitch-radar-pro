"""Hugging Face ZeroGPU Spaces entrypoint mounting PitchRadar Pro FastAPI /api/* routes
directly on Gradio's FastAPI server (with SSR disabled so /api/* routes return JSON cleanly)."""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

# Disable Gradio Node SSR proxy so Python FastAPI handles port 7860 directly
os.environ["GRADIO_SSR_MODE"] = "False"

# Configure cloud-safe defaults (CPU workers avoid main-process ZeroGPU CUDA init conflicts)
os.environ.setdefault("DEVICE", "cpu")
os.environ.setdefault("USE_HALF_PRECISION", "false")
os.environ.setdefault("DETECTOR_MODE", "coco")
os.environ.setdefault("REID_MODE", "histogram")
os.environ.setdefault("ENABLE_JERSEY_OCR", "false")
os.environ.setdefault("ULTRALYTICS_AUTOINSTALL", "False")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics")
os.environ.setdefault("DATA_DIR", "/tmp/pitchradar_data")
os.environ.setdefault(
    "ALLOWED_ORIGINS",
    "https://krishpowar.github.io,http://localhost:5173,http://127.0.0.1:5173",
)
os.environ.setdefault("MAX_UPLOAD_MB", "50")
os.environ.setdefault("MAX_CLIP_DURATION_SEC", "60")
os.environ.setdefault("JOB_TTL_MINUTES", "60")

# Unpack bundled backend/app package
ROOT_DIR = Path(__file__).resolve().parent
ZIP_PATH = ROOT_DIR / "pitchradar_backend.zip"
EXTRACT_DIR = Path("/tmp/pitchradar_src")

if ZIP_PATH.exists():
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    if str(EXTRACT_DIR) not in sys.path:
        sys.path.insert(0, str(EXTRACT_DIR))
elif (ROOT_DIR / "app").exists():
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

try:
    import spaces

    gpu_decorator = spaces.GPU
except ImportError:

    def gpu_decorator(fn=None, **_kwargs):  # type: ignore[misc]
        return fn if fn is not None else (lambda f: f)


import gradio as gr  # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402

from app.main import create_app  # noqa: E402

fastapi_app = create_app(include_root_route=False)


def _engine_status() -> str:
    return (
        "PitchRadar Pro FastAPI CV Engine: ONLINE\n"
        "REST Endpoints: /api/health, /api/landmarks, /api/upload, "
        "/api/process/{job_id}, /api/status/{job_id}, /api/jobs/{job_id}/video, /api/jobs/{job_id}/telemetry\n"
        "Allowed Frontend Origin: https://krishpowar.github.io"
    )


@gpu_decorator
def _zerogpu_probe() -> str:
    import torch

    cuda_ok = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    return f"ZeroGPU Hardware Probe OK | CUDA: {cuda_ok} | Device: {name}"


with gr.Blocks(title="PitchRadar Pro — Live CV API") as demo:
    gr.Markdown(
        """
        # PitchRadar Pro — Live Tactical CV Backend

        Hardened **FastAPI + YOLOv11m + ByteTrack + RANSAC Homography + Voronoi Pitch Control** engine powering the live PitchRadar Pro web app.

        - **Live Interactive App:** [https://krishpowar.github.io/pitch-radar-pro/](https://krishpowar.github.io/pitch-radar-pro/)
        - **Health Endpoint:** [`/api/health`](/api/health)
        - **Source Repository:** [github.com/KrishPowar/pitch-radar-pro](https://github.com/KrishPowar/pitch-radar-pro)
        """
    )
    status_box = gr.Textbox(label="API Status", value=_engine_status(), lines=3, interactive=False)
    probe_btn = gr.Button("Run ZeroGPU Hardware Check")
    probe_btn.click(fn=_zerogpu_probe, outputs=status_box)


if __name__ == "__main__":
    # Launch Gradio directly on Python FastAPI (ssr_mode=False disables the Node SSR proxy)
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        ssr_mode=False,
        prevent_thread_lock=True,
    )

    # Prepend all PitchRadar /api/* routes directly onto Gradio's live FastAPI application
    api_routes = [
        r for r in fastapi_app.routes if isinstance(r, APIRoute) and r.path.startswith("/api")
    ]
    for route in reversed(api_routes):
        demo.app.router.routes.insert(0, route)

    # Keep server running cleanly
    demo.block_thread()
