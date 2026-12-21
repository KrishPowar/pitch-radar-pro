# PitchRadar Pro — Production CV & FastAPI Backend Container
# Compatible with Hugging Face Spaces (Docker SDK, port 7860), Render, Railway, and Fly.io.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ULTRALYTICS_AUTOINSTALL=False \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    HOME=/home/appuser \
    PORT=7860 \
    DEVICE=auto \
    ALLOWED_ORIGINS="https://krishpowar.github.io,http://localhost:5173,http://127.0.0.1:5173" \
    MAX_UPLOAD_MB=50 \
    MAX_CLIP_DURATION_SEC=60 \
    JOB_TTL_MINUTES=60

# System libraries required for OpenCV, FFmpeg encoding, and container healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (UID 1000 — required by Hugging Face Spaces & Docker security best practices)
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install CPU PyTorch wheels first to keep image lean & fast on free CPU cloud hosts.
# Override TORCH_INDEX_URL at build time for CUDA GPU hosts (e.g. cu124/cu128).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
RUN pip install --upgrade pip && \
    pip install --index-url ${TORCH_INDEX_URL} torch torchvision

# Install CV & FastAPI dependencies (swap opencv-python for headless in container)
COPY requirements.txt .
RUN sed 's/^opencv-python/opencv-python-headless/' requirements.txt > requirements-docker.txt && \
    pip install -r requirements-docker.txt && \
    rm requirements-docker.txt

# Copy backend source
COPY app ./app
COPY .env.example ./.env.example

# Pre-download default YOLOv11m weights at build time for instant cold starts
RUN mkdir -p /app/data /tmp/ultralytics && \
    python -c "from ultralytics import YOLO; YOLO('yolo11m.pt')" && \
    chown -R appuser:appuser /app /tmp/ultralytics

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT:-7860}/api/health || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
