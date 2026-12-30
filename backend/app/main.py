"""Hardened FastAPI server for PitchRadar Pro.

Security controls:
  - Magic-byte video header validation (MP4/MOV ftyp, MKV/WebM EBML, RIFF AVI)
  - Hard 50 MB max upload size & 60-second max clip duration
  - Strict UUID4 path isolation & path-traversal rejection
  - IP-based sliding-window rate limiting on upload & process routes
  - Env-configured ALLOWED_ORIGINS CORS & HTTP security headers middleware
  - Safe HTTP 500 error masking (no stack trace leakage) + 60-min privacy TTL cleanup
"""

from __future__ import annotations

import json
import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import imageio_ffmpeg
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.config import (
    FIFA_LANDMARKS_M,
    PIPELINE_VERSION,
    PITCH,
    build_pitch_dimensions,
    build_pitch_landmarks,
    settings,
)
from app.cv.detector import resolve_compute_device
from app.evolution import compare_dynasties, get_evolution_catalog
from app.harman_curve import evaluate_harman_benchmark, get_harman_catalog
from app.jobs import JobManager
from app.what_if import WHAT_IF_PRESETS, run_what_if_simulation
from app.schemas import (
    HarmanEvaluateRequest,
    HealthResponse,
    JobStatusResponse,
    PitchLandmarksResponse,
    ProcessJobRequest,
    TelemetryExport,
    UploadResponse,
    WhatIfSimulateRequest,
)
from app.security import (
    SlidingWindowRateLimiter,
    ensure_within_directory,
    sanitize_display_filename,
    validate_job_id,
    validate_video_magic_bytes,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def create_app(
    data_dir: Optional[Path] = None,
    max_upload_mb: Optional[int] = None,
    max_clip_duration_sec: Optional[float] = None,
    upload_rate_limit: Optional[int] = None,
    process_rate_limit: Optional[int] = None,
    job_ttl_minutes: Optional[int] = None,
    include_root_route: bool = True,
) -> FastAPI:
    """Create and configure the hardened PitchRadar Pro FastAPI application."""
    eff_max_upload_mb = int(settings.max_upload_mb if max_upload_mb is None else max_upload_mb)
    manager = JobManager(
        data_dir=data_dir,
        max_clip_duration_sec=max_clip_duration_sec,
        job_ttl_minutes=job_ttl_minutes,
    )
    upload_limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_uploads_per_hour if upload_rate_limit is None else upload_rate_limit,
        window_seconds=3600,
    )
    process_limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_process_per_hour if process_rate_limit is None else process_rate_limit,
        window_seconds=3600,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info("PitchRadar Pro API initialized (data_dir=%s)", manager.data_dir)
        yield
        logger.info("Shutting down PitchRadar Pro worker pool...")
        manager.shutdown()

    app = FastAPI(
        title="PitchRadar Pro API",
        description="Broadcast-grade Football Tactical Intelligence Platform API",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.job_manager = manager

    # Strict env-configured CORS allowlist (never wildcard with credentials)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Range"],
    )

    # Security response headers middleware
    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/api") or include_root_route:
            response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        return response

    # Global unhandled exception handler: never leak tracebacks or internal paths
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    def _require_valid_job_id(job_id: str) -> str:
        try:
            return validate_job_id(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if include_root_route:
        @app.get("/", tags=["System"])
        def root_status() -> JSONResponse:
            return JSONResponse(
                {
                    "service": "PitchRadar Pro API",
                    "status": "ok",
                    "health": "/api/health",
                    "docs": "/docs",
                }
            )

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    def health_check() -> HealthResponse:
        device, half, gpu_name = resolve_compute_device(
            requested_device=settings.device,
            use_half_precision=settings.use_half_precision,
        )
        ffmpeg_ok = False
        try:
            exe = imageio_ffmpeg.get_ffmpeg_exe()
            ffmpeg_ok = bool(exe and Path(exe).exists())
        except Exception:  # noqa: BLE001
            ffmpeg_ok = False

        custom_model_cfg = (settings.detector_model_path or settings.player_model_path).strip()
        active_player_model = (
            Path(custom_model_cfg).name
            if custom_model_cfg and Path(custom_model_cfg).exists()
            else settings.default_yolo_model
        )
        active_kp_model = (
            Path(settings.pitch_keypoint_model_path.strip()).name
            if settings.pitch_keypoint_model_path.strip() and Path(settings.pitch_keypoint_model_path.strip()).exists()
            else None
        )

        return HealthResponse(
            status="ok",
            pipeline_version=PIPELINE_VERSION,
            device=device,
            cuda_available=device.startswith("cuda"),
            gpu_name=gpu_name,
            half_precision=half,
            player_model=active_player_model,
            keypoint_model=active_kp_model,
            ffmpeg_ready=ffmpeg_ok,
        )

    @app.get("/api/landmarks", response_model=PitchLandmarksResponse, tags=["Calibration"])
    def get_pitch_landmarks(
        preset: str = Query(default="11v11"),
        length_m: Optional[float] = Query(default=None),
        width_m: Optional[float] = Query(default=None),
    ) -> PitchLandmarksResponse:
        try:
            pitch = build_pitch_dimensions(preset=preset, length_m=length_m, width_m=width_m)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return PitchLandmarksResponse(
            preset=pitch.preset,  # type: ignore[arg-type]
            length_m=pitch.length_m,
            width_m=pitch.width_m,
            landmarks=build_pitch_landmarks(pitch),
        )

    @app.post("/api/upload", response_model=UploadResponse, tags=["Jobs"])
    async def upload_video(request: Request, file: UploadFile = File(...)) -> UploadResponse:
        client_ip = _extract_client_ip(request)
        allowed, retry_after = upload_limiter.check_and_record(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Upload rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

        safe_display_name = sanitize_display_filename(file.filename)
        max_bytes = eff_max_upload_mb * 1024 * 1024
        tmp_path: Optional[Path] = None

        try:
            # Inspect first chunk magic bytes BEFORE accepting full upload
            first_chunk = await file.read(1024 * 1024)
            if not first_chunk:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")

            canonical_ext = validate_video_magic_bytes(first_chunk[:32])
            if canonical_ext is None:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid video file signature. Only genuine MP4, MOV, MKV, WebM, or AVI streams are accepted.",
                )

            if len(first_chunk) > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"Uploaded file exceeds the {eff_max_upload_mb} MB maximum limit.",
                )

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=canonical_ext,
                dir=str(manager.data_dir),
            ) as tmp:
                tmp_path = Path(tmp.name)
                tmp.write(first_chunk)
                total_written = len(first_chunk)

                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"Uploaded file exceeds the {eff_max_upload_mb} MB maximum limit.",
                        )
                    tmp.write(chunk)

            record = manager.create_uploaded_job(
                temp_video_path=tmp_path,
                original_filename=safe_display_name,
                canonical_ext=canonical_ext,
            )
            tmp_path = None  # moved safely under uuid4 job folder
            return UploadResponse(
                job_id=record.job_id,
                status=record.status,
                video_meta=record.video_meta,
                preview_frame_url=f"/api/jobs/{record.job_id}/preview",
                suggested_calibration=record.suggested_calibration,
            )
        except HTTPException:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        except ValueError as exc:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception:  # noqa: BLE001
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            logger.exception("Video upload failed")
            raise HTTPException(status_code=500, detail="Failed to store uploaded video.") from None
        finally:
            await file.close()

    @app.post("/api/process/{job_id}", response_model=JobStatusResponse, tags=["Jobs"])
    def process_job(
        job_id: str,
        http_request: Request,
        request: Optional[ProcessJobRequest] = None,
    ) -> JobStatusResponse:
        safe_id = _require_valid_job_id(job_id)
        client_ip = _extract_client_ip(http_request)
        allowed, retry_after = process_limiter.check_and_record(client_ip)
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="Processing rate limit exceeded. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

        req = request or ProcessJobRequest()
        try:
            eff_l, eff_w = req.pitch_dimensions.resolved_bounds()
            pitch_dims = build_pitch_dimensions(
                preset=req.pitch_dimensions.preset,
                length_m=eff_l,
                width_m=eff_w,
            )
            if req.calibration.mode == "manual":
                for x_m, y_m in req.calibration.pitch_points:
                    if not (-5.0 <= x_m <= pitch_dims.length_m + 5.0 and -5.0 <= y_m <= pitch_dims.width_m + 5.0):
                        raise ValueError(
                            f"Calibration point ({x_m}, {y_m}) out of pitch bounds [0..{pitch_dims.length_m}] x [0..{pitch_dims.width_m}]."
                        )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            record = manager.start_processing(job_id=safe_id, request=req)
            return record.to_status_response()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/status/{job_id}", response_model=JobStatusResponse, tags=["Jobs"])
    def get_job_status(job_id: str) -> JobStatusResponse:
        safe_id = _require_valid_job_id(job_id)
        record = manager.get_job(safe_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return record.to_status_response()

    @app.get("/api/jobs", response_model=List[JobStatusResponse], tags=["Jobs"])
    def list_jobs() -> List[JobStatusResponse]:
        return manager.list_jobs()

    @app.delete("/api/jobs/{job_id}", tags=["Jobs"])
    def delete_job(job_id: str) -> JSONResponse:
        safe_id = _require_valid_job_id(job_id)
        try:
            deleted = manager.delete_job(safe_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Job not found.")
        return JSONResponse({"deleted": True, "job_id": safe_id})

    @app.get("/api/jobs/{job_id}/preview", tags=["Media"])
    def get_preview_frame(job_id: str) -> FileResponse:
        safe_id = _require_valid_job_id(job_id)
        record = manager.get_job(safe_id)
        if record is None or not record.preview_frame_path.exists():
            raise HTTPException(status_code=404, detail="Preview frame not found.")
        safe_path = ensure_within_directory(manager.data_dir, record.preview_frame_path)
        return FileResponse(path=str(safe_path), media_type="image/jpeg")

    @app.get("/api/jobs/{job_id}/video", tags=["Media"])
    def get_output_video(
        job_id: str,
        download: bool = Query(default=False, description="Force Content-Disposition attachment download"),
    ) -> FileResponse:
        safe_id = _require_valid_job_id(job_id)
        record = manager.get_job(safe_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if record.status != "completed" or not record.output_video_path.exists():
            raise HTTPException(status_code=409, detail="Output video not ready.")

        safe_path = ensure_within_directory(manager.data_dir, record.output_video_path)
        headers = {}
        if download:
            safe_stem = Path(sanitize_display_filename(record.video_meta.filename)).stem
            headers["Content-Disposition"] = f'attachment; filename="pitchradar_{safe_stem}_{safe_id[:8]}.mp4"'
        return FileResponse(path=str(safe_path), media_type="video/mp4", headers=headers)

    @app.get("/api/jobs/{job_id}/telemetry", response_model=TelemetryExport, tags=["Media"])
    def get_telemetry(
        job_id: str,
        download: bool = Query(default=False, description="Force JSON file download"),
    ):
        safe_id = _require_valid_job_id(job_id)
        record = manager.get_job(safe_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if record.status != "completed" or not record.telemetry_path.exists():
            raise HTTPException(status_code=409, detail="Telemetry not ready.")

        safe_path = ensure_within_directory(manager.data_dir, record.telemetry_path)
        if download:
            safe_stem = Path(sanitize_display_filename(record.video_meta.filename)).stem
            return FileResponse(
                path=str(safe_path),
                media_type="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="pitchradar_telemetry_{safe_stem}_{safe_id[:8]}.json"'
                },
            )

        data = json.loads(safe_path.read_text(encoding="utf-8"))
        return JSONResponse(content=data)

    @app.get("/api/evolution/catalog", tags=["Evolution"])
    def evolution_catalog() -> JSONResponse:
        return JSONResponse(content=get_evolution_catalog())

    @app.get("/api/evolution/compare", tags=["Evolution"])
    def evolution_compare(
        a: str = Query(default="barca_2011"),
        b: str = Query(default="spain_2024"),
    ) -> JSONResponse:
        catalog = get_evolution_catalog()
        by_id = {str(d["id"]): d for d in catalog["dynasties"]}
        if a not in by_id or b not in by_id:
            raise HTTPException(status_code=400, detail="Unknown dynasty profile ID.")
        return JSONResponse(content=compare_dynasties(by_id[a], by_id[b]))

    @app.get("/api/what-if/presets", tags=["What-If"])
    def what_if_presets() -> JSONResponse:
        return JSONResponse(content={"presets": WHAT_IF_PRESETS})

    @app.post("/api/what-if/simulate", tags=["What-If"])
    def what_if_simulate(payload: WhatIfSimulateRequest) -> JSONResponse:
        try:
            res = run_what_if_simulation(
                base_team_id=payload.base_team_id,
                opponent_id=payload.opponent_id,
                swaps=[{"slot_role": s.slot_role, "player_dna_id": s.player_dna_id} for s in payload.swaps],
                line_shift_m=payload.line_shift_m,
                press_intensity=payload.press_intensity,
                n_rollouts=payload.n_rollouts,
            )
            return JSONResponse(content=res)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/harman/catalog", tags=["Target Curve"])
    def harman_catalog() -> JSONResponse:
        return JSONResponse(content=get_harman_catalog())

    @app.post("/api/harman/evaluate", tags=["Target Curve"])
    def harman_evaluate(payload: HarmanEvaluateRequest) -> JSONResponse:
        telemetry_data = None
        if payload.job_id:
            safe_id = _require_valid_job_id(payload.job_id)
            record = manager.get_job(safe_id)
            if record is not None and record.status == "completed" and record.telemetry_path.exists():
                safe_path = ensure_within_directory(manager.data_dir, record.telemetry_path)
                telemetry_data = json.loads(safe_path.read_text(encoding="utf-8"))
        try:
            res = evaluate_harman_benchmark(
                team_a_id=payload.team_a_id,
                team_b_id=payload.team_b_id,
                competition_id=payload.competition_id,
                intensity_delta=payload.intensity_delta,
                block_shift_m=payload.block_shift_m,
                directness_delta=payload.directness_delta,
                include_counterfactual=payload.include_counterfactual,
                telemetry=telemetry_data,
            )
            return JSONResponse(content=res)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
