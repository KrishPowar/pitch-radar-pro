"""Thread-safe async job manager with granular CV stage progress, GPU serialization,
strict UUID path isolation, duration enforcement, and automatic TTL privacy cleanup."""

from __future__ import annotations

import json
import logging
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import build_pitch_dimensions, settings
from app.cv.detector import FootballDetector
from app.cv.homography import auto_estimate_calibration
from app.cv.pipeline import (
    PitchRadarPipeline,
    PipelineCalibration,
    PipelineLayerSettings,
    PipelineProgress,
)
from app.schemas import (
    CalibrationConfig,
    JobStateLiteral,
    JobStatusResponse,
    PipelineStageLiteral,
    ProcessJobRequest,
    VideoMetadata,
)
from app.security import ensure_within_directory, sanitize_display_filename, validate_job_id

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class JobRecord:
    """In-memory state of a single uploaded/processing/completed PitchRadar job."""

    job_id: str
    job_dir: Path
    input_video_path: Path
    preview_frame_path: Path
    output_video_path: Path
    telemetry_path: Path
    video_meta: VideoMetadata
    suggested_calibration: CalibrationConfig
    status: JobStateLiteral = "uploaded"
    stage: PipelineStageLiteral = "idle"
    progress_pct: float = 0.0
    current_frame: int = 0
    total_frames: int = 0
    fps_processing: float = 0.0
    eta_seconds: Optional[float] = None
    error_message: Optional[str] = None
    created_at: datetime = None  # type: ignore[assignment]
    updated_at: datetime = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        now = _utc_now()
        if self.created_at is None:
            self.created_at = now
        if self.updated_at is None:
            self.updated_at = now
        if self.total_frames == 0:
            self.total_frames = self.video_meta.frame_count

    def to_status_response(self) -> JobStatusResponse:
        completed = (
            self.status == "completed"
            and self.output_video_path.exists()
            and self.telemetry_path.exists()
        )
        return JobStatusResponse(
            job_id=self.job_id,
            status=self.status,
            stage=self.stage,
            progress_pct=round(float(self.progress_pct), 1),
            current_frame=int(self.current_frame),
            total_frames=int(self.total_frames),
            fps_processing=round(float(self.fps_processing), 2),
            eta_seconds=round(float(self.eta_seconds), 1) if self.eta_seconds is not None else None,
            video_meta=self.video_meta,
            preview_frame_url=f"/api/jobs/{self.job_id}/preview",
            output_video_url=f"/api/jobs/{self.job_id}/video" if completed else None,
            telemetry_url=f"/api/jobs/{self.job_id}/telemetry" if completed else None,
            error_message=self.error_message,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


def _extract_video_info_and_preview(
    video_path: Path,
    preview_path: Path,
    safe_display_name: str,
    max_duration_sec: float,
) -> Tuple[VideoMetadata, CalibrationConfig]:
    """Validate uploaded video with OpenCV, enforce max duration, save Frame 1 preview & auto-calib."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Uploaded file could not be decoded as a valid video stream.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 1.0 or fps > 120.0:
            fps = 25.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError("Uploaded video contains no readable frames.")

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if frame_count <= 0:
            counted = 1
            max_frames_cap = int(max_duration_sec * fps) + 5
            while counted <= max_frames_cap:
                ok_next, _ = cap.read()
                if not ok_next:
                    break
                counted += 1
            frame_count = counted

        duration_sec = round(frame_count / fps, 3)
        if duration_sec > max_duration_sec:
            raise ValueError(
                f"Clip duration ({duration_sec:.1f}s) exceeds the {max_duration_sec:.0f}-second maximum limit."
            )

        preview_path.parent.mkdir(parents=True, exist_ok=True)
        encoded_ok = cv2.imwrite(str(preview_path), first_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not encoded_ok:
            raise RuntimeError("Failed to write Frame 1 preview JPEG.")

        img_pts, pitch_pts = auto_estimate_calibration(
            first_frame,
            keypoint_model_path=settings.pitch_keypoint_model_path,
        )
        suggested = CalibrationConfig(
            mode="auto",
            image_points=[(round(p[0], 2), round(p[1], 2)) for p in img_pts],
            pitch_points=[(round(p[0], 2), round(p[1], 2)) for p in pitch_pts],
        )

        meta = VideoMetadata(
            filename=safe_display_name,
            width=width,
            height=height,
            fps=round(fps, 3),
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
        return meta, suggested
    finally:
        cap.release()


class JobManager:
    """Thread-safe manager coordinating uploads, background CV execution, and TTL privacy cleanup."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        max_workers: int = 2,
        max_clip_duration_sec: Optional[float] = None,
        job_ttl_minutes: Optional[int] = None,
    ) -> None:
        self.data_dir = (Path(data_dir) if data_dir is not None else settings.resolved_data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.max_clip_duration_sec = (
            float(max_clip_duration_sec)
            if max_clip_duration_sec is not None
            else float(settings.max_clip_duration_sec)
        )
        self.job_ttl_minutes = (
            int(job_ttl_minutes) if job_ttl_minutes is not None else int(settings.job_ttl_minutes)
        )

        self._lock = threading.RLock()
        self._pipeline_exec_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="pitchradar-worker")
        self._jobs: Dict[str, JobRecord] = {}
        self._shared_detector: Optional[FootballDetector] = None
        self._stop_cleanup = threading.Event()
        self._cleanup_thread: Optional[threading.Thread] = None

        self._restore_existing_jobs()
        self.cleanup_expired_jobs()
        self._start_cleanup_loop()

    def _start_cleanup_loop(self) -> None:
        if self.job_ttl_minutes <= 0:
            return

        def _loop() -> None:
            # Sweep every 5 minutes without blocking shutdown
            while not self._stop_cleanup.wait(timeout=300.0):
                try:
                    removed = self.cleanup_expired_jobs()
                    if removed > 0:
                        logger.info("TTL privacy cleanup removed %d expired job(s).", removed)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("TTL cleanup sweep encountered an error: %s", exc)

        self._cleanup_thread = threading.Thread(
            target=_loop, name="pitchradar-ttl-cleaner", daemon=True
        )
        self._cleanup_thread.start()

    def cleanup_expired_jobs(self, ttl_minutes: Optional[float] = None) -> int:
        """Delete non-active uploaded videos and artifacts older than ttl_minutes."""
        limit_mins = float(self.job_ttl_minutes if ttl_minutes is None else ttl_minutes)
        if limit_mins <= 0:
            return 0
        cutoff = _utc_now() - timedelta(minutes=limit_mins)
        expired_dirs: List[Path] = []

        with self._lock:
            expired_ids = [
                jid
                for jid, rec in self._jobs.items()
                if rec.status not in ("queued", "processing") and rec.updated_at < cutoff
            ]
            for jid in expired_ids:
                rec = self._jobs.pop(jid)
                expired_dirs.append(rec.job_dir)

        for jdir in expired_dirs:
            try:
                safe_dir = ensure_within_directory(self.data_dir, jdir)
                shutil.rmtree(safe_dir, ignore_errors=True)
            except PermissionError:
                logger.warning("Blocked unsafe cleanup path outside data_dir: %s", jdir)

        return len(expired_dirs)

    def _meta_file(self, job_dir: Path) -> Path:
        return job_dir / "job_meta.json"

    def _persist_job(self, record: JobRecord) -> None:
        payload = {
            "job_id": record.job_id,
            "input_video_name": record.input_video_path.name,
            "video_meta": record.video_meta.model_dump(),
            "suggested_calibration": record.suggested_calibration.model_dump(),
            "status": record.status,
            "stage": record.stage,
            "progress_pct": record.progress_pct,
            "current_frame": record.current_frame,
            "total_frames": record.total_frames,
            "fps_processing": record.fps_processing,
            "eta_seconds": record.eta_seconds,
            "error_message": record.error_message,
            "created_at": record.created_at.isoformat(),
            "updated_at": record.updated_at.isoformat(),
        }
        try:
            self._meta_file(record.job_dir).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to persist job metadata for %s: %s", record.job_id, exc)

    def _restore_existing_jobs(self) -> None:
        """Reload previously saved jobs from data_dir on backend restart."""
        if not self.data_dir.exists():
            return
        for child in self.data_dir.iterdir():
            if not child.is_dir():
                continue
            try:
                validate_job_id(child.name)
            except ValueError:
                continue
            meta_path = self._meta_file(child)
            if not meta_path.exists():
                continue
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                input_name = Path(str(raw["input_video_name"])).name
                input_path = ensure_within_directory(child, child / input_name)
                if not input_path.exists():
                    continue
                status: JobStateLiteral = raw.get("status", "uploaded")
                stage: PipelineStageLiteral = raw.get("stage", "idle")
                err = raw.get("error_message")
                if status in ("queued", "processing"):
                    status = "failed"
                    stage = "failed"
                    err = "Processing interrupted by server restart."

                rec = JobRecord(
                    job_id=child.name,
                    job_dir=child,
                    input_video_path=input_path,
                    preview_frame_path=child / "preview.jpg",
                    output_video_path=child / "output_split_screen.mp4",
                    telemetry_path=child / "telemetry.json",
                    video_meta=VideoMetadata(**raw["video_meta"]),
                    suggested_calibration=CalibrationConfig(**raw["suggested_calibration"]),
                    status=status,
                    stage=stage,
                    progress_pct=float(raw.get("progress_pct", 0.0)),
                    current_frame=int(raw.get("current_frame", 0)),
                    total_frames=int(raw.get("total_frames", raw["video_meta"]["frame_count"])),
                    fps_processing=float(raw.get("fps_processing", 0.0)),
                    eta_seconds=raw.get("eta_seconds"),
                    error_message=err,
                    created_at=datetime.fromisoformat(raw["created_at"]),
                    updated_at=datetime.fromisoformat(raw["updated_at"]),
                )
                self._jobs[rec.job_id] = rec
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping corrupt job dir %s: %s", child.name, exc)

    def create_uploaded_job(
        self,
        temp_video_path: Path,
        original_filename: str,
        canonical_ext: str = ".mp4",
    ) -> JobRecord:
        """Register an uploaded clip strictly under a generated uuid4 path (never user filename)."""
        job_id = uuid.uuid4().hex
        job_dir = ensure_within_directory(self.data_dir, self.data_dir / job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        safe_ext = canonical_ext if canonical_ext in (".mp4", ".mkv", ".avi") else ".mp4"
        safe_display = sanitize_display_filename(original_filename)

        dest_input = ensure_within_directory(job_dir, job_dir / f"input{safe_ext}")
        preview_path = ensure_within_directory(job_dir, job_dir / "preview.jpg")
        output_path = ensure_within_directory(job_dir, job_dir / "output_split_screen.mp4")
        telemetry_path = ensure_within_directory(job_dir, job_dir / "telemetry.json")

        try:
            shutil.move(str(temp_video_path), str(dest_input))
            video_meta, suggested_calib = _extract_video_info_and_preview(
                video_path=dest_input,
                preview_path=preview_path,
                safe_display_name=safe_display,
                max_duration_sec=self.max_clip_duration_sec,
            )
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        record = JobRecord(
            job_id=job_id,
            job_dir=job_dir,
            input_video_path=dest_input,
            preview_frame_path=preview_path,
            output_video_path=output_path,
            telemetry_path=telemetry_path,
            video_meta=video_meta,
            suggested_calibration=suggested_calib,
            status="uploaded",
            stage="idle",
            progress_pct=0.0,
            current_frame=0,
            total_frames=video_meta.frame_count,
        )

        with self._lock:
            self._jobs[job_id] = record
            self._persist_job(record)
        return record

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        validate_job_id(job_id)
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self) -> List[JobStatusResponse]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda r: r.created_at, reverse=True)
            return [r.to_status_response() for r in ordered]

    def start_processing(self, job_id: str, request: ProcessJobRequest) -> JobRecord:
        validate_job_id(job_id)
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                raise KeyError(f"Job '{job_id}' not found.")
            if record.status in ("queued", "processing"):
                raise RuntimeError(f"Job '{job_id}' is already {record.status}.")

            record.status = "queued"
            record.stage = "queued"
            record.progress_pct = 0.0
            record.current_frame = 0
            record.total_frames = record.video_meta.frame_count
            record.fps_processing = 0.0
            record.eta_seconds = None
            record.error_message = None
            record.updated_at = _utc_now()
            self._persist_job(record)

        self._executor.submit(self._run_job_worker, job_id, request)
        return record

    def _run_job_worker(self, job_id: str, request: ProcessJobRequest) -> None:
        record = self.get_job(job_id)
        if record is None:
            return

        def on_progress(p: PipelineProgress) -> None:
            with self._lock:
                rec = self._jobs.get(job_id)
                if rec is None:
                    return
                rec.status = "processing"
                rec.stage = p.stage  # type: ignore[assignment]
                rec.progress_pct = p.progress_pct
                rec.current_frame = p.current_frame
                rec.total_frames = max(1, p.total_frames)
                rec.fps_processing = p.fps_processing
                rec.eta_seconds = p.eta_seconds
                rec.updated_at = _utc_now()

        try:
            with self._lock:
                record.status = "processing"
                record.stage = "detection"
                record.progress_pct = 1.0
                record.updated_at = _utc_now()
                self._persist_job(record)

            with self._pipeline_exec_lock:
                if self._shared_detector is None:
                    self._shared_detector = FootballDetector(fps=record.video_meta.fps)

                pipeline = PitchRadarPipeline(detector=self._shared_detector)
                calib = PipelineCalibration(
                    mode=request.calibration.mode,
                    image_points=list(request.calibration.image_points),
                    pitch_points=list(request.calibration.pitch_points),
                )
                layers = PipelineLayerSettings(
                    voronoi=request.layers.voronoi,
                    passing_lanes=request.layers.passing_lanes,
                    team_hulls=request.layers.team_hulls,
                    speed_tags=request.layers.speed_tags,
                    broadcast_ellipses=request.layers.broadcast_ellipses,
                    ball_trail=request.layers.ball_trail,
                    velocity_arrows=request.layers.velocity_arrows,
                    officials=request.layers.officials,
                    offside_line=request.layers.offside_line,
                    tactical_zones=request.layers.tactical_zones,
                    busquets_lens=request.layers.busquets_lens,
                )

                eff_l, eff_w = request.pitch_dimensions.resolved_bounds()
                pitch_dims = build_pitch_dimensions(
                    preset=request.pitch_dimensions.preset,
                    length_m=eff_l,
                    width_m=eff_w,
                )
                pipeline.run(
                    input_video_path=record.input_video_path,
                    output_video_path=record.output_video_path,
                    telemetry_json_path=record.telemetry_path,
                    calibration=calib,
                    layers=layers,
                    pitch=pitch_dims,
                    progress_callback=on_progress,
                )

            with self._lock:
                record.status = "completed"
                record.stage = "done"
                record.progress_pct = 100.0
                record.current_frame = record.total_frames
                record.eta_seconds = 0.0
                record.error_message = None
                record.updated_at = _utc_now()
                self._persist_job(record)

        except Exception:  # noqa: BLE001
            logger.exception("Job %s failed during CV pipeline execution", job_id)
            with self._lock:
                record.status = "failed"
                record.stage = "failed"
                # Never expose raw internal tracebacks or filesystem paths to end users
                record.error_message = "Video processing failed. Please verify the clip and try again."
                record.eta_seconds = None
                record.updated_at = _utc_now()
                self._persist_job(record)

    def delete_job(self, job_id: str) -> bool:
        validate_job_id(job_id)
        with self._lock:
            record = self._jobs.get(job_id)
            if record is None:
                return False
            if record.status in ("queued", "processing"):
                raise RuntimeError("Cannot delete a job while it is actively processing.")
            del self._jobs[job_id]
        safe_dir = ensure_within_directory(self.data_dir, record.job_dir)
        shutil.rmtree(safe_dir, ignore_errors=True)
        return True

    def shutdown(self) -> None:
        self._stop_cleanup.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
