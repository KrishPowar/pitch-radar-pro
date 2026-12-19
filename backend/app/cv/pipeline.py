"""Master two-pass CV orchestrator, H.264 FFmpeg streaming encoder, and telemetry JSON exporter."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from app.config import PITCH, settings
from app.cv.analytics import TacticalAnalysisResult, TacticalAnalyzer
from app.cv.broadcast_annotator import BroadcastAnnotator, BroadcastLayerOptions
from app.cv.detector import FootballDetector
from app.cv.homography import (
    PitchHomographyTracker,
    auto_estimate_calibration,
    compute_homography,
)
from app.cv.radar_renderer import RadarLayerOptions, TacticalRadarRenderer, compose_split_screen
from app.cv.team_classifier import TeamClassifier, TorsoSample

logger = logging.getLogger(__name__)


@dataclass
class PipelineCalibration:
    mode: str = "auto"  # "auto" | "manual"
    image_points: List[Tuple[float, float]] = field(default_factory=list)
    pitch_points: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class PipelineLayerSettings:
    voronoi: bool = True
    passing_lanes: bool = True
    team_hulls: bool = True
    speed_tags: bool = True
    broadcast_ellipses: bool = True
    ball_trail: bool = True
    velocity_arrows: bool = True


@dataclass
class PipelineProgress:
    stage: str
    progress_pct: float
    current_frame: int
    total_frames: int
    fps_processing: float
    eta_seconds: Optional[float]


@dataclass
class PipelineResult:
    output_video_path: Path
    telemetry_path: Path
    telemetry: Dict[str, object]
    frame_count: int
    fps: float
    duration_sec: float
    device: str
    model_mode: str


class H264FFmpegWriter:
    """Streams raw BGR24 frames into ffmpeg (libx264, yuv420p, +faststart, crf 20) safely."""

    def __init__(self, output_path: Path, width: int, height: int, fps: float, crf: int = 20) -> None:
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError(f"H.264 yuv420p requires even dimensions, got {width}x{height}.")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = max(1.0, float(fps))
        self.crf = int(crf)

        self._ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        self._stderr_file = tempfile.TemporaryFile(mode="w+b")
        cmd = [
            self._ffmpeg_exe,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.4f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-crf",
            str(self.crf),
            "-preset",
            "medium",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )
        self._closed = False

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._closed or self._proc.stdin is None:
            raise RuntimeError("Attempted to write to a closed H264FFmpegWriter.")
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        self._proc.stdin.write(np.ascontiguousarray(frame_bgr, dtype=np.uint8).tobytes())

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        stderr_text = ""
        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.flush()
                except Exception:  # noqa: BLE001
                    pass
                try:
                    self._proc.stdin.close()
                except Exception:  # noqa: BLE001
                    pass
            ret = self._proc.wait(timeout=120)
            self._stderr_file.seek(0)
            stderr_text = self._stderr_file.read().decode("utf-8", errors="replace").strip()
            if ret != 0:
                raise RuntimeError(f"FFmpeg H.264 encoding failed (code {ret}): {stderr_text}")
        finally:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=10)
            try:
                self._stderr_file.close()
            except Exception:  # noqa: BLE001
                pass

    def __enter__(self) -> "H264FFmpegWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if exc_type is not None:
                # Abort cleanly without raising a secondary ffmpeg error
                if self._proc.stdin is not None:
                    try:
                        self._proc.stdin.close()
                    except Exception:  # noqa: BLE001
                        pass
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                self._closed = True
                try:
                    self._stderr_file.close()
                except Exception:  # noqa: BLE001
                    pass
            else:
                self.close()
        except Exception:
            if exc_type is None:
                raise


def _bgr_to_rgb_list(bgr: Tuple[int, int, int]) -> List[int]:
    return [int(bgr[2]), int(bgr[1]), int(bgr[0])]


class PitchRadarPipeline:
    """Two-pass end-to-end football tactical intelligence CV pipeline."""

    def __init__(self, detector: Optional[FootballDetector] = None) -> None:
        self._shared_detector = detector

    def run(
        self,
        input_video_path: Path | str,
        output_video_path: Path | str,
        telemetry_json_path: Path | str,
        calibration: Optional[PipelineCalibration] = None,
        layers: Optional[PipelineLayerSettings] = None,
        progress_callback: Optional[Callable[[PipelineProgress], None]] = None,
    ) -> PipelineResult:
        in_path = Path(input_video_path)
        out_path = Path(output_video_path)
        tel_path = Path(telemetry_json_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input video not found: {in_path}")

        calib = calibration or PipelineCalibration(mode="auto")
        layer_cfg = layers or PipelineLayerSettings()
        start_time = time.perf_counter()

        def emit(stage: str, pct: float, cur: int, tot: int) -> None:
            if progress_callback is None:
                return
            elapsed = max(0.001, time.perf_counter() - start_time)
            # Estimate effective frame throughput across the two-pass pipeline
            work_frac = max(0.005, min(0.999, pct / 100.0))
            eta = (elapsed / work_frac) * (1.0 - work_frac) if pct < 99.5 else 0.0
            eff_fps = float(cur) / elapsed if cur > 0 else 0.0
            progress_callback(
                PipelineProgress(
                    stage=stage,
                    progress_pct=round(float(np.clip(pct, 0.0, 100.0)), 1),
                    current_frame=int(cur),
                    total_frames=int(tot),
                    fps_processing=round(eff_fps, 2),
                    eta_seconds=round(eta, 1),
                )
            )

        # Probe video metadata
        width, height, fps, est_frames = self._probe_video(in_path)
        emit("detection", 1.0, 0, est_frames)

        # Initialize detector (auto CUDA FP16 / CPU fallback)
        detector = self._shared_detector or FootballDetector(fps=fps)
        detector.reset_tracker(fps=fps)

        # ------------------------------------------------------------------
        # PASS 1: Detection + ByteTrack + Optical Flow Homography + Torso Crops
        # ------------------------------------------------------------------
        raw_pass1_players: List[List[Dict[str, object]]] = []
        raw_ball_pitch: List[Optional[Tuple[float, float]]] = []
        raw_ball_image: List[Optional[Tuple[float, float]]] = []
        torso_samples: List[TorsoSample] = []

        homography_tracker: Optional[PitchHomographyTracker] = None
        used_calib_mode = calib.mode
        used_img_pts: List[Tuple[float, float]] = []
        used_pitch_pts: List[Tuple[float, float]] = []

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open input video: {in_path}")

        actual_frames = 0
        try:
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break

                if homography_tracker is None:
                    if calib.mode == "manual" and len(calib.image_points) >= 4 and len(calib.pitch_points) >= 4:
                        used_img_pts = [(float(p[0]), float(p[1])) for p in calib.image_points]
                        used_pitch_pts = [(float(p[0]), float(p[1])) for p in calib.pitch_points]
                        H0 = compute_homography(used_img_pts, used_pitch_pts)
                        used_calib_mode = "manual"
                    else:
                        used_img_pts, used_pitch_pts = auto_estimate_calibration(
                            frame_bgr, keypoint_model_path=settings.pitch_keypoint_model_path
                        )
                        H0 = compute_homography(used_img_pts, used_pitch_pts)
                        used_calib_mode = "auto"

                    homography_tracker = PitchHomographyTracker(
                        initial_homography=H0,
                        frame_shape=frame_bgr.shape[:2],
                    )

                dets = detector.detect_and_track(frame_bgr, frame_idx=actual_frames)

                dynamic_bboxes = [p.bbox for p in dets.players]
                if dets.ball is not None:
                    dynamic_bboxes.append(dets.ball.bbox)
                homography_tracker.update(frame_bgr, dynamic_bboxes=dynamic_bboxes)

                frame_player_records: List[Dict[str, object]] = []
                for p in dets.players:
                    if p.track_id is None:
                        continue
                    x_m, y_m = homography_tracker.project_foot(p.bbox, clamp=True)
                    torso = TeamClassifier.extract_torso_color(frame_bgr, p.bbox)
                    if torso is not None:
                        lab_vec, bgr_vec = torso
                        torso_samples.append(
                            TorsoSample(track_id=p.track_id, role=p.role, lab=lab_vec, bgr=bgr_vec)
                        )
                    frame_player_records.append(
                        {
                            "track_id": p.track_id,
                            "role": p.role,
                            "bbox": p.bbox.copy(),
                            "x_m": x_m,
                            "y_m": y_m,
                        }
                    )

                raw_pass1_players.append(frame_player_records)

                if dets.ball is not None:
                    bcx, bcy = dets.ball.center_point
                    bx_m, by_m = homography_tracker.project_point(bcx, bcy, clamp=True)
                    raw_ball_pitch.append((bx_m, by_m))
                    raw_ball_image.append((bcx, bcy))
                else:
                    raw_ball_pitch.append(None)
                    raw_ball_image.append(None)

                actual_frames += 1
                if actual_frames % 3 == 0 or actual_frames == est_frames:
                    pct = 2.0 + 46.0 * (actual_frames / max(1, est_frames))
                    emit("detection", min(48.0, pct), actual_frames, max(actual_frames, est_frames))
        finally:
            cap.release()

        if actual_frames == 0:
            raise RuntimeError(f"Input video contained 0 readable frames: {in_path}")

        total_frames = actual_frames

        # ------------------------------------------------------------------
        # STAGE 2: Team Classification (K-Means + Temporal Majority Voting)
        # ------------------------------------------------------------------
        emit("team_classification", 50.0, total_frames, total_frames)
        classifier = TeamClassifier()
        palette = classifier.fit(torso_samples)
        track_teams = classifier.assign_tracks_majority(torso_samples)

        for plist in raw_pass1_players:
            for rec in plist:
                tid = int(rec["track_id"])
                role = str(rec["role"])
                if role in ("referee", "goalkeeper"):
                    rec["team"] = role
                else:
                    rec["team"] = track_teams.get(tid, "team_a")

        # ------------------------------------------------------------------
        # STAGE 3: Tactical Analytics
        # ------------------------------------------------------------------
        emit("analytics", 56.0, total_frames, total_frames)
        analyzer = TacticalAnalyzer()
        analysis: TacticalAnalysisResult = analyzer.analyze(
            raw_frame_players=raw_pass1_players,
            raw_ball_pitch=raw_ball_pitch,
            raw_ball_image=raw_ball_image,
            fps=fps,
        )

        # ------------------------------------------------------------------
        # PASS 2: Broadcast Annotation + 2D Radar + H.264 FFmpeg Encoding
        # ------------------------------------------------------------------
        emit("rendering", 62.0, 0, total_frames)
        target_out_w = int(np.clip(width, 960, 1280))
        target_out_w -= target_out_w % 2
        radar_h = max(360, int(round(target_out_w * 0.345)))
        radar_h -= radar_h % 2

        annotator = BroadcastAnnotator(palette=palette)
        radar_renderer = TacticalRadarRenderer(
            palette=palette,
            output_width=target_out_w,
            radar_panel_height=radar_h,
        )

        b_opts = BroadcastLayerOptions(
            broadcast_ellipses=layer_cfg.broadcast_ellipses,
            speed_tags=layer_cfg.speed_tags,
            velocity_arrows=layer_cfg.velocity_arrows,
            ball_trail=layer_cfg.ball_trail,
        )
        r_opts = RadarLayerOptions(
            voronoi=layer_cfg.voronoi,
            passing_lanes=layer_cfg.passing_lanes,
            team_hulls=layer_cfg.team_hulls,
            ball_trail=layer_cfg.ball_trail,
            velocity_arrows=layer_cfg.velocity_arrows,
        )

        # Running possession counters for live HUD bar
        poss_a_cnt = 0
        poss_b_cnt = 0

        cap2 = cv2.VideoCapture(str(in_path))
        if not cap2.isOpened():
            raise RuntimeError(f"OpenCV failed to re-open input video for rendering: {in_path}")

        writer: Optional[H264FFmpegWriter] = None
        rendered_frames = 0
        try:
            for f_idx in range(total_frames):
                ok, frame_bgr = cap2.read()
                if not ok or frame_bgr is None:
                    break

                fa = analysis.frames[f_idx]
                if fa.in_possession_team == "team_a":
                    poss_a_cnt += 1
                elif fa.in_possession_team == "team_b":
                    poss_b_cnt += 1

                tot_p = poss_a_cnt + poss_b_cnt
                live_poss_a = 100.0 * poss_a_cnt / tot_p if tot_p > 0 else 50.0
                live_poss_b = 100.0 - live_poss_a

                top_annotated = annotator.annotate(frame_bgr, fa, options=b_opts)
                bottom_radar = radar_renderer.render(
                    fa,
                    team_a_poss_pct=live_poss_a,
                    team_b_poss_pct=live_poss_b,
                    options=r_opts,
                )
                split_frame = compose_split_screen(top_annotated, bottom_radar)

                if writer is None:
                    writer = H264FFmpegWriter(
                        output_path=out_path,
                        width=split_frame.shape[1],
                        height=split_frame.shape[0],
                        fps=fps,
                        crf=20,
                    )

                writer.write(split_frame)
                rendered_frames += 1

                if rendered_frames % 3 == 0 or rendered_frames == total_frames:
                    stage_name = "encoding" if rendered_frames > int(0.88 * total_frames) else "rendering"
                    pct = 62.0 + 35.0 * (rendered_frames / float(total_frames))
                    emit(stage_name, min(97.0, pct), rendered_frames, total_frames)
        finally:
            cap2.release()
            if writer is not None:
                writer.close()

        if not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError(f"H.264 output MP4 was not written properly: {out_path}")

        # ------------------------------------------------------------------
        # STAGE 4: Build & Export Telemetry JSON
        # ------------------------------------------------------------------
        duration_sec = round(total_frames / fps, 3)
        device_label = f"{detector.device} (fp16)" if detector.half else detector.device

        telemetry_dict = self._build_telemetry_payload(
            analysis=analysis,
            palette=palette,
            width=width,
            height=height,
            fps=fps,
            frame_count=total_frames,
            duration_sec=duration_sec,
            device_label=device_label,
            model_mode=detector.model_mode,
            model_source=detector.model_source,
            calibration_mode=used_calib_mode,
            image_points=used_img_pts,
            pitch_points=used_pitch_pts,
            layers=layer_cfg,
        )

        tel_path.parent.mkdir(parents=True, exist_ok=True)
        tel_path.write_text(json.dumps(telemetry_dict, indent=2), encoding="utf-8")

        emit("done", 100.0, total_frames, total_frames)

        return PipelineResult(
            output_video_path=out_path,
            telemetry_path=tel_path,
            telemetry=telemetry_dict,
            frame_count=rendered_frames,
            fps=fps,
            duration_sec=duration_sec,
            device=device_label,
            model_mode=detector.model_mode,
        )

    @staticmethod
    def _probe_video(path: Path) -> Tuple[int, int, float, int]:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {path}")
        try:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not np.isfinite(fps) or fps <= 1.0 or fps > 120.0:
                fps = 25.0
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n <= 0:
                n = 1
            return w, h, fps, n
        finally:
            cap.release()

    @staticmethod
    def _build_telemetry_payload(
        analysis: TacticalAnalysisResult,
        palette,
        width: int,
        height: int,
        fps: float,
        frame_count: int,
        duration_sec: float,
        device_label: str,
        model_mode: str,
        model_source: str,
        calibration_mode: str,
        image_points: Sequence[Tuple[float, float]],
        pitch_points: Sequence[Tuple[float, float]],
        layers: PipelineLayerSettings,
    ) -> Dict[str, object]:
        compact_frames: List[Dict[str, object]] = []
        for fa in analysis.frames:
            compact_frames.append(
                {
                    "frame_idx": fa.frame_idx,
                    "timestamp_sec": fa.timestamp_sec,
                    "ball": {
                        "valid": fa.ball.valid,
                        "interpolated": fa.ball.interpolated,
                        "x_m": round(fa.ball.x_m, 2) if fa.ball.x_m is not None else None,
                        "y_m": round(fa.ball.y_m, 2) if fa.ball.y_m is not None else None,
                        "speed_kmh": round(fa.ball.speed_kmh, 2),
                    },
                    "voronoi": {
                        "team_a_pct": fa.voronoi.team_a_pct,
                        "team_b_pct": fa.voronoi.team_b_pct,
                    },
                    "team_a_hull_area_m2": fa.team_a_hull_area_m2,
                    "team_b_hull_area_m2": fa.team_b_hull_area_m2,
                    "in_possession_team": fa.in_possession_team,
                    "ball_carrier_id": fa.ball_carrier_id,
                    "open_passing_lanes": sum(1 for ln in fa.passing_lanes if ln.status == "open"),
                    "players": [
                        {
                            "track_id": p.track_id,
                            "team": p.team,
                            "x_m": round(p.x_m, 2),
                            "y_m": round(p.y_m, 2),
                            "speed_kmh": round(p.speed_kmh, 2),
                        }
                        for p in fa.players
                    ],
                }
            )

        return {
            "metadata": {
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "frame_count": frame_count,
                "duration_sec": duration_sec,
                "pitch_length_m": PITCH.length_m,
                "pitch_width_m": PITCH.width_m,
                "device": device_label,
                "model_mode": model_mode,
                "model_source": model_source,
                "calibration_mode": calibration_mode,
                "calibration_image_points": [[round(p[0], 2), round(p[1], 2)] for p in image_points],
                "calibration_pitch_points": [[round(p[0], 2), round(p[1], 2)] for p in pitch_points],
                "layers": asdict(layers),
            },
            "teams": {
                "team_a": {
                    "label": "Team A",
                    "color_rgb": _bgr_to_rgb_list(palette.team_a_bgr),
                    "color_hex": palette.team_a_hex,
                    **analysis.team_a_summary,
                },
                "team_b": {
                    "label": "Team B",
                    "color_rgb": _bgr_to_rgb_list(palette.team_b_bgr),
                    "color_hex": palette.team_b_hex,
                    **analysis.team_b_summary,
                },
            },
            "possession_timeline": analysis.possession_timeline,
            "sprint_leaderboard": [asdict(s) for s in analysis.sprint_leaderboard],
            "heatmaps": analysis.heatmaps,
            "passing_lanes_summary": analysis.passing_lanes_summary,
            "frames": compact_frames,
        }
