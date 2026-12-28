"""Master two-pass CV orchestrator, H.264 FFmpeg streaming encoder, and telemetry JSON exporter."""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from app.config import PIPELINE_VERSION, PITCH, FifaPitchDimensions, settings
from app.cv.analytics import TacticalAnalysisResult, TacticalAnalyzer
from app.cv.broadcast_annotator import BroadcastAnnotator, BroadcastLayerOptions
from app.cv.detector import FootballDetector
from app.cv.homography import (
    HomographyDiagnostics,
    PitchHomographyTracker,
    auto_estimate_calibration,
    compute_homography,
)
from app.cv.jersey_ocr import JerseyOCRRunner
from app.cv.radar_renderer import RadarLayerOptions, TacticalRadarRenderer, compose_split_screen
from app.cv.reid import CrossExitReIDMatcher, consolidate_referee_tracks
from app.cv.shot_detector import BroadcastShotFilter
from app.cv.tactical_events import TacticalEventsAnalyzer, TacticalEventsResult
from app.cv.team_classifier import TeamClassifier, TorsoSample, TrackIdentity
from app.cv.zones import compute_zone_analytics
from app.cv.game_review import compute_game_review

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
    officials: bool = False
    offside_line: bool = False
    tactical_zones: bool = False
    busquets_lens: bool = False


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
    stage_timings_sec: Dict[str, float] = field(default_factory=dict)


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
        pitch: Optional[FifaPitchDimensions] = None,
        progress_callback: Optional[Callable[[PipelineProgress], None]] = None,
        crf: int = 20,
    ) -> PipelineResult:
        in_path = Path(input_video_path)
        out_path = Path(output_video_path)
        tel_path = Path(telemetry_json_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input video not found: {in_path}")

        calib = calibration or PipelineCalibration(mode="auto")
        layer_cfg = layers or PipelineLayerSettings()
        active_pitch = pitch or PITCH
        start_time = time.perf_counter()

        def emit(stage: str, pct: float, cur: int, tot: int) -> None:
            if progress_callback is None:
                return
            elapsed = max(0.001, time.perf_counter() - start_time)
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

        width, height, fps, est_frames = self._probe_video(in_path)
        emit("detection", 1.0, 0, est_frames)

        detector = self._shared_detector or FootballDetector(fps=fps)
        detector.reset_tracker(fps=fps)

        # ------------------------------------------------------------------
        # PASS 1: Detection + Tuned ByteTrack + Pitch-Line Homography + Crops
        # ------------------------------------------------------------------
        raw_pass1_entities: List[List[Dict[str, object]]] = []
        raw_ball_pitch: List[Optional[Tuple[float, float]]] = []
        raw_ball_image: List[Optional[Tuple[float, float]]] = []
        raw_ball_candidates: List[List[Dict[str, object]]] = []
        torso_samples: List[TorsoSample] = []
        track_raw_positions: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        track_reid_descriptors: Dict[int, List[np.ndarray]] = defaultdict(list)
        frame_homographies: List[np.ndarray] = []

        reid_matcher = CrossExitReIDMatcher(mode=settings.reid_mode)
        ocr_runner = JerseyOCRRunner(enabled=settings.enable_jersey_ocr)
        shot_filter = BroadcastShotFilter()
        stage_timings: Dict[str, float] = defaultdict(float)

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
                t_dec0 = time.perf_counter()
                ok, frame_bgr = cap.read()
                stage_timings["decode"] += time.perf_counter() - t_dec0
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
                            frame_bgr,
                            keypoint_model_path=settings.pitch_keypoint_model_path,
                            pitch=active_pitch,
                        )
                        H0 = compute_homography(used_img_pts, used_pitch_pts)
                        used_calib_mode = "auto"

                    homography_tracker = PitchHomographyTracker(
                        initial_homography=H0,
                        frame_shape=frame_bgr.shape[:2],
                        calibration_mode=used_calib_mode,
                        pitch=active_pitch,
                    )

                shot = shot_filter.evaluate(frame_bgr)
                if not shot.is_tactical_wide:
                    homography_tracker.reset_optical_flow()
                    frame_homographies.append(homography_tracker.H_current.copy())
                    raw_pass1_entities.append([])
                    raw_ball_pitch.append(None)
                    raw_ball_image.append(None)
                    raw_ball_candidates.append([])
                    actual_frames += 1
                    continue

                if shot.is_scene_cut:
                    homography_tracker.reset_optical_flow()

                t_det0 = time.perf_counter()
                dets = detector.detect_and_track(frame_bgr, frame_idx=actual_frames)
                stage_timings["detect_track"] += time.perf_counter() - t_det0

                dynamic_bboxes = [p.bbox for p in dets.players]
                if dets.ball is not None:
                    dynamic_bboxes.append(dets.ball.bbox)
                t_hom0 = time.perf_counter()
                homography_tracker.update(frame_bgr, dynamic_bboxes=dynamic_bboxes)
                frame_homographies.append(homography_tracker.H_current.copy())
                stage_timings["homography"] += time.perf_counter() - t_hom0

                frame_records: List[Dict[str, object]] = []
                for p in dets.players:
                    if p.track_id is None:
                        continue
                    raw_x_m, raw_y_m = homography_tracker.project_foot(p.bbox, clamp=False)
                    clamped_x_m, clamped_y_m = homography_tracker.project_foot(p.bbox, clamp=True)
                    track_raw_positions[p.track_id].append((raw_x_m, raw_y_m))

                    torso = TeamClassifier.extract_torso_color(frame_bgr, p.bbox)
                    if torso is not None:
                        lab_vec, bgr_vec = torso
                        torso_samples.append(
                            TorsoSample(
                                track_id=p.track_id,
                                role=p.role,
                                lab=lab_vec,
                                bgr=bgr_vec,
                                x_m=raw_x_m,
                                y_m=raw_y_m,
                            )
                        )
                    if reid_matcher.active_mode != "off" and actual_frames % 3 == 0:
                        t_reid0 = time.perf_counter()
                        desc = reid_matcher.extract_descriptor(frame_bgr, p.bbox)
                        if desc is not None:
                            track_reid_descriptors[p.track_id].append(desc)
                        stage_timings["reid"] += time.perf_counter() - t_reid0

                    if ocr_runner.enabled and actual_frames % 4 == 0:
                        ocr_runner.collect_crop(p.track_id, frame_bgr, p.bbox)

                    frame_records.append(
                        {
                            "track_id": p.track_id,
                            "role": p.role,
                            "bbox": p.bbox.copy(),
                            "x_m": clamped_x_m,
                            "y_m": clamped_y_m,
                            "raw_x_m": raw_x_m,
                            "raw_y_m": raw_y_m,
                        }
                    )

                raw_pass1_entities.append(frame_records)

                cand_objs = dets.ball_candidates if dets.ball_candidates else ([dets.ball] if dets.ball is not None else [])
                frame_ball_cands: List[Dict[str, object]] = []
                for bcand in cand_objs:
                    bcx, bcy = bcand.center_point
                    bx_m, by_m = homography_tracker.project_point(bcx, bcy, clamp=False)
                    if -0.5 <= bx_m <= active_pitch.length_m + 0.5 and -0.5 <= by_m <= active_pitch.width_m + 0.5:
                        frame_ball_cands.append(
                            {
                                "x_m": bx_m,
                                "y_m": by_m,
                                "image_xy": (bcx, bcy),
                                "confidence": float(bcand.confidence),
                            }
                        )
                raw_ball_candidates.append(frame_ball_cands)

                if frame_ball_cands:
                    top_cand = max(frame_ball_cands, key=lambda c: float(c["confidence"]))
                    raw_ball_pitch.append((float(top_cand["x_m"]), float(top_cand["y_m"])))
                    raw_ball_image.append(top_cand["image_xy"])  # type: ignore[arg-type]
                else:
                    raw_ball_pitch.append(None)
                    raw_ball_image.append(None)

                actual_frames += 1
                if actual_frames % 3 == 0 or actual_frames == est_frames:
                    pct = 2.0 + 46.0 * (actual_frames / max(1, est_frames))
                    emit("detection", min(48.0, pct), actual_frames, max(actual_frames, est_frames))
        finally:
            cap.release()

        if actual_frames == 0 or homography_tracker is None:
            raise RuntimeError(f"Input video contained 0 readable frames: {in_path}")

        total_frames = actual_frames
        homog_diag: HomographyDiagnostics = homography_tracker.get_diagnostics()

        # ------------------------------------------------------------------
        # STAGE 2: First-Class Role & Team Classification (K-Means + Spatial Gating)
        # ------------------------------------------------------------------
        emit("team_classification", 50.0, total_frames, total_frames)
        t_cls0 = time.perf_counter()
        classifier = TeamClassifier(pitch=active_pitch)
        palette = classifier.fit(torso_samples)
        identities: Dict[int, TrackIdentity] = classifier.assign_track_identities(
            torso_samples, track_positions=track_raw_positions
        )

        for plist in raw_pass1_entities:
            for rec in plist:
                tid = int(rec["track_id"])
                ident = identities.get(tid, TrackIdentity(role="player", team="A"))
                rec["role"] = ident.role
                rec["team"] = ident.team
        stage_timings["clustering"] += time.perf_counter() - t_cls0

        t_reid_m0 = time.perf_counter()
        raw_pass1_entities, reid_merges = reid_matcher.relink_tracks(
            raw_frame_entities=raw_pass1_entities,
            track_descriptors=track_reid_descriptors,
            fps=fps,
            frame_shape=(height, width),
        )
        raw_pass1_entities, ref_merges = consolidate_referee_tracks(
            raw_frame_entities=raw_pass1_entities,
            fps=fps,
        )
        reid_merges += ref_merges
        jersey_numbers: Dict[int, int] = ocr_runner.resolve_all() if ocr_runner.enabled else {}
        stage_timings["reid"] += time.perf_counter() - t_reid_m0

        emit("analytics", 56.0, total_frames, total_frames)
        t_ana0 = time.perf_counter()
        analyzer = TacticalAnalyzer()
        analysis: TacticalAnalysisResult = analyzer.analyze(
            raw_frame_players=raw_pass1_entities,
            raw_ball_pitch=raw_ball_pitch,
            raw_ball_image=raw_ball_image,
            fps=fps,
            pitch=active_pitch,
            raw_ball_candidates=raw_ball_candidates,
        )
        if jersey_numbers:
            for fa in analysis.frames:
                for pl in fa.players:
                    if pl.track_id in jersey_numbers:
                        pl.jersey_number = jersey_numbers[pl.track_id]
            for entry in analysis.sprint_leaderboard:
                if entry.track_id in jersey_numbers:
                    entry.jersey_number = jersey_numbers[entry.track_id]
        stage_timings["analytics"] += time.perf_counter() - t_ana0

        t_ev0 = time.perf_counter()
        events_analyzer = TacticalEventsAnalyzer()
        events_result: TacticalEventsResult = events_analyzer.analyze(
            analysis=analysis,
            fps=fps,
            homographies=frame_homographies,
            frame_shape=(height, width),
            pitch=active_pitch,
            jersey_numbers=jersey_numbers,
        )
        analysis.events = events_result.events
        analysis.team_a_summary["avg_xt_control_pct"] = events_result.team_a_avg_xt_pct
        analysis.team_b_summary["avg_xt_control_pct"] = events_result.team_b_avg_xt_pct
        analysis.team_a_summary["formation_hint"] = events_result.team_a_formation  # type: ignore[assignment]
        analysis.team_b_summary["formation_hint"] = events_result.team_b_formation  # type: ignore[assignment]
        analysis.team_a_summary["avg_def_line_height_m"] = events_result.team_a_avg_def_line_height_m
        analysis.team_b_summary["avg_def_line_height_m"] = events_result.team_b_avg_def_line_height_m
        analysis.team_a_summary["progressive_carries"] = events_result.team_a_progressive_carries
        analysis.team_b_summary["progressive_carries"] = events_result.team_b_progressive_carries

        ts_to_xt = {round(fa.timestamp_sec, 2): (fa.team_a_xt_pct, fa.team_b_xt_pct) for fa in analysis.frames}
        for pt in analysis.possession_timeline:
            t_key = round(float(pt["timestamp_sec"]), 2)
            xt_pair = ts_to_xt.get(t_key, (events_result.team_a_avg_xt_pct, events_result.team_b_avg_xt_pct))
            pt["team_a_xt_pct"] = xt_pair[0]
            pt["team_b_xt_pct"] = xt_pair[1]
        zones_summary = compute_zone_analytics(
            frames=analysis.frames,
            fps=fps,
            team_a_attacks_right=events_result.team_a_attacks_right,
            pitch=active_pitch,
        )
        game_review = compute_game_review(
            frames=analysis.frames,
            events=analysis.events,
            fps=fps,
            team_a_attacks_right=events_result.team_a_attacks_right,
            pitch=active_pitch,
            zones_summary=zones_summary,
        )
        stage_timings["events"] += time.perf_counter() - t_ev0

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
            pitch=active_pitch,
        )

        b_opts = BroadcastLayerOptions(
            broadcast_ellipses=layer_cfg.broadcast_ellipses,
            speed_tags=layer_cfg.speed_tags,
            velocity_arrows=layer_cfg.velocity_arrows,
            ball_trail=layer_cfg.ball_trail,
            officials=layer_cfg.officials,
            offside_line=layer_cfg.offside_line,
        )
        r_opts = RadarLayerOptions(
            voronoi=layer_cfg.voronoi,
            passing_lanes=layer_cfg.passing_lanes,
            team_hulls=layer_cfg.team_hulls,
            ball_trail=layer_cfg.ball_trail,
            velocity_arrows=layer_cfg.velocity_arrows,
            officials=layer_cfg.officials,
            offside_line=layer_cfg.offside_line,
            tactical_zones=layer_cfg.tactical_zones,
            busquets_lens=layer_cfg.busquets_lens,
            team_a_attacks_right=events_result.team_a_attacks_right,
        )

        cap2 = cv2.VideoCapture(str(in_path))
        if not cap2.isOpened():
            raise RuntimeError(f"OpenCV failed to re-open input video for rendering: {in_path}")

        writer: Optional[H264FFmpegWriter] = None
        rendered_frames = 0
        t_enc0 = time.perf_counter()
        try:
            for f_idx in range(total_frames):
                ok, frame_bgr = cap2.read()
                if not ok or frame_bgr is None:
                    break

                fa = analysis.frames[f_idx]
                top_annotated = annotator.annotate(frame_bgr, fa, options=b_opts)
                bottom_radar = radar_renderer.render(fa, options=r_opts)
                split_frame = compose_split_screen(top_annotated, bottom_radar)

                if writer is None:
                    writer = H264FFmpegWriter(
                        output_path=out_path,
                        width=split_frame.shape[1],
                        height=split_frame.shape[0],
                        fps=fps,
                        crf=crf,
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
        stage_timings["render_encode"] += time.perf_counter() - t_enc0

        if not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError(f"H.264 output MP4 was not written properly: {out_path}")

        # ------------------------------------------------------------------
        # STAGE 4: Build & Export Telemetry JSON
        # ------------------------------------------------------------------
        duration_sec = round(total_frames / fps, 3)
        device_label = f"{detector.device} (fp16)" if detector.half else detector.device

        telemetry_dict = self._build_telemetry_payload(
            analysis=analysis,
            events_result=events_result,
            zones_summary=zones_summary,
            game_review=game_review,
            palette=palette,
            homog_diag=homog_diag,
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
            reid_mode=reid_matcher.active_mode,
            reid_merges=reid_merges,
            jersey_ocr_enabled=ocr_runner.enabled,
            scene_cuts_detected=shot_filter.scene_cuts_detected,
            non_tactical_frames_skipped=shot_filter.non_tactical_frames,
            pitch=active_pitch,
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
            stage_timings_sec=dict(stage_timings),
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
        events_result: TacticalEventsResult,
        zones_summary: Dict[str, object],
        game_review: Dict[str, object],
        palette,
        homog_diag: HomographyDiagnostics,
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
        reid_mode: str = "histogram",
        reid_merges: int = 0,
        jersey_ocr_enabled: bool = False,
        scene_cuts_detected: int = 0,
        non_tactical_frames_skipped: int = 0,
        pitch: FifaPitchDimensions = PITCH,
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
                    "xt_control_pct": {
                        "team_a_pct": fa.team_a_xt_pct,
                        "team_b_pct": fa.team_b_xt_pct,
                    },
                    "def_line_x_m": fa.def_line_x_m,
                    "def_line_team": fa.def_line_team,
                    "team_a_hull_area_m2": fa.team_a_hull_area_m2,
                    "team_b_hull_area_m2": fa.team_b_hull_area_m2,
                    "in_possession_team": fa.in_possession_team,
                    "ball_carrier_id": fa.ball_carrier_id,
                    "open_passing_lanes": sum(1 for ln in fa.passing_lanes if ln.status == "open"),
                    "players": [
                        {
                            "track_id": p.track_id,
                            "jersey_number": p.jersey_number,
                            "role": p.role,
                            "team": p.team,
                            "x_m": round(p.x_m, 2),
                            "y_m": round(p.y_m, 2),
                            "speed_kmh": round(p.speed_kmh, 2),
                        }
                        for p in fa.players
                    ],
                }
            )

        officials_export = [
            {
                "track_id": o.track_id,
                "role": o.role,
                "frame": o.frame,
                "timestamp_sec": o.timestamp_sec,
                "x_m": o.x_m,
                "y_m": o.y_m,
                "speed_kmh": o.speed_kmh,
            }
            for o in analysis.officials_records
        ]

        return {
            "metadata": {
                "pipeline_version": PIPELINE_VERSION,
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "frame_count": frame_count,
                "duration_sec": duration_sec,
                "pitch_length_m": pitch.length_m,
                "pitch_width_m": pitch.width_m,
                "pitch_dimensions": {
                    "preset": pitch.preset,
                    "length_m": pitch.length_m,
                    "width_m": pitch.width_m,
                },
                "device": device_label,
                "model_mode": model_mode,
                "model_source": model_source,
                "calibration_mode": calibration_mode,
                "calibration_confidence": homog_diag.calibration_confidence,
                "mean_reproj_error_px": homog_diag.mean_reproj_error_px,
                "calibration_warning": homog_diag.calibration_warning,
                "outlier_velocity_samples_rejected": analysis.outlier_velocity_samples_rejected,
                "stitched_tracklets_count": analysis.stitched_tracklets_count,
                "reid_mode": reid_mode,
                "reid_merges": reid_merges,
                "jersey_ocr_enabled": jersey_ocr_enabled,
                "scene_cuts_detected": scene_cuts_detected,
                "non_tactical_frames_skipped": non_tactical_frames_skipped,
                "active_player_tracks_count": analysis.active_player_tracks_count,
                "officials_summary": analysis.officials_summary,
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
            "officials": officials_export,
            "events": analysis.events,
            "moments": events_result.moments,
            "pass_network": events_result.pass_network,
            "zones_summary": zones_summary,
            "game_review": game_review,
            "possession_timeline": analysis.possession_timeline,
            "sprint_leaderboard": [asdict(s) for s in analysis.sprint_leaderboard],
            "heatmaps": analysis.heatmaps,
            "passing_lanes_summary": analysis.passing_lanes_summary,
            "frames": compact_frames,
        }
