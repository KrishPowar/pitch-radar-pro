"""Dual-mode YOLO object detector + tuned ByteTrack multi-object tracker.

Provides a clean CLASS_ROLE_MAP adapter so swapping base COCO yolo11m.pt for a fine-tuned
SoccerNet .pt model maps native player/goalkeeper/referee/assistant_referee/ball classes
with zero pipeline changes.
"""

from __future__ import annotations

import inspect
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

from app.config import settings

logger = logging.getLogger(__name__)

# Clean adapter maps for SoccerNet / Roboflow weights vs base COCO fallback
SOCCERNET_CLASS_ROLE_MAP: Dict[str, str] = {
    "player": "player",
    "players": "player",
    "goalkeeper": "goalkeeper",
    "gk": "goalkeeper",
    "goalie": "goalkeeper",
    "referee": "referee",
    "ref": "referee",
    "main_referee": "referee",
    "assistant_referee": "assistant_referee",
    "linesman": "assistant_referee",
    "staff": "staff",
    "coach": "staff",
    "ball": "ball",
    "football": "ball",
    "soccer ball": "ball",
}

COCO_CLASS_ROLE_MAP: Dict[str, str] = {
    "person": "player",
    "sports ball": "ball",
    "ball": "ball",
}


def resolve_class_role_map(
    model_names: object,
    detector_mode: str = "coco",
) -> Tuple[str, Dict[int, str]]:
    names_raw = model_names or {}
    if isinstance(names_raw, list):
        names = {idx: str(name).lower().strip() for idx, name in enumerate(names_raw)}
    else:
        names = {int(k): str(v).lower().strip() for k, v in dict(names_raw).items()}

    soccernet_map: Dict[int, str] = {}
    for cid, cname in names.items():
        if cname in SOCCERNET_CLASS_ROLE_MAP:
            soccernet_map[cid] = SOCCERNET_CLASS_ROLE_MAP[cname]

    mode_clean = (detector_mode or "coco").strip().lower()
    if "player" in soccernet_map.values() or (mode_clean == "football_custom" and soccernet_map):
        return "football_custom", soccernet_map

    coco_map: Dict[int, str] = {}
    for cid, cname in names.items():
        if cname in COCO_CLASS_ROLE_MAP:
            coco_map[cid] = COCO_CLASS_ROLE_MAP[cname]

    if not coco_map:
        coco_map = {0: "player", 32: "ball"}
    return "coco_fallback", coco_map


@dataclass
class TrackedObject:
    """Single detected & tracked entity in image pixel coordinates."""

    bbox: np.ndarray  # shape (4,) float32: [x1, y1, x2, y2]
    confidence: float
    role: str  # "player" | "goalkeeper" | "referee" | "assistant_referee" | "staff" | "ball"
    track_id: Optional[int] = None

    @property
    def foot_point(self) -> Tuple[float, float]:
        return (float(0.5 * (self.bbox[0] + self.bbox[2])), float(self.bbox[3]))

    @property
    def center_point(self) -> Tuple[float, float]:
        return (
            float(0.5 * (self.bbox[0] + self.bbox[2])),
            float(0.5 * (self.bbox[1] + self.bbox[3])),
        )


@dataclass
class FrameDetections:
    frame_idx: int
    players: List[TrackedObject] = field(default_factory=list)
    ball: Optional[TrackedObject] = None
    ball_candidates: List[TrackedObject] = field(default_factory=list)


def _patch_green_ratio(patch_bgr: np.ndarray) -> float:
    if patch_bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = (h >= 28) & (h <= 92) & (s >= 30) & (v >= 35)
    return float(np.count_nonzero(mask)) / float(mask.size)


def is_ball_candidate_on_turf(frame_bgr: np.ndarray, bbox: Sequence[float]) -> bool:
    frame_h, frame_w = frame_bgr.shape[:2]
    if frame_h < 16 or frame_w < 16:
        return True

    x1 = float(bbox[0])
    y1 = float(bbox[1])
    x2 = float(bbox[2])
    y2 = float(bbox[3])
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    pad = max(12, min(32, int(round(1.25 * max(bw, bh)))))
    px1 = max(0, int(round(x1)) - pad)
    py1 = max(0, int(round(y1)) - pad)
    px2 = min(frame_w, int(round(x2)) + pad)
    py2 = min(frame_h, int(round(y2)) + pad)
    patch = frame_bgr[py1:py2, px1:px2]
    if patch.size == 0:
        return False

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    green_mask = (hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 92) & (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 35)

    ix1 = max(0, int(round(x1)) - px1)
    iy1 = max(0, int(round(y1)) - py1)
    ix2 = min(patch.shape[1], int(round(x2)) - px1)
    iy2 = min(patch.shape[0], int(round(y2)) - py1)
    valid_ring = np.ones(green_mask.shape, dtype=bool)
    if ix2 > ix1 and iy2 > iy1:
        valid_ring[iy1:iy2, ix1:ix2] = False
    ring_pixels = int(np.count_nonzero(valid_ring))
    if ring_pixels == 0:
        return False
    ring_green = float(np.count_nonzero(green_mask & valid_ring)) / float(ring_pixels)

    in_hud_margin = (
        cy < 0.12 * frame_h
        or cy > 0.94 * frame_h
        or (cy < 0.22 * frame_h and (cx < 0.34 * frame_w or cx > 0.74 * frame_w))
    )
    if in_hud_margin:
        mid_row = max(1, green_mask.shape[0] // 2)
        upper_valid = valid_ring[:mid_row, :]
        upper_px = int(np.count_nonzero(upper_valid))
        upper_green = (
            float(np.count_nonzero(green_mask[:mid_row, :] & upper_valid)) / float(upper_px)
            if upper_px > 0
            else 0.0
        )
        return ring_green >= 0.45 and upper_green >= 0.35

    if ring_green >= 0.14:
        return True

    if 0.16 * frame_h <= cy <= 0.78 * frame_h and 0.08 * frame_w <= cx <= 0.92 * frame_w:
        by1 = min(frame_h, int(round(y2)) + 4)
        by2 = min(frame_h, by1 + max(48, int(round(0.14 * frame_h))))
        bx1 = max(0, int(round(cx)) - 28)
        bx2 = min(frame_w, int(round(cx)) + 28)
        if by2 > by1 and bx2 > bx1:
            return _patch_green_ratio(frame_bgr[by1:by2, bx1:bx2]) >= 0.30

    return False


def resolve_compute_device(
    requested_device: str = "auto",
    use_half_precision: bool = True,
) -> Tuple[str, bool, Optional[str]]:
    """Resolve PyTorch compute device and FP16 flag safely."""
    req = (requested_device or "auto").strip().lower()
    if req == "cpu":
        return "cpu", False, None

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None

    if req == "auto":
        device = "cuda:0" if cuda_available else "cpu"
    elif req.startswith("cuda"):
        device = req if cuda_available else "cpu"
    else:
        device = "cpu"

    half = bool(use_half_precision and device.startswith("cuda"))
    return device, half, gpu_name


class _NumpyBoxesAdapter:
    """Lightweight NumPy detection view compatible with Ultralytics BYTETracker.update()."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        cx = 0.5 * (self.xyxy[:, 0] + self.xyxy[:, 2])
        cy = 0.5 * (self.xyxy[:, 1] + self.xyxy[:, 3])
        w = np.maximum(0.0, self.xyxy[:, 2] - self.xyxy[:, 0])
        h = np.maximum(0.0, self.xyxy[:, 3] - self.xyxy[:, 1])
        self.xywh = np.column_stack([cx, cy, w, h]).astype(np.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def __getitem__(self, idx) -> "_NumpyBoxesAdapter":
        return _NumpyBoxesAdapter(self.xyxy[idx], self.conf[idx], self.cls[idx])


class _ByteTrackWrapper:
    """Tuned ByteTrack wrapper supporting both supervision<0.28 and Ultralytics BYTETracker.

    Uses a generous lost-track buffer (~75-90 frames), higher activation/new-track thresholds,
    and a minimum_consecutive_frames gate to eliminate ID fragmentation during occlusions & pans.
    """

    def __init__(self, fps: float, minimum_consecutive_frames: int = 3) -> None:
        fps_int = max(1, int(round(fps)))
        lost_buffer = int(np.clip(round(fps_int * 3.0), 60, 90))
        self.min_consecutive = max(1, int(minimum_consecutive_frames))
        self._seen_counts: Dict[int, int] = defaultdict(int)

        if hasattr(sv, "ByteTrack"):
            sig = inspect.signature(sv.ByteTrack.__init__)
            params = sig.parameters
            kwargs: Dict[str, object] = {}
            if "track_activation_threshold" in params:
                kwargs["track_activation_threshold"] = 0.32
            elif "track_thresh" in params:
                kwargs["track_thresh"] = 0.32
            if "lost_track_buffer" in params:
                kwargs["lost_track_buffer"] = lost_buffer
            elif "track_buffer" in params:
                kwargs["track_buffer"] = lost_buffer
            if "minimum_matching_threshold" in params:
                kwargs["minimum_matching_threshold"] = 0.85
            elif "match_thresh" in params:
                kwargs["match_thresh"] = 0.85
            if "minimum_consecutive_frames" in params:
                kwargs["minimum_consecutive_frames"] = self.min_consecutive
            if "frame_rate" in params:
                kwargs["frame_rate"] = fps_int
            self._sv_tracker = sv.ByteTrack(**kwargs)
            self._ultra_tracker = None
        else:
            args = SimpleNamespace(
                track_high_thresh=0.32,
                track_low_thresh=0.12,
                new_track_thresh=0.38,
                track_buffer=lost_buffer,
                match_thresh=0.85,
                fuse_score=True,
            )
            self._sv_tracker = None
            self._ultra_tracker = BYTETracker(args)

    def update_with_detections(self, detections: sv.Detections) -> sv.Detections:
        if self._sv_tracker is not None:
            return self._sv_tracker.update_with_detections(detections)

        assert self._ultra_tracker is not None
        if len(detections) == 0:
            empty = _NumpyBoxesAdapter(np.empty((0, 4)), np.empty((0,)), np.empty((0,)))
            self._ultra_tracker.update(empty)
            return sv.Detections.empty()

        adapter = _NumpyBoxesAdapter(
            xyxy=detections.xyxy,
            conf=detections.confidence if detections.confidence is not None else np.ones(len(detections)),
            cls=detections.class_id if detections.class_id is not None else np.zeros(len(detections)),
        )
        tracks = self._ultra_tracker.update(adapter)
        if tracks is None or len(tracks) == 0:
            return sv.Detections.empty()

        tracks = np.asarray(tracks, dtype=np.float32)
        keep_mask: List[bool] = []
        for row in tracks:
            tid = int(row[4])
            self._seen_counts[tid] += 1
            keep_mask.append(self._seen_counts[tid] >= self.min_consecutive)

        keep = np.array(keep_mask, dtype=bool)
        if not np.any(keep):
            return sv.Detections.empty()

        tracks = tracks[keep]
        out = sv.Detections(
            xyxy=tracks[:, :4],
            confidence=tracks[:, 5],
            class_id=tracks[:, 6].astype(np.int32),
        )
        out.tracker_id = tracks[:, 4].astype(np.int32)
        return out


def compute_ball_roi_box(
    last_center_xy: Tuple[float, float],
    velocity_xy: Tuple[float, float],
    frame_w: int,
    frame_h: int,
    roi_size: int = 384,
) -> Tuple[int, int, int, int]:
    size = max(64, min(int(roi_size), int(frame_w), int(frame_h)))
    pred_x = float(last_center_xy[0]) + float(velocity_xy[0])
    pred_y = float(last_center_xy[1]) + float(velocity_xy[1])
    half = size // 2
    x1 = int(round(pred_x)) - half
    y1 = int(round(pred_y)) - half
    x1 = max(0, min(int(frame_w) - size, x1))
    y1 = max(0, min(int(frame_h) - size, y1))
    return (x1, y1, x1 + size, y1 + size)


class FootballDetector:
    """Dual-mode YOLO + ByteTrack detector for football broadcast footage."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        use_half: Optional[bool] = None,
        player_conf: Optional[float] = None,
        ball_conf: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        fps: float = 25.0,
    ) -> None:
        self.device, self.half, self.gpu_name = resolve_compute_device(
            requested_device=device or settings.device,
            use_half_precision=settings.use_half_precision if use_half is None else use_half,
        )
        self.player_conf = settings.player_conf_threshold if player_conf is None else player_conf
        self.ball_conf = settings.ball_conf_threshold if ball_conf is None else ball_conf
        self.iou_threshold = settings.iou_threshold if iou_threshold is None else iou_threshold

        configured_path = model_path or settings.detector_model_path or settings.player_model_path
        self.model, self.model_source = self._load_model(configured_path)
        self.model_mode, self.class_role_map = resolve_class_role_map(
            getattr(self.model, "names", {}),
            detector_mode=settings.detector_mode,
        )
        self.target_class_ids: List[int] = sorted(self.class_role_map.keys())
        self.ball_class_ids: List[int] = sorted(
            cid for cid, role in self.class_role_map.items() if role == "ball"
        )
        self.ball_imgsz: int = (
            int(settings.ball_imgsz)
            if int(settings.ball_imgsz) >= 320
            else (1280 if self.device.startswith("cuda") else 960)
        )

        self.tracker = _ByteTrackWrapper(fps=fps)
        self._last_ball_center: Optional[np.ndarray] = None
        self._ball_velocity_px: np.ndarray = np.zeros(2, dtype=np.float32)
        self._ball_miss_streak: int = 0

    def _load_model(self, configured_path: str) -> Tuple[YOLO, str]:
        cleaned = (configured_path or "").strip()
        if cleaned:
            candidate = Path(cleaned)
            if candidate.exists() and candidate.is_file():
                logger.info("Loading custom player model from %s", candidate)
                return YOLO(str(candidate)), str(candidate)
            logger.warning(
                "Configured PLAYER_MODEL_PATH '%s' not found. Falling back to %s.",
                cleaned,
                settings.default_yolo_model,
            )

        for weight_name in (settings.default_yolo_model, settings.fallback_yolo_model):
            try:
                logger.info("Loading default YOLO model: %s", weight_name)
                return YOLO(weight_name), weight_name
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to load %s (%s). Trying fallback...", weight_name, exc)

        raise RuntimeError(
            "Unable to load any YOLO model (tried custom path, yolo11m.pt, and yolov8m.pt)."
        )

    def reset_tracker(self, fps: float) -> None:
        self.tracker = _ByteTrackWrapper(fps=fps)
        self._last_ball_center = None
        self._ball_velocity_px = np.zeros(2, dtype=np.float32)
        self._ball_miss_streak = 0

    def detect_and_track(self, frame_bgr: np.ndarray, frame_idx: int) -> FrameDetections:
        """Run YOLO inference + ByteTrack association on a single BGR frame."""
        frame_h, frame_w = frame_bgr.shape[:2]
        min_conf = min(self.player_conf, self.ball_conf)

        predict_kwargs = dict(
            source=frame_bgr,
            conf=min_conf,
            iou=self.iou_threshold,
            classes=self.target_class_ids,
            imgsz=self.ball_imgsz,
            device=self.device,
            verbose=False,
        )
        if self.half:
            predict_kwargs["half"] = True
        results = self.model.predict(**predict_kwargs)

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            roi_candidates: List[TrackedObject] = []
            if self._last_ball_center is not None and 0 <= self._ball_miss_streak < 6:
                self._ball_miss_streak += 1
                roi_candidates = self._detect_balls_in_roi(frame_bgr, frame_w, frame_h)
            best_ball = self._select_best_ball(roi_candidates, frame_w, frame_h)
            self._update_ball_tracker_state(best_ball, frame_w, frame_h)
            return FrameDetections(
                frame_idx=frame_idx,
                players=[],
                ball=best_ball,
                ball_candidates=roi_candidates,
            )

        boxes = results[0].boxes
        xyxy_all = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        conf_all = boxes.conf.detach().cpu().numpy().astype(np.float32)
        cls_all = boxes.cls.detach().cpu().numpy().astype(np.int32)

        player_boxes: List[np.ndarray] = []
        player_confs: List[float] = []
        player_cls_ids: List[int] = []
        ball_candidates: List[TrackedObject] = []

        for bbox, conf, cid in zip(xyxy_all, conf_all, cls_all):
            role = self.class_role_map.get(int(cid))
            if role is None:
                continue

            bw = float(bbox[2] - bbox[0])
            bh = float(bbox[3] - bbox[1])
            if bw <= 2.0 or bh <= 2.0:
                continue

            if role == "ball":
                if conf < self.ball_conf:
                    continue
                max_ball_dim = max(24.0, 0.085 * frame_h)
                aspect = bw / bh
                if bw > max_ball_dim or bh > max_ball_dim or not (0.45 <= aspect <= 2.2):
                    continue
                if not is_ball_candidate_on_turf(frame_bgr, bbox):
                    continue
                ball_candidates.append(
                    TrackedObject(bbox=bbox, confidence=float(conf), role="ball", track_id=None)
                )
            else:
                if conf < self.player_conf:
                    continue
                aspect = bw / bh
                if bh < 14.0 or bw > 0.30 * frame_w or not (0.14 <= aspect <= 1.9):
                    continue
                player_boxes.append(bbox)
                player_confs.append(float(conf))
                player_cls_ids.append(int(cid))

        tracked_players: List[TrackedObject] = []
        if player_boxes:
            sv_dets = sv.Detections(
                xyxy=np.vstack(player_boxes).astype(np.float32),
                confidence=np.array(player_confs, dtype=np.float32),
                class_id=np.array(player_cls_ids, dtype=np.int32),
            )
            tracked = self.tracker.update_with_detections(sv_dets)
            if tracked.tracker_id is not None:
                for i in range(len(tracked)):
                    tid = int(tracked.tracker_id[i])
                    cid = int(tracked.class_id[i]) if tracked.class_id is not None else 0
                    conf_val = float(tracked.confidence[i]) if tracked.confidence is not None else 0.5
                    role = self.class_role_map.get(cid, "player")
                    tracked_players.append(
                        TrackedObject(
                            bbox=tracked.xyxy[i].astype(np.float32),
                            confidence=conf_val,
                            role=role,
                            track_id=tid,
                        )
                    )

        if not ball_candidates and self._last_ball_center is not None and 0 <= self._ball_miss_streak < 6:
            self._ball_miss_streak += 1
            ball_candidates = self._detect_balls_in_roi(frame_bgr, frame_w, frame_h)

        best_ball = self._select_best_ball(ball_candidates, frame_w, frame_h)
        self._update_ball_tracker_state(best_ball, frame_w, frame_h)

        return FrameDetections(
            frame_idx=frame_idx,
            players=tracked_players,
            ball=best_ball,
            ball_candidates=ball_candidates,
        )

    def _update_ball_tracker_state(
        self,
        best_ball: Optional[TrackedObject],
        frame_w: int,
        frame_h: int,
    ) -> None:
        if best_ball is not None:
            new_c = np.array(best_ball.center_point, dtype=np.float32)
            if self._last_ball_center is not None:
                step = new_c - self._last_ball_center
                if float(np.linalg.norm(step)) < 0.25 * float(np.hypot(frame_w, frame_h)):
                    self._ball_velocity_px = 0.5 * step + 0.5 * self._ball_velocity_px
                else:
                    self._ball_velocity_px = np.zeros(2, dtype=np.float32)
            self._last_ball_center = new_c
            self._ball_miss_streak = 0
        elif self._last_ball_center is not None:
            self._ball_miss_streak += 1
            if self._ball_miss_streak > 6:
                self._ball_velocity_px = np.zeros(2, dtype=np.float32)

    def _detect_balls_in_roi(
        self,
        frame_bgr: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> List[TrackedObject]:
        if self._last_ball_center is None or not self.ball_class_ids:
            return []
        rx1, ry1, rx2, ry2 = compute_ball_roi_box(
            last_center_xy=(float(self._last_ball_center[0]), float(self._last_ball_center[1])),
            velocity_xy=(float(self._ball_velocity_px[0]), float(self._ball_velocity_px[1])),
            frame_w=frame_w,
            frame_h=frame_h,
            roi_size=384,
        )
        crop = frame_bgr[ry1:ry2, rx1:rx2]
        if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
            return []
        roi_conf = max(0.10, self.ball_conf * 0.72)
        kwargs = dict(
            source=crop,
            conf=roi_conf,
            iou=self.iou_threshold,
            classes=self.ball_class_ids,
            imgsz=384,
            device=self.device,
            verbose=False,
        )
        if self.half:
            kwargs["half"] = True
        results = self.model.predict(**kwargs)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes = results[0].boxes
        xyxy_all = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        conf_all = boxes.conf.detach().cpu().numpy().astype(np.float32)
        max_ball_dim = max(24.0, 0.085 * frame_h)
        cands: List[TrackedObject] = []
        for bbox, conf in zip(xyxy_all, conf_all):
            bw = float(bbox[2] - bbox[0])
            bh = float(bbox[3] - bbox[1])
            if bw <= 2.0 or bh <= 2.0 or bw > max_ball_dim or bh > max_ball_dim:
                continue
            aspect = bw / bh
            if not (0.45 <= aspect <= 2.2):
                continue
            shifted = np.array(
                [bbox[0] + rx1, bbox[1] + ry1, bbox[2] + rx1, bbox[3] + ry1],
                dtype=np.float32,
            )
            if not is_ball_candidate_on_turf(frame_bgr, shifted):
                continue
            cands.append(TrackedObject(bbox=shifted, confidence=float(conf), role="ball", track_id=None))
        return cands

    def _detect_ball_in_roi(
        self,
        frame_bgr: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> Optional[TrackedObject]:
        return self._select_best_ball(
            self._detect_balls_in_roi(frame_bgr, frame_w, frame_h),
            frame_w,
            frame_h,
        )

    def _select_best_ball(
        self,
        candidates: List[TrackedObject],
        frame_w: int,
        frame_h: int,
    ) -> Optional[TrackedObject]:
        if not candidates:
            return None

        if self._last_ball_center is None or len(candidates) == 1:
            chosen = max(candidates, key=lambda c: c.confidence)
            self._last_ball_center = np.array(chosen.center_point, dtype=np.float32)
            return chosen

        diag = float(np.hypot(frame_w, frame_h))
        best_score = -1e9
        chosen = candidates[0]
        for cand in candidates:
            center = np.array(cand.center_point, dtype=np.float32)
            dist_norm = float(np.linalg.norm(center - self._last_ball_center)) / max(diag, 1.0)
            score = cand.confidence - 0.65 * dist_norm
            if score > best_score:
                best_score = score
                chosen = cand

        self._last_ball_center = np.array(chosen.center_point, dtype=np.float32)
        return chosen
