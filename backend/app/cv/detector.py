"""Dual-mode YOLO object detector + ByteTrack multi-object tracker.

Supports:
- Custom Roboflow / SoccerNet weights via PLAYER_MODEL_PATH (.env)
  (classes: player, goalkeeper, referee, ball)
- Out-of-the-box COCO fallback (auto-downloads yolo11m.pt -> fallback yolov8m.pt)
  (classes: person -> player, sports ball -> ball)
- Automatic CUDA detection with FP16 half-precision and clean CPU fallback.
"""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import supervision as sv
import torch
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    """Single detected & tracked entity in image pixel coordinates."""

    bbox: np.ndarray  # shape (4,) float32: [x1, y1, x2, y2]
    confidence: float
    role: str  # "player" | "goalkeeper" | "referee" | "ball"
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
    """Per-frame structured detections from YOLO + ByteTrack."""

    frame_idx: int
    players: List[TrackedObject] = field(default_factory=list)
    ball: Optional[TrackedObject] = None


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
    """Unified ByteTrack interface supporting both supervision<0.28 and Ultralytics BYTETracker."""

    def __init__(self, fps: float) -> None:
        fps_int = max(1, int(round(fps)))
        if hasattr(sv, "ByteTrack"):
            sig = inspect.signature(sv.ByteTrack.__init__)
            params = sig.parameters
            kwargs: Dict[str, object] = {}
            if "track_activation_threshold" in params:
                kwargs["track_activation_threshold"] = 0.25
            elif "track_thresh" in params:
                kwargs["track_thresh"] = 0.25
            if "lost_track_buffer" in params:
                kwargs["lost_track_buffer"] = max(25, int(fps_int * 1.5))
            elif "track_buffer" in params:
                kwargs["track_buffer"] = max(25, int(fps_int * 1.5))
            if "minimum_matching_threshold" in params:
                kwargs["minimum_matching_threshold"] = 0.8
            elif "match_thresh" in params:
                kwargs["match_thresh"] = 0.8
            if "frame_rate" in params:
                kwargs["frame_rate"] = fps_int
            self._sv_tracker = sv.ByteTrack(**kwargs)
            self._ultra_tracker = None
        else:
            args = SimpleNamespace(
                track_high_thresh=0.25,
                track_low_thresh=0.10,
                new_track_thresh=0.25,
                track_buffer=max(30, int(fps_int * 1.5)),
                match_thresh=0.80,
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
        out = sv.Detections(
            xyxy=tracks[:, :4],
            confidence=tracks[:, 5],
            class_id=tracks[:, 6].astype(np.int32),
        )
        out.tracker_id = tracks[:, 4].astype(np.int32)
        return out


def _create_bytetrack(fps: float) -> _ByteTrackWrapper:
    """Instantiate ByteTrack wrapper cleanly across supervision/ultralytics versions."""
    return _ByteTrackWrapper(fps=fps)


class FootballDetector:
    """Dual-mode YOLO + ByteTrack detector for football broadcast footage."""

    SOCCERNET_KEYWORDS = {
        "player": "player",
        "players": "player",
        "goalkeeper": "goalkeeper",
        "gk": "goalkeeper",
        "goalie": "goalkeeper",
        "referee": "referee",
        "ref": "referee",
        "ball": "ball",
        "football": "ball",
        "soccer ball": "ball",
    }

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

        self.model, self.model_source = self._load_model(model_path or settings.player_model_path)
        self.model_mode, self.class_role_map = self._inspect_classes()
        self.target_class_ids: List[int] = sorted(self.class_role_map.keys())

        self.tracker = _create_bytetrack(fps=fps)
        self._last_ball_center: Optional[np.ndarray] = None

    def _load_model(self, configured_path: str) -> Tuple[YOLO, str]:
        """Load custom .pt weights if present, else auto-download yolo11m.pt (fallback yolov8m.pt)."""
        cleaned = (configured_path or "").strip()
        if cleaned:
            candidate = Path(cleaned)
            if candidate.exists() and candidate.is_file():
                logger.info("Loading custom player model from %s", candidate)
                return YOLO(str(candidate)), str(candidate)
            logger.warning(
                "Configured PLAYER_MODEL_PATH '%s' does not exist. Falling back to %s.",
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

    def _inspect_classes(self) -> Tuple[str, Dict[int, str]]:
        """Auto-detect SoccerNet custom classes vs COCO fallback."""
        names_raw = getattr(self.model, "names", {}) or {}
        if isinstance(names_raw, list):
            names = {idx: str(name).lower().strip() for idx, name in enumerate(names_raw)}
        else:
            names = {int(k): str(v).lower().strip() for k, v in names_raw.items()}

        soccernet_map: Dict[int, str] = {}
        for cid, cname in names.items():
            if cname in self.SOCCERNET_KEYWORDS:
                soccernet_map[cid] = self.SOCCERNET_KEYWORDS[cname]

        if "player" in soccernet_map.values():
            return "soccernet", soccernet_map

        # COCO fallback: person (0), sports ball (32)
        coco_map: Dict[int, str] = {}
        for cid, cname in names.items():
            if cname == "person":
                coco_map[cid] = "player"
            elif cname in ("sports ball", "ball"):
                coco_map[cid] = "ball"

        if not coco_map:
            coco_map = {0: "player", 32: "ball"}

        return "coco_fallback", coco_map

    def reset_tracker(self, fps: float) -> None:
        """Reset ByteTrack state between clips."""
        self.tracker = _create_bytetrack(fps=fps)
        self._last_ball_center = None

    def detect_and_track(self, frame_bgr: np.ndarray, frame_idx: int) -> FrameDetections:
        """Run YOLO inference + ByteTrack association on a single BGR frame."""
        frame_h, frame_w = frame_bgr.shape[:2]
        min_conf = min(self.player_conf, self.ball_conf)

        predict_kwargs = dict(
            source=frame_bgr,
            conf=min_conf,
            iou=self.iou_threshold,
            classes=self.target_class_ids,
            device=self.device,
            verbose=False,
        )
        if self.half:
            predict_kwargs["half"] = True
        results = self.model.predict(**predict_kwargs)

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return FrameDetections(frame_idx=frame_idx, players=[], ball=None)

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
                # Sanity check: ball must be compact & roughly square
                max_ball_dim = max(24.0, 0.085 * frame_h)
                aspect = bw / bh
                if bw > max_ball_dim or bh > max_ball_dim or not (0.45 <= aspect <= 2.2):
                    continue
                ball_candidates.append(
                    TrackedObject(bbox=bbox, confidence=float(conf), role="ball", track_id=None)
                )
            else:
                if conf < self.player_conf:
                    continue
                # Reject microscopic noise or ultra-wide non-human banners
                aspect = bw / bh
                if bh < 12.0 or bw > 0.35 * frame_w or not (0.14 <= aspect <= 2.1):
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

        best_ball = self._select_best_ball(ball_candidates, frame_w, frame_h)
        return FrameDetections(frame_idx=frame_idx, players=tracked_players, ball=best_ball)

    def _select_best_ball(
        self,
        candidates: List[TrackedObject],
        frame_w: int,
        frame_h: int,
    ) -> Optional[TrackedObject]:
        """Select the highest-score ball candidate using confidence + spatial continuity."""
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
