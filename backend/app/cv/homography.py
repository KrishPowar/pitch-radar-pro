"""4-point homography calibration, Auto-Estimate pitch mapper, Lucas-Kanade optical flow
pan/zoom tracking, RANSAC outlier rejection, and projective-safe EMA smoothing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.config import PITCH

logger = logging.getLogger(__name__)


@dataclass
class HomographyUpdateResult:
    """Output of a single frame homography tracking step."""

    matrix: np.ndarray  # 3x3 float64 image_px -> pitch_m
    tracking_ok: bool
    inlier_count: int
    inlier_ratio: float


def validate_point_set(points: np.ndarray, min_area: float = 10.0) -> bool:
    """Verify >=4 points are finite and non-collinear (cover non-zero convex hull area)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 4:
        return False
    if not np.all(np.isfinite(pts)):
        return False
    hull = cv2.convexHull(pts.astype(np.float32))
    area = float(cv2.contourArea(hull))
    return area >= min_area


def compute_homography(
    image_points: Sequence[Sequence[float]],
    pitch_points: Sequence[Sequence[float]],
    ransac_threshold: float = 3.0,
) -> np.ndarray:
    """Compute a validated 3x3 homography mapping image pixels -> FIFA pitch meters."""
    src = np.asarray(image_points, dtype=np.float64)
    dst = np.asarray(pitch_points, dtype=np.float64)

    if src.shape != dst.shape or src.shape[0] < 4 or src.shape[1] != 2:
        raise ValueError(f"Expected >=4 matching 2D point pairs, got {src.shape} and {dst.shape}.")
    if not validate_point_set(src, min_area=25.0):
        raise ValueError("Image calibration points are collinear or cover too little area.")
    if not validate_point_set(dst, min_area=5.0):
        raise ValueError("Pitch calibration points are collinear or cover too little area.")

    method = cv2.RANSAC if src.shape[0] > 4 else 0
    H, _ = cv2.findHomography(src, dst, method=method, ransacReprojThreshold=ransac_threshold)
    if H is None or not np.all(np.isfinite(H)) or abs(float(H[2, 2])) < 1e-8:
        raise ValueError("Failed to solve a valid homography from the supplied calibration points.")

    H = H / H[2, 2]
    det = float(np.linalg.det(H))
    if abs(det) < 1e-12:
        raise ValueError("Computed homography matrix is singular.")
    return H.astype(np.float64)


def project_points(
    points_xy: np.ndarray,
    H: np.ndarray,
    clamp: bool = True,
    margin_m: float = PITCH.pitch_margin_m,
) -> np.ndarray:
    """Project (N, 2) image coordinates into FIFA pitch meters via homography H."""
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 2)

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    homog = np.hstack([pts, ones])  # (N, 3)
    mapped = (H @ homog.T).T  # (N, 3)

    w = mapped[:, 2:3]
    safe_w = np.where(np.abs(w) < 1e-6, np.where(w >= 0, 1e-6, -1e-6), w)
    out = mapped[:, :2] / safe_w

    if clamp:
        out[:, 0] = np.clip(out[:, 0], -margin_m, PITCH.length_m + margin_m)
        out[:, 1] = np.clip(out[:, 1], -margin_m, PITCH.width_m + margin_m)

    return out[0] if single else out


def estimate_interframe_homography(
    curr_pts: np.ndarray,
    prev_pts: np.ndarray,
    frame_shape: Tuple[int, int],
    ransac_threshold: float = 2.5,
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.35,
    max_corner_shift_px: float = 80.0,
) -> Tuple[Optional[np.ndarray], int, float]:
    """Estimate inter-frame warp dH mapping curr_pts -> prev_pts with RANSAC outlier rejection.

    Returns:
        (dH or None if rejected, inlier_count, inlier_ratio)
    """
    src = np.asarray(curr_pts, dtype=np.float32).reshape(-1, 2)
    dst = np.asarray(prev_pts, dtype=np.float32).reshape(-1, 2)
    n_pts = src.shape[0]
    if n_pts < max(4, min_inliers):
        return None, 0, 0.0

    dH, mask = cv2.findHomography(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
        maxIters=2000,
        confidence=0.995,
    )
    if dH is None or mask is None or not np.all(np.isfinite(dH)) or abs(float(dH[2, 2])) < 1e-8:
        return None, 0, 0.0

    inlier_count = int(np.sum(mask.ravel() > 0))
    inlier_ratio = float(inlier_count) / float(n_pts)
    if inlier_count < min_inliers or inlier_ratio < min_inlier_ratio:
        return None, inlier_count, inlier_ratio

    dH = (dH / dH[2, 2]).astype(np.float64)

    # Guard 1: reject sudden scale flips or impossible per-frame zoom jumps
    det_2x2 = float(np.linalg.det(dH[:2, :2]))
    if not (0.85 <= det_2x2 <= 1.18):
        return None, inlier_count, inlier_ratio

    # Guard 2: reject extreme corner displacement (e.g., hard broadcast cut / replay transition)
    frame_h, frame_w = frame_shape[:2]
    corners = np.array(
        [[0.0, 0.0], [frame_w, 0.0], [frame_w, frame_h], [0.0, frame_h]],
        dtype=np.float64,
    )
    warped = project_points(corners, dH, clamp=False)
    max_shift = float(np.max(np.linalg.norm(warped - corners, axis=1)))
    if not np.isfinite(max_shift) or max_shift > max_corner_shift_px:
        return None, inlier_count, inlier_ratio

    return dH, inlier_count, inlier_ratio


def auto_estimate_calibration(
    frame_bgr: np.ndarray,
    keypoint_model_path: str = "",
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Estimate 4-point Frame 1 <-> FIFA Pitch correspondence automatically.

    Uses optional fine-tuned pitch keypoint model if configured; otherwise extracts the
    dominant HSV grass pitch trapezoid for zero-config out-of-the-box homography.
    """
    frame_h, frame_w = frame_bgr.shape[:2]

    # Optional drop-in Roboflow SoccerNet pitch keypoint model hook
    cleaned_kp = (keypoint_model_path or "").strip()
    if cleaned_kp and Path(cleaned_kp).exists():
        try:
            from ultralytics import YOLO

            kp_model = YOLO(cleaned_kp)
            res = kp_model.predict(frame_bgr, verbose=False)
            if res and getattr(res[0], "keypoints", None) is not None and res[0].keypoints.xy is not None:
                xy = res[0].keypoints.xy[0].detach().cpu().numpy()
                conf = (
                    res[0].keypoints.conf[0].detach().cpu().numpy()
                    if res[0].keypoints.conf is not None
                    else np.ones(len(xy))
                )
                # Standard 4 outer pitch corners if model predicts canonical pitch keypoints
                if len(xy) >= 4 and np.sum(conf > 0.5) >= 4:
                    top4 = np.argsort(-conf)[:4]
                    img_pts = [(float(xy[i, 0]), float(xy[i, 1])) for i in top4]
                    pitch_pts = [(0.0, 0.0), (PITCH.length_m, 0.0), (PITCH.length_m, PITCH.width_m), (0.0, PITCH.width_m)]
                    if validate_point_set(np.array(img_pts), min_area=100.0):
                        return img_pts, pitch_pts
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pitch keypoint model inference failed (%s); falling back to HSV pitch trapezoid.", exc)

    # HSV green turf segmentation for perspective trapezoid estimation
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([28, 30, 30]), np.array([94, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area_ratio = float(cv2.contourArea(largest)) / float(max(1, frame_h * frame_w))
        if area_ratio >= 0.12:
            ys = largest[:, 0, 1]
            y_top = int(np.percentile(ys, 4))
            y_bot = int(np.percentile(ys, 96))
            band_h = max(8, int(0.08 * (y_bot - y_top)))

            top_band = largest[(ys >= y_top) & (ys <= y_top + band_h), 0, 0]
            bot_band = largest[(ys >= y_bot - band_h) & (ys <= y_bot), 0, 0]

            if len(top_band) >= 2 and len(bot_band) >= 2:
                tl_x, tr_x = float(np.percentile(top_band, 5)), float(np.percentile(top_band, 95))
                bl_x, br_x = float(np.percentile(bot_band, 5)), float(np.percentile(bot_band, 95))
                if (tr_x - tl_x) > 0.25 * frame_w and (br_x - bl_x) > 0.25 * frame_w and (y_bot - y_top) > 0.20 * frame_h:
                    image_pts = [
                        (tl_x, float(y_top)),
                        (tr_x, float(y_top)),
                        (br_x, float(y_bot)),
                        (bl_x, float(y_bot)),
                    ]
                    # Broadcast tactical camera typically spans central ~80% of pitch length
                    pitch_pts = [
                        (10.0, 2.0),
                        (95.0, 2.0),
                        (98.0, 66.0),
                        (7.0, 66.0),
                    ]
                    return image_pts, pitch_pts

    # Safe full-frame perspective fallback
    image_pts = [
        (0.10 * frame_w, 0.20 * frame_h),
        (0.90 * frame_w, 0.20 * frame_h),
        (0.96 * frame_w, 0.92 * frame_h),
        (0.04 * frame_w, 0.92 * frame_h),
    ]
    pitch_pts = [
        (10.0, 2.0),
        (95.0, 2.0),
        (98.0, 66.0),
        (7.0, 66.0),
    ]
    return image_pts, pitch_pts


class PitchHomographyTracker:
    """Tracks camera pan/zoom across frames using masked Lucas-Kanade optical flow + EMA smoothing."""

    def __init__(
        self,
        initial_homography: np.ndarray,
        frame_shape: Tuple[int, int],
        ema_alpha: float = 0.25,
        max_corners: int = 300,
        min_features: int = 40,
    ) -> None:
        self.H_current = (initial_homography / initial_homography[2, 2]).astype(np.float64)
        self.frame_h, self.frame_w = int(frame_shape[0]), int(frame_shape[1])
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self.max_corners = max_corners
        self.min_features = min_features

        self._image_corners = np.array(
            [
                [0.0, 0.0],
                [float(self.frame_w), 0.0],
                [float(self.frame_w), float(self.frame_h)],
                [0.0, float(self.frame_h)],
            ],
            dtype=np.float32,
        )
        self._smoothed_pitch_corners = project_points(
            self._image_corners, self.H_current, clamp=False
        ).astype(np.float64)

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None

    def _build_static_mask(
        self,
        dynamic_bboxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> np.ndarray:
        """Create uint8 mask excluding moving players/ball and top broadcast HUD."""
        mask = np.full((self.frame_h, self.frame_w), 255, dtype=np.uint8)
        # Exclude top 6% scoreboard banner
        mask[: int(0.06 * self.frame_h), :] = 0

        if dynamic_bboxes:
            pad = 12
            for bbox in dynamic_bboxes:
                x1 = max(0, int(round(float(bbox[0]))) - pad)
                y1 = max(0, int(round(float(bbox[1]))) - pad)
                x2 = min(self.frame_w, int(round(float(bbox[2]))) + pad)
                y2 = min(self.frame_h, int(round(float(bbox[3]))) + pad)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 0
        return mask

    def _detect_features(self, gray: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=12,
            blockSize=7,
            mask=mask,
        )
        return pts

    def update(
        self,
        frame_bgr: np.ndarray,
        dynamic_bboxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> HomographyUpdateResult:
        """Update homography for the current frame via Lucas-Kanade + RANSAC + EMA smoothing."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        mask = self._build_static_mask(dynamic_bboxes)

        if self._prev_gray is None:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray, mask)
            return HomographyUpdateResult(
                matrix=self.H_current.copy(),
                tracking_ok=True,
                inlier_count=0 if self._prev_pts is None else len(self._prev_pts),
                inlier_ratio=1.0,
            )

        if self._prev_pts is None or len(self._prev_pts) < self.min_features:
            self._prev_pts = self._detect_features(self._prev_gray, mask)

        if self._prev_pts is None or len(self._prev_pts) < 12:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray, mask)
            return HomographyUpdateResult(
                matrix=self.H_current.copy(),
                tracking_ok=False,
                inlier_count=0,
                inlier_ratio=0.0,
            )

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        curr_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, self._prev_pts, None, **lk_params)
        if curr_pts is None or st_fwd is None:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray, mask)
            return HomographyUpdateResult(
                matrix=self.H_current.copy(),
                tracking_ok=False,
                inlier_count=0,
                inlier_ratio=0.0,
            )

        # Forward-backward optical flow consistency check
        back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, curr_pts, None, **lk_params)
        if back_pts is None or st_bwd is None:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray, mask)
            return HomographyUpdateResult(
                matrix=self.H_current.copy(),
                tracking_ok=False,
                inlier_count=0,
                inlier_ratio=0.0,
            )

        p0 = self._prev_pts.reshape(-1, 2)
        p1 = curr_pts.reshape(-1, 2)
        p0_back = back_pts.reshape(-1, 2)

        fb_err = np.linalg.norm(p0 - p0_back, axis=1)
        valid = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 1.5)

        # Keep points landing inside frame and static mask
        xs = np.round(p1[:, 0]).astype(int)
        ys = np.round(p1[:, 1]).astype(int)
        in_bounds = (xs >= 0) & (xs < self.frame_w) & (ys >= 0) & (ys < self.frame_h)
        valid = valid & in_bounds
        if np.any(valid):
            valid_idx = np.where(valid)[0]
            mask_ok = mask[ys[valid_idx], xs[valid_idx]] > 0
            valid[valid_idx] = mask_ok

        good_prev = p0[valid]
        good_curr = p1[valid]

        dH, inliers, ratio = estimate_interframe_homography(
            curr_pts=good_curr,
            prev_pts=good_prev,
            frame_shape=(self.frame_h, self.frame_w),
        )

        tracking_ok = False
        if dH is not None:
            H_raw = self.H_current @ dH
            if abs(float(H_raw[2, 2])) > 1e-8 and np.all(np.isfinite(H_raw)):
                H_raw = H_raw / H_raw[2, 2]
                raw_pitch_corners = project_points(self._image_corners, H_raw, clamp=False)
                if np.all(np.isfinite(raw_pitch_corners)) and validate_point_set(raw_pitch_corners, min_area=10.0):
                    # Projective-safe EMA smoothing in pitch-corner space
                    self._smoothed_pitch_corners = (
                        self.ema_alpha * raw_pitch_corners
                        + (1.0 - self.ema_alpha) * self._smoothed_pitch_corners
                    )
                    H_smooth = cv2.getPerspectiveTransform(
                        self._image_corners,
                        self._smoothed_pitch_corners.astype(np.float32),
                    ).astype(np.float64)
                    if np.all(np.isfinite(H_smooth)) and abs(float(H_smooth[2, 2])) > 1e-8:
                        self.H_current = H_smooth / H_smooth[2, 2]
                        tracking_ok = True

        self._prev_gray = gray
        if tracking_ok and len(good_curr) >= self.min_features:
            self._prev_pts = good_curr.reshape(-1, 1, 2).astype(np.float32)
        else:
            self._prev_pts = self._detect_features(gray, mask)

        return HomographyUpdateResult(
            matrix=self.H_current.copy(),
            tracking_ok=tracking_ok,
            inlier_count=inliers,
            inlier_ratio=ratio,
        )

    def project_foot(self, bbox: Sequence[float], clamp: bool = True) -> Tuple[float, float]:
        """Project player's foot anchor ((x1+x2)/2, y2) onto FIFA pitch meters."""
        foot = np.array([0.5 * (float(bbox[0]) + float(bbox[2])), float(bbox[3])], dtype=np.float64)
        mapped = project_points(foot, self.H_current, clamp=clamp)
        return (float(mapped[0]), float(mapped[1]))

    def project_point(self, x_px: float, y_px: float, clamp: bool = True) -> Tuple[float, float]:
        pt = np.array([float(x_px), float(y_px)], dtype=np.float64)
        mapped = project_points(pt, self.H_current, clamp=clamp)
        return (float(mapped[0]), float(mapped[1]))
