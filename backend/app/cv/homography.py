"""4-point homography calibration, Auto-Estimate pitch mapper, pitch-line re-anchored
Lucas-Kanade optical flow pan/zoom tracking, RANSAC outlier rejection, and residual monitoring."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.config import PITCH, FifaPitchDimensions

logger = logging.getLogger(__name__)


@dataclass
class HomographyUpdateResult:
    """Output of a single frame homography tracking step."""

    matrix: np.ndarray  # 3x3 float64 image_px -> pitch_m
    tracking_ok: bool
    inlier_count: int
    inlier_ratio: float
    reproj_error_px: float = 0.0
    reanchored: bool = False


@dataclass
class HomographyDiagnostics:
    """Clip-level calibration confidence and drift residual summary."""

    calibration_confidence: float
    mean_reproj_error_px: float
    tracked_frame_ratio: float
    reanchor_count: int
    calibration_warning: Optional[str]


def _signed_polygon_area(pts: np.ndarray) -> float:
    """Signed shoelace area of a 2D polygon; detects inverted/flipped projections."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if p.shape[0] < 3:
        return 0.0
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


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
    margin_m: Optional[float] = None,
    pitch: FifaPitchDimensions = PITCH,
) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 2)

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    homog = np.hstack([pts, ones])
    mapped = (H @ homog.T).T

    w = mapped[:, 2:3]
    safe_w = np.where(np.abs(w) < 1e-6, np.where(w >= 0, 1e-6, -1e-6), w)
    out = mapped[:, :2] / safe_w

    if clamp:
        eff_margin = pitch.pitch_margin_m if margin_m is None else float(margin_m)
        out[:, 0] = np.clip(out[:, 0], -eff_margin, pitch.length_m + eff_margin)
        out[:, 1] = np.clip(out[:, 1], -eff_margin, pitch.width_m + eff_margin)

    return out[0] if single else out


def detect_pitch_turf_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Segment green playing surface via HSV morphology."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([28, 30, 30]), np.array([94, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def extract_pitch_line_mask(frame_bgr: np.ndarray, turf_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """Detect white regulation pitch lines masked strictly to the green playing surface via HoughLinesP."""
    h, w = frame_bgr.shape[:2]
    if turf_mask is None:
        turf_mask = detect_pitch_turf_mask(frame_bgr)

    # Dilate turf slightly to include white touchlines/goal lines bordering the grass
    dilated_turf = cv2.dilate(turf_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, np.array([0, 0, 165]), np.array([180, 75, 255]))
    pitch_white = cv2.bitwise_and(white_mask, dilated_turf)

    edges = cv2.Canny(pitch_white, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=45,
        minLineLength=max(24, int(0.035 * w)),
        maxLineGap=14,
    )

    line_mask = np.zeros((h, w), dtype=np.uint8)
    line_count = 0
    if lines is not None:
        segments = np.asarray(lines, dtype=np.int32).reshape(-1, 4)
        line_count = int(len(segments))
        for x1, y1, x2, y2 in segments[:120]:
            cv2.line(line_mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thickness=9)
    return line_mask, line_count


def estimate_interframe_homography(
    curr_pts: np.ndarray,
    prev_pts: np.ndarray,
    frame_shape: Tuple[int, int],
    ransac_threshold: float = 2.5,
    min_inliers: int = 12,
    min_inlier_ratio: float = 0.35,
    max_corner_shift_px: float = 75.0,
) -> Tuple[Optional[np.ndarray], int, float, float]:
    """Estimate inter-frame warp dH mapping curr_pts -> prev_pts with strict RANSAC & geometry guards.

    Returns:
        (dH or None if rejected, inlier_count, inlier_ratio, mean_reproj_err_px)
    """
    src = np.asarray(curr_pts, dtype=np.float32).reshape(-1, 2)
    dst = np.asarray(prev_pts, dtype=np.float32).reshape(-1, 2)
    n_pts = src.shape[0]
    if n_pts < max(4, min_inliers):
        return None, 0, 0.0, 999.0

    dH, mask = cv2.findHomography(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=ransac_threshold,
        maxIters=2000,
        confidence=0.995,
    )
    if dH is None or mask is None or not np.all(np.isfinite(dH)) or abs(float(dH[2, 2])) < 1e-8:
        return None, 0, 0.0, 999.0

    inlier_bool = mask.ravel() > 0
    inlier_count = int(np.sum(inlier_bool))
    inlier_ratio = float(inlier_count) / float(n_pts)
    if inlier_count < min_inliers or inlier_ratio < min_inlier_ratio:
        return None, inlier_count, inlier_ratio, 999.0

    dH = (dH / dH[2, 2]).astype(np.float64)

    # Guard 1: reject determinant sign flips or sharp per-frame scale jumps
    det_2x2 = float(np.linalg.det(dH[:2, :2]))
    if det_2x2 <= 0.0 or not (0.88 <= det_2x2 <= 1.14):
        return None, inlier_count, inlier_ratio, 999.0

    # Guard 2: reject implausible perspective skew distortion
    if abs(float(dH[2, 0])) > 3.0e-4 or abs(float(dH[2, 1])) > 3.0e-4:
        return None, inlier_count, inlier_ratio, 999.0

    # Guard 3: reject hard broadcast cuts / extreme corner displacement or flipped quad
    frame_h, frame_w = frame_shape[:2]
    corners = np.array(
        [[0.0, 0.0], [frame_w, 0.0], [frame_w, frame_h], [0.0, frame_h]],
        dtype=np.float64,
    )
    warped = project_points(corners, dH, clamp=False)
    max_shift = float(np.max(np.linalg.norm(warped - corners, axis=1)))
    if not np.isfinite(max_shift) or max_shift > max_corner_shift_px:
        return None, inlier_count, inlier_ratio, 999.0
    if _signed_polygon_area(warped) * _signed_polygon_area(corners) <= 0.0:
        return None, inlier_count, inlier_ratio, 999.0

    # Compute mean inlier reprojection residual (px)
    proj_in = project_points(src[inlier_bool], dH, clamp=False)
    reproj_err = float(np.mean(np.linalg.norm(proj_in - dst[inlier_bool], axis=1)))
    return dH, inlier_count, inlier_ratio, reproj_err


def auto_estimate_calibration(
    frame_bgr: np.ndarray,
    keypoint_model_path: str = "",
    pitch: FifaPitchDimensions = PITCH,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    frame_h, frame_w = frame_bgr.shape[:2]
    L = pitch.length_m
    W = pitch.width_m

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
                if len(xy) >= 4 and np.sum(conf > 0.5) >= 4:
                    top4 = np.argsort(-conf)[:4]
                    img_pts = [(float(xy[i, 0]), float(xy[i, 1])) for i in top4]
                    pitch_pts = [(0.0, 0.0), (L, 0.0), (L, W), (0.0, W)]
                    if validate_point_set(np.array(img_pts), min_area=100.0):
                        return img_pts, pitch_pts
        except Exception as exc:  # noqa: BLE001
            logger.warning("Pitch keypoint model inference failed (%s); using HSV/Hough fallback.", exc)

    mask = detect_pitch_turf_mask(frame_bgr)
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
                    sees_right_end = tr_x < 0.93 * frame_w
                    sees_left_end = tl_x > 0.07 * frame_w
                    if sees_right_end and not sees_left_end:
                        pitch_pts = [(round(L * 0.33, 2), 0.0), (L, 0.0), (L, W), (round(L * 0.33, 2), W)]
                    elif sees_left_end and not sees_right_end:
                        pitch_pts = [(0.0, 0.0), (round(L * 0.67, 2), 0.0), (round(L * 0.67, 2), W), (0.0, W)]
                    elif sees_left_end and sees_right_end:
                        pitch_pts = [(0.0, 0.0), (L, 0.0), (L, W), (0.0, W)]
                    else:
                        pitch_pts = [
                            (round(L * 0.114, 2), round(W * 0.015, 2)),
                            (round(L * 0.886, 2), round(W * 0.015, 2)),
                            (round(L * 0.914, 2), round(W * 0.985, 2)),
                            (round(L * 0.086, 2), round(W * 0.985, 2)),
                        ]
                    return image_pts, pitch_pts

    image_pts = [
        (0.10 * frame_w, 0.20 * frame_h),
        (0.90 * frame_w, 0.20 * frame_h),
        (0.96 * frame_w, 0.92 * frame_h),
        (0.04 * frame_w, 0.92 * frame_h),
    ]
    pitch_pts = [
        (round(L * 0.114, 2), round(W * 0.015, 2)),
        (round(L * 0.886, 2), round(W * 0.015, 2)),
        (round(L * 0.914, 2), round(W * 0.985, 2)),
        (round(L * 0.086, 2), round(W * 0.985, 2)),
    ]
    return image_pts, pitch_pts


class PitchHomographyTracker:
    """Tracks camera pan/zoom using pitch-line re-anchored Lucas-Kanade optical flow + RANSAC guards."""

    def __init__(
        self,
        initial_homography: np.ndarray,
        frame_shape: Tuple[int, int],
        calibration_mode: str = "auto",
        ema_alpha: float = 0.45,
        max_corners: int = 320,
        min_features: int = 45,
        reanchor_interval: int = 12,
        pitch: FifaPitchDimensions = PITCH,
    ) -> None:
        self.H_current = (initial_homography / initial_homography[2, 2]).astype(np.float64)
        self.frame_h, self.frame_w = int(frame_shape[0]), int(frame_shape[1])
        self.calibration_mode = calibration_mode
        self.pitch = pitch
        self.ema_alpha = float(np.clip(ema_alpha, 0.10, 1.0))
        self.max_corners = max_corners
        self.min_features = min_features
        self.reanchor_interval = max(4, int(reanchor_interval))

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
        self._initial_sign = 1.0 if _signed_polygon_area(self._smoothed_pitch_corners) >= 0.0 else -1.0

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._frame_counter = 0
        self._tracked_ok_frames = 0
        self._reanchor_count = 0
        self._reproj_errors: List[float] = []
        self._inlier_ratios: List[float] = []

    def _build_static_mask(
        self,
        dynamic_bboxes: Optional[Sequence[Sequence[float]]] = None,
        turf_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Mask out moving players/ball and broadcast scoreboards; prioritize pitch-plane features."""
        mask = np.full((self.frame_h, self.frame_w), 255, dtype=np.uint8)
        mask[: int(0.08 * self.frame_h), :] = 0

        if turf_mask is not None and np.count_nonzero(turf_mask) > 0.12 * turf_mask.size:
            # Restrict optical flow to pitch + immediate touchline apron (avoids upper-stand parallax drift)
            apron = cv2.dilate(turf_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45)))
            mask = cv2.bitwise_and(mask, apron)

        if dynamic_bboxes:
            pad = 14
            for bbox in dynamic_bboxes:
                x1 = max(0, int(round(float(bbox[0]))) - pad)
                y1 = max(0, int(round(float(bbox[1]))) - pad)
                x2 = min(self.frame_w, int(round(float(bbox[2]))) + pad)
                y2 = min(self.frame_h, int(round(float(bbox[3]))) + pad)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = 0
        return mask

    def _detect_features(
        self,
        gray: np.ndarray,
        static_mask: np.ndarray,
        line_mask: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Prioritize corners on white pitch lines, supplemented by static turf texture."""
        pts_list: List[np.ndarray] = []
        if line_mask is not None:
            combined_line = cv2.bitwise_and(static_mask, line_mask)
            if np.count_nonzero(combined_line) > 200:
                line_pts = cv2.goodFeaturesToTrack(
                    gray,
                    maxCorners=self.max_corners // 2,
                    qualityLevel=0.01,
                    minDistance=10,
                    blockSize=7,
                    mask=combined_line,
                )
                if line_pts is not None:
                    pts_list.append(line_pts)

        rem = self.max_corners - sum(len(p) for p in pts_list)
        if rem > 30:
            gen_pts = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=rem,
                qualityLevel=0.01,
                minDistance=14,
                blockSize=7,
                mask=static_mask,
            )
            if gen_pts is not None:
                pts_list.append(gen_pts)

        if not pts_list:
            return None
        return np.vstack(pts_list).astype(np.float32)

    def _apply_goal_line_boundary_reanchor(self, turf_mask: np.ndarray) -> bool:
        """Softly re-anchor horizontal drift when the right or left pitch goal line is clearly visible."""
        if np.count_nonzero(turf_mask) < 0.15 * self.frame_h * self.frame_w:
            return False

        y_start = int(0.30 * self.frame_h)
        y_end = int(0.75 * self.frame_h)
        right_edges: List[float] = []
        left_edges: List[float] = []
        edge_ys: List[float] = []

        for y in range(y_start, y_end, 8):
            xs = np.flatnonzero(turf_mask[y] > 0)
            if len(xs) >= int(0.25 * self.frame_w):
                left_edges.append(float(xs[0]))
                right_edges.append(float(xs[-1]))
                edge_ys.append(float(y))

        if len(edge_ys) < 4:
            return False

        rightmost_x = float(np.median(right_edges))
        leftmost_x = float(np.median(left_edges))
        mid_y = float(np.median(edge_ys))

        shift_x = 0.0
        if 0.60 * self.frame_w <= rightmost_x <= 0.94 * self.frame_w:
            mapped_right = project_points(np.array([rightmost_x, mid_y]), self.H_current, clamp=False, pitch=self.pitch)
            err_right = self.pitch.length_m - float(mapped_right[0])
            if 2.0 < abs(err_right) < 0.40 * self.pitch.length_m:
                shift_x = 0.22 * err_right
        elif 0.06 * self.frame_w <= leftmost_x <= 0.40 * self.frame_w:
            mapped_left = project_points(np.array([leftmost_x, mid_y]), self.H_current, clamp=False, pitch=self.pitch)
            err_left = 0.0 - float(mapped_left[0])
            if 2.0 < abs(err_left) < 0.40 * self.pitch.length_m:
                shift_x = 0.22 * err_left

        if abs(shift_x) < 0.25:
            return False

        self._smoothed_pitch_corners[:, 0] += shift_x
        H_re = cv2.getPerspectiveTransform(
            self._image_corners,
            self._smoothed_pitch_corners.astype(np.float32),
        ).astype(np.float64)
        if np.all(np.isfinite(H_re)) and abs(float(H_re[2, 2])) > 1e-8:
            self.H_current = H_re / H_re[2, 2]
            return True
        return False

    def update(
        self,
        frame_bgr: np.ndarray,
        dynamic_bboxes: Optional[Sequence[Sequence[float]]] = None,
    ) -> HomographyUpdateResult:
        """Update homography for the current frame with pitch-line re-anchoring and RANSAC guards."""
        self._frame_counter += 1
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        turf_mask = detect_pitch_turf_mask(frame_bgr)
        static_mask = self._build_static_mask(dynamic_bboxes, turf_mask=turf_mask)

        need_line_reanchor = (self._frame_counter == 1) or (self._frame_counter % self.reanchor_interval == 0)
        line_mask: Optional[np.ndarray] = None
        if need_line_reanchor:
            line_mask, _ = extract_pitch_line_mask(frame_bgr, turf_mask=turf_mask)

        if self._prev_gray is None:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray, static_mask, line_mask=line_mask)
            self._tracked_ok_frames += 1
            return HomographyUpdateResult(
                matrix=self.H_current.copy(),
                tracking_ok=True,
                inlier_count=0 if self._prev_pts is None else len(self._prev_pts),
                inlier_ratio=1.0,
                reproj_error_px=0.0,
                reanchored=True,
            )

        if self._prev_pts is None or len(self._prev_pts) < self.min_features:
            self._prev_pts = self._detect_features(self._prev_gray, static_mask, line_mask=line_mask)

        if self._prev_pts is None or len(self._prev_pts) < 12:
            reanchored_low = False
            if need_line_reanchor and self._apply_goal_line_boundary_reanchor(turf_mask):
                reanchored_low = True
                self._reanchor_count += 1
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray, static_mask, line_mask=line_mask)
            return HomographyUpdateResult(
                matrix=self.H_current.copy(),
                tracking_ok=False,
                inlier_count=0,
                inlier_ratio=0.0,
                reproj_error_px=999.0,
                reanchored=reanchored_low,
            )

        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        curr_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, self._prev_pts, None, **lk_params)
        if curr_pts is None or st_fwd is None:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray, static_mask, line_mask=line_mask)
            return HomographyUpdateResult(self.H_current.copy(), False, 0, 0.0, 999.0)

        back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, curr_pts, None, **lk_params)
        if back_pts is None or st_bwd is None:
            self._prev_gray = gray
            self._prev_pts = self._detect_features(gray, static_mask, line_mask=line_mask)
            return HomographyUpdateResult(self.H_current.copy(), False, 0, 0.0, 999.0)

        p0 = self._prev_pts.reshape(-1, 2)
        p1 = curr_pts.reshape(-1, 2)
        p0_back = back_pts.reshape(-1, 2)

        fb_err = np.linalg.norm(p0 - p0_back, axis=1)
        valid = (st_fwd.ravel() == 1) & (st_bwd.ravel() == 1) & (fb_err < 1.5)

        xs = np.round(p1[:, 0]).astype(int)
        ys = np.round(p1[:, 1]).astype(int)
        in_bounds = (xs >= 0) & (xs < self.frame_w) & (ys >= 0) & (ys < self.frame_h)
        valid = valid & in_bounds
        if np.any(valid):
            valid_idx = np.where(valid)[0]
            valid[valid_idx] = static_mask[ys[valid_idx], xs[valid_idx]] > 0

        good_prev = p0[valid]
        good_curr = p1[valid]

        dH, inliers, ratio, reproj_err = estimate_interframe_homography(
            curr_pts=good_curr,
            prev_pts=good_prev,
            frame_shape=(self.frame_h, self.frame_w),
        )

        tracking_ok = False
        reanchored = False
        if dH is not None:
            H_raw = self.H_current @ dH
            if abs(float(H_raw[2, 2])) > 1e-8 and np.all(np.isfinite(H_raw)):
                H_raw = H_raw / H_raw[2, 2]
                raw_pitch_corners = project_points(self._image_corners, H_raw, clamp=False)
                signed_area = _signed_polygon_area(raw_pitch_corners)
                orientation_ok = (signed_area * self._initial_sign) > 0.0
                if (
                    orientation_ok
                    and np.all(np.isfinite(raw_pitch_corners))
                    and validate_point_set(raw_pitch_corners, min_area=20.0)
                ):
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
                        self._tracked_ok_frames += 1
                        self._reproj_errors.append(reproj_err)
                        self._inlier_ratios.append(ratio)

        # Periodic pitch-line & goal-line boundary re-anchoring to prevent long-pan drift
        if need_line_reanchor:
            if self._apply_goal_line_boundary_reanchor(turf_mask):
                reanchored = True
                self._reanchor_count += 1

        self._prev_gray = gray
        if tracking_ok and not need_line_reanchor and len(good_curr) >= self.min_features and ratio >= 0.55:
            self._prev_pts = good_curr.reshape(-1, 1, 2).astype(np.float32)
        else:
            if line_mask is None:
                line_mask, _ = extract_pitch_line_mask(frame_bgr, turf_mask=turf_mask)
            self._prev_pts = self._detect_features(gray, static_mask, line_mask=line_mask)
            if need_line_reanchor:
                reanchored = True
                self._reanchor_count += 1

        return HomographyUpdateResult(
            matrix=self.H_current.copy(),
            tracking_ok=tracking_ok,
            inlier_count=inliers,
            inlier_ratio=ratio,
            reproj_error_px=round(reproj_err, 3),
            reanchored=reanchored,
        )

    def get_diagnostics(self) -> HomographyDiagnostics:
        """Summarize homography tracking health and surface manual-calibration warning if needed."""
        total = max(1, self._frame_counter)
        tracked_ratio = float(self._tracked_ok_frames) / float(total)
        mean_err = float(np.mean(self._reproj_errors)) if self._reproj_errors else 0.0
        mean_inlier = float(np.mean(self._inlier_ratios)) if self._inlier_ratios else 0.5

        err_score = float(np.clip(1.0 - (mean_err / 3.5), 0.0, 1.0))
        base_conf = 0.45 * tracked_ratio + 0.35 * mean_inlier + 0.20 * err_score
        if self.calibration_mode == "manual":
            confidence = float(np.clip(base_conf * 1.10, 0.0, 1.0))
        else:
            confidence = float(np.clip(base_conf * 0.92, 0.0, 1.0))

        warning: Optional[str] = None
        if self.calibration_mode == "auto" and confidence < 0.58:
            warning = (
                f"Auto-calibration confidence is low ({confidence:.0%}, mean residual {mean_err:.2f}px). "
                "Use 4-point manual landmarks on Frame 1 for precise FIFA pitch alignment."
            )

        logger.info(
            "Homography summary: mode=%s confidence=%.2f tracked=%.1f%% mean_reproj=%.2fpx reanchors=%d",
            self.calibration_mode,
            confidence,
            tracked_ratio * 100.0,
            mean_err,
            self._reanchor_count,
        )
        return HomographyDiagnostics(
            calibration_confidence=round(confidence, 3),
            mean_reproj_error_px=round(mean_err, 3),
            tracked_frame_ratio=round(tracked_ratio, 3),
            reanchor_count=self._reanchor_count,
            calibration_warning=warning,
        )

    def reset_optical_flow(self) -> None:
        self._prev_gray = None
        self._prev_pts = None

    def project_foot(self, bbox: Sequence[float], clamp: bool = True) -> Tuple[float, float]:
        foot = np.array([0.5 * (float(bbox[0]) + float(bbox[2])), float(bbox[3])], dtype=np.float64)
        mapped = project_points(foot, self.H_current, clamp=clamp, pitch=self.pitch)
        return (float(mapped[0]), float(mapped[1]))

    def project_point(self, x_px: float, y_px: float, clamp: bool = True) -> Tuple[float, float]:
        pt = np.array([float(x_px), float(y_px)], dtype=np.float64)
        mapped = project_points(pt, self.H_current, clamp=clamp, pitch=self.pitch)
        return (float(mapped[0]), float(mapped[1]))
