from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from app.cv.homography import detect_pitch_turf_mask


@dataclass
class ShotAnalysis:
    is_tactical_wide: bool
    is_scene_cut: bool
    turf_ratio: float
    hist_distance: float


class BroadcastShotFilter:
    def __init__(
        self,
        min_turf_ratio: float = 0.16,
        cut_hist_threshold: float = 0.42,
    ) -> None:
        self.min_turf_ratio = float(min_turf_ratio)
        self.cut_hist_threshold = float(cut_hist_threshold)
        self._prev_hist: Optional[np.ndarray] = None
        self.scene_cuts_detected: int = 0
        self.non_tactical_frames: int = 0

    @staticmethod
    def _compute_frame_hist(frame_bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        return hist

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        turf_mask: Optional[np.ndarray] = None,
    ) -> ShotAnalysis:
        mask = turf_mask if turf_mask is not None else detect_pitch_turf_mask(frame_bgr)
        turf_ratio = float(np.count_nonzero(mask)) / float(max(1, mask.size))

        hist = self._compute_frame_hist(frame_bgr)
        hist_dist = 0.0
        is_cut = False
        if self._prev_hist is not None:
            hist_dist = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            if hist_dist >= self.cut_hist_threshold:
                is_cut = True
                self.scene_cuts_detected += 1
        self._prev_hist = hist

        is_wide = turf_ratio >= self.min_turf_ratio
        if not is_wide:
            self.non_tactical_frames += 1

        return ShotAnalysis(
            is_tactical_wide=is_wide,
            is_scene_cut=is_cut,
            turf_ratio=round(turf_ratio, 4),
            hist_distance=round(hist_dist, 4),
        )
