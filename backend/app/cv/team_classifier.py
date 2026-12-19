"""HSV grass-masked torso extraction, K-Means team clustering, and temporal majority voting."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

from app.config import THEME


@dataclass
class TorsoSample:
    """Extracted jersey color signature from a single player bounding box."""

    track_id: int
    role: str
    lab: np.ndarray  # shape (3,) float32 in OpenCV CIE-Lab space
    bgr: np.ndarray  # shape (3,) float32 in BGR space


@dataclass
class TeamPalette:
    """Resolved team cluster centroids and display colors."""

    team_a_bgr: Tuple[int, int, int]
    team_b_bgr: Tuple[int, int, int]
    team_a_hex: str
    team_b_hex: str
    centroids_lab: np.ndarray  # shape (2, 3)


def bgr_to_hex(bgr: Tuple[int, int, int]) -> str:
    b, g, r = (int(np.clip(c, 0, 255)) for c in bgr)
    return f"#{r:02X}{g:02X}{b:02X}"


def _enhance_display_bgr(bgr: np.ndarray, fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Preserve jersey hue while ensuring readable broadcast contrast on dark HUD & green pitch."""
    if bgr is None or len(bgr) != 3 or not np.all(np.isfinite(bgr)):
        return fallback
    arr = np.clip(bgr, 0, 255).astype(np.uint8).reshape(1, 1, 3)
    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV).astype(np.float32)
    # Keep white/black kits faithful; gently boost saturation/value on muted colored kits
    h, s, v = hsv[0, 0]
    if s > 35:
        s = min(235.0, max(s * 1.15, 110.0))
        v = min(245.0, max(v * 1.10, 125.0))
    else:
        # Neutral kit (white, grey, or black)
        v = 235.0 if v >= 135.0 else 75.0
    out_hsv = np.array([[[h, s, v]]], dtype=np.uint8)
    out_bgr = cv2.cvtColor(out_hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(out_bgr[0]), int(out_bgr[1]), int(out_bgr[2]))


class TeamClassifier:
    """Separates players into Team A / Team B via grass-masked jersey K-Means + majority voting."""

    # OpenCV HSV ranges for green turf (H in [0..179])
    GRASS_H_LOW: int = 32
    GRASS_H_HIGH: int = 90
    GRASS_S_MIN: int = 40
    GRASS_V_MIN: int = 35

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.kmeans: Optional[KMeans] = None
        self.cluster_to_team: Dict[int, str] = {0: "team_a", 1: "team_b"}
        self.palette = TeamPalette(
            team_a_bgr=THEME.default_team_a_bgr,
            team_b_bgr=THEME.default_team_b_bgr,
            team_a_hex=bgr_to_hex(THEME.default_team_a_bgr),
            team_b_hex=bgr_to_hex(THEME.default_team_b_bgr),
            centroids_lab=np.array([[140.0, 120.0, 95.0], [130.0, 165.0, 145.0]], dtype=np.float32),
        )
        self._cluster_dist_threshold: float = 55.0
        self._votes: Dict[int, Counter] = defaultdict(Counter)

    @classmethod
    def extract_torso_color(
        cls,
        frame_bgr: np.ndarray,
        bbox: Sequence[float],
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Extract grass-masked torso color in both CIE-Lab and BGR spaces.

        Returns:
            (lab_vec, bgr_vec) as float32 arrays of shape (3,), or None if crop is invalid.
        """
        h_img, w_img = frame_bgr.shape[:2]
        x1 = int(max(0, min(w_img - 1, round(float(bbox[0])))))
        y1 = int(max(0, min(h_img - 1, round(float(bbox[1])))))
        x2 = int(max(0, min(w_img, round(float(bbox[2])))))
        y2 = int(max(0, min(h_img, round(float(bbox[3])))))

        bw = x2 - x1
        bh = y2 - y1
        if bw < 6 or bh < 10:
            return None

        # Torso region: skips head/hair (top 18%) and shorts/legs (bottom 44%)
        ty1 = y1 + int(0.18 * bh)
        ty2 = max(ty1 + 2, y1 + int(0.56 * bh))
        tx1 = x1 + int(0.24 * bw)
        tx2 = max(tx1 + 2, x1 + int(0.76 * bw))

        crop_bgr = frame_bgr[ty1:ty2, tx1:tx2]
        if crop_bgr.size == 0:
            return None

        crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        h_ch = crop_hsv[:, :, 0]
        s_ch = crop_hsv[:, :, 1]
        v_ch = crop_hsv[:, :, 2]

        grass_mask = (
            (h_ch >= cls.GRASS_H_LOW)
            & (h_ch <= cls.GRASS_H_HIGH)
            & (s_ch >= cls.GRASS_S_MIN)
            & (v_ch >= cls.GRASS_V_MIN)
        )
        valid_mask = (~grass_mask) & (v_ch >= 20)

        # Edge-case guard: green away jersey on green pitch -> fallback to tight inner core
        if int(np.count_nonzero(valid_mask)) < max(4, int(0.10 * valid_mask.size)):
            ch, cw = crop_bgr.shape[:2]
            inner = crop_bgr[
                int(0.20 * ch) : max(int(0.80 * ch), int(0.20 * ch) + 1),
                int(0.20 * cw) : max(int(0.80 * cw), int(0.20 * cw) + 1),
            ]
            pixels_bgr = inner.reshape(-1, 3)
        else:
            pixels_bgr = crop_bgr[valid_mask]

        if pixels_bgr.shape[0] == 0:
            return None

        pixels_lab = cv2.cvtColor(pixels_bgr.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
        median_lab = np.median(pixels_lab.astype(np.float32), axis=0)
        median_bgr = np.median(pixels_bgr.astype(np.float32), axis=0)
        return median_lab, median_bgr

    def fit(self, samples: Sequence[TorsoSample]) -> TeamPalette:
        """Fit 2-cluster K-Means in CIE-Lab space across collected outfield player crops."""
        outfield = [s for s in samples if s.role == "player"]
        if len(outfield) < 2:
            return self.palette

        lab_matrix = np.vstack([s.lab for s in outfield]).astype(np.float32)
        bgr_matrix = np.vstack([s.bgr for s in outfield]).astype(np.float32)

        # Guard against degenerate identical samples
        if float(np.std(lab_matrix)) < 1e-3:
            return self.palette

        kmeans = KMeans(n_clusters=2, n_init=10, random_state=self.random_state)
        labels = kmeans.fit_predict(lab_matrix)
        self.kmeans = kmeans

        # Compute representative median BGR per cluster
        c0_bgr = np.median(bgr_matrix[labels == 0], axis=0) if np.any(labels == 0) else np.array(THEME.default_team_a_bgr)
        c1_bgr = np.median(bgr_matrix[labels == 1], axis=0) if np.any(labels == 1) else np.array(THEME.default_team_b_bgr)

        # Deterministic ordering: cluster with higher blue-vs-red diff (or higher L) -> team_a
        score0 = float(c0_bgr[0]) - float(c0_bgr[2]) + 0.1 * float(kmeans.cluster_centers_[0][0])
        score1 = float(c1_bgr[0]) - float(c1_bgr[2]) + 0.1 * float(kmeans.cluster_centers_[1][0])

        if score0 >= score1:
            self.cluster_to_team = {0: "team_a", 1: "team_b"}
            raw_a_bgr, raw_b_bgr = c0_bgr, c1_bgr
            ordered_centroids = np.vstack([kmeans.cluster_centers_[0], kmeans.cluster_centers_[1]])
        else:
            self.cluster_to_team = {1: "team_a", 0: "team_b"}
            raw_a_bgr, raw_b_bgr = c1_bgr, c0_bgr
            ordered_centroids = np.vstack([kmeans.cluster_centers_[1], kmeans.cluster_centers_[0]])

        # Ensure Team A & Team B display colors remain visually distinct
        team_a_bgr = _enhance_display_bgr(raw_a_bgr, THEME.default_team_a_bgr)
        team_b_bgr = _enhance_display_bgr(raw_b_bgr, THEME.default_team_b_bgr)
        if np.linalg.norm(np.array(team_a_bgr, dtype=float) - np.array(team_b_bgr, dtype=float)) < 55.0:
            team_a_bgr = THEME.default_team_a_bgr
            team_b_bgr = THEME.default_team_b_bgr

        # Estimate within-cluster distance spread for outlier detection
        dists = np.linalg.norm(lab_matrix - kmeans.cluster_centers_[labels], axis=1)
        self._cluster_dist_threshold = float(max(48.0, np.mean(dists) + 3.0 * np.std(dists)))

        self.palette = TeamPalette(
            team_a_bgr=team_a_bgr,
            team_b_bgr=team_b_bgr,
            team_a_hex=bgr_to_hex(team_a_bgr),
            team_b_hex=bgr_to_hex(team_b_bgr),
            centroids_lab=ordered_centroids.astype(np.float32),
        )
        return self.palette

    def predict_single(self, lab_vec: np.ndarray, role: str = "player") -> str:
        """Predict team label for a single torso Lab vector."""
        if role in ("referee", "goalkeeper"):
            return role
        if self.kmeans is None:
            return "team_a"

        cid = int(self.kmeans.predict(lab_vec.reshape(1, -1).astype(np.float32))[0])
        return self.cluster_to_team[cid]

    def vote_and_predict(self, track_id: int, lab_vec: np.ndarray, role: str = "player") -> str:
        """Online temporal majority voting for streaming classification."""
        raw_label = self.predict_single(lab_vec, role=role)
        self._votes[track_id][raw_label] += 1
        return self._votes[track_id].most_common(1)[0][0]

    def assign_tracks_majority(self, samples: Sequence[TorsoSample]) -> Dict[int, str]:
        """Assign every tracked player a flicker-free team label via temporal majority voting."""
        per_track_votes: Dict[int, Counter] = defaultdict(Counter)
        per_track_labs: Dict[int, List[np.ndarray]] = defaultdict(list)

        for sample in samples:
            label = self.predict_single(sample.lab, role=sample.role)
            per_track_votes[sample.track_id][label] += 1
            if sample.role == "player":
                per_track_labs[sample.track_id].append(sample.lab)

        assignments: Dict[int, str] = {}
        for tid, counter in per_track_votes.items():
            best_label, _ = counter.most_common(1)[0]
            # Optional conservative referee outlier check in COCO fallback mode
            if best_label in ("team_a", "team_b") and self.kmeans is not None and per_track_labs[tid]:
                med_lab = np.median(np.vstack(per_track_labs[tid]), axis=0)
                min_centroid_dist = float(
                    np.min(np.linalg.norm(self.palette.centroids_lab - med_lab, axis=1))
                )
                if min_centroid_dist > self._cluster_dist_threshold and len(per_track_labs[tid]) >= 5:
                    best_label = "referee"
            assignments[tid] = best_label

        return assignments

    def color_for_team(self, team_label: str) -> Tuple[int, int, int]:
        if team_label == "team_a":
            return self.palette.team_a_bgr
        if team_label == "team_b":
            return self.palette.team_b_bgr
        if team_label == "goalkeeper":
            return THEME.goalkeeper_bgr
        return THEME.referee_bgr
