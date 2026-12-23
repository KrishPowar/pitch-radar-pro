"""HSV grass-masked torso extraction, CIE-Lab K-Means team clustering, and first-class
role separation (player, goalkeeper, referee, assistant_referee, staff)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans

from app.config import PITCH, THEME, FifaPitchDimensions


@dataclass
class TorsoSample:
    """Extracted jersey color signature + optional projected pitch coordinate."""

    track_id: int
    role: str
    lab: np.ndarray  # shape (3,) float32 in OpenCV CIE-Lab space
    bgr: np.ndarray  # shape (3,) float32 in BGR space
    x_m: Optional[float] = None
    y_m: Optional[float] = None


@dataclass
class TrackIdentity:
    """Resolved first-class role + team assignment for a tracked entity."""

    role: str  # "player" | "goalkeeper" | "referee" | "assistant_referee" | "staff"
    team: Optional[str]  # "A" | "B" | None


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
    if bgr is None or len(bgr) != 3 or not np.all(np.isfinite(bgr)):
        return fallback
    arr = np.clip(bgr, 0, 255).astype(np.uint8).reshape(1, 1, 3)
    hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[0, 0]
    if s > 35:
        s = min(235.0, max(s * 1.15, 110.0))
        v = min(245.0, max(v * 1.10, 125.0))
    else:
        v = 235.0 if v >= 135.0 else 75.0
    out_hsv = np.array([[[h, s, v]]], dtype=np.uint8)
    out_bgr = cv2.cvtColor(out_hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return (int(out_bgr[0]), int(out_bgr[1]), int(out_bgr[2]))


def _is_inside_pitch(x_m: float, y_m: float, pad_m: float = 1.0, pitch: FifaPitchDimensions = PITCH) -> bool:
    return (-pad_m <= x_m <= pitch.length_m + pad_m) and (-pad_m <= y_m <= pitch.width_m + pad_m)


def _is_in_sideline_band(x_m: float, y_m: float, pitch: FifaPitchDimensions = PITCH) -> bool:
    band = max(2.0, pitch.pitch_margin_m + 0.5)
    in_x = -1.0 <= x_m <= pitch.length_m + 1.0
    in_y_band = (-band <= y_m < -1.0) or (pitch.width_m + 1.0 < y_m <= pitch.width_m + band)
    in_goal_band = (
        ((-band <= x_m < -1.0) or (pitch.length_m + 1.0 < x_m <= pitch.length_m + band))
        and (-1.0 <= y_m <= pitch.width_m + 1.0)
    )
    return (in_x and in_y_band) or in_goal_band


def _is_inside_penalty_box(x_m: float, y_m: float, pitch: FifaPitchDimensions = PITCH) -> bool:
    margin_y = max(2.0, (pitch.width_m - pitch.penalty_area_width_m) * 0.45)
    in_y = margin_y <= y_m <= pitch.width_m - margin_y
    box_d = pitch.penalty_area_length_m + 1.5
    return in_y and (x_m <= box_d or x_m >= pitch.length_m - box_d)


def _looks_like_referee_kit_hsv(bgr_vec: np.ndarray) -> bool:
    """Detect common referee kit signatures (neon yellow/lime, bright pink/cyan, or solid black)."""
    arr = np.clip(bgr_vec, 0, 255).astype(np.uint8).reshape(1, 1, 3)
    h, s, v = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)[0, 0]
    is_neon_yellow_lime = (18 <= int(h) <= 44) and int(s) >= 95 and int(v) >= 135
    is_dark_black = int(v) <= 58 and int(s) <= 75
    return is_neon_yellow_lime or is_dark_black


class TeamClassifier:
    """Separates tracked detections into first-class roles and Team A / Team B clusters."""

    GRASS_H_LOW: int = 32
    GRASS_H_HIGH: int = 90
    GRASS_S_MIN: int = 40
    GRASS_V_MIN: int = 35

    def __init__(self, random_state: int = 42, pitch: FifaPitchDimensions = PITCH) -> None:
        self.random_state = random_state
        self.pitch = pitch
        self.kmeans: Optional[KMeans] = None
        self.cluster_to_team: Dict[int, str] = {0: "A", 1: "B"}
        self.palette = TeamPalette(
            team_a_bgr=THEME.default_team_a_bgr,
            team_b_bgr=THEME.default_team_b_bgr,
            team_a_hex=bgr_to_hex(THEME.default_team_a_bgr),
            team_b_hex=bgr_to_hex(THEME.default_team_b_bgr),
            centroids_lab=np.array([[140.0, 120.0, 95.0], [130.0, 165.0, 145.0]], dtype=np.float32),
        )
        self._outlier_lab_threshold: float = 42.0
        self._team_centroid_is_dark: Dict[str, bool] = {"A": False, "B": False}
        self._votes: Dict[int, Counter] = defaultdict(Counter)

    @classmethod
    def extract_torso_color(
        cls,
        frame_bgr: np.ndarray,
        bbox: Sequence[float],
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Extract grass-masked torso color in CIE-Lab and BGR spaces."""
        h_img, w_img = frame_bgr.shape[:2]
        x1 = int(max(0, min(w_img - 1, round(float(bbox[0])))))
        y1 = int(max(0, min(h_img - 1, round(float(bbox[1])))))
        x2 = int(max(0, min(w_img, round(float(bbox[2])))))
        y2 = int(max(0, min(h_img, round(float(bbox[3])))))

        bw = x2 - x1
        bh = y2 - y1
        if bw < 6 or bh < 10:
            return None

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

        # Fallback for green away kits so they remain classifiable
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
        """Fit 2-cluster K-Means on in-pitch outfield player crops only (excluding officials/staff)."""
        outfield = [
            s
            for s in samples
            if s.role == "player"
            and (s.x_m is None or s.y_m is None or _is_inside_pitch(s.x_m, s.y_m, pad_m=1.0, pitch=self.pitch))
        ]
        if len(outfield) < 2:
            outfield = [s for s in samples if s.role == "player"]
        if len(outfield) < 2:
            return self.palette

        lab_matrix = np.vstack([s.lab for s in outfield]).astype(np.float32)
        bgr_matrix = np.vstack([s.bgr for s in outfield]).astype(np.float32)

        if float(np.std(lab_matrix)) < 1e-3:
            return self.palette

        # Two-stage robust fit: initial fit -> trim extreme 8% color outliers (referees/GKs) -> refit
        km_init = KMeans(n_clusters=2, n_init=10, random_state=self.random_state)
        init_labels = km_init.fit_predict(lab_matrix)
        init_dists = np.linalg.norm(lab_matrix - km_init.cluster_centers_[init_labels], axis=1)

        if len(lab_matrix) >= 16:
            cutoff = float(np.percentile(init_dists, 90))
            inlier_mask = init_dists <= max(cutoff, 18.0)
            if int(np.count_nonzero(inlier_mask)) >= 6:
                kmeans = KMeans(n_clusters=2, n_init=10, random_state=self.random_state)
                labels = kmeans.fit_predict(lab_matrix[inlier_mask])
                fit_lab = lab_matrix[inlier_mask]
                fit_bgr = bgr_matrix[inlier_mask]
            else:
                kmeans, labels, fit_lab, fit_bgr = km_init, init_labels, lab_matrix, bgr_matrix
        else:
            kmeans, labels, fit_lab, fit_bgr = km_init, init_labels, lab_matrix, bgr_matrix

        self.kmeans = kmeans

        c0_bgr = np.median(fit_bgr[labels == 0], axis=0) if np.any(labels == 0) else np.array(THEME.default_team_a_bgr)
        c1_bgr = np.median(fit_bgr[labels == 1], axis=0) if np.any(labels == 1) else np.array(THEME.default_team_b_bgr)

        score0 = float(c0_bgr[0]) - float(c0_bgr[2]) + 0.1 * float(kmeans.cluster_centers_[0][0])
        score1 = float(c1_bgr[0]) - float(c1_bgr[2]) + 0.1 * float(kmeans.cluster_centers_[1][0])

        if score0 >= score1:
            self.cluster_to_team = {0: "A", 1: "B"}
            raw_a_bgr, raw_b_bgr = c0_bgr, c1_bgr
            ordered_centroids = np.vstack([kmeans.cluster_centers_[0], kmeans.cluster_centers_[1]])
        else:
            self.cluster_to_team = {1: "A", 0: "B"}
            raw_a_bgr, raw_b_bgr = c1_bgr, c0_bgr
            ordered_centroids = np.vstack([kmeans.cluster_centers_[1], kmeans.cluster_centers_[0]])

        team_a_bgr = _enhance_display_bgr(raw_a_bgr, THEME.default_team_a_bgr)
        team_b_bgr = _enhance_display_bgr(raw_b_bgr, THEME.default_team_b_bgr)
        if np.linalg.norm(np.array(team_a_bgr, dtype=float) - np.array(team_b_bgr, dtype=float)) < 55.0:
            team_a_bgr = THEME.default_team_a_bgr
            team_b_bgr = THEME.default_team_b_bgr

        self._team_centroid_is_dark = {
            "A": float(np.mean(raw_a_bgr)) < 65.0,
            "B": float(np.mean(raw_b_bgr)) < 65.0,
        }

        dists = np.linalg.norm(fit_lab - kmeans.cluster_centers_[labels], axis=1)
        self._outlier_lab_threshold = float(max(34.0, np.mean(dists) + 2.3 * np.std(dists)))

        self.palette = TeamPalette(
            team_a_bgr=team_a_bgr,
            team_b_bgr=team_b_bgr,
            team_a_hex=bgr_to_hex(team_a_bgr),
            team_b_hex=bgr_to_hex(team_b_bgr),
            centroids_lab=ordered_centroids.astype(np.float32),
        )
        return self.palette

    def predict_single(self, lab_vec: np.ndarray, role: str = "player") -> str:
        """Predict legacy team/role label for single-sample evaluation."""
        if role in ("referee", "assistant_referee", "goalkeeper", "staff"):
            return role
        if self.kmeans is None:
            return "team_a"
        cid = int(self.kmeans.predict(lab_vec.reshape(1, -1).astype(np.float32))[0])
        return "team_a" if self.cluster_to_team[cid] == "A" else "team_b"

    def assign_track_identities(
        self,
        samples: Sequence[TorsoSample],
        track_positions: Optional[Dict[int, List[Tuple[float, float]]]] = None,
    ) -> Dict[int, TrackIdentity]:
        """Classify every tracked entity into first-class (role, team) with outlier & spatial guards."""
        per_track_roles: Dict[int, Counter] = defaultdict(Counter)
        per_track_team_votes: Dict[int, Counter] = defaultdict(Counter)
        per_track_labs: Dict[int, List[np.ndarray]] = defaultdict(list)
        per_track_bgrs: Dict[int, List[np.ndarray]] = defaultdict(list)
        per_track_coords: Dict[int, List[Tuple[float, float]]] = defaultdict(list)

        for s in samples:
            per_track_roles[s.track_id][s.role] += 1
            per_track_labs[s.track_id].append(s.lab)
            per_track_bgrs[s.track_id].append(s.bgr)
            if s.x_m is not None and s.y_m is not None:
                per_track_coords[s.track_id].append((s.x_m, s.y_m))
            if self.kmeans is not None:
                cid = int(self.kmeans.predict(s.lab.reshape(1, -1).astype(np.float32))[0])
                per_track_team_votes[s.track_id][self.cluster_to_team[cid]] += 1
            else:
                per_track_team_votes[s.track_id]["A"] += 1

        if track_positions:
            for tid, pts in track_positions.items():
                if pts and not per_track_coords[tid]:
                    per_track_coords[tid].extend(pts)

        # Estimate Team A vs Team B mean x-coordinate so GKs can be assigned to their defending side
        team_xs: Dict[str, List[float]] = {"A": [], "B": []}
        for tid, coords in per_track_coords.items():
            if not coords:
                continue
            med_x = float(np.median([p[0] for p in coords]))
            med_y = float(np.median([p[1] for p in coords]))
            if _is_inside_pitch(med_x, med_y, pad_m=1.0, pitch=self.pitch) and per_track_team_votes[tid]:
                t_vote = per_track_team_votes[tid].most_common(1)[0][0]
                team_xs[t_vote].append(med_x)

        mean_x_a = float(np.mean(team_xs["A"])) if team_xs["A"] else self.pitch.length_m * 0.33
        mean_x_b = float(np.mean(team_xs["B"])) if team_xs["B"] else self.pitch.length_m * 0.67

        def _defending_team_for_x(x_m: float) -> str:
            return "A" if abs(x_m - mean_x_a) <= abs(x_m - mean_x_b) else "B"

        all_tids = set(per_track_roles.keys()) | set(per_track_coords.keys())
        identities: Dict[int, TrackIdentity] = {}

        for tid in all_tids:
            native_role = per_track_roles[tid].most_common(1)[0][0] if per_track_roles[tid] else "player"
            coords = per_track_coords.get(tid, [])
            labs = per_track_labs.get(tid, [])
            bgrs = per_track_bgrs.get(tid, [])

            med_lab = np.median(np.vstack(labs), axis=0) if labs else None
            med_bgr = np.median(np.vstack(bgrs), axis=0) if bgrs else None

            # 1. Explicit SoccerNet non-player roles pass straight through
            if native_role in ("referee", "assistant_referee", "staff"):
                identities[tid] = TrackIdentity(role=native_role, team=None)
                continue
            if native_role == "goalkeeper":
                gx = float(np.median([p[0] for p in coords])) if coords else 5.0
                identities[tid] = TrackIdentity(role="goalkeeper", team=_defending_team_for_x(gx))
                continue

            # 2. Spatial pitch-boundary role gating (when homography coords are available)
            if coords:
                xs = np.array([p[0] for p in coords], dtype=np.float64)
                ys = np.array([p[1] for p in coords], dtype=np.float64)
                med_x = float(np.median(xs))
                med_y = float(np.median(ys))

                if not _is_inside_pitch(med_x, med_y, pad_m=1.0, pitch=self.pitch):
                    if _is_in_sideline_band(med_x, med_y, pitch=self.pitch):
                        std_x = float(np.std(xs))
                        std_y = float(np.std(ys))
                        is_touchline_runner = std_x > max(0.8, 1.6 * std_y)
                        is_ref_color = False
                        if med_lab is not None and self.kmeans is not None:
                            min_d = float(np.min(np.linalg.norm(self.palette.centroids_lab - med_lab, axis=1)))
                            is_ref_color = min_d > self._outlier_lab_threshold * 0.85 or (
                                med_bgr is not None and _looks_like_referee_kit_hsv(med_bgr)
                            )
                        if is_touchline_runner or is_ref_color:
                            identities[tid] = TrackIdentity(role="assistant_referee", team=None)
                        else:
                            identities[tid] = TrackIdentity(role="staff", team=None)
                    else:
                        # Deep off-pitch: coaches, subs, ball boys, stewards
                        identities[tid] = TrackIdentity(role="staff", team=None)
                    continue

            # 3. Inside-pitch jersey outlier separation -> goalkeeper vs referee vs outfield player
            team_vote = per_track_team_votes[tid].most_common(1)[0][0] if per_track_team_votes[tid] else "A"
            if med_lab is not None and self.kmeans is not None:
                dists = np.linalg.norm(self.palette.centroids_lab - med_lab, axis=1)
                min_d = float(np.min(dists))
                ref_kit_hint = (
                    med_bgr is not None
                    and _looks_like_referee_kit_hsv(med_bgr)
                    and not (self._team_centroid_is_dark["A"] or self._team_centroid_is_dark["B"])
                )
                is_color_outlier = (min_d > self._outlier_lab_threshold) or (ref_kit_hint and min_d > 24.0)

                if is_color_outlier:
                    if coords:
                        med_x = float(np.median([p[0] for p in coords]))
                        med_y = float(np.median([p[1] for p in coords]))
                        if _is_inside_penalty_box(med_x, med_y, pitch=self.pitch):
                            identities[tid] = TrackIdentity(
                                role="goalkeeper",
                                team=_defending_team_for_x(med_x),
                            )
                            continue
                    identities[tid] = TrackIdentity(role="referee", team=None)
                    continue

            identities[tid] = TrackIdentity(role="player", team=team_vote)

        return identities

    def assign_tracks_majority(self, samples: Sequence[TorsoSample]) -> Dict[int, str]:
        """Backward-compatible helper returning team_a / team_b / goalkeeper / referee / staff."""
        identities = self.assign_track_identities(samples)
        out: Dict[int, str] = {}
        for tid, ident in identities.items():
            if ident.role == "player":
                out[tid] = "team_a" if ident.team == "A" else "team_b"
            else:
                out[tid] = ident.role
        return out

    def color_for_team(self, team_label: Optional[str], role: str = "player") -> Tuple[int, int, int]:
        if role in ("referee", "assistant_referee", "staff"):
            return (168, 172, 178)  # Muted neutral slate for officials
        if role == "goalkeeper":
            return THEME.goalkeeper_bgr
        if team_label in ("A", "team_a"):
            return self.palette.team_a_bgr
        if team_label in ("B", "team_b"):
            return self.palette.team_b_bgr
        return (168, 172, 178)
