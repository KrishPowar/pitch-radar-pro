from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ReIDObservation:
    track_id: int
    frame_idx: int
    descriptor: np.ndarray
    bbox: np.ndarray
    x_m: float
    y_m: float


def extract_multiband_histogram(
    frame_bgr: np.ndarray,
    bbox: Sequence[float],
) -> Optional[np.ndarray]:
    h_img, w_img = frame_bgr.shape[:2]
    x1 = int(max(0, min(w_img - 1, round(float(bbox[0])))))
    y1 = int(max(0, min(h_img - 1, round(float(bbox[1])))))
    x2 = int(max(0, min(w_img, round(float(bbox[2])))))
    y2 = int(max(0, min(h_img, round(float(bbox[3])))))

    bw = x2 - x1
    bh = y2 - y1
    if bw < 6 or bh < 12:
        return None

    tx1 = x1 + int(0.18 * bw)
    tx2 = max(tx1 + 2, x1 + int(0.82 * bw))
    ty1 = y1 + int(0.14 * bh)
    ty2 = max(ty1 + 6, y1 + int(0.78 * bh))
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0 or crop.shape[0] < 6:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    grass = (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 35)
    valid = (~grass) & (hsv[:, :, 2] >= 18)

    ch = crop.shape[0]
    splits = (0, ch // 3, (2 * ch) // 3, ch)
    feats: List[np.ndarray] = []

    for b0, b1 in zip(splits[:-1], splits[1:]):
        if b1 <= b0:
            feats.append(np.zeros(34, dtype=np.float32))
            continue
        band_mask = valid[b0:b1, :].astype(np.uint8) * 255
        if int(np.count_nonzero(band_mask)) < 4:
            band_mask = np.full((b1 - b0, crop.shape[1]), 255, dtype=np.uint8)

        band_hsv = hsv[b0:b1, :]
        band_lab = lab[b0:b1, :]
        h_hist = cv2.calcHist([band_hsv], [0], band_mask, [12], [0, 180]).ravel()
        s_hist = cv2.calcHist([band_hsv], [1], band_mask, [6], [0, 256]).ravel()
        a_hist = cv2.calcHist([band_lab], [1], band_mask, [8], [0, 256]).ravel()
        b_hist = cv2.calcHist([band_lab], [2], band_mask, [8], [0, 256]).ravel()
        vec = np.concatenate([h_hist, s_hist, a_hist, b_hist]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        feats.append(vec)

    full = np.concatenate(feats).astype(np.float32)
    full_norm = float(np.linalg.norm(full))
    if full_norm <= 1e-6:
        return None
    return full / full_norm


def _near_same_edge(
    bbox_a: np.ndarray,
    bbox_b: np.ndarray,
    frame_shape: Tuple[int, int],
    edge_frac: float = 0.22,
) -> bool:
    h_img, w_img = frame_shape
    ax = 0.5 * (float(bbox_a[0]) + float(bbox_a[2]))
    ay = 0.5 * (float(bbox_a[1]) + float(bbox_a[3]))
    bx = 0.5 * (float(bbox_b[0]) + float(bbox_b[2]))
    by = 0.5 * (float(bbox_b[1]) + float(bbox_b[3]))

    if ax <= edge_frac * w_img and bx <= edge_frac * w_img:
        return True
    if ax >= (1.0 - edge_frac) * w_img and bx >= (1.0 - edge_frac) * w_img:
        return True
    if ay <= edge_frac * h_img and by <= edge_frac * h_img:
        return True
    if ay >= (1.0 - edge_frac) * h_img and by >= (1.0 - edge_frac) * h_img:
        return True
    return False


class _DeepEmbeddingExtractor:
    def __init__(self) -> None:
        self._available = False
        self._model = None
        self._device = "cpu"
        try:
            import torch
            import torchvision.models as models

            weights = models.MobileNet_V3_Small_Weights.DEFAULT
            backbone = models.mobilenet_v3_small(weights=weights)
            backbone.classifier = torch.nn.Identity()
            backbone.eval()
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
            self._model = backbone.to(self._device)
            self._available = True
        except Exception as exc:  # noqa: BLE001
            logger.info("Deep Re-ID optional deps unavailable (%s); falling back to histogram mode.", exc)

    @property
    def available(self) -> bool:
        return self._available

    def extract(self, frame_bgr: np.ndarray, bbox: Sequence[float]) -> Optional[np.ndarray]:
        if not self._available or self._model is None:
            return None
        import torch

        h_img, w_img = frame_bgr.shape[:2]
        x1 = int(max(0, min(w_img - 1, round(float(bbox[0])))))
        y1 = int(max(0, min(h_img - 1, round(float(bbox[1])))))
        x2 = int(max(0, min(w_img, round(float(bbox[2])))))
        y2 = int(max(0, min(h_img, round(float(bbox[3])))))
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 6:
            return None
        rgb = cv2.cvtColor(cv2.resize(crop, (64, 128)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        tensor = torch.from_numpy(((rgb - mean) / std).transpose(2, 0, 1)).unsqueeze(0).to(self._device)
        with torch.no_grad():
            emb = self._model(tensor).detach().cpu().numpy().ravel().astype(np.float32)
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 1e-6 else None


class CrossExitReIDMatcher:
    def __init__(
        self,
        mode: str = "histogram",
        max_gap_frames: int = 150,
        min_cosine_sim: float = 0.78,
        max_speed_mps: float = 12.0,
    ) -> None:
        clean_mode = (mode or "histogram").strip().lower()
        if clean_mode not in ("off", "histogram", "deep"):
            clean_mode = "histogram"
        self.requested_mode = clean_mode
        self.max_gap_frames = max(1, int(max_gap_frames))
        self.min_cosine_sim = float(min_cosine_sim)
        self.max_speed_mps = float(max_speed_mps)
        self._deep: Optional[_DeepEmbeddingExtractor] = None
        self.active_mode = clean_mode
        if clean_mode == "deep":
            self._deep = _DeepEmbeddingExtractor()
            if not self._deep.available:
                self.active_mode = "histogram"

    def extract_descriptor(self, frame_bgr: np.ndarray, bbox: Sequence[float]) -> Optional[np.ndarray]:
        if self.active_mode == "off":
            return None
        if self.active_mode == "deep" and self._deep is not None and self._deep.available:
            emb = self._deep.extract(frame_bgr, bbox)
            if emb is not None:
                return emb
        return extract_multiband_histogram(frame_bgr, bbox)

    def relink_tracks(
        self,
        raw_frame_entities: Sequence[List[Dict[str, object]]],
        track_descriptors: Dict[int, List[np.ndarray]],
        fps: float,
        frame_shape: Tuple[int, int],
    ) -> Tuple[List[List[Dict[str, object]]], int]:
        if self.active_mode == "off" or not raw_frame_entities:
            return [list(flist) for flist in raw_frame_entities], 0

        fps = max(1.0, float(fps))
        mean_desc: Dict[int, np.ndarray] = {}
        for tid, vecs in track_descriptors.items():
            if not vecs:
                continue
            avg = np.mean(np.vstack(vecs), axis=0).astype(np.float32)
            norm = float(np.linalg.norm(avg))
            if norm > 1e-6:
                mean_desc[tid] = avg / norm

        spans: Dict[int, Dict[str, object]] = {}
        for f_idx, flist in enumerate(raw_frame_entities):
            for rec in flist:
                tid = int(rec["track_id"])
                role = str(rec.get("role", "player"))
                team = rec.get("team")
                pos = (float(rec["x_m"]), float(rec["y_m"]))
                bbox = np.asarray(rec["bbox"], dtype=np.float32)
                if tid not in spans:
                    spans[tid] = {
                        "role": role,
                        "team": team,
                        "start_f": f_idx,
                        "end_f": f_idx,
                        "start_pos": pos,
                        "end_pos": pos,
                        "start_bbox": bbox,
                        "end_bbox": bbox,
                        "frames": {f_idx},
                    }
                else:
                    sp = spans[tid]
                    sp["end_f"] = f_idx
                    sp["end_pos"] = pos
                    sp["end_bbox"] = bbox
                    sp["frames"].add(f_idx)

        ordered = sorted(spans.keys(), key=lambda t: (int(spans[t]["start_f"]), t))
        parent: Dict[int, int] = {t: t for t in ordered}
        root_state: Dict[int, Dict[str, object]] = {t: dict(spans[t]) for t in ordered}
        root_desc: Dict[int, np.ndarray] = {t: mean_desc[t] for t in ordered if t in mean_desc}

        def find_root(t: int) -> int:
            while parent[t] != t:
                parent[t] = parent[parent[t]]
                t = parent[t]
            return t

        merges = 0
        for tid_new in ordered:
            new_sp = spans[tid_new]
            if new_sp["role"] == "staff" or tid_new not in root_desc:
                continue

            best_root: Optional[int] = None
            best_score = -1.0
            new_vec = root_desc[tid_new]

            for cand_root, cand_sp in root_state.items():
                if cand_root == tid_new or cand_root not in root_desc:
                    continue
                if cand_sp["role"] != new_sp["role"] or cand_sp["team"] != new_sp["team"]:
                    continue

                gap = int(new_sp["start_f"]) - int(cand_sp["end_f"])
                if not (1 <= gap <= self.max_gap_frames):
                    continue

                sim = float(np.dot(new_vec, root_desc[cand_root]))
                if sim < self.min_cosine_sim:
                    continue

                p_end = cand_sp["end_pos"]
                p_start = new_sp["start_pos"]
                dist_m = float(np.hypot(p_start[0] - p_end[0], p_start[1] - p_end[1]))
                gap_sec = max(0.25, gap / fps)
                kinematic_ok = (dist_m / gap_sec <= self.max_speed_mps) and (dist_m <= 28.0)
                edge_ok = _near_same_edge(
                    cand_sp["end_bbox"],  # type: ignore[arg-type]
                    new_sp["start_bbox"],  # type: ignore[arg-type]
                    frame_shape=frame_shape,
                )
                if not (kinematic_ok or edge_ok):
                    continue

                score = sim - 0.008 * dist_m + (0.04 if edge_ok else 0.0)
                if score > best_score:
                    best_score = score
                    best_root = cand_root

            if best_root is not None:
                parent[tid_new] = best_root
                root_state[best_root]["end_f"] = new_sp["end_f"]
                root_state[best_root]["end_pos"] = new_sp["end_pos"]
                root_state[best_root]["end_bbox"] = new_sp["end_bbox"]
                root_state[best_root]["frames"] = set(root_state[best_root]["frames"]) | set(new_sp["frames"])
                blended = 0.6 * root_desc[best_root] + 0.4 * new_vec
                bn = float(np.linalg.norm(blended))
                if bn > 1e-6:
                    root_desc[best_root] = blended / bn
                del root_state[tid_new]
                merges += 1

        remapped: List[List[Dict[str, object]]] = []
        for flist in raw_frame_entities:
            seen: set[int] = set()
            out_list: List[Dict[str, object]] = []
            for rec in flist:
                r_tid = find_root(int(rec["track_id"]))
                if r_tid in seen:
                    continue
                seen.add(r_tid)
                copied = dict(rec)
                copied["track_id"] = r_tid
                out_list.append(copied)
            remapped.append(out_list)

        return remapped, merges


def consolidate_referee_tracks(
    raw_frame_entities: Sequence[List[Dict[str, object]]],
    fps: float,
    max_gap_frames: int = 300,
    max_speed_mps: float = 12.0,
) -> Tuple[List[List[Dict[str, object]]], int]:
    if not raw_frame_entities:
        return [], 0

    fps = max(1.0, float(fps))
    ref_spans: Dict[int, Dict[str, object]] = {}
    for f_idx, flist in enumerate(raw_frame_entities):
        for rec in flist:
            if str(rec.get("role", "")) != "referee":
                continue
            tid = int(rec["track_id"])
            pos = (float(rec["x_m"]), float(rec["y_m"]))
            if tid not in ref_spans:
                ref_spans[tid] = {
                    "start_f": f_idx,
                    "end_f": f_idx,
                    "start_pos": pos,
                    "end_pos": pos,
                    "frames": {f_idx},
                }
            else:
                sp = ref_spans[tid]
                sp["end_f"] = f_idx
                sp["end_pos"] = pos
                sp["frames"].add(f_idx)

    if len(ref_spans) <= 1:
        return [list(flist) for flist in raw_frame_entities], 0

    ordered = sorted(ref_spans.keys(), key=lambda t: (int(ref_spans[t]["start_f"]), t))
    parent: Dict[int, int] = {t: t for t in ordered}
    roots: Dict[int, Dict[str, object]] = {t: dict(ref_spans[t]) for t in ordered}

    def find_root(t: int) -> int:
        while parent.get(t, t) != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    merges = 0
    for tid_new in ordered:
        new_sp = ref_spans[tid_new]
        new_frames: set[int] = set(new_sp["frames"])  # type: ignore[arg-type]
        best_root: Optional[int] = None
        best_gap = max_gap_frames + 1

        for cand_root, cand_sp in roots.items():
            if cand_root == tid_new:
                continue
            cand_frames: set[int] = set(cand_sp["frames"])  # type: ignore[arg-type]
            if not cand_frames.isdisjoint(new_frames):
                continue
            gap = int(new_sp["start_f"]) - int(cand_sp["end_f"])
            if not (1 <= gap <= max_gap_frames):
                continue
            p_end = cand_sp["end_pos"]
            p_start = new_sp["start_pos"]
            dist_m = float(np.hypot(p_start[0] - p_end[0], p_start[1] - p_end[1]))
            gap_sec = max(0.5, gap / fps)
            if (dist_m / gap_sec) <= max_speed_mps and gap < best_gap:
                best_gap = gap
                best_root = cand_root

        if best_root is not None:
            parent[tid_new] = best_root
            roots[best_root]["end_f"] = max(int(roots[best_root]["end_f"]), int(new_sp["end_f"]))
            roots[best_root]["end_pos"] = new_sp["end_pos"]
            roots[best_root]["frames"] = set(roots[best_root]["frames"]) | new_frames  # type: ignore[arg-type]
            del roots[tid_new]
            merges += 1

    if merges == 0:
        return [list(flist) for flist in raw_frame_entities], 0

    out_frames: List[List[Dict[str, object]]] = []
    for flist in raw_frame_entities:
        seen_ref: set[int] = set()
        new_flist: List[Dict[str, object]] = []
        for rec in flist:
            if str(rec.get("role", "")) == "referee":
                r_tid = find_root(int(rec["track_id"]))
                if r_tid in seen_ref:
                    continue
                seen_ref.add(r_tid)
                copied = dict(rec)
                copied["track_id"] = r_tid
                new_flist.append(copied)
            else:
                new_flist.append(dict(rec))
        out_frames.append(new_flist)

    return out_frames, merges
