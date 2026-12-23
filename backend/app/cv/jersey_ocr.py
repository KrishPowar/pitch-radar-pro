from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_DIGIT_RE = re.compile(r"\d{1,2}")


def crop_sharpness_score(crop_bgr: np.ndarray) -> float:
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
        return 0.0
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_torso_ocr_crop(frame_bgr: np.ndarray, bbox: Sequence[float]) -> Optional[np.ndarray]:
    h_img, w_img = frame_bgr.shape[:2]
    x1 = int(max(0, min(w_img - 1, round(float(bbox[0])))))
    y1 = int(max(0, min(h_img - 1, round(float(bbox[1])))))
    x2 = int(max(0, min(w_img, round(float(bbox[2])))))
    y2 = int(max(0, min(h_img, round(float(bbox[3])))))
    bw = x2 - x1
    bh = y2 - y1
    if bw < 16 or bh < 28:
        return None
    tx1 = x1 + int(0.16 * bw)
    tx2 = max(tx1 + 8, x1 + int(0.84 * bw))
    ty1 = y1 + int(0.18 * bh)
    ty2 = max(ty1 + 8, y1 + int(0.62 * bh))
    crop = frame_bgr[ty1:ty2, tx1:tx2]
    return crop.copy() if crop.size > 0 else None


class JerseyNumberVoter:
    def __init__(self, min_confidence: float = 0.65, min_votes: int = 2) -> None:
        self.min_confidence = float(min_confidence)
        self.min_votes = max(1, int(min_votes))
        self._votes: Dict[int, Counter] = defaultdict(Counter)
        self._weighted: Dict[int, Dict[int, float]] = defaultdict(lambda: defaultdict(float))

    def add_observation(self, track_id: int, raw_text: str, confidence: float) -> Optional[int]:
        if float(confidence) < self.min_confidence:
            return None
        cleaned = (raw_text or "").strip()
        matches = _DIGIT_RE.findall(cleaned)
        if not matches:
            return None
        num = int(matches[0])
        if not (1 <= num <= 99):
            return None
        self._votes[track_id][num] += 1
        self._weighted[track_id][num] += float(confidence)
        return num

    def resolve_numbers(self) -> Dict[int, int]:
        resolved: Dict[int, int] = {}
        for tid, counts in self._votes.items():
            best_num, best_cnt = max(
                counts.items(),
                key=lambda kv: (kv[1], self._weighted[tid][kv[0]]),
            )
            if best_cnt >= self.min_votes:
                resolved[tid] = int(best_num)
        return resolved


class JerseyOCRRunner:
    def __init__(
        self,
        enabled: bool = False,
        min_confidence: float = 0.65,
        min_votes: int = 2,
        max_crops_per_track: int = 5,
    ) -> None:
        self.enabled = bool(enabled)
        self.min_confidence = float(min_confidence)
        self.min_votes = int(min_votes)
        self.max_crops_per_track = max(1, int(max_crops_per_track))
        self._reader = None
        self._backend: Optional[str] = None
        self._crops: Dict[int, List[Tuple[float, np.ndarray]]] = defaultdict(list)

        if self.enabled:
            self._init_optional_reader()

    def _init_optional_reader(self) -> None:
        try:
            import easyocr
            import torch

            self._reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available(), verbose=False)
            self._backend = "easyocr"
            return
        except Exception as exc:  # noqa: BLE001
            logger.info("Optional EasyOCR unavailable (%s); jersey OCR disabled cleanly.", exc)
        self.enabled = False

    def collect_crop(self, track_id: int, frame_bgr: np.ndarray, bbox: Sequence[float]) -> None:
        if not self.enabled or self._reader is None:
            return
        crop = extract_torso_ocr_crop(frame_bgr, bbox)
        if crop is None:
            return
        score = crop_sharpness_score(crop)
        if score < 35.0:
            return
        bucket = self._crops[track_id]
        if len(bucket) < self.max_crops_per_track:
            bucket.append((score, crop))
            bucket.sort(key=lambda item: item[0], reverse=True)
        elif score > bucket[-1][0]:
            bucket[-1] = (score, crop)
            bucket.sort(key=lambda item: item[0], reverse=True)

    def resolve_all(self) -> Dict[int, int]:
        if not self.enabled or self._reader is None or not self._crops:
            return {}
        voter = JerseyNumberVoter(min_confidence=self.min_confidence, min_votes=self.min_votes)
        for tid, items in self._crops.items():
            for _, crop in items:
                try:
                    results = self._reader.readtext(crop, allowlist="0123456789", detail=1)
                    for _, text, conf in results:
                        voter.add_observation(tid, str(text), float(conf))
                except Exception:  # noqa: BLE001
                    continue
        return voter.resolve_numbers()
