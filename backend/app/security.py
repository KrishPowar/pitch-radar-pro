"""Security utilities: magic-byte video validation, path-traversal guards, filename sanitization,
and thread-safe IP sliding-window rate limiting."""

from __future__ import annotations

import math
import re
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

_JOB_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._ -]")


def validate_video_magic_bytes(header: bytes) -> Optional[str]:
    """Validate uploaded file header magic bytes and return a canonical safe extension.

    Supported container signatures:
      - ISO BMFF (MP4 / MOV / M4V): bytes[4:8] == b"ftyp"
      - EBML (MKV / WebM): bytes[0:4] == b"\\x1a\\x45\\xdf\\xa3"
      - RIFF AVI: bytes[0:4] == b"RIFF" and bytes[8:12] == b"AVI "
    """
    if not header or len(header) < 12:
        return None
    if header[4:8] == b"ftyp":
        return ".mp4"
    if header[:4] == b"\x1a\x45\xdf\xa3":
        return ".mkv"
    if header[:4] == b"RIFF" and header[8:12] == b"AVI ":
        return ".avi"
    return None


def validate_job_id(job_id: str) -> str:
    """Strictly validate hex UUID job identifiers to block path traversal."""
    if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id):
        raise ValueError("Invalid job identifier format.")
    return job_id


def sanitize_display_filename(filename: Optional[str]) -> str:
    """Sanitize user-provided filename strictly for UI display and Content-Disposition headers."""
    if not filename:
        return "clip.mp4"
    base = Path(filename).name
    cleaned = _SAFE_NAME_RE.sub("_", base).lstrip(".").strip()
    if not cleaned:
        return "clip.mp4"
    return cleaned[:80]


def ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    """Assert target_path resolves strictly inside base_dir (blocks symlink/.. traversal)."""
    base_resolved = base_dir.resolve()
    target_resolved = target_path.resolve()
    if not target_resolved.is_relative_to(base_resolved):
        raise PermissionError("Path traversal outside isolated data directory blocked.")
    return target_resolved


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int = 3600) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)

    def check_and_record(self, client_key: str) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        key = (client_key or "unknown").strip() or "unknown"

        with self._lock:
            dq = self._buckets[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.max_requests:
                retry_after = max(1, int(math.ceil(dq[0] + self.window_seconds - now)))
                return False, retry_after

            dq.append(now)
            return True, 0
