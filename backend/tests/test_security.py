"""Security hardening verification tests (magic bytes, size/duration caps, path traversal,
rate limiting, HTTP security headers, and 60-minute TTL cleanup)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.security import ensure_within_directory, sanitize_display_filename, validate_video_magic_bytes
from tests.test_e2e_synthetic import generate_synthetic_match_video


def test_security_headers_present(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "sec_headers")
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.headers.get("x-content-type-options") == "nosniff"
        assert res.headers.get("x-frame-options") == "DENY"
        assert res.headers.get("referrer-policy") == "strict-origin-when-cross-origin"


def test_rejects_spoofed_magic_bytes(tmp_path: Path) -> None:
    """A text/HTML payload renamed to fake.mp4 must be rejected by magic-byte inspection."""
    assert validate_video_magic_bytes(b"<html><script>alert(1)</script></html>") is None
    assert validate_video_magic_bytes(b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00") == ".mp4"

    app = create_app(data_dir=tmp_path / "sec_magic")
    with TestClient(app) as client:
        res = client.post(
            "/api/upload",
            files={"file": ("spoofed.mp4", b"<html>not a real video file</html>", "video/mp4")},
        )
        assert res.status_code == 400
        assert "signature" in res.json()["detail"].lower()


def test_rejects_oversized_upload(tmp_path: Path) -> None:
    """Uploads exceeding configured MB limit return HTTP 413 Payload Too Large."""
    app = create_app(data_dir=tmp_path / "sec_size", max_upload_mb=1)
    # Valid MP4 ftyp header followed by 1.2 MB of padding
    payload = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + (b"\x00" * (1_250_000))
    with TestClient(app) as client:
        res = client.post(
            "/api/upload",
            files={"file": ("huge.mp4", payload, "video/mp4")},
        )
        assert res.status_code == 413


def test_rejects_excessive_clip_duration(tmp_path: Path) -> None:
    """Clips exceeding max_clip_duration_sec are rejected cleanly and cleaned off disk."""
    clip = tmp_path / "too_long.mp4"
    generate_synthetic_match_video(clip, width=320, height=180, fps=10.0, duration_sec=3.0)

    data_dir = tmp_path / "sec_dur"
    app = create_app(data_dir=data_dir, max_clip_duration_sec=1.5)
    with TestClient(app) as client:
        with clip.open("rb") as fh:
            res = client.post("/api/upload", files={"file": ("too_long.mp4", fh, "video/mp4")})
        assert res.status_code == 400
        assert "duration" in res.json()["detail"].lower()
        # No leftover job directory should remain on disk
        assert list(data_dir.iterdir()) == []


def test_blocks_path_traversal_and_sanitizes_filenames(tmp_path: Path) -> None:
    """Malformed job IDs & traversal payloads are rejected; user filenames never touch disk."""
    assert sanitize_display_filename("../../etc/passwd") == "passwd"
    assert ".." not in sanitize_display_filename("..\\..\\evil.mp4")

    data_dir = tmp_path / "sec_path"
    data_dir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    try:
        ensure_within_directory(data_dir, outside)
        assert False, "Expected PermissionError for path outside data_dir"
    except PermissionError:
        pass

    app = create_app(data_dir=data_dir)
    with TestClient(app) as client:
        for bad_id in ("..%2F..%2Fetc", "not-a-hex-id!", "abc;rm-rf"):
            assert client.get(f"/api/status/{bad_id}").status_code in (400, 404)
            assert client.get(f"/api/jobs/{bad_id}/video").status_code in (400, 404)

        # Uploading with a hostile path-traversal filename still stores safely under uuid4
        clip = tmp_path / "valid.mp4"
        generate_synthetic_match_video(clip, width=320, height=180, fps=10.0, duration_sec=0.5)
        with clip.open("rb") as fh:
            res = client.post(
                "/api/upload",
                files={"file": ("../../malicious_name.mp4", fh, "video/mp4")},
            )
        assert res.status_code == 200
        job_id = res.json()["job_id"]
        assert len(job_id) == 32
        assert (data_dir / job_id / "input.mp4").exists()
        assert not (tmp_path / "malicious_name.mp4").exists()


def test_upload_rate_limiting_and_ttl_cleanup(tmp_path: Path) -> None:
    """IP rate limiting returns 429 + Retry-After, and TTL cleanup purges expired jobs."""
    clip = tmp_path / "mini.mp4"
    generate_synthetic_match_video(clip, width=320, height=180, fps=10.0, duration_sec=0.4)

    data_dir = tmp_path / "sec_rl"
    app = create_app(data_dir=data_dir, upload_rate_limit=2, job_ttl_minutes=60)
    with TestClient(app) as client:
        created_ids = []
        for _ in range(2):
            with clip.open("rb") as fh:
                r = client.post("/api/upload", files={"file": ("mini.mp4", fh, "video/mp4")})
            assert r.status_code == 200
            created_ids.append(r.json()["job_id"])

        # 3rd upload from same IP hits rate limit
        with clip.open("rb") as fh:
            r3 = client.post("/api/upload", files={"file": ("mini.mp4", fh, "video/mp4")})
        assert r3.status_code == 429
        assert int(r3.headers.get("retry-after", "0")) >= 1

        # Simulate job[0] aging past 60 minutes and run TTL cleanup
        manager = app.state.job_manager
        old_rec = manager.get_job(created_ids[0])
        assert old_rec is not None
        old_rec.updated_at = datetime.now(timezone.utc) - timedelta(minutes=75)

        removed = manager.cleanup_expired_jobs(ttl_minutes=60)
        assert removed == 1
        assert not (data_dir / created_ids[0]).exists()
        assert (data_dir / created_ids[1]).exists()
