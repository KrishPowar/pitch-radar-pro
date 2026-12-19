"""Automated FastAPI backend integration test (Phase 2 verification).

Verifies:
  1. GET /api/health -> 200 OK & valid HealthResponse
  2. GET /openapi.json -> 200 OK & complete route schema
  3. POST /api/upload -> uploads synthetic video clip & extracts Frame 1 JPEG preview
  4. POST /api/process/{job_id} -> triggers async CV pipeline
  5. GET /api/status/{job_id} -> polls until completed
  6. GET /api/jobs/{job_id}/video -> serves H.264 MP4 with HTTP 200 + Range 206 support
  7. GET /api/jobs/{job_id}/telemetry -> serves valid TelemetryExport JSON with HTTP 200
  8. DELETE /api/jobs/{job_id} -> cleans up job cleanly.
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app
from app.schemas import TelemetryExport
from tests.test_e2e_synthetic import generate_synthetic_match_video


def test_api_health_and_openapi(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path / "api_data")
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["ffmpeg_ready"] is True
        assert body["player_model"]

        schema = client.get("/openapi.json")
        assert schema.status_code == 200
        paths = schema.json()["paths"]
        for expected_route in (
            "/api/health",
            "/api/landmarks",
            "/api/upload",
            "/api/process/{job_id}",
            "/api/status/{job_id}",
            "/api/jobs",
            "/api/jobs/{job_id}/preview",
            "/api/jobs/{job_id}/video",
            "/api/jobs/{job_id}/telemetry",
        ):
            assert expected_route in paths, f"Missing OpenAPI route: {expected_route}"


def test_api_upload_process_poll_and_serve(tmp_path: Path) -> None:
    # Generate a crisp 1.5-second synthetic football clip (38 frames @ 25 fps)
    clip_path = tmp_path / "api_test_clip.mp4"
    expected_frames = generate_synthetic_match_video(
        output_path=clip_path,
        width=960,
        height=540,
        fps=25.0,
        duration_sec=1.5,
    )

    app = create_app(data_dir=tmp_path / "api_jobs")
    with TestClient(app) as client:
        # 1. Upload clip
        with clip_path.open("rb") as fh:
            upload_res = client.post(
                "/api/upload",
                files={"file": ("api_test_clip.mp4", fh, "video/mp4")},
            )
        assert upload_res.status_code == 200, upload_res.text
        upload_data = upload_res.json()
        job_id = upload_data["job_id"]
        assert upload_data["status"] == "uploaded"
        assert upload_data["video_meta"]["frame_count"] == expected_frames
        assert len(upload_data["suggested_calibration"]["image_points"]) == 4

        # 2. Verify Frame 1 preview JPEG is served cleanly
        prev_res = client.get(upload_data["preview_frame_url"])
        assert prev_res.status_code == 200
        assert prev_res.headers["content-type"].startswith("image/jpeg")
        assert len(prev_res.content) > 5_000

        # 3. Trigger /api/process/{job_id}
        proc_res = client.post(
            f"/api/process/{job_id}",
            json={
                "calibration": {"mode": "auto"},
                "layers": {
                    "voronoi": True,
                    "passing_lanes": True,
                    "team_hulls": True,
                    "speed_tags": True,
                    "broadcast_ellipses": True,
                    "ball_trail": True,
                    "velocity_arrows": True,
                },
            },
        )
        assert proc_res.status_code == 200, proc_res.text
        assert proc_res.json()["status"] in ("queued", "processing")

        # 4. Poll /api/status/{job_id} until completed
        deadline = time.monotonic() + 120.0
        final_status = None
        while time.monotonic() < deadline:
            st_res = client.get(f"/api/status/{job_id}")
            assert st_res.status_code == 200
            payload = st_res.json()
            if payload["status"] == "completed":
                final_status = payload
                break
            assert payload["status"] != "failed", f"Job failed: {payload.get('error_message')}"
            time.sleep(0.25)

        assert final_status is not None, "Timed out waiting for CV job to complete."
        assert final_status["progress_pct"] == 100.0
        assert final_status["output_video_url"] == f"/api/jobs/{job_id}/video"
        assert final_status["telemetry_url"] == f"/api/jobs/{job_id}/telemetry"

        # 5. Confirm output MP4 is served cleanly with HTTP 200 + Range 206
        vid_res = client.get(final_status["output_video_url"])
        assert vid_res.status_code == 200
        assert vid_res.headers["content-type"].startswith("video/mp4")
        assert len(vid_res.content) > 15_000

        range_res = client.get(final_status["output_video_url"], headers={"Range": "bytes=0-1023"})
        assert range_res.status_code == 206
        assert len(range_res.content) == 1024

        # 6. Confirm telemetry.json is served cleanly with HTTP 200 and validates against TelemetryExport
        tel_res = client.get(final_status["telemetry_url"])
        assert tel_res.status_code == 200
        parsed_telemetry = TelemetryExport.model_validate(tel_res.json())
        assert len(parsed_telemetry.frames) == expected_frames
        assert parsed_telemetry.metadata.pitch_length_m == 105.0
        assert parsed_telemetry.metadata.pitch_width_m == 68.0

        # 7. Confirm clean deletion
        del_res = client.delete(f"/api/jobs/{job_id}")
        assert del_res.status_code == 200
        assert client.get(f"/api/status/{job_id}").status_code == 404
