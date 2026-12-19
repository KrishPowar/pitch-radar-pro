"""Synthetic 3-second full E2E pipeline verification test (Check 2).

Generates a realistic 3-second (75 frames @ 25 fps) green-pitch synthetic football clip
with moving colored teams, pitch lines, camera pan, and a moving ball, runs the ENTIRE
PitchRadarPipeline end-to-end (real YOLO + ByteTrack + K-Means + Lucas-Kanade Homography
+ Tactical Analytics + Broadcast Annotator + 2D Radar + H.264 FFmpeg export), and verifies:
  1. Output MP4 exists and has > 0 decoded frames (exact match to input frame count)
  2. Output stream is valid H.264 (yuv420p) suitable for native browser & LinkedIn playback
  3. Telemetry JSON is exported with complete schema fields.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Tuple

import cv2
import imageio_ffmpeg
import numpy as np

from app.cv.pipeline import (
    H264FFmpegWriter,
    PitchRadarPipeline,
    PipelineCalibration,
    PipelineLayerSettings,
)


def _draw_synthetic_player(
    img: np.ndarray,
    foot_x: int,
    foot_y: int,
    jersey_bgr: Tuple[int, int, int],
    shorts_bgr: Tuple[int, int, int],
    phase: float,
) -> None:
    """Draw a realistically proportioned shaded humanoid footballer for synthetic broadcast testing."""
    # Ground shadow
    cv2.ellipse(img, (foot_x, foot_y + 2), (16, 6), 0, 0, 360, (25, 55, 25), -1, cv2.LINE_AA)

    stride = int(round(8 * np.sin(phase)))
    # Legs & boots
    cv2.line(img, (foot_x - 5, foot_y - 32), (foot_x - 6 - stride, foot_y - 2), (175, 195, 225), 5, cv2.LINE_AA)
    cv2.line(img, (foot_x + 5, foot_y - 32), (foot_x + 6 + stride, foot_y - 2), (175, 195, 225), 5, cv2.LINE_AA)
    cv2.circle(img, (foot_x - 6 - stride, foot_y), 4, (25, 25, 28), -1, cv2.LINE_AA)
    cv2.circle(img, (foot_x + 6 + stride, foot_y), 4, (25, 25, 28), -1, cv2.LINE_AA)

    # Shorts
    cv2.rectangle(img, (foot_x - 12, foot_y - 46), (foot_x + 12, foot_y - 28), shorts_bgr, -1)

    # Jersey torso + arms
    cv2.rectangle(img, (foot_x - 14, foot_y - 76), (foot_x + 14, foot_y - 45), jersey_bgr, -1)
    cv2.line(img, (foot_x - 14, foot_y - 72), (foot_x - 20, foot_y - 50), jersey_bgr, 5, cv2.LINE_AA)
    cv2.line(img, (foot_x + 14, foot_y - 72), (foot_x + 20, foot_y - 50), jersey_bgr, 5, cv2.LINE_AA)

    # Head & hair
    cv2.circle(img, (foot_x, foot_y - 86), 9, (165, 195, 232), -1, cv2.LINE_AA)
    cv2.ellipse(img, (foot_x, foot_y - 90), (9, 5), 0, 180, 360, (35, 30, 25), -1, cv2.LINE_AA)


def generate_synthetic_match_video(
    output_path: Path,
    width: int = 960,
    height: int = 540,
    fps: float = 25.0,
    duration_sec: float = 3.0,
) -> int:
    """Generate a 3-second synthetic broadcast football video with moving teams, pitch markings & ball."""
    total_frames = int(round(fps * duration_sec))
    team_a_specs = [
        (240.0, 260.0, 2.2, 0.3),
        (340.0, 350.0, 2.5, -0.4),
        (290.0, 440.0, 1.9, -0.2),
        (430.0, 310.0, 2.8, 0.5),
    ]
    team_b_specs = [
        (580.0, 265.0, -1.8, 0.3),
        (660.0, 355.0, -2.1, -0.3),
        (610.0, 445.0, -1.6, -0.2),
        (730.0, 315.0, -2.4, 0.4),
    ]

    with H264FFmpegWriter(output_path=output_path, width=width, height=height, fps=fps, crf=20) as writer:
        for f_idx in range(total_frames):
            # Subtle camera pan across clip to exercise Lucas-Kanade optical flow
            pan_x = int(round(f_idx * 0.45))

            frame = np.full((height, width, 3), (38, 42, 48), dtype=np.uint8)

            # Stadium upper stands strip (top 14%)
            cv2.rectangle(frame, (0, 0), (width, int(0.14 * height)), (55, 52, 60), -1)
            for s in range(0, width, 40):
                cv2.rectangle(frame, (s - pan_x % 40, 56), (s + 32 - pan_x % 40, 74), (190, 185, 175), -1)

            # Perspective green pitch with mowed grass stripes
            pitch_poly = np.array(
                [
                    [90 - pan_x // 2, 85],
                    [width - 90 - pan_x // 2, 85],
                    [width + 40 - pan_x // 2, height - 12],
                    [-40 - pan_x // 2, height - 12],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(frame, [pitch_poly], (44, 122, 48))

            # Alternating grass stripes clipped to pitch region
            stripe_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(stripe_mask, [pitch_poly], 255)
            x_coords = np.arange(width)[None, :]
            for i in range(0, 12, 2):
                sx0 = int(i * (width / 10.0)) - pan_x
                sx1 = sx0 + int(width / 10.0)
                sel = (stripe_mask > 0) & (x_coords >= sx0) & (x_coords < sx1)
                frame[sel] = (54, 138, 56)

            # White FIFA pitch lines
            cv2.polylines(frame, [pitch_poly], True, (240, 245, 240), 2, cv2.LINE_AA)
            mid_x = width // 2 - pan_x // 2
            cv2.line(frame, (mid_x, 85), (mid_x, height - 12), (240, 245, 240), 2, cv2.LINE_AA)
            cv2.ellipse(frame, (mid_x, 305), (70, 38), 0, 0, 360, (240, 245, 240), 2, cv2.LINE_AA)

            # Draw Team A (Royal Blue) & Team B (Crimson Red)
            for idx, (x0, y0, vx, vy) in enumerate(team_a_specs):
                px = int(round(x0 + vx * f_idx - pan_x * 0.4))
                py = int(round(y0 + vy * f_idx))
                _draw_synthetic_player(frame, px, py, (215, 75, 25), (245, 245, 245), f_idx * 0.35 + idx)

            for idx, (x0, y0, vx, vy) in enumerate(team_b_specs):
                px = int(round(x0 + vx * f_idx - pan_x * 0.4))
                py = int(round(y0 + vy * f_idx))
                _draw_synthetic_player(frame, px, py, (35, 40, 220), (30, 30, 35), f_idx * 0.35 + idx + 1.5)

            # Moving white football
            bx = int(round(360 + f_idx * 3.1 - pan_x * 0.4))
            by = int(round(330 + 22 * np.sin(f_idx * 0.14)))
            cv2.circle(frame, (bx, by), 7, (248, 248, 248), -1, cv2.LINE_AA)
            cv2.circle(frame, (bx - 2, by - 1), 2, (25, 25, 25), -1, cv2.LINE_AA)
            cv2.circle(frame, (bx + 2, by + 2), 2, (25, 25, 25), -1, cv2.LINE_AA)

            writer.write(frame)

    return total_frames


def _inspect_video_codec(video_path: Path) -> str:
    """Use bundled ffmpeg binary to inspect encoded stream metadata."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-i", str(video_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    # ffmpeg prints stream info to stderr when no output file is provided
    return (proc.stderr or "") + "\n" + (proc.stdout or "")


def test_e2e_synthetic_3sec_pipeline(tmp_path: Path) -> None:
    """Run the ENTIRE CV pipeline on a 3-second synthetic match clip and validate H.264 MP4 + telemetry."""
    input_mp4 = tmp_path / "synthetic_match_3s.mp4"
    output_mp4 = tmp_path / "pitchradar_split_screen.mp4"
    telemetry_json = tmp_path / "telemetry.json"

    expected_frames = generate_synthetic_match_video(input_mp4, width=960, height=540, fps=25.0, duration_sec=3.0)
    assert input_mp4.exists() and input_mp4.stat().st_size > 10_000

    stages_seen: list[str] = []
    pipeline = PitchRadarPipeline()
    result = pipeline.run(
        input_video_path=input_mp4,
        output_video_path=output_mp4,
        telemetry_json_path=telemetry_json,
        calibration=PipelineCalibration(mode="auto"),
        layers=PipelineLayerSettings(),
        progress_callback=lambda p: stages_seen.append(p.stage),
    )

    # 1. Verify output MP4 exists, has exact frame count > 0, and even split-screen geometry
    assert result.output_video_path.exists()
    assert result.output_video_path.stat().st_size > 15_000
    assert result.frame_count == expected_frames

    cap = cv2.VideoCapture(str(output_mp4))
    try:
        assert cap.isOpened()
        decoded_frames = 0
        first_shape = None
        while True:
            ok, frm = cap.read()
            if not ok or frm is None:
                break
            if first_shape is None:
                first_shape = frm.shape
            decoded_frames += 1
        assert decoded_frames == expected_frames
        assert first_shape is not None
        out_h, out_w = first_shape[:2]
        assert out_w % 2 == 0 and out_h % 2 == 0
        assert out_h > 540  # split-screen (broadcast + radar) taller than input broadcast
    finally:
        cap.release()

    # 2. Verify output stream is valid H.264 + yuv420p (browser & LinkedIn compatible)
    codec_info = _inspect_video_codec(output_mp4).lower()
    assert "h264" in codec_info, f"Expected H.264 codec in ffmpeg metadata:\n{codec_info}"
    assert "yuv420p" in codec_info, f"Expected yuv420p pixel format in ffmpeg metadata:\n{codec_info}"

    # 3. Verify telemetry JSON contract and pipeline stage progression
    assert telemetry_json.exists()
    payload = json.loads(telemetry_json.read_text(encoding="utf-8"))
    for key in (
        "metadata",
        "teams",
        "possession_timeline",
        "sprint_leaderboard",
        "heatmaps",
        "passing_lanes_summary",
        "frames",
    ):
        assert key in payload, f"Missing telemetry key: {key}"
    assert len(payload["frames"]) == expected_frames
    assert "detection" in stages_seen
    assert "analytics" in stages_seen
    assert "done" in stages_seen
