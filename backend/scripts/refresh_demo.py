from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
from typing import List, Optional, Tuple

import torch

BACKEND_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import PIPELINE_VERSION, build_pitch_dimensions, settings
from app.cv.pipeline import PitchRadarPipeline, PipelineCalibration, PipelineLayerSettings
from scripts.benchmark import _PeakRssMonitor


def _parse_points(spec: Optional[str]) -> Optional[List[Tuple[float, float]]]:
    if not spec:
        return None
    pts: List[Tuple[float, float]] = []
    for token in spec.split(";"):
        token = token.strip()
        if not token:
            continue
        x_s, y_s = token.split(",")
        pts.append((float(x_s.strip()), float(y_s.strip())))
    if len(pts) != 4:
        raise ValueError(f"Expected exactly 4 semicolon-separated x,y pairs, got {len(pts)}")
    return pts


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh PitchRadar Pro v2.0 bundled demo MP4 & telemetry.")
    parser.add_argument("--input", required=True, type=Path, help="Path to raw broadcast football MP4/MOV clip.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "frontend" / "public" / "demo",
        help="Destination directory for match_radar.mp4 and telemetry.json.",
    )
    parser.add_argument("--image-points", type=str, default=None, help='4 Frame-1 image points: "x1,y1;x2,y2;x3,y3;x4,y4"')
    parser.add_argument("--pitch-points", type=str, default=None, help='4 pitch points (m): "X1,Y1;X2,Y2;X3,Y3;X4,Y4"')
    parser.add_argument("--pitch-preset", type=str, default="11v11", choices=["11v11", "7v7", "5v5", "custom"])
    parser.add_argument("--pitch-length", type=float, default=None)
    parser.add_argument("--pitch-width", type=float, default=None)
    parser.add_argument("--officials", action="store_true")
    parser.add_argument("--offside-line", action="store_true")
    parser.add_argument("--write-benchmark", action="store_true")
    parser.add_argument("--crf", type=int, default=23)
    args = parser.parse_args()

    if not args.input.exists():
        print(f"ERROR: Input clip not found: {args.input}", file=sys.stderr)
        return 1

    img_pts = _parse_points(args.image_points)
    pitch_pts = _parse_points(args.pitch_points)
    if (img_pts is None) != (pitch_pts is None):
        print("ERROR: Provide both --image-points and --pitch-points together, or neither.", file=sys.stderr)
        return 1

    pitch = build_pitch_dimensions(
        preset=args.pitch_preset,
        length_m=args.pitch_length,
        width_m=args.pitch_width,
    )
    calibration = (
        PipelineCalibration(mode="manual", image_points=img_pts, pitch_points=pitch_pts)
        if img_pts is not None and pitch_pts is not None
        else PipelineCalibration(mode="auto")
    )
    layers = PipelineLayerSettings(officials=bool(args.officials), offside_line=bool(args.offside_line))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = args.output_dir / "match_radar.mp4"
    out_json = args.output_dir / "telemetry.json"

    tracemalloc.start()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_wall0 = time.perf_counter()
    with _PeakRssMonitor(interval_sec=0.15) as rss_mon:
        pipeline = PitchRadarPipeline()
        result = pipeline.run(
            input_video_path=args.input,
            output_video_path=out_mp4,
            telemetry_json_path=out_json,
            calibration=calibration,
            layers=layers,
            pitch=pitch,
            progress_callback=lambda _p: rss_mon.sample(),
            crf=args.crf,
        )
        wall_sec = max(0.001, time.perf_counter() - t_wall0)
        peak_rss_mb = rss_mon.peak_mb

    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_python_heap_mb = round(peak_heap_bytes / (1024.0 * 1024.0), 1)
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
        if torch.cuda.is_available()
        else None
    )

    data = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")

    if args.write_benchmark:
        meta_b = data["metadata"]
        frames_b = data["frames"]
        n_f = max(1, int(result.frame_count))
        all_tids = {int(p["track_id"]) for fr in frames_b for p in fr.get("players", [])}
        tot_vel = sum(len(fr.get("players", [])) for fr in frames_b) + len(data.get("officials", []))
        rej = int(meta_b.get("outlier_velocity_samples_rejected", 0))
        act_ids = int(meta_b.get("active_player_tracks_count", 0))
        ball_cov = round(100.0 * sum(1 for fr in frames_b if fr.get("ball", {}).get("valid")) / float(n_f), 1)
        stages_ms = {
            k: round((float(result.stage_timings_sec.get(k, 0.0)) * 1000.0) / float(n_f), 2)
            for k in ("decode", "detect_track", "homography", "clustering", "reid", "analytics", "events", "render_encode")
        }
        hw_label = (
            f"CUDA FP16 ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available() and "cuda" in result.device
            else f"CPU ({platform.processor() or platform.machine()})"
        )
        bench_payload = {
            "pipeline_version": PIPELINE_VERSION,
            "clip_label": f"Broadcast Match Clip ({meta_b['width']}x{meta_b['height']} @ {meta_b['fps']:.0f}fps, {result.duration_sec:.1f}s)",
            "hardware": hw_label,
            "device": result.device,
            "model_source": meta_b.get("model_source", settings.default_yolo_model),
            "reid_mode": meta_b.get("reid_mode", settings.reid_mode),
            "jersey_ocr_enabled": bool(meta_b.get("jersey_ocr_enabled", False)),
            "frame_count": n_f,
            "duration_sec": result.duration_sec,
            "total_wall_sec": round(wall_sec, 2),
            "throughput_fps": round(n_f / wall_sec, 2),
            "total_ms_per_frame": round((wall_sec * 1000.0) / float(n_f), 2),
            "stages_ms_per_frame": stages_ms,
            "peak_rss_mb": peak_rss_mb,
            "peak_python_heap_mb": peak_python_heap_mb,
            "peak_vram_mb": peak_vram_mb,
            "quality_metrics": {
                "active_player_ids": act_ids,
                "ghost_tracks_filtered": max(0, len(all_tids) - act_ids),
                "reid_merges": int(meta_b.get("reid_merges", 0)),
                "stitched_tracklets": int(meta_b.get("stitched_tracklets_count", 0)),
                "ball_coverage_pct": ball_cov,
                "rejected_velocity_outliers": rej,
                "outlier_rejection_pct": round(100.0 * rej / float(max(1, tot_vel)), 2),
                "mean_homography_residual_px": float(meta_b.get("mean_reproj_error_px", 0.0)),
                "calibration_confidence": float(meta_b.get("calibration_confidence", 0.0)),
            },
        }
        bench_path = args.output_dir / "benchmark.json"
        bench_path.write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")
        print(f"Saved benchmark: {bench_path} (RSS={peak_rss_mb} MB, ball_cov={ball_cov}%)")

    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    meta = data["metadata"]
    off = meta.get("officials_summary", {})
    print(f"Saved v{meta.get('pipeline_version')}: {out_mp4} ({size_mb:.2f} MB) and {out_json}")
    print(
        f"Pitch: {pitch.preset} ({pitch.length_m}x{pitch.width_m}m) | "
        f"Active tracks: {meta.get('active_player_tracks_count')} | Re-ID merges: {meta.get('reid_merges', 0)}"
    )
    print(
        f"Events: {len(data.get('events', []))} | Moments: {len(data.get('moments', []))} | "
        f"Officials: {off.get('total_officials', 0)} (staff filtered: {off.get('staff_filtered', 0)})"
    )
    print(
        f"xT Control: A {data['teams']['team_a'].get('avg_xt_control_pct')}% / "
        f"B {data['teams']['team_b'].get('avg_xt_control_pct')}% | "
        f"Possession: A {data['teams']['team_a']['possession_pct']}% / B {data['teams']['team_b']['possession_pct']}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
