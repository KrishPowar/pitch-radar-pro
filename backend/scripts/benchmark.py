from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import sys
import tempfile
import threading
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

BACKEND_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import PIPELINE_VERSION, settings
from app.cv.pipeline import PitchRadarPipeline, PipelineCalibration, PipelineLayerSettings


def _current_process_rss_bytes() -> int:
    try:
        import psutil

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:  # noqa: BLE001
        pass

    if os.name == "nt":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return int(max(counters.WorkingSetSize, counters.PeakWorkingSetSize))
        except Exception:  # noqa: BLE001
            pass
    else:
        try:
            import resource

            ru_maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            return ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024
        except Exception:  # noqa: BLE001
            pass
    return 0


class _PeakRssMonitor:
    def __init__(self, interval_sec: float = 0.15) -> None:
        self._interval = interval_sec
        self._stop = threading.Event()
        self._peak_bytes = _current_process_rss_bytes()
        self._thread: Optional[threading.Thread] = None

    def sample(self) -> None:
        rss = _current_process_rss_bytes()
        if rss > self._peak_bytes:
            self._peak_bytes = rss

    def __enter__(self) -> "_PeakRssMonitor":
        self.sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.sample()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.sample()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    @property
    def peak_mb(self) -> float:
        return round(self._peak_bytes / (1024.0 * 1024.0), 1)


def _evaluate_mot_csv(gt_csv_path: Path, telemetry: Dict[str, object]) -> Dict[str, float]:
    gt_by_frame: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)
    with gt_csv_path.open("r", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            try:
                f_idx = int(float(row[0]))
                gt_id = int(float(row[1]))
                gx = float(row[2])
                gy = float(row[3])
                gt_by_frame[f_idx].append((gt_id, gx, gy))
            except (ValueError, IndexError):
                continue

    if not gt_by_frame:
        return {}

    prev_match: Dict[int, int] = {}
    pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    id_switches = 0
    total_gt = 0
    total_pred = 0
    matched_total = 0

    for fr in telemetry.get("frames", []):  # type: ignore[union-attr]
        f_idx = int(fr["frame_idx"])
        preds = [(int(p["track_id"]), float(p["x_m"]), float(p["y_m"])) for p in fr.get("players", [])]
        gts = gt_by_frame.get(f_idx, [])
        total_gt += len(gts)
        total_pred += len(preds)
        used_pred: set[int] = set()
        for gt_id, gx, gy in gts:
            best_pid: Optional[int] = None
            best_d = 3.5
            for pid, px, py in preds:
                if pid in used_pred:
                    continue
                d = float(np.hypot(px - gx, py - gy))
                if d < best_d:
                    best_d = d
                    best_pid = pid
            if best_pid is not None:
                used_pred.add(best_pid)
                matched_total += 1
                pair_counts[(gt_id, best_pid)] += 1
                if gt_id in prev_match and prev_match[gt_id] != best_pid:
                    id_switches += 1
                prev_match[gt_id] = best_pid

    if total_gt == 0:
        return {}

    gt_best: Dict[int, int] = defaultdict(int)
    for (gid, _), cnt in pair_counts.items():
        if cnt > gt_best[gid]:
            gt_best[gid] = cnt
    idtp = sum(gt_best.values())
    idf1 = (2.0 * idtp) / max(1.0, float(total_gt + total_pred))
    return {
        "idf1": round(idf1, 4),
        "id_switches": int(id_switches),
        "matched_detections": int(matched_total),
        "gt_detections": int(total_gt),
    }


def run_benchmark(
    input_path: Optional[Path],
    output_json: Path,
    gt_mot_path: Optional[Path] = None,
    use_synthetic: bool = False,
) -> Dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="pitchradar_bench_") as tmp_str:
        tmp_dir = Path(tmp_str)
        if input_path is None or use_synthetic:
            from tests.test_e2e_synthetic import generate_synthetic_match_video

            clip_path = tmp_dir / "synthetic_bench_3s.mp4"
            generate_synthetic_match_video(clip_path, width=960, height=540, fps=25.0, duration_sec=3.0)
            clip_label = "Synthetic 3s Broadcast Benchmark (960x540 @ 25fps)"
        else:
            clip_path = input_path
            clip_label = input_path.name

        out_mp4 = tmp_dir / "bench_out.mp4"
        out_tel = tmp_dir / "bench_telemetry.json"

        tracemalloc.start()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t_wall0 = time.perf_counter()
        with _PeakRssMonitor(interval_sec=0.15) as rss_mon:
            pipeline = PitchRadarPipeline()
            result = pipeline.run(
                input_video_path=clip_path,
                output_video_path=out_mp4,
                telemetry_json_path=out_tel,
                calibration=PipelineCalibration(mode="auto"),
                layers=PipelineLayerSettings(),
                progress_callback=lambda _p: rss_mon.sample(),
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

        tel = result.telemetry
        meta = tel["metadata"]  # type: ignore[index]
        frames = tel["frames"]  # type: ignore[index]
        n_frames = max(1, int(result.frame_count))

        all_track_ids = {int(p["track_id"]) for fr in frames for p in fr.get("players", [])}
        total_velocity_samples = sum(len(fr.get("players", [])) for fr in frames) + len(tel.get("officials", []))  # type: ignore[arg-type]
        rejected_outliers = int(meta.get("outlier_velocity_samples_rejected", 0))
        outlier_rejection_pct = (
            round(100.0 * rejected_outliers / float(total_velocity_samples), 2)
            if total_velocity_samples > 0
            else 0.0
        )

        active_ids = int(meta.get("active_player_tracks_count", 0))
        ghost_filtered = max(0, len(all_track_ids) - active_ids)
        ball_valid_frames = sum(1 for fr in frames if fr.get("ball", {}).get("valid"))
        ball_coverage_pct = round(100.0 * ball_valid_frames / float(n_frames), 1)

        stages_ms_per_frame: Dict[str, float] = {}
        for stage_name in ("decode", "detect_track", "homography", "clustering", "reid", "analytics", "events", "render_encode"):
            sec = float(result.stage_timings_sec.get(stage_name, 0.0))
            stages_ms_per_frame[stage_name] = round((sec * 1000.0) / float(n_frames), 2)

        hw_label = (
            f"CUDA FP16 ({torch.cuda.get_device_name(0)})"
            if torch.cuda.is_available() and "cuda" in result.device
            else f"CPU ({platform.processor() or platform.machine()})"
        )

        payload: Dict[str, object] = {
            "pipeline_version": PIPELINE_VERSION,
            "clip_label": clip_label,
            "hardware": hw_label,
            "device": result.device,
            "model_source": meta.get("model_source", settings.default_yolo_model),
            "reid_mode": meta.get("reid_mode", settings.reid_mode),
            "jersey_ocr_enabled": bool(meta.get("jersey_ocr_enabled", False)),
            "frame_count": n_frames,
            "duration_sec": result.duration_sec,
            "total_wall_sec": round(wall_sec, 2),
            "throughput_fps": round(n_frames / wall_sec, 2),
            "total_ms_per_frame": round((wall_sec * 1000.0) / float(n_frames), 2),
            "stages_ms_per_frame": stages_ms_per_frame,
            "peak_rss_mb": peak_rss_mb,
            "peak_python_heap_mb": peak_python_heap_mb,
            "peak_vram_mb": peak_vram_mb,
            "quality_metrics": {
                "active_player_ids": active_ids,
                "ghost_tracks_filtered": ghost_filtered,
                "reid_merges": int(meta.get("reid_merges", 0)),
                "stitched_tracklets": int(meta.get("stitched_tracklets_count", 0)),
                "ball_coverage_pct": ball_coverage_pct,
                "rejected_velocity_outliers": rejected_outliers,
                "outlier_rejection_pct": outlier_rejection_pct,
                "mean_homography_residual_px": float(meta.get("mean_reproj_error_px", 0.0)),
                "calibration_confidence": float(meta.get("calibration_confidence", 0.0)),
            },
        }

        if gt_mot_path is not None and gt_mot_path.exists():
            payload["mot_evaluation"] = _evaluate_mot_csv(gt_mot_path, tel)  # type: ignore[arg-type]

        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="PitchRadar Pro v2.0 Evaluation & Latency Benchmark")
    parser.add_argument("--input", type=Path, default=None, help="Path to raw broadcast MP4 clip.")
    parser.add_argument("--synthetic", action="store_true", help="Run on a generated 3s synthetic clip.")
    parser.add_argument("--gt-mot", type=Path, default=None, help="Optional MOT CSV (frame,id,x_m,y_m) for IDF1.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "frontend" / "public" / "demo" / "benchmark.json",
        help="Destination benchmark JSON path.",
    )
    args = parser.parse_args()

    result = run_benchmark(
        input_path=args.input,
        output_json=args.output,
        gt_mot_path=args.gt_mot,
        use_synthetic=args.synthetic or args.input is None,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
