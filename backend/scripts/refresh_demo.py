from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

BACKEND_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import build_pitch_dimensions
from app.cv.pipeline import PitchRadarPipeline, PipelineCalibration, PipelineLayerSettings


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

    pipeline = PitchRadarPipeline()
    pipeline.run(
        input_video_path=args.input,
        output_video_path=out_mp4,
        telemetry_json_path=out_json,
        calibration=calibration,
        layers=layers,
        pitch=pitch,
        crf=args.crf,
    )

    data = json.loads(out_json.read_text(encoding="utf-8"))
    out_json.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")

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
