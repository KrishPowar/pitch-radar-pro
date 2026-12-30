from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.evolution import extract_clip_fingerprint, get_evolution_catalog, normalize_statsbomb_events
from app.what_if import WHAT_IF_PRESETS


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build or extend the PitchRadar Evolution & Player DNA catalog from StatsBomb Open Data or PitchRadar telemetry."
    )
    parser.add_argument("--statsbomb-events", type=Path, default=None, help="Optional StatsBomb Open Data event JSON file.")
    parser.add_argument("--team-name", type=str, default=None, help="Team name to extract from the StatsBomb event JSON.")
    parser.add_argument("--dynasty-id", type=str, default="statsbomb_custom", help="Unique ID for the imported StatsBomb team.")
    parser.add_argument("--telemetry-json", type=Path, default=None, help="Optional PitchRadar telemetry.json to append.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "frontend" / "public" / "demo" / "evolution_catalog.json",
        help="Destination catalog JSON path.",
    )
    args = parser.parse_args()

    catalog = get_evolution_catalog()
    dynasties = list(catalog["dynasties"])

    if args.statsbomb_events is not None:
        if not args.statsbomb_events.exists():
            print(f"ERROR: StatsBomb file not found: {args.statsbomb_events}", file=sys.stderr)
            return 1
        events = json.loads(args.statsbomb_events.read_text(encoding="utf-8"))
        team_name = args.team_name or next(
            (ev["team"]["name"] for ev in events if isinstance(ev.get("team"), dict) and ev["team"].get("name")),
            "Imported Team",
        )
        imported = normalize_statsbomb_events(events, team_name=team_name, dynasty_id=args.dynasty_id)
        dynasties = [d for d in dynasties if d["id"] != imported["id"]] + [imported]
        print(f"Ingested StatsBomb profile: {team_name} ({imported['id']})")

    if args.telemetry_json is not None:
        if not args.telemetry_json.exists():
            print(f"ERROR: Telemetry JSON not found: {args.telemetry_json}", file=sys.stderr)
            return 1
        tel = json.loads(args.telemetry_json.read_text(encoding="utf-8"))
        for tk in ("team_a", "team_b"):
            fp = extract_clip_fingerprint(tel, team_key=tk)
            dynasties = [d for d in dynasties if d["id"] != fp["id"]] + [fp]
        print(f"Appended PitchRadar telemetry fingerprints from {args.telemetry_json.name}")

    catalog["dynasties"] = dynasties
    catalog["what_if_presets"] = WHAT_IF_PRESETS
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"Wrote evolution catalog: {args.output} ({len(dynasties)} dynasties, {len(catalog['player_dna'])} player DNAs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
