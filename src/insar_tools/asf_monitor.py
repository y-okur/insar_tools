#!/usr/bin/env python3
"""Monitor ASF Search for newly available products matching track/frame criteria."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_STATE = Path.home() / ".insar_tools" / "asf_monitor_seen.json"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    print("Starting ASF monitor.", flush=True)
    while True:
        try:
            status = run_once(args)
        except Exception as exc:
            status = 1
            print(
                f"ASF monitor search failed at {datetime.now(timezone.utc).isoformat()}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if args.interval_minutes is None:
                return status
        if args.interval_minutes is None:
            return status
        print(f"Sleeping for {args.interval_minutes:g} minutes.", flush=True)
        time.sleep(args.interval_minutes * 60.0)


def run_once(args: argparse.Namespace) -> int:
    print(f"Searching ASF at {datetime.now(timezone.utc).isoformat()}", flush=True)
    state_file = Path(args.state).expanduser()
    state = load_state(state_file)
    query_key = build_query_key(args)
    seen = set(state.get(query_key, []))

    results = search_asf(args)
    records = [result_to_record(result) for result in results]
    records = [record for record in records if record["id"]]

    if args.bootstrap and query_key not in state:
        state[query_key] = sorted(record["id"] for record in records)
        save_state(state_file, state)
        print(f"Bootstrapped {len(records)} existing ASF products; no new-product alert emitted.", flush=True)
        return 0

    new_records = [record for record in records if record["id"] not in seen]
    if new_records:
        print_records(new_records, output_format=args.format)
        state[query_key] = sorted(seen | {record["id"] for record in new_records})
        save_state(state_file, state)
        if args.on_new:
            run_on_new_command(args.on_new, new_records)
        return 2 if args.exit_code_on_new else 0

    state.setdefault(query_key, sorted(seen))
    save_state(state_file, state)
    print(f"No new ASF products found. Matched {len(records)} total products.", flush=True)
    return 0


def search_asf(args: argparse.Namespace):
    try:
        import asf_search as asf
    except ImportError as exc:
        raise SystemExit(
            "asf_search is required. Install the package with `pip install -e .` "
            "inside the insar_tools environment."
        ) from exc

    configure_asf_search(args)

    kwargs: dict[str, Any] = {
        "maxResults": args.max_results,
    }
    optional_values = {
        "platform": args.platform,
        "processingLevel": args.processing_level,
        "relativeOrbit": args.relative_orbit,
        "frame": args.frame,
        "asfFrame": args.asf_frame,
        "flightDirection": args.flight_direction,
        "start": args.start,
        "end": args.end,
        "intersectsWith": args.intersects_with,
    }
    kwargs.update({key: value for key, value in optional_values.items() if value is not None})
    return asf.search(**kwargs)


def configure_asf_search(args: argparse.Namespace) -> None:
    if args.cmr_timeout is None:
        return
    try:
        import asf_search.constants as constants
    except ImportError:
        return
    internal = getattr(constants, "INTERNAL", None)
    if internal is not None and hasattr(internal, "CMR_TIMEOUT"):
        internal.CMR_TIMEOUT = args.cmr_timeout


def result_to_record(result) -> dict[str, Any]:
    properties = dict(getattr(result, "properties", {}) or {})
    geometry = getattr(result, "geometry", None)
    product_id = (
        properties.get("fileID")
        or properties.get("sceneName")
        or properties.get("granuleName")
        or properties.get("productName")
        or properties.get("fileName")
        or properties.get("url")
        or str(result)
    )
    return {
        "id": product_id,
        "sceneName": properties.get("sceneName"),
        "fileID": properties.get("fileID"),
        "platform": properties.get("platform"),
        "processingLevel": properties.get("processingLevel"),
        "startTime": properties.get("startTime"),
        "stopTime": properties.get("stopTime"),
        "relativeOrbit": properties.get("relativeOrbit"),
        "frameNumber": properties.get("frameNumber") or properties.get("frame"),
        "flightDirection": properties.get("flightDirection"),
        "url": properties.get("url"),
        "geometry": geometry,
    }


def print_records(records: list[dict[str, Any]], *, output_format: str) -> None:
    if output_format == "json":
        print(json.dumps(records, indent=2, default=str), flush=True)
        return

    print(f"Found {len(records)} new ASF product(s):", flush=True)
    for record in records:
        parts = [
            record.get("id") or "",
            record.get("platform") or "",
            record.get("processingLevel") or "",
            record.get("startTime") or "",
        ]
        print("  " + " | ".join(str(part) for part in parts if part), flush=True)
        if record.get("url"):
            print(f"    {record['url']}", flush=True)


def build_query_key(args: argparse.Namespace) -> str:
    key_data = {
        "platform": args.platform,
        "processingLevel": args.processing_level,
        "relativeOrbit": args.relative_orbit,
        "frame": args.frame,
        "asfFrame": args.asf_frame,
        "flightDirection": args.flight_direction,
        "start": args.start,
        "end": args.end,
        "intersectsWith": args.intersects_with,
    }
    return json.dumps(key_data, sort_keys=True)


def load_state(state_file: Path) -> dict[str, list[str]]:
    if not state_file.exists():
        return {}
    with state_file.open("r", encoding="utf-8") as stream:
        state = json.load(stream)
    state.pop("_updated", None)
    return state


def save_state(state_file: Path, state: dict[str, list[str]]) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_suffix(state_file.suffix + ".tmp")
    payload = {
        "_updated": datetime.now(timezone.utc).isoformat(),
        **state,
    }
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    tmp.replace(state_file)


def run_on_new_command(command: str, records: list[dict[str, Any]]) -> None:
    env = os.environ.copy()
    env["INSAR_TOOLS_ASF_NEW_COUNT"] = str(len(records))
    env["INSAR_TOOLS_ASF_NEW_JSON"] = json.dumps(records, default=str)
    subprocess.run(shlex.split(command), check=False, env=env)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", action="append", default=None, help="ASF platform/dataset, e.g. SENTINEL-1 or NISAR.")
    parser.add_argument("--processing-level", action="append", default=None, help="ASF processing level, e.g. SLC, GUNW_STD, RSLC.")
    parser.add_argument("--relative-orbit", type=int, default=None, help="Relative orbit/track number.")
    parser.add_argument("--frame", type=int, default=None, help="Frame number.")
    parser.add_argument("--asf-frame", type=int, default=None, help="ASF frame number, when different from frame.")
    parser.add_argument("--flight-direction", choices=("ASCENDING", "DESCENDING"), default=None)
    parser.add_argument("--start", default=None, help="Search start time/date, e.g. 2026-07-01 or 2026-07-01T00:00:00Z.")
    parser.add_argument("--end", default=None, help="Search end time/date.")
    parser.add_argument("--intersects-with", default=None, help="Optional WKT geometry.")
    parser.add_argument("--max-results", type=int, default=250)
    parser.add_argument(
        "--cmr-timeout",
        type=int,
        default=None,
        help="Override asf_search CMR timeout in seconds, useful for slow CMR/network responses.",
    )
    parser.add_argument("--state", default=str(DEFAULT_STATE), help=f"Seen-product state file. Default: {DEFAULT_STATE}")
    parser.add_argument("--bootstrap", action="store_true", help="Record current matches without reporting them as new.")
    parser.add_argument("--interval-minutes", type=float, default=None, help="Repeat search every N minutes until stopped.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--exit-code-on-new", action="store_true", help="Exit with code 2 when new products are found.")
    parser.add_argument("--on-new", default=None, help="Optional shell command to run when new products are found.")
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(main())
