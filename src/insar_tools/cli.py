"""Command-line tools for insar_tools."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys

from insar_tools.observation_plan import (
    Observation,
    list_observations,
    normalize_direction,
    parse_iso_date,
)


def print_table(observations: list[Observation]) -> None:
    headers = [
        "flightDirection",
        "pathNumber",
        "frameNumber",
        "acquisition_date",
        "radar_mode_mnemonic",
    ]
    rows = [
        [
            obs.flightDirection,
            str(obs.pathNumber),
            str(obs.frameNumber),
            obs.acquisition_date,
            obs.radar_mode_mnemonic,
        ]
        for obs in observations
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    print("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    print("  ".join("-" * width for width in widths))
    for row in rows:
        print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def write_output(
    observations: list[Observation], output_format: str, output_path: str | None
) -> None:
    destination = (
        open(output_path, "w", newline="", encoding="utf-8")
        if output_path
        else sys.stdout
    )
    try:
        if output_format == "json":
            data = [obs.as_dict() for obs in observations]
            json.dump(data, destination, indent=2)
            destination.write("\n")
        elif output_format == "csv":
            writer = csv.DictWriter(
                destination,
                fieldnames=[
                    "flightDirection",
                    "pathNumber",
                    "frameNumber",
                    "acquisition_date",
                    "radar_mode_mnemonic",
                ],
            )
            writer.writeheader()
            for obs in observations:
                writer.writerow(obs.as_dict())
        else:
            if output_path:
                buffer = io.StringIO()
                original_stdout = sys.stdout
                sys.stdout = buffer
                try:
                    print_table(observations)
                finally:
                    sys.stdout = original_stdout
                destination.write(buffer.getvalue())
            else:
                print_table(observations)
    finally:
        if output_path:
            destination.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "List acquisition dates and radar modes for a NISAR track/frame "
            "in a KMZ observation plan."
        )
    )
    parser.add_argument("kmz", help="Path to the NISAR observation-plan KMZ file")
    parser.add_argument(
        "--relativeOrbit",
        type=int,
        required=True,
        help="Relative orbit, also commonly called track/path",
    )
    parser.add_argument("--frame", "-f", type=int, required=True, help="Frame number")
    parser.add_argument(
        "--flightDirection",
        type=normalize_direction,
        required=True,
        help="Pass direction: asc/ascending or desc/descending",
    )
    parser.add_argument(
        "--start",
        type=parse_iso_date,
        help="Only include dates on/after YYYY-MM-DD",
    )
    parser.add_argument(
        "--end",
        type=parse_iso_date,
        help="Only include dates on/before YYYY-MM-DD",
    )
    parser.add_argument(
        "--format",
        choices=("table", "csv", "json"),
        default="table",
        help="Output format; default: table",
    )
    parser.add_argument("--output", "-o", help="Write output to a file")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.start and args.end and args.start > args.end:
        parser.error("--start cannot be after --end")

    observations = list_observations(
        args.kmz,
        relativeOrbit=args.relativeOrbit,
        frame=args.frame,
        flightDirection=args.flightDirection,
        start=args.start,
        end=args.end,
    )

    if not observations:
        print(
            f"No observations found for {args.flightDirection} relativeOrbit {args.relativeOrbit}, "
            f"frame {args.frame}.",
            file=sys.stderr,
        )
        return 1

    write_output(observations, args.format, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
