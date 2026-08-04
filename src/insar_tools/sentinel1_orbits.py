#!/usr/bin/env python3
"""Download the matching Sentinel-1 orbit file for a SAFE product."""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


RAW_BASE = "https://raw.githubusercontent.com/InSARdev/S1orbits/main"


@dataclass(frozen=True)
class Sentinel1Scene:
    satellite: str
    start: datetime
    stop: datetime


@dataclass(frozen=True)
class OrbitCandidate:
    satellite: str
    orbit_type: str
    filename: str
    validity_start: datetime
    validity_stop: datetime
    url: str


def parse_s1_safe_name(safe_name: str | Path) -> Sentinel1Scene:
    """Parse satellite and sensing times from a Sentinel-1 SAFE name."""

    name = Path(str(safe_name)).name
    name = remove_suffix(remove_suffix(name, ".SAFE"), ".zip")
    match = re.match(
        r"^(S1[ABCD])_.*_(\d{8}T\d{6})_(\d{8}T\d{6})_",
        name,
    )
    if not match:
        raise ValueError(f"Could not parse Sentinel-1 SAFE name: {safe_name}")

    satellite, start, stop = match.groups()
    return Sentinel1Scene(
        satellite=satellite,
        start=datetime.strptime(start, "%Y%m%dT%H%M%S"),
        stop=datetime.strptime(stop, "%Y%m%dT%H%M%S"),
    )


def remove_suffix(value: str, suffix: str) -> str:
    """Return value without suffix, compatible with Python 3.8."""

    if value.endswith(suffix):
        return value[: -len(suffix)]
    return value


def parse_orbit_filename(filename: str, url: str = "") -> OrbitCandidate | None:
    """Parse a Sentinel-1 AUX_POEORB/AUX_RESORB filename."""

    match = re.match(
        r"^(S1[ABCD])_OPER_AUX_(POEORB|RESORB)_OPOD_"
        r"\d{8}T\d{6}_V"
        r"(\d{8}T\d{6})_(\d{8}T\d{6})"
        r"\.EOF(?:\.zip)?$",
        filename,
    )
    if not match:
        return None

    satellite, orbit_type, valid_start, valid_stop = match.groups()
    return OrbitCandidate(
        satellite=satellite,
        orbit_type=orbit_type,
        filename=filename,
        validity_start=datetime.strptime(valid_start, "%Y%m%dT%H%M%S"),
        validity_stop=datetime.strptime(valid_stop, "%Y%m%dT%H%M%S"),
        url=url,
    )


def read_index(url: str, timeout: int) -> list[str]:
    """Read an InSARdev/S1orbits daily index.csv file."""

    try:
        with urlopen(url, timeout=timeout) as response:
            text = response.read().decode("utf-8")
    except HTTPError as exc:
        if exc.code == 404:
            return []
        raise
    return [line.strip() for line in text.splitlines() if line.strip()]


def candidate_index_dates(scene: Sentinel1Scene, days: int) -> list[datetime]:
    """Return nearby dates to search for orbit indexes."""

    center = scene.start.date()
    return [
        datetime.combine(center + timedelta(days=offset), datetime.min.time())
        for offset in range(-days, days + 1)
    ]


def find_s1_orbit(
    safe_name: str | Path,
    *,
    prefer: tuple[str, ...] = ("POEORB", "RESORB"),
    search_days: int = 1,
    timeout: int = 30,
) -> OrbitCandidate:
    """Find the best available orbit covering a Sentinel-1 SAFE product."""

    scene = parse_s1_safe_name(safe_name)
    candidates: list[OrbitCandidate] = []

    for day in candidate_index_dates(scene, search_days):
        index_url = f"{RAW_BASE}/{scene.satellite}/{day:%Y/%m/%d}/index.csv"
        for filename in read_index(index_url, timeout=timeout):
            orbit_url = f"{RAW_BASE}/{scene.satellite}/{day:%Y/%m/%d}/{filename}"
            candidate = parse_orbit_filename(filename, url=orbit_url)
            if candidate is None:
                continue
            if candidate.satellite != scene.satellite:
                continue
            if candidate.orbit_type not in prefer:
                continue
            if candidate.validity_start <= scene.start and scene.stop <= candidate.validity_stop:
                candidates.append(candidate)

    if not candidates:
        raise FileNotFoundError(
            f"No matching orbit found for {safe_name}. "
            f"Searched +/- {search_days} day(s) around {scene.start:%Y-%m-%d}."
        )

    priority = {orbit_type: i for i, orbit_type in enumerate(prefer)}
    return sorted(candidates, key=lambda candidate: priority[candidate.orbit_type])[0]


def download_file(url: str, output_path: Path, timeout: int) -> None:
    """Download a URL to a local path using a temporary file."""

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with urlopen(url, timeout=timeout) as response:
        tmp_path.write_bytes(response.read())
    if tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded file is empty: {url}")
    tmp_path.replace(output_path)


def extract_eof(zip_path: Path, output_dir: Path) -> Path:
    """Extract a single EOF file from an orbit zip archive."""

    with zipfile.ZipFile(zip_path) as archive:
        eof_names = [name for name in archive.namelist() if name.endswith(".EOF")]
        if len(eof_names) != 1:
            raise RuntimeError(f"Expected one EOF inside {zip_path}, found {eof_names}")
        eof_name = Path(eof_names[0]).name
        eof_path = output_dir / eof_name
        eof_path.write_bytes(archive.read(eof_names[0]))
    return eof_path


def download_s1_orbit(
    safe_name: str | Path,
    output_dir: str | Path,
    *,
    prefer: tuple[str, ...] = ("POEORB", "RESORB"),
    extract: bool = False,
    remove_archive_after_extract: bool = False,
    search_days: int = 1,
    timeout: int = 60,
) -> Path:
    """Find and download the matching Sentinel-1 orbit."""

    orbit = find_s1_orbit(
        safe_name,
        prefer=prefer,
        search_days=search_days,
        timeout=timeout,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / orbit.filename
    if not output_path.exists() or output_path.stat().st_size == 0:
        download_file(orbit.url, output_path, timeout)

    if extract and output_path.suffix == ".zip":
        eof_path = extract_eof(output_path, output_dir)
        if remove_archive_after_extract:
            output_path.unlink()
        return eof_path
    return output_path


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the best matching Sentinel-1 orbit for a SAFE product.",
    )
    parser.add_argument(
        "safe",
        help="Sentinel-1 SAFE name or path, for example S1D_IW_SLC__...SAFE",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default="orbits",
        help="Directory where the orbit file will be saved. Default: orbits",
    )
    parser.add_argument(
        "--orbit-type",
        choices=("best", "poeorb", "resorb"),
        default="best",
        help="Orbit type to download. best prefers POEORB, then RESORB. Default: best",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract and return the .EOF file when the downloaded orbit is a zip archive.",
    )
    parser.add_argument(
        "--remove-archive-after-extract",
        action="store_true",
        help="Delete the downloaded .zip after extracting the .EOF file.",
    )
    parser.add_argument(
        "--search-days",
        type=int,
        default=1,
        help="Number of neighboring days to search around sensing start. Default: 1",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Network timeout in seconds. Default: 60",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.orbit_type == "best":
        prefer = ("POEORB", "RESORB")
    elif args.orbit_type == "poeorb":
        prefer = ("POEORB",)
    else:
        prefer = ("RESORB",)

    try:
        path = download_s1_orbit(
            args.safe,
            args.output_dir,
            prefer=prefer,
            extract=args.extract,
            remove_archive_after_extract=args.remove_archive_after_extract,
            search_days=args.search_days,
            timeout=args.timeout,
        )
    except (HTTPError, URLError, OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
