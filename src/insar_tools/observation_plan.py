"""Tools for reading NISAR observation-plan KMZ files."""

from __future__ import annotations

import argparse
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree as ET


KML_DOC = "doc.kml"
NAME_RE = re.compile(r"^T(?P<track>\d+)_F(?P<frame>\d+)$", re.IGNORECASE)
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
KML_DIRECTIONS = {"Ascending": "ASCENDING", "Descending": "DESCENDING"}


@dataclass(frozen=True)
class Observation:
    """One planned acquisition for a selected NISAR track/frame."""

    flightDirection: str
    pathNumber: int
    frameNumber: int
    acquisition_date: str
    radar_mode_mnemonic: str

    def as_dict(self) -> dict[str, str | int]:
        return asdict(self)


class DescriptionTableParser(HTMLParser):
    """Extract text rows from the simple HTML tables in KML descriptions."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self._current_row = []
        elif tag in {"td", "th"} and self._current_row is not None:
            self._current_cell = []

    def handle_data(self, data: str) -> None:
        if self._current_cell is not None:
            self._current_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"td", "th"} and self._current_cell is not None:
            text = " ".join("".join(self._current_cell).split())
            self._current_row.append(text)
            self._current_cell = None
        elif tag == "tr" and self._current_row is not None:
            if self._current_row:
                self.rows.append(self._current_row)
            self._current_row = None


def normalize_direction(value: str) -> str:
    """Normalize common asc/desc spellings to ASF-style direction values."""

    lowered = value.strip().lower()
    if lowered in {"asc", "ascending", "a"}:
        return "ASCENDING"
    if lowered in {"desc", "descending", "d"}:
        return "DESCENDING"
    raise argparse.ArgumentTypeError(
        "direction must be one of: asc, ascending, desc, descending"
    )


def parse_iso_date(value: str | date) -> date:
    """Return a date from either a date object or a YYYY-MM-DD string."""

    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a valid date; use YYYY-MM-DD"
        ) from exc


def list_observations(
    kmz_path: str | Path,
    *,
    relativeOrbit: int,
    frame: int,
    flightDirection: str,
    start: str | date | None = None,
    end: str | date | None = None,
) -> list[Observation]:
    """List planned observations for one track/frame/pass direction.

    Parameters
    ----------
    kmz_path
        Path to a NISAR observation-plan KMZ.
    relativeOrbit
        NISAR relative orbit, also commonly called track/path.
    frame
        NISAR frame number.
    flightDirection
        Pass direction: ``asc``, ``ascending``, ``desc``, or ``descending``.
    start, end
        Optional inclusive date filters. Use ``YYYY-MM-DD`` strings or
        ``datetime.date`` objects.
    """

    selected_direction = normalize_direction(flightDirection)
    start_date = parse_iso_date(start) if start else None
    end_date = parse_iso_date(end) if end else None
    if start_date and end_date and start_date > end_date:
        raise ValueError("start cannot be after end")

    return _filter_by_date(
        iter_observations(kmz_path, relativeOrbit, frame, selected_direction),
        start_date,
        end_date,
    )


def iter_observations(
    kmz_path: str | Path,
    selected_track: int,
    selected_frame: int,
    selected_direction: str,
) -> Iterable[Observation]:
    """Yield observations from a KMZ whose direction is already normalized."""

    folder_names: list[str | None] = []
    element_stack: list[ET.Element] = []
    placemark: dict[str, str] | None = None

    with zipfile.ZipFile(kmz_path) as kmz:
        if KML_DOC not in kmz.namelist():
            raise FileNotFoundError(f"{str(kmz_path)!r} does not contain {KML_DOC!r}")

        with kmz.open(KML_DOC) as raw_kml:
            for event, elem in ET.iterparse(raw_kml, events=("start", "end")):
                tag = _local_name(elem.tag)

                if event == "start":
                    element_stack.append(elem)
                    if tag == "Folder":
                        folder_names.append(None)
                    elif tag == "Placemark":
                        placemark = {"name": "", "description": ""}
                    continue

                if tag == "name" and len(element_stack) >= 2:
                    parent = element_stack[-2]
                    if _local_name(parent.tag) == "Folder" and folder_names:
                        folder_names[-1] = (elem.text or "").strip()
                    elif _local_name(parent.tag) == "Placemark" and placemark is not None:
                        placemark["name"] = (elem.text or "").strip()

                if tag == "description" and len(element_stack) >= 2:
                    parent = element_stack[-2]
                    if _local_name(parent.tag) == "Placemark" and placemark is not None:
                        placemark["description"] = elem.text or ""

                if tag == "Placemark":
                    flight_direction = _current_direction(folder_names)
                    if flight_direction == selected_direction:
                        placemark_name = placemark["name"] if placemark else ""
                        track_frame = _placemark_track_frame(placemark_name)
                        if track_frame == (selected_track, selected_frame):
                            description = placemark["description"] if placemark else ""
                            for acquisition_date, radar_mode in _extract_observation_rows(
                                description
                            ):
                                yield Observation(
                                    flightDirection=flight_direction,
                                    pathNumber=selected_track,
                                    frameNumber=selected_frame,
                                    acquisition_date=acquisition_date,
                                    radar_mode_mnemonic=radar_mode,
                                )
                    placemark = None

                if tag == "Folder":
                    folder_names.pop()

                element_stack.pop()
                elem.clear()


def _filter_by_date(
    observations: Iterable[Observation],
    start: date | None,
    end: date | None,
) -> list[Observation]:
    filtered: list[Observation] = []
    for obs in observations:
        obs_date = date.fromisoformat(obs.acquisition_date)
        if start and obs_date < start:
            continue
        if end and obs_date > end:
            continue
        filtered.append(obs)
    return filtered


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _current_direction(folder_names: list[str | None]) -> str:
    return next(
        (
            KML_DIRECTIONS[name]
            for name in reversed(folder_names)
            if name in KML_DIRECTIONS
        ),
        "",
    )


def _extract_observation_rows(description_html: str) -> list[tuple[str, str]]:
    parser = DescriptionTableParser()
    parser.feed(description_html)

    observations: list[tuple[str, str]] = []
    in_product_list = False
    for row in parser.rows:
        if row == ["Product List"]:
            in_product_list = True
            continue
        if in_product_list and row == ["Acquisition Date", "Radar Mode Mnemonic"]:
            continue
        if in_product_list and len(row) >= 2 and DATE_RE.match(row[0]):
            observations.append((row[0], row[1]))
            continue
        if in_product_list and observations:
            break
    return observations


def _placemark_track_frame(name: str) -> tuple[int, int] | None:
    match = NAME_RE.match(name.strip())
    if not match:
        return None
    return int(match.group("track")), int(match.group("frame"))
