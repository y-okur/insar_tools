"""Water-body mask helpers for InSAR plotting."""

from __future__ import annotations

import http.cookiejar
import json
import math
import netrc
from pathlib import Path
import re
import shutil
import urllib.parse
import urllib.request
import zipfile
from typing import Any

import numpy as np


SRTMSWBD_COLLECTION_CONCEPT_ID = "C2763268445-LPCLOUD"
CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"
EARTHDATA_LOGIN_HOST = "urs.earthdata.nasa.gov"


def prepare_isce2_wbd(
    *,
    bbox: list[float],
    output_dir: str | Path,
    tile_dir: str | Path | None = None,
    download_missing: bool = False,
    netrc_file: str | Path | None = None,
    overwrite: bool = False,
    fail_missing_tiles: bool = False,
) -> Path:
    """Prepare an ISCE2-compatible WBD mosaic from NASA SRTMSWBD tiles.

    Missing tiles are filled with byte 254 by default, which is -2/no-data
    under the ISCE signed-byte convention and is masked out by plotting.
    """

    south, north, west, east = rounded_extent(bbox)
    output_dir = Path(output_dir).expanduser().resolve()
    tile_dir = (output_dir / "tiles" if tile_dir is None else Path(tile_dir).expanduser()).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_dir.mkdir(parents=True, exist_ok=True)

    expected = {swbd_tile_id(lat, lon): (lat, lon) for lat in range(south, north) for lon in range(west, east)}
    tile_files = find_existing_tiles(tile_dir, expected)
    missing = sorted(tile_id for tile_id in expected if tile_id not in tile_files)
    if missing and not download_missing:
        raise RuntimeError(
            "Missing SWBD tiles: "
            + ", ".join(missing)
            + "\nPut the .raw.zip files in --wbd-tile-dir or rerun with --download-wbd."
        )

    if missing:
        downloads = query_nasa_swbd_granules(south=south, north=north, west=west, east=east)
        opener = earthdata_opener(None if netrc_file is None else Path(netrc_file).expanduser())
        for tile_id in list(missing):
            if tile_id not in downloads:
                if fail_missing_tiles:
                    raise RuntimeError(f"NASA CMR did not return a URL for {tile_id}")
                print(f"Missing SWBD tile from NASA CMR; filling as no-data: {tile_id}")
                continue
            zip_file = tile_dir / f"{tile_id}.zip"
            try:
                tile_files[tile_id] = download_file(downloads[tile_id], zip_file, opener=opener, overwrite=overwrite)
            except Exception:
                if fail_missing_tiles:
                    raise
                print(f"Could not download SWBD tile; filling as no-data: {tile_id}")

    available_tile_files = {expected[tile_id]: tile_files[tile_id] for tile_id in expected if tile_id in tile_files}
    unavailable_tile_ids = sorted(tile_id for tile_id in expected if tile_id not in tile_files)
    if unavailable_tile_ids:
        print("WBD no-data tile(s): " + ", ".join(unavailable_tile_ids))

    output_file = output_dir / wbd_filename(south, north, west, east)
    write_wbd_mosaic(
        tile_zip_files=available_tile_files,
        output_file=output_file,
        south=south,
        north=north,
        west=west,
        east=east,
        overwrite=overwrite,
    )
    return output_file


def apply_wbd_land_mask(data: np.ndarray, extent: dict[str, float], wbd_file: str | Path) -> np.ndarray:
    """Return ``data`` with WBD water/no-data pixels set to NaN."""

    wbd_path = Path(wbd_file).expanduser().resolve()
    wbd_extent = read_wbd_extent(wbd_path)
    wbd = np.memmap(wbd_path, dtype=np.uint8, mode="r", shape=(wbd_extent["length"], wbd_extent["width"]))
    rows, cols = data.shape
    dx = (extent["east"] - extent["west"]) / cols
    dy = (extent["north"] - extent["south"]) / rows
    x = np.linspace(extent["west"], extent["east"], cols, endpoint=False) + 0.5 * dx
    y = np.linspace(extent["north"], extent["south"], rows, endpoint=False) - 0.5 * dy
    col_index = np.floor((x - wbd_extent["west"]) / wbd_extent["delta"]).astype(int)
    row_index = np.floor((wbd_extent["north"] - y) / wbd_extent["delta"]).astype(int)
    valid_cols = (col_index >= 0) & (col_index < wbd_extent["width"])
    valid_rows = (row_index >= 0) & (row_index < wbd_extent["length"])

    land = np.zeros((rows, cols), dtype=bool)
    if valid_rows.any() and valid_cols.any():
        sampled = wbd[np.ix_(row_index[valid_rows], col_index[valid_cols])]
        land[np.ix_(valid_rows, valid_cols)] = sampled == 0
    return np.where(land, data, np.nan)


def read_wbd_extent(wbd_file: str | Path) -> dict[str, Any]:
    path = Path(wbd_file)
    parsed = parse_wbd_filename(path.name)
    if parsed is not None:
        south, north, west, east = parsed
        width = int((east - west) * 3600)
        length = int((north - south) * 3600)
        return {"south": south, "north": north, "west": west, "east": east, "width": width, "length": length, "delta": 1.0 / 3600.0}
    xml_file = Path(str(path) + ".xml")
    if xml_file.exists():
        return read_wbd_xml_extent(xml_file)
    raise ValueError(f"Could not infer WBD extent from filename or XML: {path}")


def read_wbd_xml_extent(xml_file: Path) -> dict[str, Any]:
    import xml.etree.ElementTree as ET

    root = ET.parse(xml_file).getroot()
    width = int(xml_property(root, "width") or 0)
    length = int(xml_property(root, "length") or 0)
    c1 = component_by_name(root, "coordinate1")
    c2 = component_by_name(root, "coordinate2")
    if c1 is None or c2 is None:
        raise ValueError(f"Could not read WBD coordinates from {xml_file}")
    west = float(component_property(c1, "startingvalue") or 0.0)
    east = float(component_property(c1, "endingvalue") or width)
    north = float(component_property(c2, "startingvalue") or 0.0)
    south = float(component_property(c2, "endingvalue") or length)
    delta = abs(float(component_property(c1, "delta") or 1.0 / 3600.0))
    return {"south": min(south, north), "north": max(south, north), "west": min(west, east), "east": max(west, east), "width": width, "length": length, "delta": delta}


def parse_wbd_filename(name: str) -> tuple[int, int, int, int] | None:
    match = re.match(r"^swbdLat_([NS]\d{2})_([NS]\d{2})_Lon_([EW]\d{3})_([EW]\d{3})\.wbd$", name)
    if match is None:
        return None
    south, north, west, east = match.groups()
    return parse_lat(south), parse_lat(north), parse_lon(west), parse_lon(east)


def parse_lat(value: str) -> int:
    sign = 1 if value[0] == "N" else -1
    return sign * int(value[1:])


def parse_lon(value: str) -> int:
    sign = 1 if value[0] == "E" else -1
    return sign * int(value[1:])


def rounded_extent(bbox: list[float]) -> tuple[int, int, int, int]:
    south, north, west, east = bbox
    return math.floor(south), math.ceil(north), math.floor(west), math.ceil(east)


def format_lat(value: int) -> str:
    return f"{'N' if value >= 0 else 'S'}{abs(value):02d}"


def format_lon(value: int) -> str:
    return f"{'E' if value >= 0 else 'W'}{abs(value):03d}"


def swbd_tile_id(lat: int, lon: int) -> str:
    return f"{format_lat(lat)}{format_lon(lon)}.SRTMSWBD.raw"


def wbd_filename(south: int, north: int, west: int, east: int) -> str:
    return f"swbdLat_{format_lat(south)}_{format_lat(north)}_Lon_{format_lon(west)}_{format_lon(east)}.wbd"


def find_existing_tiles(tile_dir: Path, expected: dict[str, tuple[int, int]]) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for tile_id in expected:
        matches = sorted(tile_dir.glob(f"{tile_id}*.zip"))
        if matches:
            found[tile_id] = matches[0]
    return found


def query_nasa_swbd_granules(*, south: int, north: int, west: int, east: int) -> dict[str, str]:
    params = {
        "collection_concept_id": SRTMSWBD_COLLECTION_CONCEPT_ID,
        "bounding_box": f"{west},{south},{east},{north}",
        "page_size": 2000,
    }
    url = f"{CMR_GRANULES_URL}?{urllib.parse.urlencode(params)}"
    print(f"Querying NASA CMR: {url}")
    with urllib.request.urlopen(url, timeout=60) as response:
        feed = json.load(response).get("feed", {})
    downloads: dict[str, str] = {}
    for entry in feed.get("entry", []):
        tile_id = entry.get("producer_granule_id") or entry.get("title")
        if not tile_id:
            continue
        for link in entry.get("links", []):
            href = link.get("href", "")
            rel = link.get("rel", "")
            inherited = link.get("inherited", False)
            if inherited or not href.startswith("https://"):
                continue
            if rel.endswith("/data#") and href.endswith(".SRTMSWBD.raw.zip"):
                downloads[tile_id] = href
                break
    return downloads


def earthdata_opener(netrc_file: Path | None):
    try:
        auth = netrc.netrc(None if netrc_file is None else str(netrc_file))
    except FileNotFoundError as exc:
        raise RuntimeError("Earthdata .netrc credentials were not found. Create ~/.netrc with urs.earthdata.nasa.gov credentials.") from exc
    except netrc.NetrcParseError as exc:
        message = str(exc)
        if "access too permissive" in message:
            message += "; fix with: chmod 600 ~/.netrc"
        raise RuntimeError(f"Could not parse .netrc: {message}") from exc
    credentials = auth.authenticators(EARTHDATA_LOGIN_HOST)
    if credentials is None:
        raise RuntimeError(f".netrc has no entry for {EARTHDATA_LOGIN_HOST!r}")
    login, _, password = credentials
    password_mgr = urllib.request.HTTPPasswordMgrWithPriorAuth()
    password_mgr.add_password(realm=None, uri=f"https://{EARTHDATA_LOGIN_HOST}", user=login, passwd=password, is_authenticated=True)
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()), urllib.request.HTTPBasicAuthHandler(password_mgr))


def download_file(url: str, output_file: Path, *, opener: Any, overwrite: bool = False) -> Path:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.exists() and output_file.stat().st_size > 0 and not overwrite:
        print(f"Already downloaded: {output_file}")
        return output_file
    print(f"Downloading: {url}")
    tmp_file = output_file.with_suffix(output_file.suffix + ".part")
    if tmp_file.exists():
        tmp_file.unlink()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "insar-tools-wbd"})
        with opener.open(request, timeout=120) as response, open(tmp_file, "wb") as stream:
            shutil.copyfileobj(response, stream)
        tmp_file.replace(output_file)
    except Exception:
        if tmp_file.exists():
            tmp_file.unlink()
        raise
    return output_file


def read_swbd_raw_zip(zip_file: Path) -> np.ndarray:
    with zipfile.ZipFile(zip_file, "r") as archive:
        members = [info for info in archive.infolist() if not info.is_dir() and info.filename.lower().endswith(".raw")]
        if len(members) != 1:
            raise RuntimeError(f"Expected one .raw member in {zip_file}, found {len(members)}")
        raw = archive.read(members[0])
    side = math.isqrt(len(raw))
    if side * side != len(raw) or side not in (3600, 3601):
        raise RuntimeError(f"Unsupported SWBD tile byte count in {zip_file}: {len(raw)}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(side, side)


def write_wbd_mosaic(
    *,
    tile_zip_files: dict[tuple[int, int], Path],
    output_file: Path,
    south: int,
    north: int,
    west: int,
    east: int,
    overwrite: bool = False,
    missing_fill_value: int = 254,
) -> None:
    width = (east - west) * 3600
    length = (north - south) * 3600
    if output_file.exists() and output_file.stat().st_size > 0 and not overwrite:
        print(f"Already prepared WBD: {output_file}")
    else:
        mosaic = np.memmap(output_file, mode="w+", dtype=np.uint8, shape=(length, width))
        for lat in range(south, north):
            for lon in range(west, east):
                row = (north - lat - 1) * 3600
                col = (lon - west) * 3600
                tile_file = tile_zip_files.get((lat, lon))
                if tile_file is None:
                    mosaic[row : row + 3600, col : col + 3600] = np.uint8(missing_fill_value)
                    continue
                tile = read_swbd_raw_zip(tile_file)
                isce_tile = np.where(tile[:3600, :3600] != 0, 255, 0).astype(np.uint8)
                mosaic[row : row + 3600, col : col + 3600] = isce_tile
        mosaic.flush()
        del mosaic
    write_wbd_vrt(output_file, width=width, length=length, south=south, north=north, west=west, east=east)


def write_wbd_vrt(output_file: Path, *, width: int, length: int, south: int, north: int, west: int, east: int) -> None:
    delta = 1.0 / 3600.0
    vrt = f"""<VRTDataset rasterXSize=\"{width}\" rasterYSize=\"{length}\">
    <SRS>EPSG:4326</SRS>
    <GeoTransform>{float(west)}, {delta}, 0.0, {float(north)}, 0.0, {-delta}</GeoTransform>
    <VRTRasterBand dataType=\"Byte\" band=\"1\" subClass=\"VRTRawRasterBand\">
        <SourceFilename relativeToVRT=\"1\">{output_file.name}</SourceFilename>
        <ByteOrder>LSB</ByteOrder>
        <ImageOffset>0</ImageOffset>
        <PixelOffset>1</PixelOffset>
        <LineOffset>{width}</LineOffset>
    </VRTRasterBand>
</VRTDataset>
"""
    Path(str(output_file) + ".vrt").write_text(vrt, encoding="utf-8")


def xml_property(root: Any, name: str) -> str | None:
    for prop in root.findall(".//property"):
        if prop.attrib.get("name", "").lower() == name.lower():
            value = prop.findtext("value")
            if value is None and prop.text:
                value = prop.text.strip()
            return None if value is None else value.strip()
    return None


def component_by_name(root: Any, name: str) -> Any | None:
    for component in root.findall("component"):
        if component.attrib.get("name") == name:
            return component
    return None


def component_property(component: Any, name: str) -> str | None:
    for prop in component.findall("property"):
        if prop.attrib.get("name") == name:
            return prop.findtext("value")
    return None
