#!/usr/bin/env python3
"""Prepare a minimal topsApp.xml for a Sentinel-1 single interferogram."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import urllib.request
import zipfile
import xml.dom.minidom
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.error import HTTPError, URLError

from insar_tools.sentinel1_orbits import download_s1_orbit, parse_s1_safe_name


def absolute_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def add_property(parent: ET.Element, name: str, value: str) -> None:
    prop = ET.SubElement(parent, "property", {"name": name})
    prop.text = value


def add_xml_comment(parent: ET.Element, text: str) -> None:
    parent.append(ET.Comment(text))


def add_optional_property(
    parent: ET.Element,
    name: str,
    value: object | None,
    example: object,
    note: str,
) -> None:
    if value is not None:
        add_property(parent, name, str(value))
        return
    add_xml_comment(
        parent,
        f' {note}\n  <property name="{name}">{example}</property> ',
    )


def build_topsapp_xml(
    reference_safe: Path,
    secondary_safe: Path,
    reference_orbit_dir: Path,
    secondary_orbit_dir: Path,
    *,
    reference_output_dir: str,
    secondary_output_dir: str,
    swaths: str | None,
    roi: str | None,
    dem_filename: Path | None,
    optional_properties: dict[str, object | None],
) -> ET.Element:
    root = ET.Element("topsApp")
    topsinsar = ET.SubElement(root, "component", {"name": "topsinsar"})
    add_property(topsinsar, "Sensor name", "SENTINEL1")
    add_xml_comment(topsinsar, " Optional processing controls. Commented values are examples. ")
    add_optional_property(
        topsinsar,
        "demFilename",
        str(dem_filename) if dem_filename is not None else None,
        "dem_latest.dem",
        "Use a prepared DEM. The .xml sidecar should exist.",
    )
    add_optional_property(
        topsinsar,
        "range looks",
        optional_properties["range looks"],
        2,
        "Multilooking in range.",
    )
    add_optional_property(
        topsinsar,
        "azimuth looks",
        optional_properties["azimuth looks"],
        4,
        "Multilooking in azimuth.",
    )
    add_optional_property(
        topsinsar,
        "swaths",
        swaths,
        "[1,2,3]",
        "Process selected IW swaths only.",
    )
    add_optional_property(
        topsinsar,
        "region of interest",
        roi,
        "[32.5, 33.0, 130.4, 132.5]",
        "Subset processing using SNWE lat/lon bounds.",
    )
    add_optional_property(
        topsinsar,
        "do ESD",
        optional_properties["do ESD"],
        "False",
        "Enhanced Spectral Diversity azimuth refinement.",
    )
    add_optional_property(
        topsinsar,
        "filter strength",
        optional_properties["filter strength"],
        0.4,
        "Goldstein filter strength.",
    )
    add_optional_property(
        topsinsar,
        "do unwrap",
        optional_properties["do unwrap"],
        "True",
        "Enable or disable phase unwrapping.",
    )
    add_optional_property(
        topsinsar,
        "unwrapper name",
        optional_properties["unwrapper name"],
        "snaphu_mcf",
        "Common options include grass, icu, snaphu, snaphu_mcf, downsample_snaphu.",
    )
    add_optional_property(
        topsinsar,
        "do unwrap 2 stage",
        optional_properties["do unwrap 2 stage"],
        "True",
        "Enable two-stage unwrapping.",
    )
    add_optional_property(
        topsinsar,
        "unwrapper 2 stage name",
        optional_properties["unwrapper 2 stage name"],
        "MCF",
        "Two-stage unwrapping method.",
    )
    add_optional_property(
        topsinsar,
        "geocode bounding box",
        optional_properties["geocode bounding box"],
        "[32.5, 33.0, 130.4, 132.5]",
        "Geocode output grid bounds in SNWE order.",
    )
    add_optional_property(
        topsinsar,
        "geocode list",
        optional_properties["geocode list"],
        "['filt_topophase.flat', 'los.rdr', 'topophase.cor', 'phsig.cor']",
        "Limit geocoding to selected products.",
    )
    add_optional_property(
        topsinsar,
        "do dense offsets",
        optional_properties["do dense offsets"],
        "True",
        "Run dense offset estimation.",
    )
    add_optional_property(
        topsinsar,
        "Ampcor window width",
        optional_properties["Ampcor window width"],
        64,
        "Dense offsets: Ampcor matching window width.",
    )
    add_optional_property(
        topsinsar,
        "Ampcor window height",
        optional_properties["Ampcor window height"],
        64,
        "Dense offsets: Ampcor matching window height.",
    )
    add_optional_property(
        topsinsar,
        "Ampcor search window width",
        optional_properties["Ampcor search window width"],
        20,
        "Dense offsets: search half-window width.",
    )
    add_optional_property(
        topsinsar,
        "Ampcor search window height",
        optional_properties["Ampcor search window height"],
        20,
        "Dense offsets: search half-window height.",
    )
    add_optional_property(
        topsinsar,
        "Ampcor skip width",
        optional_properties["Ampcor skip width"],
        32,
        "Dense offsets: output spacing/stride across range.",
    )
    add_optional_property(
        topsinsar,
        "Ampcor skip height",
        optional_properties["Ampcor skip height"],
        32,
        "Dense offsets: output spacing/stride along azimuth.",
    )
    add_optional_property(
        topsinsar,
        "Ampcor margin",
        optional_properties["Ampcor margin"],
        50,
        "Dense offsets: image-edge margin.",
    )
    add_optional_property(
        topsinsar,
        "Ampcor oversampling factor",
        optional_properties["Ampcor oversampling factor"],
        32,
        "Dense offsets: correlation oversampling factor.",
    )
    add_optional_property(
        topsinsar,
        "Range shift",
        optional_properties["Range shift"],
        0,
        "Dense offsets: gross range/across offset in pixels.",
    )
    add_optional_property(
        topsinsar,
        "Azimuth shift",
        optional_properties["Azimuth shift"],
        0,
        "Dense offsets: gross azimuth/down offset in pixels.",
    )
    add_optional_property(
        topsinsar,
        "SNR Threshold factor",
        optional_properties["SNR Threshold factor"],
        8.0,
        "Dense offsets: SNR threshold used while filtering offset fields.",
    )
    add_optional_property(
        topsinsar,
        "Filter NULL factor",
        optional_properties["Filter NULL factor"],
        -10000.0,
        "Dense offsets: null value used while filtering offset fields.",
    )
    add_optional_property(
        topsinsar,
        "Filter window size",
        optional_properties["Filter window size"],
        5,
        "Dense offsets: median-filter window size.",
    )
    add_optional_property(
        topsinsar,
        "offset geocode list",
        optional_properties["offset geocode list"],
        "['denseOffsets.bil', 'denseOffsets_snr.bil']",
        "Dense offsets: offset products to geocode.",
    )
    add_optional_property(
        topsinsar,
        "use GPU",
        optional_properties["use GPU"],
        "False",
        "Dense offsets: allow GPU acceleration when available.",
    )
    add_ionosphere_comment_block(topsinsar)

    reference = ET.SubElement(topsinsar, "component", {"name": "reference"})
    add_property(reference, "orbit directory", str(reference_orbit_dir))
    add_property(reference, "output directory", reference_output_dir)
    add_property(reference, "safe", str(reference_safe))

    secondary = ET.SubElement(topsinsar, "component", {"name": "secondary"})
    add_property(secondary, "orbit directory", str(secondary_orbit_dir))
    add_property(secondary, "output directory", secondary_output_dir)
    add_property(secondary, "safe", str(secondary_safe))

    return root


def add_ionosphere_comment_block(parent: ET.Element) -> None:
    add_xml_comment(
        parent,
        """
Ionospheric correction controls.
These are intentionally comments so users decide explicitly whether to enable them.

<property name="do ionosphere correction">False</property>
<property name="apply ionosphere correction">False</property>
<property name="consider burst properties in ionosphere computation">False</property>
<property name="start ionosphere step">subband</property>
<property name="end ionosphere step">esd</property>
<property name="height of ionosphere layer in km">200.0</property>
<property name="apply polynomial fit before filtering ionosphere phase">True</property>
<property name="maximum window size for filtering ionosphere phase">200</property>
<property name="minimum window size for filtering ionosphere phase">100</property>
<property name="maximum window size for filtering ionosphere azimuth shift">150</property>
<property name="minimum window size for filtering ionosphere azimuth shift">75</property>
<property name="correct phase error caused by ionosphere azimuth shift">1</property>
<property name="areas masked out in ionospheric phase estimation">None</property>
<property name="total number of azimuth looks in the ionosphere processing">50</property>
<property name="total number of range looks in the ionosphere processing">200</property>
<property name="number of azimuth looks at first stage for ionosphere phase unwrapping">10</property>
<property name="number of range looks at first stage for ionosphere phase unwrapping">40</property>
""",
    )


def write_pretty_xml(root: ET.Element, output_path: Path) -> None:
    rough = ET.tostring(root, encoding="utf-8")
    pretty = xml.dom.minidom.parseString(rough).toprettyxml(
        indent="  ",
        encoding="UTF-8",
    )
    output_path.write_bytes(pretty)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare topsApp.xml for a Sentinel-1 pair and download matching orbit files."
        ),
    )
    parser.add_argument("reference_safe", help="Reference/master Sentinel-1 SAFE path")
    parser.add_argument("secondary_safe", help="Secondary/slave Sentinel-1 SAFE path")
    parser.add_argument(
        "-w",
        "--work-dir",
        default=".",
        help="Processing directory where topsApp.xml and orbits are written. Default: .",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="topsApp.xml",
        help="Output XML filename or path. Default: topsApp.xml inside work-dir",
    )
    parser.add_argument(
        "--orbit-dir",
        default=None,
        help="Orbit root directory. Default: <work-dir>/orbits",
    )
    parser.add_argument(
        "--orbit-type",
        choices=("best", "poeorb", "resorb"),
        default="best",
        help="Orbit type to download. best prefers POEORB, then RESORB. Default: best",
    )
    parser.add_argument(
        "--keep-zips",
        action="store_true",
        help="Keep downloaded orbit zip archives after extracting EOF files.",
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
    parser.add_argument(
        "--reference-output-dir",
        default="reference",
        help="ISCE reference output directory written to XML. Default: reference",
    )
    parser.add_argument(
        "--secondary-output-dir",
        default="secondary",
        help="ISCE secondary output directory written to XML. Default: secondary",
    )
    parser.add_argument(
        "--swaths",
        default=None,
        help='Optional ISCE swaths list, for example "[1,2,3]".',
    )
    parser.add_argument(
        "--roi",
        default=None,
        help='Optional region of interest in SNWE format, for example "[32.5,33,130.4,132.5]".',
    )
    parser.add_argument(
        "--dem",
        default=None,
        help="Existing ISCE DEM path to write as demFilename.",
    )
    parser.add_argument(
        "--download-dem",
        choices=("none", "srtm1", "srtm3"),
        default="none",
        help="Download and prepare a DEM from the ESA STEP SRTM mirror. Default: none",
    )
    parser.add_argument(
        "--dem-dir",
        default=None,
        help="DEM output directory. Default: <work-dir>/dem",
    )
    parser.add_argument(
        "--dem-bbox",
        default=None,
        help="DEM bounding box as SNWE, for example '[31,34,129,133]'. Default: inferred from SAFE annotation.",
    )
    parser.add_argument(
        "--dem-margin",
        type=float,
        default=0.25,
        help="Margin in degrees added to inferred DEM bounds. Default: 0.25",
    )
    parser.add_argument(
        "--dem-overwrite",
        action="store_true",
        help="Overwrite downloaded tiles and prepared DEM outputs.",
    )
    parser.add_argument(
        "--fail-missing-dem-tiles",
        action="store_true",
        help="Fail instead of skipping unavailable SRTM tiles.",
    )
    parser.add_argument(
        "--no-dem-wgs84-ellipsoid",
        action="store_true",
        help="Keep SRTM orthometric heights instead of converting to WGS84 ellipsoid heights.",
    )
    parser.add_argument(
        "--prepare-wbd",
        action="store_true",
        help="Also create an all-valid WBD fallback file next to the DEM. This is not written to topsApp.xml.",
    )
    return parser.parse_args(argv)


def orbit_preference(orbit_type: str) -> tuple[str, ...]:
    if orbit_type == "best":
        return ("POEORB", "RESORB")
    if orbit_type == "poeorb":
        return ("POEORB",)
    return ("RESORB",)


def output_xml_path(work_dir: Path, output: str | Path) -> Path:
    output_path = Path(output).expanduser()
    if output_path.is_absolute():
        return output_path
    return work_dir / output_path


SRTMGL1_BASE_URL = "https://step.esa.int/auxdata/dem/SRTMGL1"
SRTMGL3_BASE_URL = "https://step.esa.int/auxdata/dem/SRTMGL3"


def parse_bbox(value: str) -> list[float]:
    text = value.strip().strip("[]")
    parts = [float(part.strip()) for part in text.split(",") if part.strip()]
    if len(parts) != 4:
        raise ValueError("Bounding box must have four values in SNWE order")
    south, north, west, east = parts
    if south >= north or west >= east:
        raise ValueError("Bounding box values must be [south, north, west, east]")
    return [south, north, west, east]


def infer_safe_bbox(safe_paths: list[Path], margin: float) -> list[float]:
    lats: list[float] = []
    lons: list[float] = []
    for safe_path in safe_paths:
        annotation_dir = safe_path / "annotation"
        for annotation in annotation_dir.glob("*.xml"):
            try:
                root = ET.parse(annotation).getroot()
            except ET.ParseError:
                continue
            for point in root.findall(".//geolocationGridPoint"):
                lat = point.findtext("latitude")
                lon = point.findtext("longitude")
                if lat is None or lon is None:
                    continue
                lats.append(float(lat))
                lons.append(float(lon))

    if not lats or not lons:
        raise RuntimeError(
            "Could not infer DEM bounds from SAFE annotation geolocation grids. "
            "Use --dem-bbox '[south,north,west,east]'."
        )

    return [
        min(lats) - margin,
        max(lats) + margin,
        min(lons) - margin,
        max(lons) + margin,
    ]


def prepare_dem(
    bounding_box: list[float],
    output_dir: Path,
    *,
    source: str,
    overwrite: bool,
    convert_to_wgs84_ellipsoid: bool,
    fail_missing_tiles: bool,
    prepare_wbd: bool,
) -> dict[str, Path]:
    arcsec = 1 if source == "srtm1" else 3
    dem_file = prepare_srtm_dem(
        bounding_box,
        output_dir / source,
        arcsec=arcsec,
        overwrite=overwrite,
        convert_to_wgs84_ellipsoid=convert_to_wgs84_ellipsoid,
        fail_missing_tiles=fail_missing_tiles,
    )
    result = {"dem": dem_file}
    if prepare_wbd:
        result["water_body"] = create_ones_wbd(
            bounding_box,
            output_dir / "wbd_1_arcsec",
            overwrite=overwrite,
        )
    return result


def prepare_srtm_dem(
    bounding_box: list[float],
    output_dir: Path,
    *,
    arcsec: int,
    overwrite: bool,
    convert_to_wgs84_ellipsoid: bool,
    fail_missing_tiles: bool,
) -> Path:
    if arcsec not in (1, 3):
        raise ValueError("arcsec must be 1 or 3")

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    south, north, west, east = rounded_dem_extent(bounding_box)
    delta = 1.0 / (3600.0 if arcsec == 1 else 1200.0)
    width = int(round((east - west) / delta))
    length = int(round((north - south) / delta))

    dem_file = output_dir / dem_filename(south, north, west, east, arcsec)
    if dem_file.exists() and dem_file.stat().st_size > 0 and not overwrite:
        print(f"Using existing prepared DEM: {dem_file}")
        write_dem_sidecars(
            dem_file,
            width=width,
            length=length,
            west=west,
            east=east,
            south=south,
            north=north,
            delta=delta,
        )
        return dem_file

    hgt_files = download_srtm_tiles(
        south,
        north,
        west,
        east,
        output_dir / "tiles",
        arcsec=arcsec,
        overwrite=overwrite,
        fail_missing_tiles=fail_missing_tiles,
    )
    mosaic_vrt = output_dir / f"srtm_{arcsec}_arcsec_egm96_mosaic.vrt"
    run_command(["gdalbuildvrt", mosaic_vrt, *hgt_files])

    cmd = [
        "gdalwarp",
        "-overwrite",
        "-te",
        west,
        south,
        east,
        north,
        "-tr",
        delta,
        delta,
        "-r",
        "bilinear",
        "-of",
        "ENVI",
        "-ot",
        "Float32",
    ]
    if convert_to_wgs84_ellipsoid:
        cmd += ["-s_srs", "EPSG:4326+5773", "-t_srs", "EPSG:4979"]
    else:
        cmd += ["-t_srs", "EPSG:4326"]
    cmd += [mosaic_vrt, dem_file]
    run_command(cmd)

    write_dem_sidecars(
        dem_file,
        width=width,
        length=length,
        west=west,
        east=east,
        south=south,
        north=north,
        delta=delta,
    )
    return dem_file


def download_srtm_tiles(
    south: int,
    north: int,
    west: int,
    east: int,
    tile_dir: Path,
    *,
    arcsec: int,
    overwrite: bool,
    fail_missing_tiles: bool,
) -> list[Path]:
    tile_dir = tile_dir.resolve()
    tile_dir.mkdir(parents=True, exist_ok=True)
    hgt_files: list[Path] = []
    base_url = SRTMGL1_BASE_URL if arcsec == 1 else SRTMGL3_BASE_URL

    for lat in range(south, north):
        for lon in range(west, east):
            zip_name = srtm_zip_name(lat, lon, arcsec)
            hgt_name = f"{format_lat(lat)}{format_lon(lon)}.hgt"
            zip_file = tile_dir / zip_name
            hgt_file = tile_dir / hgt_name
            if not hgt_file.exists() or overwrite:
                try:
                    download_file(f"{base_url}/{zip_name}", zip_file, overwrite=overwrite)
                    print(f"Unzipping: {zip_file}")
                    with zipfile.ZipFile(zip_file, "r") as archive:
                        archive.extractall(tile_dir)
                except RuntimeError:
                    if fail_missing_tiles:
                        raise
                    print(f"Missing SRTM tile; skipping: {zip_name}")
                    continue
            if not hgt_file.exists():
                raise FileNotFoundError(f"Expected HGT file was not created: {hgt_file}")
            hgt_files.append(hgt_file)
    if not hgt_files:
        raise RuntimeError("No SRTM tiles were available for the requested DEM extent")
    return hgt_files


def download_file(url: str, output_file: Path, *, overwrite: bool) -> Path:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    if output_file.exists() and output_file.stat().st_size > 0 and not overwrite:
        print(f"Already downloaded: {output_file}")
        return output_file
    print(f"Downloading: {url}")
    try:
        urllib.request.urlretrieve(url, output_file)
    except Exception as exc:
        if output_file.exists() and output_file.stat().st_size == 0:
            output_file.unlink()
        raise RuntimeError(f"Could not download {url}") from exc
    return output_file


def create_ones_wbd(
    bounding_box: list[float],
    output_dir: Path,
    *,
    overwrite: bool,
) -> Path:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    south, north, west, east = rounded_dem_extent(bounding_box)
    delta = 1.0 / 3600.0
    width = int(round((east - west) / delta))
    length = int(round((north - south) / delta))
    wbd_file = output_dir / wbd_filename(south, north, west, east)

    if not wbd_file.exists() or overwrite:
        write_constant_binary_file(
            wbd_file,
            total_values=width * length,
            dtype_bytes=1,
            fill_byte=1,
        )
    write_isce_raster_xml(
        wbd_file,
        width=width,
        length=length,
        west=west,
        east=east,
        south=south,
        north=north,
        delta=delta,
        data_type="BYTE",
        family="image",
    )
    write_vrt(
        wbd_file,
        width=width,
        length=length,
        west=west,
        north=north,
        delta=delta,
        vrt_dtype="Byte",
        pixel_offset=1,
        line_offset=width,
    )
    return wbd_file


def write_dem_sidecars(
    dem_file: Path,
    *,
    width: int,
    length: int,
    west: int,
    east: int,
    south: int,
    north: int,
    delta: float,
) -> None:
    write_isce_raster_xml(
        dem_file,
        width=width,
        length=length,
        west=west,
        east=east,
        south=south,
        north=north,
        delta=delta,
        data_type="FLOAT",
        family="demimage",
        image_type="dem",
        reference="WGS84",
    )
    write_vrt(
        dem_file,
        width=width,
        length=length,
        west=west,
        north=north,
        delta=delta,
        vrt_dtype="Float32",
        pixel_offset=4,
        line_offset=width * 4,
    )


def run_command(cmd: list[object]) -> None:
    cmd = [str(item) for item in cmd]
    print("Running:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Required command was not found: {cmd[0]!r}. "
            "Install GDAL command-line tools and make sure they are in PATH."
        ) from exc


def format_lat(value: int) -> str:
    return ("N" if value >= 0 else "S") + f"{abs(int(value)):02d}"


def format_lon(value: int) -> str:
    return ("E" if value >= 0 else "W") + f"{abs(int(value)):03d}"


def srtm_zip_name(lat: int, lon: int, arcsec: int) -> str:
    tile = f"{format_lat(lat)}{format_lon(lon)}"
    if arcsec == 1:
        return f"{tile}.SRTMGL1.hgt.zip"
    if arcsec == 3:
        return f"{tile}.SRTMGL3.hgt.zip"
    raise ValueError("arcsec must be 1 or 3")


def rounded_dem_extent(bounding_box: list[float]) -> tuple[int, int, int, int]:
    south_f, north_f, west_f, east_f = bounding_box
    south = math.floor(south_f)
    north = math.ceil(north_f)
    west = math.floor(west_f)
    east = math.ceil(east_f)
    if south >= north or west >= east:
        raise ValueError("Invalid DEM bounds after integer-degree rounding")
    return south, north, west, east


def dem_filename(south: int, north: int, west: int, east: int, arcsec: int) -> str:
    return (
        f"demLat_{format_lat(south)}_{format_lat(north)}_"
        f"Lon_{format_lon(west)}_{format_lon(east)}_srtm{arcsec}.dem.wgs84"
    )


def wbd_filename(south: int, north: int, west: int, east: int) -> str:
    return (
        f"swbdLat_{format_lat(south)}_{format_lat(north)}_"
        f"Lon_{format_lon(west)}_{format_lon(east)}.wbd"
    )


def write_constant_binary_file(
    output_file: Path,
    *,
    total_values: int,
    dtype_bytes: int,
    fill_byte: int,
    chunk_values: int = 8_000_000,
) -> Path:
    total_bytes = int(total_values) * int(dtype_bytes)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    chunk = bytes([fill_byte]) * min(chunk_values * dtype_bytes, total_bytes)
    remaining = total_bytes
    with open(output_file, "wb") as stream:
        while remaining > 0:
            count = min(len(chunk), remaining)
            stream.write(chunk[:count])
            remaining -= count
    return output_file


def write_isce_raster_xml(
    raster_file: Path,
    *,
    width: int,
    length: int,
    west: int,
    east: int,
    south: int,
    north: int,
    delta: float,
    data_type: str,
    family: str,
    image_type: str | None = None,
    reference: str | None = None,
) -> Path:
    raster_file = raster_file.resolve()
    xml_file = Path(str(raster_file) + ".xml")

    def prop(name: str, value: object, indent: str = "    ") -> str:
        return (
            f'{indent}<property name="{name}">\n'
            f"{indent}    <value>{value}</value>\n"
            f"{indent}</property>"
        )

    def coord(name: str, delta_value: float, ending: float, size: int, starting: float) -> str:
        return (
            f'    <component name="{name}">\n'
            "        <factorymodule>isceobj.Image</factorymodule>\n"
            "        <factoryname>createCoordinate</factoryname>\n"
            f"{prop('delta', delta_value, indent='        ')}\n"
            f"{prop('endingvalue', ending, indent='        ')}\n"
            f"{prop('family', 'imagecoordinate', indent='        ')}\n"
            f"{prop('name', 'imagecoordinate_name', indent='        ')}\n"
            f"{prop('size', size, indent='        ')}\n"
            f"{prop('startingvalue', starting, indent='        ')}\n"
            "    </component>"
        )

    properties = [
        prop("ISCE_VERSION", "Generated by prepare_topsAppxml.py"),
        prop("access_mode", "READ"),
        prop("byte_order", "l"),
        coord("coordinate1", delta, float(east), width, float(west)),
        coord("coordinate2", -delta, float(south), length, float(north)),
        prop("data_type", data_type),
        prop("extra_file_name", raster_file.name + ".vrt"),
        prop("family", family),
        prop("file_name", raster_file),
        prop("length", length),
        prop("metadata_location", raster_file.name + ".xml"),
        prop("name", f"{family}_name"),
        prop("number_bands", 1),
        prop("scheme", "BIP"),
        prop("width", width),
        prop("xmax", float(east)),
        prop("xmin", float(west)),
    ]
    if image_type is not None:
        properties.insert(8, prop("image_type", image_type))
    if reference is not None:
        properties.insert(-4, prop("reference", reference))

    xml_file.write_text("<imageFile>\n" + "\n".join(properties) + "\n</imageFile>\n")
    return xml_file


def write_vrt(
    raster_file: Path,
    *,
    width: int,
    length: int,
    west: int,
    north: int,
    delta: float,
    vrt_dtype: str,
    pixel_offset: int,
    line_offset: int,
) -> Path:
    vrt_file = Path(str(raster_file) + ".vrt")
    text = (
        f'<VRTDataset rasterXSize="{width}" rasterYSize="{length}">\n'
        "    <SRS>EPSG:4326</SRS>\n"
        f"    <GeoTransform>{float(west)}, {delta}, 0.0, {float(north)}, 0.0, {-delta}</GeoTransform>\n"
        f'    <VRTRasterBand dataType="{vrt_dtype}" band="1" subClass="VRTRawRasterBand">\n'
        f'        <SourceFilename relativeToVRT="1">{raster_file.name}</SourceFilename>\n'
        "        <ByteOrder>LSB</ByteOrder>\n"
        "        <ImageOffset>0</ImageOffset>\n"
        f"        <PixelOffset>{pixel_offset}</PixelOffset>\n"
        f"        <LineOffset>{line_offset}</LineOffset>\n"
        "    </VRTRasterBand>\n"
        "</VRTDataset>\n"
    )
    vrt_file.write_text(text, encoding="utf-8")
    return vrt_file


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)

    reference_safe = absolute_path(args.reference_safe)
    secondary_safe = absolute_path(args.secondary_safe)
    work_dir = absolute_path(args.work_dir)
    orbit_root = absolute_path(args.orbit_dir) if args.orbit_dir else work_dir / "orbits"
    dem_dir = absolute_path(args.dem_dir) if args.dem_dir else work_dir / "dem"
    xml_path = output_xml_path(work_dir, args.output)

    if not reference_safe.exists():
        print(f"ERROR: Reference SAFE does not exist: {reference_safe}", file=sys.stderr)
        return 1
    if not secondary_safe.exists():
        print(f"ERROR: Secondary SAFE does not exist: {secondary_safe}", file=sys.stderr)
        return 1

    reference_scene = parse_s1_safe_name(reference_safe)
    secondary_scene = parse_s1_safe_name(secondary_safe)
    reference_orbit_dir = orbit_root / reference_scene.satellite
    secondary_orbit_dir = orbit_root / secondary_scene.satellite

    prefer = orbit_preference(args.orbit_type)
    try:
        reference_orbit = download_s1_orbit(
            reference_safe,
            reference_orbit_dir,
            prefer=prefer,
            extract=True,
            remove_archive_after_extract=not args.keep_zips,
            search_days=args.search_days,
            timeout=args.timeout,
        )
        secondary_orbit = download_s1_orbit(
            secondary_safe,
            secondary_orbit_dir,
            prefer=prefer,
            extract=True,
            remove_archive_after_extract=not args.keep_zips,
            search_days=args.search_days,
            timeout=args.timeout,
        )
    except (HTTPError, URLError, OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    dem_filename = absolute_path(args.dem) if args.dem else None
    water_body = None
    if dem_filename is not None:
        if not dem_filename.exists():
            print(f"ERROR: DEM does not exist: {dem_filename}", file=sys.stderr)
            return 1
        print(f"Using provided DEM: {dem_filename}")
    elif args.download_dem != "none":
        try:
            bbox = (
                parse_bbox(args.dem_bbox)
                if args.dem_bbox
                else infer_safe_bbox(
                    [reference_safe, secondary_safe],
                    margin=args.dem_margin,
                )
            )
            print(f"DEM bounding box SNWE: {bbox}")
            dem_result = prepare_dem(
                bbox,
                dem_dir,
                source=args.download_dem,
                overwrite=args.dem_overwrite,
                convert_to_wgs84_ellipsoid=not args.no_dem_wgs84_ellipsoid,
                fail_missing_tiles=args.fail_missing_dem_tiles,
                prepare_wbd=args.prepare_wbd,
            )
            dem_filename = dem_result["dem"]
            water_body = dem_result.get("water_body")
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    xml_path.parent.mkdir(parents=True, exist_ok=True)
    root = build_topsapp_xml(
        reference_safe,
        secondary_safe,
        reference_orbit_dir,
        secondary_orbit_dir,
        reference_output_dir=args.reference_output_dir,
        secondary_output_dir=args.secondary_output_dir,
        swaths=args.swaths,
        roi=args.roi,
        dem_filename=dem_filename,
        optional_properties={
            "range looks": None,
            "azimuth looks": None,
            "do ESD": None,
            "filter strength": None,
            "do unwrap": None,
            "unwrapper name": None,
            "do unwrap 2 stage": None,
            "unwrapper 2 stage name": None,
            "geocode bounding box": None,
            "geocode list": None,
            "do dense offsets": None,
            "Ampcor window width": None,
            "Ampcor window height": None,
            "Ampcor search window width": None,
            "Ampcor search window height": None,
            "Ampcor skip width": None,
            "Ampcor skip height": None,
            "Ampcor margin": None,
            "Ampcor oversampling factor": None,
            "Range shift": None,
            "Azimuth shift": None,
            "SNR Threshold factor": None,
            "Filter NULL factor": None,
            "Filter window size": None,
            "offset geocode list": None,
            "use GPU": None,
        },
    )
    write_pretty_xml(root, xml_path)

    print(f"Wrote XML: {xml_path}")
    print(f"Reference orbit: {reference_orbit}")
    print(f"Secondary orbit: {secondary_orbit}")
    if dem_filename is not None:
        print(f"DEM: {dem_filename}")
    if water_body is not None:
        print(f"WBD fallback: {water_body}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
