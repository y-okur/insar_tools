#!/usr/bin/env python3
"""Package ISCE2 topsApp.py outputs into compact HDF5 files."""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from insar_tools.isce_geo import read_geo_extent, read_isce_raster_metadata


DEFAULT_GEOCODED_PRODUCTS = [
    "filt_topophase.flat.geo",
    "topophase.flat.geo",
    "filt_topophase.unw.geo",
    "topophase.cor.geo",
    "phsig.cor.geo",
    "los.rdr.geo",
    "dense_offsets.bil.geo",
    "filt_dense_offsets.bil.geo",
    "dense_offsets_snr.bil.geo",
    "dense_offsets_cov.bil.geo",
]

DEFAULT_RADAR_PRODUCTS = [
    "filt_topophase.flat",
    "topophase.flat",
    "topophase_ori.flat",
    "filt_topophase.unw",
    "filt_topophase.unw.conncomp",
    "topophase.cor",
    "phsig.cor",
    "los.rdr",
    "topophase.ion",
    "dense_offsets.bil",
    "filt_dense_offsets.bil",
    "dense_offsets_snr.bil",
    "dense_offsets_cov.bil",
]

DEFAULT_AUXILIARY_PRODUCTS = [
    "dem.crop",
]

EARTH_RADIUS_M = 6378137.0


TEXT_METADATA_PATTERNS = [
    "topsApp.xml",
    "topsProc.xml",
    "reference/IW*.xml",
    "secondary/IW*.xml",
    "isce.log",
    "topsinsar.log",
    "topsApp_*.log",
    "denseampcor.log",
]


def package_topsapp_run(
    run_dir: str | Path,
    output_h5: str | Path | None = None,
    *,
    product: str = "geocoded",
    compression: str | None = "gzip",
    compression_level: int | None = 4,
    shuffle: bool = True,
    chunk_rows: int = 256,
    overwrite: bool = False,
    include_missing: bool = False,
    include_geom_reference: bool = False,
    dry_run: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Package a topsApp.py run into an HDF5 file.

    Parameters
    ----------
    run_dir
        Path to a topsApp.py working directory. The function accepts either the
        directory containing ``merged`` or a parent containing a nested run.
    output_h5
        Destination HDF5 path.
    product
        ``"geocoded"`` stores all available ``*.geo`` products in ``merged``
        plus compact metadata.
        ``"radar"`` stores radar-coordinate merged products plus compact
        metadata. Full merged SLCs are excluded by default.
    """

    run_path = find_topsapp_run_dir(Path(run_dir).expanduser())
    if product not in {"geocoded", "radar"}:
        raise ValueError("product must be 'geocoded' or 'radar'")
    output_path = (
        Path(output_h5).expanduser()
        if output_h5 is not None
        else Path(default_topsapp_package_name(run_path, product=product))
    )
    if compression == "none":
        compression = None
        compression_level = None
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be >= 1")

    plan = build_package_plan(
        run_path,
        product=product,
        include_missing=include_missing,
        include_geom_reference=include_geom_reference,
    )
    if dry_run:
        return plan_summary(run_path, output_path, plan, product=product)

    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output_path}")
        output_path.unlink()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    progress = ProgressBar(package_plan_size(plan), enabled=show_progress and not dry_run)
    with h5py.File(output_path, "w") as h5:
        write_root_metadata(h5, run_path, product=product, compression=compression)
        write_text_metadata(h5, run_path)
        for group_name, files in plan["products"].items():
            group = h5.require_group(f"products/{group_name}")
            for raster_file in files:
                progress.set_label(str(raster_file.relative_to(run_path)))
                dataset = write_raster_to_hdf5(
                    h5,
                    group,
                    raster_file,
                    run_path=run_path,
                    compression=compression,
                    compression_level=compression_level,
                    shuffle=shuffle,
                    chunk_rows=chunk_rows,
                    progress=progress,
                )
                write_meter_offset_dataset(
                    h5,
                    group,
                    dataset,
                    raster_file,
                    run_path=run_path,
                    compression=compression,
                    compression_level=compression_level,
                    shuffle=shuffle,
                    chunk_rows=chunk_rows,
                    progress=progress,
                )
        if include_geom_reference:
            geom_group = h5.require_group("products/burst_geometry")
            for raster_file in plan["burst_geometry"]:
                progress.set_label(str(raster_file.relative_to(run_path)))
                write_raster_to_hdf5(
                    h5,
                    geom_group,
                    raster_file,
                    run_path=run_path,
                    compression=compression,
                    compression_level=compression_level,
                    shuffle=shuffle,
                    chunk_rows=chunk_rows,
                    progress=progress,
                )
        progress.done()

    summary = plan_summary(run_path, output_path, plan, product=product)
    summary["output_size_bytes"] = output_path.stat().st_size
    return summary


def find_topsapp_run_dir(path: Path) -> Path:
    path = path.resolve()
    if (path / "merged").is_dir():
        return path
    if (path / "new_run" / "merged").is_dir():
        return path / "new_run"
    candidates = sorted(p for p in path.glob("*/merged") if p.is_dir())
    if len(candidates) == 1:
        return candidates[0].parent
    raise FileNotFoundError(f"Could not locate a topsApp run directory containing merged/: {path}")


def build_package_plan(
    run_path: Path,
    *,
    product: str,
    include_missing: bool,
    include_geom_reference: bool,
) -> dict[str, Any]:
    merged = run_path / "merged"
    products: dict[str, list[Path]]
    if product == "geocoded":
        products = {
            "geocoded": discover_geocoded_products(merged),
            "auxiliary": existing_products(merged, DEFAULT_AUXILIARY_PRODUCTS, include_missing=include_missing),
        }
    else:
        products = {
            "radar": existing_products(merged, DEFAULT_RADAR_PRODUCTS, include_missing=include_missing),
            "auxiliary": existing_products(merged, DEFAULT_AUXILIARY_PRODUCTS, include_missing=include_missing),
        }

    plan: dict[str, Any] = {"products": products, "burst_geometry": []}
    if include_geom_reference:
        plan["burst_geometry"] = discover_rasters(run_path / "geom_reference")
    return plan


def discover_geocoded_products(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    files: list[Path] = []
    for xml_file in sorted(directory.glob("*.geo.xml")):
        raster_file = Path(str(xml_file)[: -len(".xml")])
        if raster_file.is_file():
            files.append(raster_file)
    return files


def existing_products(directory: Path, names: list[str], *, include_missing: bool) -> list[Path]:
    files: list[Path] = []
    missing: list[str] = []
    for name in names:
        path = directory / name
        if path.exists() and Path(str(path) + ".xml").exists():
            files.append(path)
        else:
            missing.append(name)
    if missing and include_missing:
        raise FileNotFoundError("Missing expected products:\n  " + "\n  ".join(missing))
    return files


def discover_rasters(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    rasters: list[Path] = []
    for xml_file in sorted(directory.rglob("*.xml")):
        name = xml_file.name
        if name.endswith(".vrt.xml") or name.endswith(".aux.xml"):
            continue
        raster_file = Path(str(xml_file)[:-4])
        if raster_file.exists() and raster_file.is_file():
            rasters.append(raster_file)
    return rasters


def write_root_metadata(h5: h5py.File, run_path: Path, *, product: str, compression: str | None) -> None:
    run_info = read_topsapp_run_metadata(run_path)
    h5.attrs["package_type"] = "ISCE2 topsApp.py"
    h5.attrs["package_product"] = product
    h5.attrs["created_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    h5.attrs["source_run_dir"] = str(run_path)
    h5.attrs["compression"] = compression or "none"
    h5.attrs["software"] = "insar_tools"
    for key, value in run_info.items():
        if value is None:
            continue
        h5.attrs[key] = value


def default_topsapp_package_name(run_path: str | Path, *, product: str) -> str:
    info = read_topsapp_run_metadata(run_path)
    satellite = str(info.get("satellite") or "S1").upper()
    reference_date = str(info.get("reference_date") or "unknown")
    secondary_date = str(info.get("secondary_date") or "unknown")
    track = info.get("track_number")
    track_label = f"track{track}" if track is not None else "trackunknown"
    direction = str(info.get("flight_direction") or "unknown").lower()
    return f"topsapp_{satellite}_{reference_date}_{secondary_date}_{track_label}_{direction}_{product}.h5"


def read_topsapp_run_metadata(run_path: str | Path) -> dict[str, Any]:
    run_path = find_topsapp_run_dir(Path(run_path).expanduser())
    info: dict[str, Any] = {}

    info.update(read_reference_pixel_spacing(run_path))

    safe_paths = read_safe_paths(run_path / "topsApp.xml")
    for role, safe_path in safe_paths.items():
        scene = parse_safe_summary(safe_path)
        info[f"{role}_safe"] = str(safe_path)
        info[f"{role}_safe_name"] = Path(safe_path).name
        for key, value in scene.items():
            info[f"{role}_{key}"] = value
    if info.get("reference_satellite") == info.get("secondary_satellite"):
        info["satellite"] = info.get("reference_satellite")

    for role in ("reference", "secondary"):
        scene_dir = run_path / role
        if scene_dir.exists():
            for key, value in read_swath_summary(scene_dir).items():
                info[f"{role}_{key}"] = value

    if info.get("reference_track_number") == info.get("secondary_track_number"):
        info["track_number"] = info.get("reference_track_number")
        info["relative_orbit"] = info.get("reference_track_number")
    if info.get("reference_pass_direction") == info.get("secondary_pass_direction"):
        info["flight_direction"] = info.get("reference_pass_direction")
    if info.get("reference_frame_number") == info.get("secondary_frame_number"):
        info["isce_frame_number"] = info.get("reference_frame_number")
    return info


def read_safe_paths(topsapp_xml: Path) -> dict[str, str]:
    if not topsapp_xml.exists():
        return {}
    root = ET.parse(topsapp_xml).getroot()
    paths: dict[str, str] = {}
    for role in ("reference", "secondary"):
        component = root.find(f".//component[@name='{role}']")
        if component is None:
            continue
        safe = component.find(".//property[@name='safe']")
        if safe is not None and safe.text and safe.text.strip():
            paths[role] = safe.text.strip()
    return paths


def parse_safe_summary(safe_path: str | Path) -> dict[str, Any]:
    name = Path(str(safe_path)).name
    name = remove_suffix(remove_suffix(name, ".SAFE"), ".zip")
    match = re.match(r"^(S1[ABCD])_.*_(\d{8})T\d{6}_\d{8}T\d{6}_(\d{6})_", name)
    if match is None:
        return {}
    satellite, date, absolute_orbit = match.groups()
    return {
        "satellite": satellite,
        "date": date,
        "absolute_orbit": int(absolute_orbit),
    }


def remove_suffix(value: str, suffix: str) -> str:
    if value.endswith(suffix):
        return value[: -len(suffix)]
    return value


def read_swath_summary(scene_dir: Path) -> dict[str, Any]:
    values = {
        "track_number": [],
        "pass_direction": [],
        "frame_number": [],
        "orbit_number": [],
    }
    for xml_path in sorted(scene_dir.glob("IW*.xml")):
        root = ET.parse(xml_path).getroot()
        for key, property_name in (
            ("track_number", "tracknumber"),
            ("pass_direction", "passdirection"),
            ("frame_number", "framenumber"),
            ("orbit_number", "orbitnumber"),
        ):
            values[key].extend(read_property_values(root, property_name))

    summary: dict[str, Any] = {}
    for key, items in values.items():
        unique = unique_values(items)
        if len(unique) == 1:
            summary[key] = coerce_scalar(unique[0])
        elif unique:
            summary[f"{key}s"] = [coerce_scalar(value) for value in unique]
    return summary


def read_reference_pixel_spacing(run_path: Path) -> dict[str, Any]:
    return read_scene_pixel_spacing(run_path / "reference", prefix="reference")


def read_scene_pixel_spacing(scene_dir: Path, *, prefix: str) -> dict[str, Any]:
    xml_paths = sorted(scene_dir.glob("IW*.xml"))
    if not xml_paths:
        return {}

    range_pixel_sizes: list[float] = []
    azimuth_time_intervals: list[float] = []
    satellite_speed_values: list[float] = []
    ground_track_speed_values: list[float] = []
    source_files: list[str] = []
    for xml_path in xml_paths:
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue
        source_files.append(xml_path.name)
        range_pixel_sizes.extend(read_float_property_values(root, "rangepixelsize"))
        azimuth_time_intervals.extend(read_float_property_values(root, "azimuthtimeinterval"))
        satellite_speed_values.extend(read_velocity_magnitudes(root))
        ground_track_speed_values.extend(read_ground_track_speeds(root))

    summary: dict[str, Any] = {}
    range_pixel_size = first_or_mean(range_pixel_sizes)
    azimuth_time_interval = first_or_mean(azimuth_time_intervals)
    average_satellite_speed = mean_or_none(satellite_speed_values)
    average_ground_track_speed = mean_or_none(ground_track_speed_values)
    if range_pixel_size is not None:
        summary[f"{prefix}_range_pixel_size_m"] = range_pixel_size
        summary["range_pixel_size_m"] = range_pixel_size
    if azimuth_time_interval is not None:
        summary[f"{prefix}_azimuth_time_interval_s"] = azimuth_time_interval
        summary["azimuth_time_interval_s"] = azimuth_time_interval
    if average_satellite_speed is not None:
        summary[f"{prefix}_average_orbit_speed_m_per_s"] = average_satellite_speed
        summary["average_orbit_speed_m_per_s"] = average_satellite_speed
    if average_ground_track_speed is not None:
        summary[f"{prefix}_average_ground_track_speed_m_per_s"] = average_ground_track_speed
        summary["average_ground_track_speed_m_per_s"] = average_ground_track_speed
    azimuth_speed = average_ground_track_speed if average_ground_track_speed is not None else average_satellite_speed
    if azimuth_time_interval is not None and azimuth_speed is not None:
        azimuth_pixel_size = azimuth_time_interval * azimuth_speed
        summary[f"{prefix}_azimuth_pixel_size_m"] = azimuth_pixel_size
        summary["azimuth_pixel_size_m"] = azimuth_pixel_size
        summary["azimuth_pixel_size_speed_source"] = (
            "ground_track" if average_ground_track_speed is not None else "satellite_orbit"
        )
    if source_files:
        summary[f"{prefix}_pixel_spacing_source_files"] = json.dumps(source_files)
    return summary


def read_float_property_values(root: ET.Element, name: str) -> list[float]:
    values: list[float] = []
    for value in read_property_values(root, name):
        coerced = coerce_scalar(value)
        if isinstance(coerced, (int, float)):
            values.append(float(coerced))
    return values


def read_velocity_magnitudes(root: ET.Element) -> list[float]:
    magnitudes: list[float] = []
    for value in read_property_values(root, "velocity"):
        vector = parse_xyz_vector(value)
        if vector is None:
            continue
        magnitudes.append(float(np.linalg.norm(vector)))
    return magnitudes


def read_ground_track_speeds(root: ET.Element) -> list[float]:
    positions = [vector for value in read_property_values(root, "position") if (vector := parse_xyz_vector(value)) is not None]
    velocities = [vector for value in read_property_values(root, "velocity") if (vector := parse_xyz_vector(value)) is not None]
    speeds: list[float] = []
    for position, velocity in zip(positions, velocities):
        speed = estimate_ground_track_speed(position, velocity)
        if speed is not None:
            speeds.append(speed)
    return speeds


def parse_xyz_vector(value: str) -> np.ndarray | None:
    try:
        vector = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return None
    if not isinstance(vector, (list, tuple)) or len(vector) != 3:
        return None
    try:
        return np.asarray([float(component) for component in vector], dtype=np.float64)
    except (TypeError, ValueError):
        return None


def estimate_ground_track_speed(
    position_xyz: np.ndarray,
    velocity_xyz: np.ndarray,
    *,
    earth_radius_m: float = EARTH_RADIUS_M,
) -> float | None:
    radius = float(np.linalg.norm(position_xyz))
    if not np.isfinite(radius) or radius <= 0.0:
        return None
    radial_unit = position_xyz / radius
    radial_velocity = float(np.dot(velocity_xyz, radial_unit)) * radial_unit
    tangent_velocity = velocity_xyz - radial_velocity
    tangent_speed = float(np.linalg.norm(tangent_velocity))
    if not np.isfinite(tangent_speed):
        return None
    return tangent_speed * float(earth_radius_m) / radius


def first_or_mean(values: list[float]) -> float | None:
    if not values:
        return None
    unique = []
    for value in values:
        if not any(np.isclose(value, existing, rtol=0.0, atol=1e-9) for existing in unique):
            unique.append(value)
    if len(unique) == 1:
        return float(unique[0])
    return float(np.mean(values))


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def read_property_values(root: ET.Element, name: str) -> list[str]:
    return [
        value.text.strip()
        for value in root.findall(f".//property[@name='{name}']/value")
        if value.text and value.text.strip()
    ]


def unique_values(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def coerce_scalar(value: str) -> int | float | str:
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def write_text_metadata(h5: h5py.File, run_path: Path) -> None:
    group = h5.require_group("metadata/text")
    seen: set[Path] = set()
    for pattern in TEXT_METADATA_PATTERNS:
        for path in sorted(run_path.glob(pattern)):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            source_path = path.relative_to(run_path)
            dataset_name = safe_hdf5_name("__".join(source_path.parts))
            text = path.read_text(encoding="utf-8", errors="replace")
            group.create_dataset(dataset_name, data=np.bytes_(text))
            group[dataset_name].attrs["source_path"] = str(source_path)


def write_raster_to_hdf5(
    h5: h5py.File,
    group: h5py.Group,
    raster_file: Path,
    *,
    run_path: Path,
    compression: str | None,
    compression_level: int | None,
    shuffle: bool,
    chunk_rows: int,
    progress: ProgressBar | None = None,
) -> h5py.Dataset:
    meta = read_isce_raster_metadata(raster_file)
    dataset_name = dataset_name_for_raster(raster_file, run_path)
    parent_name, leaf_name = split_dataset_path(dataset_name)
    parent = group.require_group(parent_name) if parent_name else group
    if leaf_name in parent:
        del parent[leaf_name]

    shape = dataset_shape(meta)
    chunks = dataset_chunks(meta, chunk_rows=chunk_rows)
    kwargs: dict[str, Any] = {"chunks": chunks}
    if compression is not None:
        kwargs["compression"] = compression
        if compression == "gzip" and compression_level is not None:
            kwargs["compression_opts"] = compression_level
        kwargs["shuffle"] = shuffle

    dataset = parent.create_dataset(leaf_name, shape=shape, dtype=meta["dtype"], **kwargs)
    for key, value in meta.items():
        if key == "dtype":
            dataset.attrs[key] = str(value)
        else:
            dataset.attrs[key] = value
    dataset.attrs["source_path"] = str(raster_file.relative_to(run_path))
    dataset.attrs["layout"] = "bands_length_width" if meta["number_bands"] > 1 else "length_width"
    dataset.attrs["sidecar_xml"] = read_sidecar_text(raster_file, ".xml")
    dataset.attrs["sidecar_vrt"] = read_sidecar_text(raster_file, ".vrt")
    try:
        extent = read_geo_extent(raster_file)
    except Exception:
        extent = None
    if extent is not None:
        for key, value in extent.items():
            dataset.attrs[key] = value

    copy_raster_streaming(raster_file, dataset, meta, chunk_rows=chunk_rows, progress=progress)
    return dataset


def write_meter_offset_dataset(
    h5: h5py.File,
    group: h5py.Group,
    source_dataset: h5py.Dataset,
    raster_file: Path,
    *,
    run_path: Path,
    compression: str | None,
    compression_level: int | None,
    shuffle: bool,
    chunk_rows: int,
    progress: ProgressBar | None = None,
) -> h5py.Dataset | None:
    if raster_file.name not in {"dense_offsets.bil", "dense_offsets.bil.geo", "filt_dense_offsets.bil", "filt_dense_offsets.bil.geo"}:
        return None
    if len(source_dataset.shape) != 3 or source_dataset.shape[0] < 2:
        return None
    azimuth_pixel_size = h5.attrs.get("azimuth_pixel_size_m")
    range_pixel_size = h5.attrs.get("range_pixel_size_m")
    if azimuth_pixel_size is None or range_pixel_size is None:
        return None

    target_name = offset_meter_dataset_name(raster_file, run_path)
    parent_name, leaf_name = split_dataset_path(target_name)
    parent = group.require_group(parent_name) if parent_name else group
    if leaf_name in parent:
        del parent[leaf_name]

    kwargs: dict[str, Any] = {"chunks": source_dataset.chunks}
    if compression is not None:
        kwargs["compression"] = compression
        if compression == "gzip" and compression_level is not None:
            kwargs["compression_opts"] = compression_level
        kwargs["shuffle"] = shuffle

    target = parent.create_dataset(leaf_name, shape=source_dataset.shape, dtype=np.float32, **kwargs)
    for key, value in source_dataset.attrs.items():
        target.attrs[key] = value
    target.attrs["source_path"] = source_dataset.attrs.get("source_path", str(raster_file.relative_to(run_path)))
    target.attrs["source_dataset"] = source_dataset.name
    target.attrs["derived_from"] = source_dataset.name
    target.attrs["units"] = "m"
    target.attrs["band_0"] = "azimuth offset, meters"
    target.attrs["band_1"] = "range offset, meters"
    target.attrs["azimuth_pixel_size_m"] = float(azimuth_pixel_size)
    target.attrs["range_pixel_size_m"] = float(range_pixel_size)

    length = source_dataset.shape[1]
    width = source_dataset.shape[2]
    for row0 in range(0, length, chunk_rows):
        row1 = min(length, row0 + chunk_rows)
        chunk = source_dataset[:, row0:row1, :].astype(np.float32, copy=True)
        chunk[0, :, :] *= float(azimuth_pixel_size)
        chunk[1, :, :] *= float(range_pixel_size)
        target[:, row0:row1, :] = chunk
        update_progress(progress, row1 - row0, width, 2, np.dtype(np.float32))
    return target


def offset_meter_dataset_name(raster_file: Path, run_path: Path) -> str:
    rel_name = dataset_name_for_raster(raster_file, run_path)
    if rel_name.endswith(".bil.geo"):
        return rel_name[: -len(".bil.geo")] + "_m.bil.geo"
    if rel_name.endswith(".bil"):
        return rel_name[: -len(".bil")] + "_m.bil"
    return rel_name + "_m"


def dataset_shape(meta: dict[str, Any]) -> tuple[int, ...]:
    if meta["number_bands"] == 1:
        return (meta["length"], meta["width"])
    return (meta["number_bands"], meta["length"], meta["width"])


def dataset_chunks(meta: dict[str, Any], *, chunk_rows: int) -> tuple[int, ...]:
    rows = min(chunk_rows, meta["length"])
    if meta["number_bands"] == 1:
        return (rows, meta["width"])
    return (1, rows, meta["width"])


def copy_raster_streaming(
    raster_file: Path,
    dataset: h5py.Dataset,
    meta: dict[str, Any],
    *,
    chunk_rows: int,
    progress: ProgressBar | None = None,
) -> None:
    data = np.memmap(raster_file, dtype=meta["dtype"], mode="r")
    expected = meta["width"] * meta["length"] * meta["number_bands"]
    if data.size != expected:
        raise ValueError(
            f"Raster size mismatch for {raster_file}: found {data.size}, expected {expected} "
            f"({meta['length']} x {meta['width']} x {meta['number_bands']})"
        )

    length = meta["length"]
    width = meta["width"]
    bands = meta["number_bands"]
    scheme = meta["scheme"].upper()
    if bands == 1:
        raw = data.reshape(length, width)
        for row0 in range(0, length, chunk_rows):
            row1 = min(length, row0 + chunk_rows)
            dataset[row0:row1, :] = raw[row0:row1, :]
            update_progress(progress, row1 - row0, width, bands, meta["dtype"])
        return

    if scheme == "BIP":
        raw = data.reshape(length, width, bands)
        for row0 in range(0, length, chunk_rows):
            row1 = min(length, row0 + chunk_rows)
            dataset[:, row0:row1, :] = raw[row0:row1, :, :].transpose(2, 0, 1)
            update_progress(progress, row1 - row0, width, bands, meta["dtype"])
    elif scheme == "BIL":
        raw = data.reshape(length, bands, width)
        for row0 in range(0, length, chunk_rows):
            row1 = min(length, row0 + chunk_rows)
            dataset[:, row0:row1, :] = raw[row0:row1, :, :].transpose(1, 0, 2)
            update_progress(progress, row1 - row0, width, bands, meta["dtype"])
    elif scheme == "BSQ":
        raw = data.reshape(bands, length, width)
        for band in range(bands):
            for row0 in range(0, length, chunk_rows):
                row1 = min(length, row0 + chunk_rows)
                dataset[band, row0:row1, :] = raw[band, row0:row1, :]
                update_progress(progress, row1 - row0, width, 1, meta["dtype"])
    else:
        raise ValueError(f"Unsupported raster scheme={scheme!r} for {raster_file}")


class ProgressBar:
    """Small stderr progress bar for long HDF5 packaging runs."""

    def __init__(self, total_bytes: int, *, enabled: bool, width: int = 32) -> None:
        self.total_bytes = max(1, int(total_bytes))
        self.done_bytes = 0
        self.enabled = enabled
        self.width = width
        self.label = ""
        self._last_line_length = 0

    def set_label(self, label: str) -> None:
        self.label = label
        self.render()

    def update(self, byte_count: int) -> None:
        self.done_bytes += int(byte_count)
        self.render()

    def done(self) -> None:
        if not self.enabled:
            return
        if self.done_bytes < self.total_bytes:
            self.done_bytes = self.total_bytes
            self.render()
        print(file=sys.stderr, flush=True)

    def render(self) -> None:
        if not self.enabled:
            return
        fraction = min(1.0, self.done_bytes / self.total_bytes)
        filled = int(round(self.width * fraction))
        bar = "#" * filled + "-" * (self.width - filled)
        message = (
            f"\r[{bar}] {fraction * 100:5.1f}% "
            f"{format_bytes(self.done_bytes)}/{format_bytes(self.total_bytes)} {self.label}"
        )
        line = message[:180]
        padding = " " * max(0, self._last_line_length - len(line))
        self._last_line_length = len(line)
        print(line + padding, end="", file=sys.stderr, flush=True)


def update_progress(
    progress: ProgressBar | None,
    rows: int,
    width: int,
    bands: int,
    dtype: np.dtype,
) -> None:
    if progress is None:
        return
    progress.update(rows * width * bands * np.dtype(dtype).itemsize)


def package_plan_size(plan: dict[str, Any]) -> int:
    total = 0
    for files in plan["products"].values():
        for path in files:
            total += path.stat().st_size
            if path.name in {"dense_offsets.bil", "dense_offsets.bil.geo", "filt_dense_offsets.bil", "filt_dense_offsets.bil.geo"}:
                total += path.stat().st_size
    total += sum(path.stat().st_size for path in plan.get("burst_geometry", []))
    return total


def dataset_name_for_raster(raster_file: Path, run_path: Path) -> str:
    rel = raster_file.relative_to(run_path)
    if rel.parts[0] == "merged":
        return safe_hdf5_name(rel.name)
    return "/".join(safe_hdf5_name(part) for part in rel.parts)


def split_dataset_path(name: str) -> tuple[str, str]:
    if "/" not in name:
        return "", name
    parent, _, leaf = name.rpartition("/")
    return parent, leaf


def safe_hdf5_name(name: str) -> str:
    return name.replace("/", "_")


def read_sidecar_text(raster_file: Path, suffix: str) -> str:
    path = Path(str(raster_file) + suffix)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def plan_summary(run_path: Path, output_path: Path, plan: dict[str, Any], *, product: str) -> dict[str, Any]:
    product_counts = {name: len(files) for name, files in plan["products"].items()}
    product_sizes = {name: sum(path.stat().st_size for path in files) for name, files in plan["products"].items()}
    burst_geometry = plan.get("burst_geometry", [])
    return {
        "run_dir": str(run_path),
        "output": str(output_path),
        "product": product,
        "product_counts": product_counts,
        "product_sizes_bytes": product_sizes,
        "burst_geometry_count": len(burst_geometry),
        "burst_geometry_size_bytes": sum(path.stat().st_size for path in burst_geometry),
        "estimated_free_space_bytes": shutil.disk_usage(output_path.parent if output_path.parent.exists() else Path.cwd()).free,
    }


def print_summary(summary: dict[str, Any]) -> None:
    print(f"Run directory: {summary['run_dir']}")
    print(f"Output HDF5: {summary['output']}")
    print(f"Package product: {summary['product']}")
    for name, count in summary["product_counts"].items():
        size = summary["product_sizes_bytes"].get(name, 0)
        print(f"  {name}: {count} raster(s), {format_bytes(size)} raw")
    if summary["burst_geometry_count"]:
        print(
            f"  burst_geometry: {summary['burst_geometry_count']} raster(s), "
            f"{format_bytes(summary['burst_geometry_size_bytes'])} raw"
        )
    if "output_size_bytes" in summary:
        print(f"Wrote: {format_bytes(summary['output_size_bytes'])}")
    print(f"Free space near output: {format_bytes(summary['estimated_free_space_bytes'])}")


def format_bytes(value: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="topsApp.py run directory, or parent containing a nested run.")
    parser.add_argument("output_h5", nargs="?", help="Output HDF5 file. Default: metadata-derived filename.")
    parser.add_argument(
        "--product",
        choices=("geocoded", "radar"),
        default="geocoded",
        help="Package type. geocoded stores geocoded products; radar stores radar-coordinate merged products.",
    )
    parser.add_argument(
        "--compression",
        choices=("gzip", "lzf", "none"),
        default="gzip",
        help="HDF5 compression. Default: gzip",
    )
    parser.add_argument("--compression-level", type=int, default=4, help="gzip compression level. Default: 4")
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false", help="Disable HDF5 shuffle filter.")
    parser.add_argument("--chunk-rows", type=int, default=256, help="Rows per HDF5 chunk. Default: 256")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output file if it exists.")
    parser.add_argument(
        "--require-all",
        dest="include_missing",
        action="store_true",
        help="Fail if an expected product is missing.",
    )
    parser.add_argument(
        "--include-geom-reference",
        action="store_true",
        help="Include burst-level geom_reference rasters. This can add tens of GB before compression.",
    )
    parser.add_argument("--no-progress", dest="show_progress", action="store_false", help="Disable the progress bar.")
    parser.add_argument("--dry-run", action="store_true", help="Print package plan without writing HDF5.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    summary = package_topsapp_run(
        args.run_dir,
        args.output_h5,
        product=args.product,
        compression=args.compression,
        compression_level=args.compression_level,
        shuffle=args.shuffle,
        chunk_rows=args.chunk_rows,
        overwrite=args.overwrite,
        include_missing=args.include_missing,
        include_geom_reference=args.include_geom_reference,
        dry_run=args.dry_run,
        show_progress=args.show_progress,
    )
    print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
