#!/usr/bin/env python3
"""Create a publication-style phase map from geocoded ISCE outputs."""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from insar_tools.isce_geo import (  # noqa: E402
    escape_xml,
    is_hdf5_file,
    prepare_values,
    read_cpt_colormap,
    read_geo_extent,
    read_hdf5_product,
    read_isce_raster,
    read_isce_raster_metadata,
)
from insar_tools.wbd import apply_wbd_land_mask, prepare_isce2_wbd


DEFAULT_CPT = "cmy"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "isce-map-mpl"))

    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    phase_file = Path(args.phase).expanduser().resolve()
    output_file = Path(args.output).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    bbox = parse_bbox(args.bbox) if args.bbox else None
    phase, extent = read_phase_image(
        phase_file,
        value_mode=args.value_mode,
        max_pixels=args.max_pixels,
        bbox=bbox,
        h5_product=args.h5_product,
        h5_dataset=args.h5_dataset,
        h5_group=args.h5_group,
    )
    bbox = parse_bbox(args.bbox) if args.bbox else [
        extent["south"],
        extent["north"],
        extent["west"],
        extent["east"],
    ]

    wbd_file = resolve_wbd_for_mask(args, bbox) if args.mask_ocean else None
    if wbd_file is not None:
        phase = apply_wbd_land_mask(phase, extent, wbd_file)
    elif args.mask_ocean:
        if not args.gshhg_root:
            raise SystemExit("ERROR: --mask-ocean requires --wbd, --download-wbd, or --gshhg-root")
        land_segments = read_gshhg_land_segments(
            Path(args.gshhg_root).expanduser(),
            resolution=mask_resolution(args.mask_gshhg_resolution, args.gshhg_resolution),
            bbox=bbox,
        )
        phase = np.where(land_mask_from_segments(phase.shape, extent, land_segments), phase, np.nan)

    cmap, cpt_limits = read_cpt_colormap(args.cpt)
    vmin = args.vmin if args.vmin is not None else cpt_limits[0]
    vmax = args.vmax if args.vmax is not None else cpt_limits[1]

    fig, ax = plt.subplots(figsize=parse_figsize(args.figsize), dpi=args.dpi)
    ax.set_facecolor(args.ocean_color)
    im = ax.imshow(
        phase,
        extent=[extent["west"], extent["east"], extent["south"], extent["north"]],
        origin="upper",
        cmap=cmap,
        norm=Normalize(vmin=vmin, vmax=vmax),
        interpolation=args.interpolation,
        zorder=10,
    )

    coast_segments = []
    if args.coastline:
        if not args.gshhg_root:
            raise SystemExit("ERROR: --coastline requires --gshhg-root")
        coast_segments = read_gshhg_land_segments(
            Path(args.gshhg_root).expanduser(),
            resolution=args.coastline_gshhg_resolution or args.gshhg_resolution,
            bbox=bbox,
        )
        plot_segments(ax, coast_segments, color=args.coast_color, linewidth=args.coast_width, zorder=30, bbox=bbox)

    fault_segments = []
    if args.faults:
        fault_file = Path(args.faults).expanduser()
        if not fault_file.exists():
            raise SystemExit(f"ERROR: Fault file does not exist: {fault_file}")
        fault_segments = read_gmt_segments(fault_file, bbox=bbox)
        plot_segments(ax, fault_segments, color=args.fault_color, linewidth=args.fault_width, zorder=40, bbox=bbox)

    symbols = [parse_symbol(value) for value in args.symbol]
    if symbols:
        plot_symbols(
            ax,
            symbols,
            marker=args.symbol_marker,
            size=args.symbol_size,
            color=args.symbol_color,
            edge_color=args.symbol_edge_color,
            edge_width=args.symbol_edge_width,
            label_size=args.symbol_label_size,
            label_dx=args.symbol_label_dx,
            label_dy=args.symbol_label_dy,
            zorder=70,
        )

    ax.set_xlim(extent["west"], extent["east"])
    ax.set_ylim(extent["south"], extent["north"])
    set_map_aspect(ax, extent, mode=args.aspect)
    if args.show_axis_labels:
        ax.set_xlabel("Longitude", fontsize=args.axis_label_size, labelpad=args.x_label_pad)
        ax.set_ylabel("Latitude", fontsize=args.axis_label_size, labelpad=args.y_label_pad)
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")
    ax.tick_params(top=True, right=True, direction="out", labelsize=args.tick_label_size)
    ax.set_title(args.title or phase_file.name, fontsize=args.title_size, pad=args.title_pad)

    add_scale_bar(
        ax,
        args.scale_km,
        location=args.scale_location,
        linewidth=args.scale_linewidth,
        fontsize=args.scale_font_size,
        segments=args.scale_segments,
        height_fraction=args.scale_height_fraction,
        unit_label=args.scale_unit_label,
    )

    if args.los:
        incidence, los_heading = read_los_summary(args.los, target_shape=phase.shape, h5_group=args.h5_group)
    elif is_hdf5_file(phase_file):
        try:
            incidence, los_heading = read_los_summary(phase_file, target_shape=phase.shape, h5_group=args.h5_group)
        except Exception:
            incidence, los_heading = None, None
    else:
        incidence, los_heading = None, None
    if args.incidence_angle is not None:
        incidence = args.incidence_angle
    heading = heading_from_orbit_direction(args.orbit_direction)
    if args.satellite_heading is not None:
        heading = args.satellite_heading
    add_direction_arrows(
        ax,
        heading=heading,
        incidence=incidence,
        satellite_label=args.satellite_label,
        look_label=args.look_label,
        orbit_label=args.orbit_label,
        look_direction=args.look_direction,
        location=args.arrow_location,
        arrow_font_size=args.arrow_font_size,
        orbit_font_size=args.orbit_font_size,
        arrow_label_dx=args.arrow_label_dx,
        arrow_label_dy=args.arrow_label_dy,
    )

    cbar = fig.colorbar(im, ax=ax, orientation="horizontal", pad=args.colorbar_pad, shrink=args.colorbar_shrink)
    cbar.set_ticks([vmin, 0.0, vmax])
    cbar.set_ticklabels([f"{vmin:.2f}", "0.00", f"{vmax:.2f}"])
    cbar.ax.tick_params(labelsize=args.colorbar_tick_size)
    if args.colorbar_label:
        cbar.ax.text(
            1.02,
            0.5,
            args.colorbar_label,
            transform=cbar.ax.transAxes,
            ha="left",
            va="center",
            fontsize=args.colorbar_label_size,
        )
    if args.cycle_label:
        cbar.ax.text(
            0.5,
            -1.8,
            args.cycle_label,
            transform=cbar.ax.transAxes,
            ha="center",
            va="top",
            fontsize=args.colorbar_label_size,
        )

    if args.credit:
        ax.text(
            0.02,
            0.02,
            args.credit,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=args.credit_size,
            color="black",
            zorder=95,
        )

    fig.savefig(output_file, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote figure: {output_file}")
    if args.kmz_output:
        kmz_file = write_kmz_overlay(
            phase,
            extent,
            Path(args.kmz_output).expanduser().resolve(),
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=args.kmz_alpha,
            coast_segments=coast_segments if args.kmz_include_vectors else [],
            fault_segments=fault_segments if args.kmz_include_vectors else [],
            coast_color=args.coast_color,
            coast_width=args.coast_width,
            fault_color=args.fault_color,
            fault_width=args.fault_width,
            name=args.kmz_name or (args.title or phase_file.name),
            keep_png=args.kmz_keep_png,
        )
        print(f"Wrote KMZ: {kmz_file}")
    if incidence is not None:
        print(f"Mean incidence angle: {incidence:.2f} deg")
    if los_heading is not None:
        print(f"Mean LOS heading-like band value: {los_heading:.2f} deg")
    if heading is not None:
        print(f"Satellite heading used for arrow: {heading:.2f} deg")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", help="Geocoded ISCE wrapped phase raster or topsApp HDF5 package.")
    parser.add_argument("-o", "--output", default="isce_phase_map.png", help="Output PNG/PDF path.")
    parser.add_argument("--kmz-output", default=None, help="Optional georeferenced KMZ overlay output.")
    parser.add_argument("--kmz-alpha", type=float, default=1.0, help="KMZ overlay opacity. Default: 1.0")
    parser.add_argument("--kmz-name", default=None, help="KMZ layer name. Default: title or input filename.")
    parser.add_argument("--kmz-keep-png", action="store_true", help="Keep the intermediate PNG used inside the KMZ.")
    parser.add_argument(
        "--kmz-include-vectors",
        action="store_true",
        default=True,
        help="Burn loaded coastline and fault traces into the KMZ overlay. Default: on when vectors are loaded",
    )
    parser.add_argument("--kmz-no-vectors", dest="kmz_include_vectors", action="store_false")
    parser.add_argument("--los", default=None, help="Optional los.rdr.geo file for incidence and heading annotation.")
    parser.add_argument("--bbox", default=None, help="Plot bbox in SNWE order: '[south,north,west,east]'.")
    parser.add_argument("--value-mode", choices=("auto", "real", "imag", "magnitude", "phase"), default="phase")
    parser.add_argument("--h5-product", default=None, help="Product alias to read from a topsApp HDF5 package. Default for .h5 inputs: wrapped_phase.")
    parser.add_argument("--h5-dataset", default=None, help="Exact HDF5 dataset path to read instead of a product alias.")
    parser.add_argument("--h5-group", default=None, help="HDF5 product group, usually geocoded or radar. Default: package product.")
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=2_000_000,
        help="Downsample raster for plotting. Use 0 to keep all pixels.",
    )
    parser.add_argument("--cpt", default=DEFAULT_CPT, help="GMT CPT path or built-in alias, e.g. cmy. Default: cmy")
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--gshhg-root", default=None, help="Optional gshhg-gmt root used only when coastline plotting or GSHHG masking is enabled.")
    parser.add_argument(
        "--gshhg-resolution",
        default="i",
        help="GSHHG resolution: c/crude, l/low, i/intermediate, h/high, or f/full. Default: i",
    )
    parser.add_argument(
        "--coastline-gshhg-resolution",
        default=None,
        help="GSHHG resolution for coastline drawing. Default: same as --gshhg-resolution",
    )
    parser.add_argument(
        "--mask-gshhg-resolution",
        default="auto",
        help="GSHHG resolution for polygon land/ocean mask if --mask-ocean is used with --gshhg-root. Default: auto",
    )
    parser.add_argument("--mask-ocean", dest="mask_ocean", action="store_true", default=False)
    parser.add_argument("--no-mask-ocean", dest="mask_ocean", action="store_false")
    parser.add_argument("--wbd", default=None, help="Existing ISCE/SRTMSWBD .wbd file for fast ocean masking.")
    parser.add_argument("--download-wbd", action="store_true", help="Download/mosaic NASA SRTMSWBD tiles for --mask-ocean. Requires Earthdata .netrc.")
    parser.add_argument("--wbd-dir", default=None, help="WBD output/cache directory. Default: <output directory>/wbd")
    parser.add_argument("--wbd-tile-dir", default=None, help="Directory containing cached *.SRTMSWBD.raw.zip tiles. Default: <wbd-dir>/tiles")
    parser.add_argument("--wbd-netrc", default=None, help="Optional Earthdata .netrc path for --download-wbd.")
    parser.add_argument("--wbd-overwrite", action="store_true", help="Overwrite prepared/downloaded WBD files.")
    parser.add_argument("--wbd-fail-missing-tiles", action="store_true", help="Fail if NASA CMR/download does not provide every required WBD tile.")
    parser.add_argument("--coastline", dest="coastline", action="store_true", default=False)
    parser.add_argument("--no-coastline", dest="coastline", action="store_false")
    parser.add_argument("--faults", default=None, help="Optional GMT multi-segment fault file. Omit or pass empty string to skip.")
    parser.add_argument("--fault-color", default="0.25")
    parser.add_argument("--fault-width", type=float, default=0.8)
    parser.add_argument("--coast-color", default="white")
    parser.add_argument("--coast-width", type=float, default=0.5)
    parser.add_argument("--ocean-color", default="#c9edf5")
    parser.add_argument(
        "--symbol",
        action="append",
        default=[],
        help="Plot a map symbol as lon,lat or lon,lat,label. May be repeated.",
    )
    parser.add_argument("--symbol-marker", default="*", help="Matplotlib marker for --symbol. Default: *")
    parser.add_argument("--symbol-size", type=float, default=80.0, help="Symbol marker size. Default: 80")
    parser.add_argument("--symbol-color", default="yellow", help="Symbol fill color. Default: yellow")
    parser.add_argument("--symbol-edge-color", default="black", help="Symbol edge color. Default: black")
    parser.add_argument("--symbol-edge-width", type=float, default=0.8, help="Symbol edge width. Default: 0.8")
    parser.add_argument("--symbol-label-size", type=float, default=8.0, help="Symbol label font size. Default: 8")
    parser.add_argument("--symbol-label-dx", type=float, default=0.01, help="Symbol label longitude offset. Default: 0.01")
    parser.add_argument("--symbol-label-dy", type=float, default=0.01, help="Symbol label latitude offset. Default: 0.01")
    parser.add_argument("--title", default=None)
    parser.add_argument("--title-size", type=float, default=14)
    parser.add_argument("--title-pad", type=float, default=8)
    parser.add_argument("--show-axis-labels", action="store_true", default=False)
    parser.add_argument("--axis-label-size", type=float, default=12)
    parser.add_argument("--x-label-pad", type=float, default=8)
    parser.add_argument("--y-label-pad", type=float, default=8)
    parser.add_argument("--tick-label-size", type=float, default=10)
    parser.add_argument("--figsize", default="7,7", help="Figure size in inches: WIDTH,HEIGHT")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--interpolation", default="nearest")
    parser.add_argument(
        "--aspect",
        choices=("geographic", "equal", "auto"),
        default="geographic",
        help="Map aspect handling. geographic corrects lon/lat scale by latitude. Default: geographic",
    )
    parser.add_argument("--scale-km", type=float, default=10.0)
    parser.add_argument("--scale-location", default="lower right")
    parser.add_argument("--scale-font-size", type=float, default=9)
    parser.add_argument("--scale-linewidth", type=float, default=4)
    parser.add_argument("--scale-segments", type=int, default=2)
    parser.add_argument("--scale-height-fraction", type=float, default=0.012)
    parser.add_argument("--scale-unit-label", default="km")
    parser.add_argument("--colorbar-label", default="rad")
    parser.add_argument("--colorbar-label-size", type=float, default=10)
    parser.add_argument("--colorbar-tick-size", type=float, default=9)
    parser.add_argument("--colorbar-shrink", type=float, default=0.55)
    parser.add_argument("--colorbar-pad", type=float, default=0.10)
    parser.add_argument("--cycle-label", default="Phase (+/-3.14 rad = 2.8 cm LOS displacement)")
    parser.add_argument("--credit", default=None)
    parser.add_argument("--credit-size", type=float, default=9)
    parser.add_argument("--satellite-label", default="Satellite dir.")
    parser.add_argument("--look-label", default="")
    parser.add_argument("--orbit-label", default=None)
    parser.add_argument("--orbit-font-size", type=float, default=9)
    parser.add_argument("--arrow-font-size", type=float, default=9)
    parser.add_argument("--arrow-location", default="upper left")
    parser.add_argument("--arrow-label-dx", type=float, default=-0.055, help="Satellite-direction label x offset in axes coordinates.")
    parser.add_argument("--arrow-label-dy", type=float, default=0.085, help="Satellite-direction label y offset in axes coordinates.")
    parser.add_argument(
        "--orbit-direction",
        choices=("ascending", "descending"),
        default=None,
        help="Use standard SAR satellite heading for arrows. Descending is southward; ascending is northward.",
    )
    parser.add_argument(
        "--look-direction",
        choices=("right", "left"),
        default="right",
        help="Look direction relative to satellite motion. Default: right",
    )
    parser.add_argument("--incidence-angle", type=float, default=None, help="Override incidence angle in degrees.")
    parser.add_argument("--satellite-heading", type=float, default=None, help="Override satellite heading in degrees clockwise from north.")
    return parser.parse_args(argv)


def resolve_wbd_for_mask(args: argparse.Namespace, bbox: list[float]) -> Path | None:
    if args.wbd:
        wbd_file = Path(args.wbd).expanduser().resolve()
        if not wbd_file.exists():
            raise SystemExit(f"ERROR: WBD file does not exist: {wbd_file}")
        return wbd_file
    if not args.download_wbd:
        return None
    output_dir = Path(args.wbd_dir).expanduser().resolve() if args.wbd_dir else Path(args.output).expanduser().resolve().parent / "wbd"
    tile_dir = Path(args.wbd_tile_dir).expanduser().resolve() if args.wbd_tile_dir else None
    return prepare_isce2_wbd(
        bbox=bbox,
        output_dir=output_dir,
        tile_dir=tile_dir,
        download_missing=True,
        netrc_file=args.wbd_netrc,
        overwrite=args.wbd_overwrite,
        fail_missing_tiles=args.wbd_fail_missing_tiles,
    )


def read_phase_image(
    phase_file: Path,
    *,
    value_mode: str,
    max_pixels: int,
    bbox: list[float] | None = None,
    h5_product: str | None = None,
    h5_dataset: str | None = None,
    h5_group: str | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    if is_hdf5_file(phase_file):
        data, extent, _ = read_hdf5_product(
            phase_file,
            product=h5_product,
            dataset_path=h5_dataset,
            group=h5_group,
            value_mode=value_mode,
            max_pixels=max_pixels,
        )
        values = np.asarray(data, dtype=np.float32)
        values[~np.isfinite(values)] = np.nan
        if bbox:
            values, extent = crop_array_to_bbox(values, extent, bbox)
        return values, extent

    meta = read_isce_raster_metadata(phase_file)
    full_extent = read_geo_extent(phase_file)
    window = pixel_window_for_bbox(meta, full_extent, bbox) if bbox else None
    if window:
        row_start, row_stop, col_start, col_stop, extent = window
        pixel_count = (row_stop - row_start) * (col_stop - col_start)
    else:
        row_start, row_stop = 0, meta["length"]
        col_start, col_stop = 0, meta["width"]
        extent = full_extent
        pixel_count = meta["width"] * meta["length"]
    stride = 1 if max_pixels <= 0 else max(1, int(math.ceil(math.sqrt(pixel_count / max_pixels))))
    data = read_isce_raster_window_decimated(
        phase_file,
        meta,
        row_start=row_start,
        row_stop=row_stop,
        col_start=col_start,
        col_stop=col_stop,
        stride=stride,
    )
    values, _ = prepare_values(data, value_mode=value_mode)
    values = values.astype(np.float32, copy=False)
    values[~np.isfinite(values)] = np.nan
    return values, extent


def pixel_window_for_bbox(
    meta: dict,
    extent: dict[str, float],
    bbox: list[float],
) -> tuple[int, int, int, int, dict[str, float]]:
    south, north, west, east = bbox
    width = meta["width"]
    length = meta["length"]
    dx = (extent["east"] - extent["west"]) / width
    dy = (extent["north"] - extent["south"]) / length
    col_start = max(0, int(math.floor((west - extent["west"]) / dx)))
    col_stop = min(width, int(math.ceil((east - extent["west"]) / dx)))
    row_start = max(0, int(math.floor((extent["north"] - north) / dy)))
    row_stop = min(length, int(math.ceil((extent["north"] - south) / dy)))
    if row_start >= row_stop or col_start >= col_stop:
        raise ValueError("Requested bbox does not overlap raster extent")
    cropped_extent = {
        "west": extent["west"] + col_start * dx,
        "east": extent["west"] + col_stop * dx,
        "north": extent["north"] - row_start * dy,
        "south": extent["north"] - row_stop * dy,
    }
    return row_start, row_stop, col_start, col_stop, cropped_extent


def read_isce_raster_window_decimated(
    path: Path,
    meta: dict,
    *,
    row_start: int,
    row_stop: int,
    col_start: int,
    col_stop: int,
    stride: int,
) -> np.ndarray:
    if row_start == 0 and row_stop == meta["length"] and col_start == 0 and col_stop == meta["width"]:
        return read_isce_raster_decimated(path, meta, stride=stride)

    width = meta["width"]
    length = meta["length"]
    bands = meta["number_bands"]
    dtype = meta["dtype"]
    scheme = meta["scheme"].upper()
    mm = np.memmap(path, dtype=dtype, mode="r")
    rows = slice(row_start, row_stop, stride)
    cols = slice(col_start, col_stop, stride)
    if bands == 1:
        return np.asarray(mm.reshape(length, width)[rows, cols])
    if scheme == "BIL":
        return np.asarray(mm.reshape(length, bands, width)[rows, 0, cols])
    if scheme == "BIP":
        return np.asarray(mm.reshape(length, width, bands)[rows, cols, 0])
    if scheme == "BSQ":
        return np.asarray(mm.reshape(bands, length, width)[0, rows, cols])
    raise ValueError(f"Unsupported raster scheme={scheme!r}")


def read_isce_raster_decimated(path: Path, meta: dict, *, stride: int) -> np.ndarray:
    if stride == 1:
        data = read_isce_raster(path, metadata=meta)
        return data[0] if getattr(data, "ndim", 0) == 3 else data

    width = meta["width"]
    length = meta["length"]
    bands = meta["number_bands"]
    dtype = meta["dtype"]
    scheme = meta["scheme"].upper()
    mm = np.memmap(path, dtype=dtype, mode="r")
    if bands == 1:
        return np.asarray(mm.reshape(length, width)[::stride, ::stride])
    if scheme == "BIL":
        return np.asarray(mm.reshape(length, bands, width)[::stride, 0, ::stride])
    if scheme == "BIP":
        return np.asarray(mm.reshape(length, width, bands)[::stride, ::stride, 0])
    if scheme == "BSQ":
        return np.asarray(mm.reshape(bands, length, width)[0, ::stride, ::stride])
    raise ValueError(f"Unsupported raster scheme={scheme!r}")


def crop_array_to_bbox(data: np.ndarray, extent: dict[str, float], bbox: list[float]) -> tuple[np.ndarray, dict[str, float]]:
    south, north, west, east = bbox
    rows, cols = data.shape
    x = np.linspace(extent["west"], extent["east"], cols)
    y = np.linspace(extent["north"], extent["south"], rows)
    col_mask = (x >= west) & (x <= east)
    row_mask = (y >= south) & (y <= north)
    if not col_mask.any() or not row_mask.any():
        raise ValueError("Requested bbox does not overlap raster extent")
    cropped = data[np.ix_(row_mask, col_mask)]
    cropped_extent = {
        "west": float(x[col_mask][0]),
        "east": float(x[col_mask][-1]),
        "north": float(y[row_mask][0]),
        "south": float(y[row_mask][-1]),
    }
    return cropped, cropped_extent


def parse_bbox(value: str) -> list[float]:
    parts = [float(part.strip()) for part in value.strip().strip("[]").split(",") if part.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("bbox must be '[south,north,west,east]'")
    return parts


def parse_figsize(value: str) -> tuple[float, float]:
    parts = [float(part.strip()) for part in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("figsize must be WIDTH,HEIGHT")
    return parts[0], parts[1]


def read_gshhg_land_segments(root: Path, *, resolution: str, bbox: list[float]) -> list[np.ndarray]:
    resolution = normalize_gshhg_resolution(resolution)
    paths = gshhg_land_paths(root, resolution=resolution, bbox=bbox)
    segments: list[np.ndarray] = []
    for path in paths:
        segments.extend(read_gmt_segments(path, bbox=bbox))
    return segments


def gshhg_land_paths(root: Path, *, resolution: str, bbox: list[float]) -> list[Path]:
    res_dir = root / "GSHHS" / f"res_{resolution}"
    continent = gshhg_continent_for_bbox(bbox)
    candidates: list[Path] = []
    candidates.append(res_dir / f"GSHHS_{resolution}_Level_1.txt")
    if resolution == "f":
        candidates.extend(
            [
                res_dir / "GSHHS_f_Level_1a.txt",
                res_dir / "GSHHS_f_Level_1b.txt",
            ]
        )
    if continent is not None:
        candidates.append(res_dir / f"GSHHS_{resolution}_{continent}.txt")

    existing = [path for path in candidates if path.exists()]
    if existing:
        if resolution == "f" and not (res_dir / "GSHHS_f_Level_1.txt").exists():
            split = [path for path in candidates[1:3] if path.exists()]
            if split:
                return split
        return [existing[0]]
    searched = "\n  ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find GSHHG land file. Searched:\n  {searched}")


def gshhg_continent_for_bbox(bbox: list[float]) -> str | None:
    south, north, west, east = bbox
    center_lon = 0.5 * (west + east)
    center_lat = 0.5 * (south + north)
    if center_lat < -55:
        return "Antarctica"
    if -30 <= center_lon <= 180 and center_lat > -15:
        return "Eurasia"
    if -20 <= center_lon <= 55 and -35 <= center_lat <= 38:
        return "Africa"
    if 110 <= center_lon <= 180 and center_lat < -5:
        return "Australia"
    if -170 <= center_lon <= -25 and center_lat >= 5:
        return "NAmerica"
    if -85 <= center_lon <= -30 and center_lat < 15:
        return "SAmerica"
    return None


def normalize_gshhg_resolution(resolution: str) -> str:
    aliases = {
        "c": "c",
        "crude": "c",
        "l": "l",
        "low": "l",
        "i": "i",
        "intermediate": "i",
        "m": "i",
        "medium": "i",
        "h": "h",
        "high": "h",
        "f": "f",
        "full": "f",
    }
    key = resolution.lower()
    if key not in aliases:
        raise ValueError("GSHHG resolution must be one of c, l, i, h, f, crude, low, intermediate, high, full")
    return aliases[key]


def mask_resolution(mask_resolution_value: str, coastline_resolution: str) -> str:
    if mask_resolution_value.lower() != "auto":
        return mask_resolution_value
    normalized = normalize_gshhg_resolution(coastline_resolution)
    return "h" if normalized == "f" else normalized


def set_map_aspect(ax, extent: dict[str, float], *, mode: str) -> None:
    if mode == "auto":
        ax.set_aspect("auto")
        return
    if mode == "equal":
        ax.set_aspect("equal", adjustable="box")
        return
    mean_lat = 0.5 * (extent["south"] + extent["north"])
    cos_lat = math.cos(math.radians(mean_lat))
    if cos_lat <= 0:
        ax.set_aspect("equal", adjustable="box")
        return
    ax.set_aspect(1.0 / cos_lat, adjustable="box")


def read_gmt_segments(path: Path, *, bbox: list[float] | None = None) -> list[np.ndarray]:
    if path is None or str(path) == "":
        return []
    segments: list[np.ndarray] = []
    current: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                append_segment(segments, current, bbox)
                current = []
                continue
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                lon = float(parts[0])
                lat = float(parts[1])
            except ValueError:
                continue
            if lon > 180.0:
                lon -= 360.0
            current.append((lon, lat))
    append_segment(segments, current, bbox)
    return segments


def append_segment(segments: list[np.ndarray], current: list[tuple[float, float]], bbox: list[float] | None) -> None:
    if len(current) < 2:
        return
    arr = np.asarray(current, dtype=float)
    if bbox is not None:
        south, north, west, east = bbox
        lon = arr[:, 0]
        lat = arr[:, 1]
        if lon.max() < west or lon.min() > east or lat.max() < south or lat.min() > north:
            return
    segments.append(arr)


def land_mask_from_segments(shape: tuple[int, int], extent: dict[str, float], segments: list[np.ndarray]) -> np.ndarray:
    from matplotlib.path import Path as MplPath

    rows, cols = shape
    x = np.linspace(extent["west"], extent["east"], cols)
    y = np.linspace(extent["north"], extent["south"], rows)
    xx, yy = np.meshgrid(x, y)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    mask = np.zeros(points.shape[0], dtype=bool)
    for segment in segments:
        if len(segment) < 3:
            continue
        path = MplPath(segment)
        mask |= path.contains_points(points)
    return mask.reshape(shape)


def plot_segments(
    ax,
    segments: list[np.ndarray],
    *,
    color: str,
    linewidth: float,
    zorder: int,
    bbox: list[float] | None = None,
) -> None:
    if bbox is not None:
        segments = clip_segments_to_bbox(segments, bbox)
    for segment in segments:
        ax.plot(segment[:, 0], segment[:, 1], color=color, linewidth=linewidth, zorder=zorder)


def parse_symbol(value: str) -> tuple[float, float, str | None]:
    parts = [part.strip() for part in value.split(",", 2)]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise SystemExit(f"ERROR: --symbol must be lon,lat or lon,lat,label: {value!r}")
    try:
        lon = float(parts[0])
        lat = float(parts[1])
    except ValueError as exc:
        raise SystemExit(f"ERROR: --symbol lon/lat must be numeric: {value!r}") from exc
    label = parts[2] if len(parts) == 3 and parts[2] else None
    return lon, lat, label


def plot_symbols(
    ax,
    symbols: list[tuple[float, float, str | None]],
    *,
    marker: str,
    size: float,
    color: str,
    edge_color: str,
    edge_width: float,
    label_size: float,
    label_dx: float,
    label_dy: float,
    zorder: int,
) -> None:
    for lon, lat, label in symbols:
        ax.scatter(
            [lon],
            [lat],
            marker=marker,
            s=size,
            c=color,
            edgecolors=edge_color,
            linewidths=edge_width,
            zorder=zorder,
        )
        if label:
            ax.text(
                lon + label_dx,
                lat + label_dy,
                label,
                ha="left",
                va="bottom",
                fontsize=label_size,
                color=edge_color,
                zorder=zorder + 1,
            )


def clip_segments_to_bbox(segments: list[np.ndarray], bbox: list[float]) -> list[np.ndarray]:
    south, north, west, east = bbox
    clipped_segments: list[np.ndarray] = []
    for segment in segments:
        current: list[tuple[float, float]] = []
        for start, end in zip(segment[:-1], segment[1:]):
            clipped = clip_line_to_bbox(
                float(start[0]),
                float(start[1]),
                float(end[0]),
                float(end[1]),
                west,
                east,
                south,
                north,
            )
            if clipped is None:
                if len(current) >= 2:
                    clipped_segments.append(np.asarray(current, dtype=float))
                current = []
                continue
            x0, y0, x1, y1 = clipped
            p0 = (x0, y0)
            p1 = (x1, y1)
            if current and np.hypot(current[-1][0] - x0, current[-1][1] - y0) > 1e-10:
                if len(current) >= 2:
                    clipped_segments.append(np.asarray(current, dtype=float))
                current = []
            if not current:
                current.append(p0)
            current.append(p1)
        if len(current) >= 2:
            clipped_segments.append(np.asarray(current, dtype=float))
    return clipped_segments


def clip_line_to_bbox(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    west: float,
    east: float,
    south: float,
    north: float,
) -> tuple[float, float, float, float] | None:
    left, right, bottom, top = 1, 2, 4, 8

    def code(x: float, y: float) -> int:
        out = 0
        if x < west:
            out |= left
        elif x > east:
            out |= right
        if y < south:
            out |= bottom
        elif y > north:
            out |= top
        return out

    c0 = code(x0, y0)
    c1 = code(x1, y1)
    while True:
        if not (c0 | c1):
            return x0, y0, x1, y1
        if c0 & c1:
            return None
        out = c0 or c1
        if out & top:
            x = x0 + (x1 - x0) * (north - y0) / (y1 - y0)
            y = north
        elif out & bottom:
            x = x0 + (x1 - x0) * (south - y0) / (y1 - y0)
            y = south
        elif out & right:
            y = y0 + (y1 - y0) * (east - x0) / (x1 - x0)
            x = east
        else:
            y = y0 + (y1 - y0) * (west - x0) / (x1 - x0)
            x = west
        if out == c0:
            x0, y0 = x, y
            c0 = code(x0, y0)
        else:
            x1, y1 = x, y
            c1 = code(x1, y1)


def write_kmz_overlay(
    phase: np.ndarray,
    extent: dict[str, float],
    kmz_file: Path,
    *,
    cmap,
    vmin: float,
    vmax: float,
    alpha: float,
    coast_segments: list[np.ndarray],
    fault_segments: list[np.ndarray],
    coast_color: str,
    coast_width: float,
    fault_color: str,
    fault_width: float,
    name: str,
    keep_png: bool,
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    kmz_file.parent.mkdir(parents=True, exist_ok=True)
    png_file = kmz_file.with_suffix(".kmz.png")
    height, width = phase.shape
    dpi = 200
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, frameon=False)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.imshow(
        phase,
        extent=[extent["west"], extent["east"], extent["south"], extent["north"]],
        origin="upper",
        cmap=cmap,
        norm=Normalize(vmin=vmin, vmax=vmax),
        interpolation="nearest",
        alpha=alpha,
        zorder=10,
    )
    plot_segments(ax, coast_segments, color=coast_color, linewidth=coast_width, zorder=30)
    plot_segments(ax, fault_segments, color=fault_color, linewidth=fault_width, zorder=40)
    ax.set_xlim(extent["west"], extent["east"])
    ax.set_ylim(extent["south"], extent["north"])
    ax.set_aspect("auto")
    fig.savefig(png_file, transparent=True, dpi=dpi, pad_inches=0)
    plt.close(fig)

    kml_text = kmz_kml_document(image_href=png_file.name, extent=extent, name=name)
    with zipfile.ZipFile(kmz_file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("doc.kml", kml_text)
        archive.write(png_file, arcname=png_file.name)
    if not keep_png:
        png_file.unlink(missing_ok=True)
    return kmz_file


def kmz_kml_document(*, image_href: str, extent: dict[str, float], name: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
  <Document>
    <name>{escape_xml(name)}</name>
    <GroundOverlay>
      <name>{escape_xml(name)}</name>
      <Icon>
        <href>{escape_xml(image_href)}</href>
      </Icon>
      <LatLonBox>
        <north>{extent["north"]}</north>
        <south>{extent["south"]}</south>
        <east>{extent["east"]}</east>
        <west>{extent["west"]}</west>
      </LatLonBox>
    </GroundOverlay>
  </Document>
</kml>
"""


def read_los_summary(
    los_file: str | Path | None,
    *,
    target_shape: tuple[int, int],
    h5_group: str | None = None,
) -> tuple[float | None, float | None]:
    if los_file is None:
        return None, None
    los_path = Path(los_file).expanduser().resolve()
    if is_hdf5_file(los_path):
        max_pixels = max(1, int(target_shape[0] * target_shape[1]))
        inc_data, _, _ = read_hdf5_product(
            los_path,
            product="los_incidence",
            group=h5_group,
            value_mode="real",
            max_pixels=max_pixels,
            masked=False,
        )
        az_data, _, _ = read_hdf5_product(
            los_path,
            product="los_azimuth",
            group=h5_group,
            value_mode="real",
            max_pixels=max_pixels,
            masked=False,
        )
        return robust_mean_angle_or_value(inc_data), robust_mean_angle_or_value(az_data)

    meta = read_isce_raster_metadata(los_path)
    stride = max(1, int(math.ceil(max(meta["width"] / target_shape[1], meta["length"] / target_shape[0]))))
    data = read_los_decimated(los_path, meta, stride=stride)
    if data.shape[0] < 2:
        return None, None
    inc = robust_mean_angle_or_value(data[0])
    head = robust_mean_angle_or_value(data[1])
    return inc, head


def read_los_decimated(path: Path, meta: dict, *, stride: int) -> np.ndarray:
    width = meta["width"]
    length = meta["length"]
    bands = meta["number_bands"]
    dtype = meta["dtype"]
    scheme = meta["scheme"].upper()
    mm = np.memmap(path, dtype=dtype, mode="r")
    if bands < 2:
        arr = read_isce_raster(path, metadata=meta)
        return arr[np.newaxis, ::stride, ::stride] if arr.ndim == 2 else arr[:, ::stride, ::stride]
    if scheme == "BIL":
        return np.asarray(mm.reshape(length, bands, width)[::stride, :, ::stride]).transpose(1, 0, 2)
    if scheme == "BIP":
        return np.asarray(mm.reshape(length, width, bands)[::stride, ::stride, :]).transpose(2, 0, 1)
    if scheme == "BSQ":
        return np.asarray(mm.reshape(bands, length, width)[:, ::stride, ::stride])
    raise ValueError(f"Unsupported LOS raster scheme={scheme!r}")


def robust_mean_angle_or_value(values: np.ndarray) -> float | None:
    valid = np.isfinite(values) & (values != 0)
    if not valid.any():
        return None
    sample = values[valid]
    median = float(np.nanmedian(sample))
    if np.nanmax(np.abs(sample)) <= 2.0 * np.pi:
        sample = np.degrees(sample)
        median = float(np.nanmedian(sample))
    return median


def add_direction_arrows(
    ax,
    *,
    heading: float | None,
    incidence: float | None,
    satellite_label: str,
    look_label: str,
    orbit_label: str | None,
    look_direction: str,
    location: str,
    arrow_font_size: float,
    orbit_font_size: float,
    arrow_label_dx: float,
    arrow_label_dy: float,
) -> None:
    x0, y0 = location_to_axes_xy(location)
    if heading is not None:
        draw_axes_arrow(ax, x0, y0, heading, color="blue", length=0.09)
        look_heading = heading + (90.0 if look_direction == "right" else -90.0)
        draw_axes_arrow(ax, x0, y0, look_heading, color="black", length=0.075)
    text_box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.62, "pad": 1.5}
    ax.text(
        x0 + arrow_label_dx,
        y0 + arrow_label_dy,
        satellite_label,
        color="blue",
        transform=ax.transAxes,
        fontsize=arrow_font_size,
        zorder=96,
        bbox=text_box,
    )
    if look_label:
        ax.text(
            x0 + 0.06,
            y0 - 0.055,
            look_label,
            color="black",
            transform=ax.transAxes,
            fontsize=arrow_font_size,
            zorder=96,
            bbox=text_box,
        )
    if orbit_label:
        label = orbit_label
        if incidence is not None:
            label += f"\nIncidence ang. {incidence:.1f} deg."
        ax.text(
            0.98,
            0.98,
            label,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=orbit_font_size,
            zorder=95,
            bbox=text_box,
        )


def draw_axes_arrow(ax, x: float, y: float, heading_deg: float, *, color: str, length: float) -> None:
    theta = math.radians(heading_deg)
    dx = length * math.sin(theta)
    dy = length * math.cos(theta)
    ax.annotate(
        "",
        xy=(x + dx, y + dy),
        xytext=(x, y),
        xycoords=ax.transAxes,
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.0, "mutation_scale": 12},
        zorder=95,
    )


def heading_from_orbit_direction(orbit_direction: str | None) -> float | None:
    if orbit_direction == "ascending":
        return 10.0
    if orbit_direction == "descending":
        return 190.0
    return None


def location_to_axes_xy(location: str) -> tuple[float, float]:
    mapping = {
        "upper left": (0.10, 0.86),
        "upper right": (0.82, 0.86),
        "lower left": (0.12, 0.14),
        "lower right": (0.82, 0.14),
    }
    return mapping.get(location.lower(), mapping["upper left"])


def add_scale_bar(
    ax,
    length_km: float,
    *,
    location: str,
    linewidth: float,
    fontsize: float,
    segments: int,
    height_fraction: float,
    unit_label: str,
) -> None:
    import matplotlib.patches as patches

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    y_span = ylim[1] - ylim[0]
    x_span = xlim[1] - xlim[0]
    lat = ylim[0] + 0.08 * y_span
    km_per_deg_lon = 111.32 * math.cos(math.radians((ylim[0] + ylim[1]) / 2.0))
    if km_per_deg_lon <= 0:
        return
    length_deg = length_km / km_per_deg_lon
    if location.lower() == "lower right":
        x1 = xlim[1] - 0.05 * x_span
        x0 = x1 - length_deg
    else:
        x0 = xlim[0] + 0.05 * x_span
        x1 = x0 + length_deg

    segments = max(1, int(segments))
    height = max(0.001 * y_span, height_fraction * y_span)
    segment_width = length_deg / segments
    for index in range(segments):
        facecolor = "black" if index % 2 == 0 else "white"
        rect = patches.Rectangle(
            (x0 + index * segment_width, lat),
            segment_width,
            height,
            facecolor=facecolor,
            edgecolor="black",
            linewidth=max(0.5, linewidth * 0.25),
            zorder=95,
        )
        ax.add_patch(rect)

    text_y = lat - 0.012 * y_span
    ax.text(x0, text_y, "0", ha="center", va="top", fontsize=fontsize, zorder=96)
    ax.text(
        x1,
        text_y,
        f"{length_km:g}",
        ha="center",
        va="top",
        fontsize=fontsize,
        zorder=96,
    )
    if unit_label:
        ax.text(
            0.5 * (x0 + x1),
            text_y,
            unit_label,
            ha="center",
            va="top",
            fontsize=fontsize,
            zorder=96,
        )


if __name__ == "__main__":
    raise SystemExit(main())
