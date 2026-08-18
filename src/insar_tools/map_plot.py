#!/usr/bin/env python3
"""Create publication-style maps from geocoded ISCE/topsApp products."""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from insar_tools.isce_geo import (
    is_hdf5_file,
    prepare_values,
    read_cpt_colormap,
    read_hdf5_product,
    read_isce_raster_metadata,
)
from insar_tools.phase_map import (
    add_direction_arrows,
    add_scale_bar,
    apply_wbd_land_mask,
    crop_array_to_bbox,
    heading_from_orbit_direction,
    land_mask_from_segments,
    mask_resolution,
    parse_bbox,
    parse_figsize,
    parse_symbol,
    pixel_window_for_bbox,
    plot_segments,
    plot_symbols,
    read_geo_extent,
    read_gmt_segments,
    read_gshhg_land_segments,
    read_los_summary,
    resolve_wbd_for_mask,
    set_map_aspect,
    write_kmz_overlay,
)

PHASE_PRODUCTS = {
    "wrapped_phase",
    "unfiltered_wrapped_phase",
    "original_wrapped_phase",
    "unwrapped_phase",
    "ionosphere",
}
OFFSET_PRODUCTS = {
    "azimuth_offsets",
    "range_offsets",
    "filtered_azimuth_offsets",
    "filtered_range_offsets",
    "azimuth_offsets_m",
    "range_offsets_m",
    "filtered_azimuth_offsets_m",
    "filtered_range_offsets_m",
}
PRODUCT_LABELS = {
    "wrapped_phase": "Wrapped phase",
    "unfiltered_wrapped_phase": "Unfiltered wrapped phase",
    "original_wrapped_phase": "Original wrapped phase",
    "unwrapped_phase": "Unwrapped phase",
    "ionosphere": "Ionosphere phase",
    "coherence": "Coherence",
    "correlation_amplitude": "Correlation amplitude",
    "azimuth_offsets": "Azimuth offsets",
    "range_offsets": "Range offsets",
    "filtered_azimuth_offsets": "Filtered azimuth offsets",
    "filtered_range_offsets": "Filtered range offsets",
    "azimuth_offsets_m": "Azimuth offsets",
    "range_offsets_m": "Range offsets",
    "filtered_azimuth_offsets_m": "Filtered azimuth offsets",
    "filtered_range_offsets_m": "Filtered range offsets",
}
PRODUCT_UNITS = {
    "wrapped_phase": "rad",
    "unfiltered_wrapped_phase": "rad",
    "original_wrapped_phase": "rad",
    "unwrapped_phase": "rad",
    "ionosphere": "rad",
    "azimuth_offsets": "pixels",
    "range_offsets": "pixels",
    "filtered_azimuth_offsets": "pixels",
    "filtered_range_offsets": "pixels",
    "azimuth_offsets_m": "m",
    "range_offsets_m": "m",
    "filtered_azimuth_offsets_m": "m",
    "filtered_range_offsets_m": "m",
}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "insar-map-mpl"))

    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    input_file = Path(args.input).expanduser().resolve()
    output_file = Path(args.output).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    preset = resolve_preset(args.preset, args.product, input_file)
    product = args.product or default_product_for_preset(preset, input_file)
    value_mode = args.value_mode or default_value_mode(preset)

    bbox = parse_bbox(args.bbox) if args.bbox else None
    data, extent, product_name = read_map_image(
        input_file,
        product=product,
        dataset=args.h5_dataset,
        group=args.h5_group,
        band=args.band,
        value_mode=value_mode,
        max_pixels=args.max_pixels,
        bbox=bbox,
    )
    bbox = bbox or [extent["south"], extent["north"], extent["west"], extent["east"]]

    wbd_file = resolve_wbd_for_mask(args, bbox) if args.mask_ocean else None
    if wbd_file is not None:
        data = apply_wbd_land_mask(data, extent, wbd_file)
    elif args.mask_ocean:
        if not args.gshhg_root:
            raise SystemExit("ERROR: --mask-ocean requires --wbd, --download-wbd, or --gshhg-root")
        land_segments = read_gshhg_land_segments(
            Path(args.gshhg_root).expanduser(),
            resolution=mask_resolution(args.mask_gshhg_resolution, args.gshhg_resolution),
            bbox=bbox,
        )
        data = np.where(land_mask_from_segments(data.shape, extent, land_segments), data, np.nan)

    if args.auto_mask_fill and preset == "offset":
        data = auto_mask_repeated_minimum(data)
    finite = np.isfinite(data)
    if not finite.any():
        raise SystemExit("ERROR: Map image has no finite pixels to plot")

    cmap, vmin, vmax = resolve_colormap_and_limits(data, args=args, preset=preset)
    title = args.title or PRODUCT_LABELS.get(product_name or "", product_name or input_file.name)
    units = args.units if args.units is not None else PRODUCT_UNITS.get(product_name or "", "")

    fig, ax = plt.subplots(figsize=parse_figsize(args.figsize), dpi=args.dpi)
    ax.set_facecolor(args.ocean_color)
    im = ax.imshow(
        data,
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
    ax.set_title(title, fontsize=args.title_size, pad=args.title_pad)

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

    incidence, los_heading = read_los_for_map(args, input_file, data.shape)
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
    if preset == "phase" and args.phase_ticks:
        cbar.set_ticks([vmin, 0.0, vmax])
        cbar.set_ticklabels([f"{vmin:.2f}", "0.00", f"{vmax:.2f}"])
    cbar.ax.tick_params(labelsize=args.colorbar_tick_size)
    label = args.colorbar_label if args.colorbar_label is not None else units
    if label:
        cbar.set_label(label, fontsize=args.colorbar_label_size)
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
            data,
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
            name=args.kmz_name or title,
            keep_png=args.kmz_keep_png,
        )
        print(f"Wrote KMZ: {kmz_file}")
    if incidence is not None:
        print(f"Mean incidence angle: {incidence:.2f} deg")
    if los_heading is not None:
        print(f"Mean LOS heading-like band value: {los_heading:.2f} deg")
    if heading is not None:
        print(f"Satellite heading used for arrow: {heading:.2f} deg")
    print(f"Color limits: {vmin:.6g}, {vmax:.6g} {units}".rstrip())
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="topsApp HDF5 package or geocoded ISCE raster.")
    parser.add_argument("-o", "--output", default="insar_map.png", help="Output PNG/PDF path.")
    parser.add_argument("--preset", choices=("auto", "phase", "offset", "generic"), default="auto")
    parser.add_argument("--product", default=None, help="HDF5 product alias, e.g. wrapped_phase, coherence, azimuth_offsets_m.")
    parser.add_argument("--h5-product", dest="product", help=argparse.SUPPRESS)
    parser.add_argument("--h5-dataset", default=None, help="Exact HDF5 dataset path to read instead of a product alias.")
    parser.add_argument("--h5-group", default=None, help="HDF5 product group, usually geocoded or radar. Default: package product.")
    parser.add_argument("--band", type=int, default=None, help="Zero-based band. ISCE dense offsets: 0 azimuth, 1 range.")
    parser.add_argument("--value-mode", choices=("auto", "real", "imag", "magnitude", "phase"), default=None)
    parser.add_argument("--units", default=None, help="Override colorbar units label. Default: inferred from product.")
    parser.add_argument("--bbox", default=None, help="Plot bbox in SNWE order: '[south,north,west,east]'.")
    parser.add_argument("--max-pixels", type=int, default=2_000_000, help="Downsample raster for plotting. Use 0 to keep all pixels.")
    parser.add_argument("--cpt", default="cmy", help="GMT CPT path or built-in alias for phase preset. Default: cmy")
    parser.add_argument("--cmap", default=None, help="Matplotlib colormap for non-CPT plots. Default: preset-dependent.")
    parser.add_argument("--percentile", default="2,98", help="Percentile color limits, e.g. 2,98.")
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--symmetric", dest="symmetric", action="store_true", default=True, help="Use symmetric color limits around zero for offset preset. Default: on")
    parser.add_argument("--no-symmetric", dest="symmetric", action="store_false")
    parser.add_argument("--auto-mask-fill", dest="auto_mask_fill", action="store_true", default=True, help="Auto-mask repeated extreme minimum fill values for offset preset. Default: on")
    parser.add_argument("--no-auto-mask-fill", dest="auto_mask_fill", action="store_false")
    parser.add_argument("--phase-ticks", dest="phase_ticks", action="store_true", default=True)
    parser.add_argument("--no-phase-ticks", dest="phase_ticks", action="store_false")
    parser.add_argument("--kmz-output", default=None, help="Optional georeferenced KMZ overlay output.")
    parser.add_argument("--kmz-alpha", type=float, default=1.0, help="KMZ overlay opacity. Default: 1.0")
    parser.add_argument("--kmz-name", default=None, help="KMZ layer name. Default: title or product name.")
    parser.add_argument("--kmz-keep-png", action="store_true", help="Keep the intermediate PNG used inside the KMZ.")
    parser.add_argument("--kmz-include-vectors", action="store_true", default=True, help="Burn loaded coastline and fault traces into the KMZ overlay.")
    parser.add_argument("--kmz-no-vectors", dest="kmz_include_vectors", action="store_false")
    parser.add_argument("--los", default=None, help="Optional los.rdr.geo file or HDF5 package for incidence annotation.")
    parser.add_argument("--gshhg-root", default=None, help="Optional gshhg-gmt root used only when coastline plotting or GSHHG masking is enabled.")
    parser.add_argument("--gshhg-resolution", default="i", help="GSHHG resolution: c/l/i/h/f. Default: i")
    parser.add_argument("--coastline-gshhg-resolution", default=None, help="GSHHG resolution for coastline drawing. Default: same as --gshhg-resolution")
    parser.add_argument("--mask-gshhg-resolution", default="auto", help="GSHHG resolution for polygon land/ocean mask if --mask-ocean is used with --gshhg-root.")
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
    parser.add_argument("--faults", default=None, help="Optional GMT multi-segment fault file.")
    parser.add_argument("--fault-color", default="0.25")
    parser.add_argument("--fault-width", type=float, default=0.8)
    parser.add_argument("--coast-color", default="white")
    parser.add_argument("--coast-width", type=float, default=0.5)
    parser.add_argument("--ocean-color", default="#c9edf5")
    parser.add_argument("--symbol", action="append", default=[], help="Plot a map symbol as lon,lat or lon,lat,label. May be repeated.")
    parser.add_argument("--symbol-marker", default="o", help="Matplotlib marker for --symbol. Default: o")
    parser.add_argument("--symbol-size", type=float, default=80.0, help="Symbol marker size. Default: 80")
    parser.add_argument("--symbol-color", default="none", help="Symbol fill color. Default: none")
    parser.add_argument("--symbol-edge-color", default="black", help="Symbol edge color. Default: black")
    parser.add_argument("--symbol-edge-width", type=float, default=1.2, help="Symbol edge width. Default: 1.2")
    parser.add_argument("--symbol-label-size", type=float, default=8.0)
    parser.add_argument("--symbol-label-dx", type=float, default=0.01)
    parser.add_argument("--symbol-label-dy", type=float, default=0.01)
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
    parser.add_argument("--aspect", choices=("geographic", "equal", "auto"), default="geographic")
    parser.add_argument("--scale-km", type=float, default=10.0)
    parser.add_argument("--scale-location", default="lower right")
    parser.add_argument("--scale-font-size", type=float, default=9)
    parser.add_argument("--scale-linewidth", type=float, default=4)
    parser.add_argument("--scale-segments", type=int, default=2)
    parser.add_argument("--scale-height-fraction", type=float, default=0.012)
    parser.add_argument("--scale-unit-label", default="km")
    parser.add_argument("--colorbar-label", default=None, help="Colorbar label. Default: inferred units.")
    parser.add_argument("--colorbar-label-size", type=float, default=10)
    parser.add_argument("--colorbar-tick-size", type=float, default=9)
    parser.add_argument("--colorbar-shrink", type=float, default=0.55)
    parser.add_argument("--colorbar-pad", type=float, default=0.10)
    parser.add_argument("--cycle-label", default=None, help="Optional centered label below the colorbar.")
    parser.add_argument("--credit", default=None)
    parser.add_argument("--credit-size", type=float, default=9)
    parser.add_argument("--satellite-label", default="Satellite dir.")
    parser.add_argument("--look-label", default="")
    parser.add_argument("--orbit-label", default=None)
    parser.add_argument("--orbit-font-size", type=float, default=9)
    parser.add_argument("--arrow-font-size", type=float, default=9)
    parser.add_argument("--arrow-location", default="upper left")
    parser.add_argument("--arrow-label-dx", type=float, default=-0.055)
    parser.add_argument("--arrow-label-dy", type=float, default=0.085)
    parser.add_argument("--orbit-direction", choices=("ascending", "descending"), default=None)
    parser.add_argument("--look-direction", choices=("right", "left"), default="right")
    parser.add_argument("--incidence-angle", type=float, default=None)
    parser.add_argument("--satellite-heading", type=float, default=None)
    return parser.parse_args(argv)


def resolve_preset(preset: str, product: str | None, input_file: Path) -> str:
    if preset != "auto":
        return preset
    if product in OFFSET_PRODUCTS:
        return "offset"
    if product in PHASE_PRODUCTS or product is None:
        return "phase"
    if input_file.suffix.lower() == ".h5":
        return "phase"
    return "generic"


def default_product_for_preset(preset: str, input_file: Path) -> str | None:
    if not is_hdf5_file(input_file):
        return None
    if preset == "offset":
        return "azimuth_offsets_m"
    if preset == "phase":
        return "wrapped_phase"
    return None


def default_value_mode(preset: str) -> str:
    return "phase" if preset == "phase" else "real"


def read_map_image(
    input_file: Path,
    *,
    product: str | None,
    dataset: str | None,
    group: str | None,
    band: int | None,
    value_mode: str,
    max_pixels: int,
    bbox: list[float] | None,
) -> tuple[np.ndarray, dict[str, float], str | None]:
    if is_hdf5_file(input_file):
        data, extent, product_name = read_hdf5_product(
            input_file,
            product=product,
            dataset_path=dataset,
            group=group,
            band=band,
            value_mode=value_mode,
            max_pixels=max_pixels,
        )
        values = np.asarray(data, dtype=np.float32)
        values[~np.isfinite(values)] = np.nan
        if bbox:
            values, extent = crop_array_to_bbox(values, extent, bbox)
        return values, extent, product_name

    meta = read_isce_raster_metadata(input_file)
    full_extent = read_geo_extent(input_file)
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
    selected_band = 0 if band is None else band
    data = read_raster_window_decimated(
        input_file,
        meta,
        band=selected_band,
        row_start=row_start,
        row_stop=row_stop,
        col_start=col_start,
        col_stop=col_stop,
        stride=stride,
    )
    values, _ = prepare_values(data, value_mode=value_mode)
    values = values.astype(np.float32, copy=False)
    values[~np.isfinite(values)] = np.nan
    values[np.isclose(values, 0.0, atol=1e-8)] = np.nan
    return values, extent, input_file.name


def read_raster_window_decimated(
    path: Path,
    meta: dict,
    *,
    band: int,
    row_start: int,
    row_stop: int,
    col_start: int,
    col_stop: int,
    stride: int,
) -> np.ndarray:
    if band < 0 or band >= meta["number_bands"]:
        raise ValueError(f"Requested band={band}, but raster has {meta['number_bands']} band(s)")
    width = meta["width"]
    length = meta["length"]
    bands = meta["number_bands"]
    dtype = meta["dtype"]
    scheme = meta["scheme"].upper()
    rows = slice(row_start, row_stop, stride)
    cols = slice(col_start, col_stop, stride)
    mm = np.memmap(path, dtype=dtype, mode="r")
    if bands == 1:
        return np.asarray(mm.reshape(length, width)[rows, cols])
    if scheme == "BIL":
        return np.asarray(mm.reshape(length, bands, width)[rows, band, cols])
    if scheme == "BIP":
        return np.asarray(mm.reshape(length, width, bands)[rows, cols, band])
    if scheme == "BSQ":
        return np.asarray(mm.reshape(bands, length, width)[band, rows, cols])
    raise ValueError(f"Unsupported raster scheme={scheme!r}")


def resolve_colormap_and_limits(values: np.ndarray, *, args: argparse.Namespace, preset: str):
    if preset == "phase":
        if args.cmap:
            cmap = args.cmap
            cpt_limits = (-np.pi, np.pi)
        else:
            cmap, cpt_limits = read_cpt_colormap(args.cpt)
        vmin = args.vmin if args.vmin is not None else cpt_limits[0]
        vmax = args.vmax if args.vmax is not None else cpt_limits[1]
        return cmap, vmin, vmax

    cmap = args.cmap or ("RdBu_r" if preset == "offset" else "viridis")
    vmin, vmax = percentile_limits(
        values,
        percentile=args.percentile,
        vmin=args.vmin,
        vmax=args.vmax,
        symmetric=args.symmetric and preset == "offset",
    )
    return cmap, vmin, vmax


def auto_mask_repeated_minimum(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    if not finite.any():
        return values
    sample = values[finite]
    min_value = float(np.nanmin(sample))
    median = float(np.nanmedian(sample))
    high = float(np.nanpercentile(sample, 98.0))
    spread = max(abs(high - median), 1.0)
    min_fraction = float(np.count_nonzero(np.isclose(sample, min_value, rtol=0.0, atol=max(abs(min_value) * 1e-7, 1e-5))) / sample.size)
    if min_fraction >= 0.001 and min_value < median - 10.0 * spread:
        masked = values.astype(np.float32, copy=True)
        masked[np.isclose(masked, min_value, rtol=0.0, atol=max(abs(min_value) * 1e-7, 1e-5))] = np.nan
        return masked
    return values


def parse_percentile(value: str) -> tuple[float, float]:
    parts = [float(part.strip()) for part in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("percentile must be LOW,HIGH")
    return parts[0], parts[1]


def percentile_limits(
    values: np.ndarray,
    *,
    percentile: str,
    vmin: float | None,
    vmax: float | None,
    symmetric: bool,
) -> tuple[float, float]:
    finite = np.isfinite(values)
    if vmin is not None and vmax is not None:
        return vmin, vmax
    low_p, high_p = parse_percentile(percentile)
    low, high = np.nanpercentile(values[finite], [low_p, high_p])
    if symmetric:
        limit = max(abs(float(low)), abs(float(high)))
        return (-limit if vmin is None else vmin, limit if vmax is None else vmax)
    return (float(low) if vmin is None else vmin, float(high) if vmax is None else vmax)


def read_los_for_map(args: argparse.Namespace, input_file: Path, target_shape: tuple[int, int]) -> tuple[float | None, float | None]:
    if args.los:
        return read_los_summary(args.los, target_shape=target_shape, h5_group=args.h5_group)
    if is_hdf5_file(input_file):
        try:
            return read_los_summary(input_file, target_shape=target_shape, h5_group=args.h5_group)
        except Exception:
            return None, None
    return None, None


if __name__ == "__main__":
    raise SystemExit(main())
