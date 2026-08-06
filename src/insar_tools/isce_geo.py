#!/usr/bin/env python3
"""Render geocoded ISCE .geo rasters to PNG, KML, or KMZ overlays."""

from __future__ import annotations

import argparse
import glob
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from insar_tools.colormaps import CMY_PHASE_LIMITS, get_colormap, is_builtin_colormap


CPT_ALIASES = {
    "cmy": Path("/home/yagizalpokur/.cpt/cmy_half_ma51_2pi.cpt"),
}


def read_isce_raster_metadata(raster_file: str | Path) -> dict[str, Any]:
    import numpy as np

    raster_file = Path(raster_file)
    xml_file = Path(str(raster_file) + ".xml")
    if not xml_file.exists():
        raise FileNotFoundError(f"Could not find ISCE XML metadata: {xml_file}")

    root = ET.parse(xml_file).getroot()
    dtype_map = {
        "BYTE": np.uint8,
        "SHORT": np.int16,
        "INT": np.int32,
        "LONG": np.int64,
        "FLOAT": np.float32,
        "DOUBLE": np.float64,
        "CFLOAT": np.complex64,
        "CDOUBLE": np.complex128,
    }

    width = xml_property_value(root, "width")
    length = xml_property_value(root, "length")
    data_type = xml_property_value(root, "data_type") or "FLOAT"
    number_bands = xml_property_value(root, "number_bands") or "1"
    scheme = (xml_property_value(root, "scheme") or "BIP").upper()
    if width is None or length is None:
        raise ValueError(f"Could not read width/length from {xml_file}")

    data_type_key = data_type.upper()
    if data_type_key not in dtype_map:
        raise ValueError(f"Unsupported ISCE data_type={data_type!r} in {xml_file}")

    return {
        "width": int(width),
        "length": int(length),
        "dtype": np.dtype(dtype_map[data_type_key]),
        "data_type": data_type_key,
        "number_bands": int(number_bands),
        "scheme": scheme,
    }


def read_isce_raster(
    raster_file: str | Path,
    *,
    band: int | None = None,
    metadata: dict[str, Any] | None = None,
):
    import numpy as np

    raster_file = Path(raster_file)
    meta = metadata or read_isce_raster_metadata(raster_file)
    width = meta["width"]
    length = meta["length"]
    dtype = meta["dtype"]
    number_bands = meta["number_bands"]
    scheme = meta["scheme"].upper()

    data = np.fromfile(raster_file, dtype=dtype)
    expected = width * length * number_bands
    if data.size != expected:
        raise ValueError(
            f"Raster size mismatch for {raster_file}: found {data.size}, "
            f"expected {expected} ({length} x {width} x {number_bands})"
        )

    if number_bands == 1:
        arr = data.reshape(length, width)
        if band is not None and band != 0:
            raise ValueError(f"Requested band={band}, but raster has only one band")
        return arr

    if scheme == "BIP":
        arr = data.reshape(length, width, number_bands).transpose(2, 0, 1)
    elif scheme == "BIL":
        arr = data.reshape(length, number_bands, width).transpose(1, 0, 2)
    elif scheme == "BSQ":
        arr = data.reshape(number_bands, length, width)
    else:
        raise ValueError(f"Unsupported raster scheme={scheme!r} for {raster_file}")

    if band is None:
        return arr
    if band < 0 or band >= number_bands:
        raise ValueError(f"Requested band={band}, but raster has {number_bands} bands")
    return arr[band]


def read_geo_extent(raster_file: str | Path) -> dict[str, float]:
    raster_file = Path(raster_file).resolve()
    vrt_file = Path(str(raster_file) + ".vrt")
    xml_file = Path(str(raster_file) + ".xml")

    if vrt_file.exists():
        extent = read_extent_from_vrt(vrt_file)
        if extent is not None:
            return extent
    if xml_file.exists():
        extent = read_extent_from_xml(xml_file)
        if extent is not None:
            return extent
    raise ValueError(f"Could not read geographic extent from {raster_file}")


def is_hdf5_file(path: str | Path) -> bool:
    return Path(path).suffix.lower() in {".h5", ".hdf5", ".he5"}


def read_hdf5_product(
    h5_file: str | Path,
    *,
    product: str | None = None,
    dataset_path: str | None = None,
    group: str | None = None,
    band: int | None = None,
    value_mode: str = "auto",
    max_pixels: int | None = None,
    masked: bool = True,
) -> tuple[Any, dict[str, float], str]:
    if dataset_path:
        return read_hdf5_dataset(
            h5_file,
            dataset_path=dataset_path,
            band=band,
            value_mode=value_mode,
            max_pixels=max_pixels,
            masked=masked,
        )

    from insar_tools.topsapp_reader import TopsAppProduct

    product_name = product or "wrapped_phase"
    reader = TopsAppProduct(h5_file, group=group)
    data = reader.read_product(
        product_name,
        group=group,
        band=band,
        value_mode=value_mode,
        max_pixels=max_pixels,
        masked=masked,
    )
    extent_tuple = reader.extent(product_name, group=group)
    if extent_tuple is None:
        raise ValueError(f"Could not read geographic extent for HDF5 product {product_name!r}")
    west, east, south, north = extent_tuple
    extent = ordered_extent(west=west, east=east, south=south, north=north)
    return data, extent, product_name


def read_hdf5_dataset(
    h5_file: str | Path,
    *,
    dataset_path: str,
    band: int | None = None,
    value_mode: str = "auto",
    max_pixels: int | None = None,
    masked: bool = True,
) -> tuple[Any, dict[str, float], str]:
    import h5py
    import numpy as np

    with h5py.File(h5_file, "r") as h5:
        if dataset_path not in h5:
            raise KeyError(f"Could not find HDF5 dataset: {dataset_path}")
        dataset = h5[dataset_path]
        data = read_hdf5_dataset_array(dataset, max_pixels=max_pixels)
        if getattr(data, "ndim", 0) == 3:
            selected_band = 0 if band is None else band
            data = data[selected_band]
        values, _ = prepare_values(data, value_mode=value_mode)
        values = np.asarray(values, dtype=np.float32)
        values[~np.isfinite(values)] = np.nan
        if masked:
            values[np.isclose(values, 0.0, atol=1e-8)] = np.nan
        extent = extent_from_hdf5_attrs(dataset.attrs)
        if extent is None:
            raise ValueError(f"Could not read geographic extent from HDF5 dataset attrs: {dataset_path}")
    return values, extent, dataset_path


def read_hdf5_dataset_array(dataset: Any, *, max_pixels: int | None = None) -> Any:
    import math

    shape = dataset.shape
    if len(shape) < 2:
        return dataset[()]
    rows, cols = shape[-2], shape[-1]
    stride = 1 if max_pixels is None or max_pixels <= 0 else max(1, int(math.ceil(math.sqrt((rows * cols) / max_pixels))))
    if len(shape) == 2:
        return dataset[::stride, ::stride]
    if len(shape) == 3:
        return dataset[:, ::stride, ::stride]
    raise ValueError(f"Expected 2D or 3D HDF5 dataset, got shape {shape}")


def extent_from_hdf5_attrs(attrs: Any) -> dict[str, float] | None:
    keys = ("west", "east", "south", "north")
    if not all(key in attrs for key in keys):
        return None
    return ordered_extent(
        west=float(attrs["west"]),
        east=float(attrs["east"]),
        south=float(attrs["south"]),
        north=float(attrs["north"]),
    )


def render_png(
    data,
    output_png: str | Path,
    *,
    value_mode: str,
    cmap: str | None,
    cpt: str | Path | None,
    alpha: float,
    percentile: tuple[float, float] | None,
    vmin: float | None,
    vmax: float | None,
    colorbar: bool,
) -> Path:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "isce-geo-mpl"))
    import matplotlib.cm as cm
    import matplotlib.image as mpimg
    import numpy as np

    output_png = Path(output_png).resolve()
    output_png.parent.mkdir(parents=True, exist_ok=True)

    values, mode = prepare_values(data, value_mode=value_mode)
    values = values.astype(np.float32, copy=False)
    finite = np.isfinite(values)
    if not finite.any():
        raise ValueError("Cannot render PNG because raster has no finite pixels")

    cpt_limits = None
    if cpt is not None:
        cmap, cpt_limits = read_cpt_colormap(cpt)
    if cmap is None:
        cmap = default_cmap(mode, output_png.name)

    if cpt_limits is not None and vmin is None and vmax is None:
        vmin, vmax = cpt_limits
    elif mode == "phase" and vmin is None and vmax is None:
        vmin, vmax = -np.pi, np.pi
    elif vmin is None or vmax is None:
        if percentile is None:
            low = float(np.nanmin(values[finite]))
            high = float(np.nanmax(values[finite]))
        else:
            low, high = np.nanpercentile(values[finite], percentile)
        if vmin is None:
            vmin = float(low)
        if vmax is None:
            vmax = float(high)

    if vmax == vmin:
        vmax = vmin + 1.0

    normalized = np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)
    rgba = get_colormap(cmap)(normalized) if isinstance(cmap, str) else cmap(normalized)
    rgba[..., 3] = np.where(finite, float(alpha), 0.0)

    if colorbar:
        render_png_with_colorbar(rgba, output_png, cmap=cmap, vmin=vmin, vmax=vmax)
    else:
        mpimg.imsave(output_png, rgba)
    return output_png


def export_geo(
    input_file: str | Path,
    *,
    output_dir: str | Path | None,
    format_name: str,
    band: int | None,
    value_mode: str,
    cmap: str | None,
    cpt: str | Path | None,
    alpha: float,
    percentile: tuple[float, float] | None,
    vmin: float | None,
    vmax: float | None,
    colorbar: bool,
    h5_product: str | None = None,
    h5_dataset: str | None = None,
    h5_group: str | None = None,
    max_pixels: int | None = None,
) -> dict[str, Path]:
    input_file = Path(input_file).resolve()
    out_dir = Path(output_dir).resolve() if output_dir else input_file.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    render_value_mode = value_mode
    if is_hdf5_file(input_file):
        data, extent, layer_name = read_hdf5_product(
            input_file,
            product=h5_product,
            dataset_path=h5_dataset,
            group=h5_group,
            band=band,
            value_mode=value_mode,
            max_pixels=max_pixels,
        )
        render_value_mode = "real"
    else:
        meta = read_isce_raster_metadata(input_file)
        data = read_isce_raster(input_file, band=band, metadata=meta)
        if getattr(data, "ndim", 0) == 3:
            data = data[0]
        extent = read_geo_extent(input_file)
        layer_name = input_file.name

    suffix = "" if band is None else f".band{band}"
    h5_suffix = "" if not is_hdf5_file(input_file) else f".{safe_output_name(layer_name)}"
    png_file = out_dir / f"{input_file.name}{h5_suffix}{suffix}.png"
    png_file = render_png(
        data,
        png_file,
        value_mode=render_value_mode,
        cmap=cmap,
        cpt=cpt,
        alpha=alpha,
        percentile=percentile,
        vmin=vmin,
        vmax=vmax,
        colorbar=colorbar,
    )

    result = {"png": png_file}
    if format_name in {"kml", "kmz"}:
        if format_name == "kml":
            kml_file = out_dir / f"{input_file.name}{h5_suffix}{suffix}.kml"
            write_kml(kml_file, image_href=png_file.name, extent=extent, name=layer_name)
            result["kml"] = kml_file
        else:
            kmz_file = out_dir / f"{input_file.name}{h5_suffix}{suffix}.kmz"
            kml_text = kml_document(image_href=png_file.name, extent=extent, name=layer_name)
            with zipfile.ZipFile(kmz_file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("doc.kml", kml_text)
                archive.write(png_file, arcname=png_file.name)
            result["kmz"] = kmz_file
    return result


def prepare_values(data, *, value_mode: str):
    import numpy as np

    valid_modes = {"auto", "real", "imag", "magnitude", "phase"}
    if value_mode not in valid_modes:
        raise ValueError(f"value_mode must be one of {sorted(valid_modes)}")

    is_complex = np.iscomplexobj(data)
    mode = "phase" if value_mode == "auto" and is_complex else value_mode
    if mode == "auto":
        mode = "real"
    if mode == "real":
        return np.real(data), mode
    if mode == "imag":
        return np.imag(data), mode
    if mode == "magnitude":
        return np.abs(data), mode
    if mode == "phase":
        return np.angle(data) if is_complex else np.asarray(data), mode
    raise AssertionError(f"Unhandled value_mode: {mode}")


def default_cmap(mode: str, name: str) -> str:
    lower = name.lower()
    if mode == "phase" or "flat" in lower:
        return "hsv"
    if "cor" in lower or "coh" in lower:
        return "viridis"
    if "unw" in lower or "offset" in lower or "dem" in lower:
        return "RdBu_r"
    return "viridis"


def read_cpt_colormap(cpt_file: str | Path):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "isce-geo-mpl"))
    import matplotlib.colors as mcolors
    import numpy as np

    if str(cpt_file) == "cmy":
        return get_colormap("cmy"), CMY_PHASE_LIMITS

    cpt_file = resolve_cpt_path(cpt_file)
    if not cpt_file.exists():
        aliases = ", ".join(f"{name}={path}" for name, path in CPT_ALIASES.items())
        raise FileNotFoundError(f"Could not find CPT colormap: {cpt_file}. Known aliases: {aliases}")

    color_model = "RGB"
    stops: list[tuple[float, tuple[float, float, float]]] = []
    with cpt_file.open("r", encoding="utf-8") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if "COLOR_MODEL" in line.upper() and "HSV" in line.upper():
                    color_model = "HSV"
                continue
            if line[0] in {"B", "F", "N"}:
                continue

            parts = line.split()
            if len(parts) < 8:
                continue
            try:
                x1 = float(parts[0])
                c1 = tuple(float(value) for value in parts[1:4])
                x2 = float(parts[4])
                c2 = tuple(float(value) for value in parts[5:8])
            except ValueError:
                continue
            stops.append((x1, convert_cpt_color(c1, color_model)))
            stops.append((x2, convert_cpt_color(c2, color_model)))

    if len(stops) < 2:
        raise ValueError(f"No GMT-style RGB/HSV color stops found in {cpt_file}")

    unique: dict[float, tuple[float, float, float]] = {}
    for value, color in stops:
        unique[value] = color
    ordered = sorted(unique.items(), key=lambda item: item[0])
    values = np.array([value for value, _ in ordered], dtype=float)
    vmin = float(values[0])
    vmax = float(values[-1])
    if vmax == vmin:
        raise ValueError(f"CPT colormap has identical min/max values: {cpt_file}")

    normalized = (values - vmin) / (vmax - vmin)
    colors = [color for _, color in ordered]
    name = cpt_file.stem.replace("-", "_").replace(".", "_")
    cmap = mcolors.LinearSegmentedColormap.from_list(name, list(zip(normalized, colors)))
    return cmap, (vmin, vmax)


def resolve_cpt_path(cpt_file: str | Path) -> Path:
    cpt_text = str(cpt_file)
    if is_builtin_colormap(cpt_text):
        return Path(f"<built-in:{cpt_text}>")
    if cpt_text in CPT_ALIASES:
        return CPT_ALIASES[cpt_text]
    return Path(cpt_text).expanduser().resolve()


def convert_cpt_color(color: tuple[float, float, float], color_model: str) -> tuple[float, float, float]:
    import colorsys

    if color_model.upper() == "HSV":
        hue, sat, val = color
        return colorsys.hsv_to_rgb((hue % 360.0) / 360.0, sat, val)
    return tuple(channel / 255.0 if channel > 1.0 else channel for channel in color)


def write_kml(output_kml: str | Path, *, image_href: str, extent: dict[str, float], name: str) -> Path:
    output_kml = Path(output_kml).resolve()
    output_kml.write_text(kml_document(image_href=image_href, extent=extent, name=name), encoding="utf-8")
    return output_kml


def kml_document(*, image_href: str, extent: dict[str, float], name: str) -> str:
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


def read_extent_from_vrt(vrt_file: Path) -> dict[str, float] | None:
    root = ET.parse(vrt_file).getroot()
    geo = root.findtext("GeoTransform")
    if geo is None:
        return None
    values = [float(value.strip()) for value in geo.split(",")]
    if len(values) != 6:
        return None
    origin_x, pixel_width, rot_x, origin_y, rot_y, pixel_height = values
    if rot_x != 0.0 or rot_y != 0.0:
        raise ValueError(f"Rotated GeoTransform is not supported: {vrt_file}")
    width = int(root.attrib["rasterXSize"])
    length = int(root.attrib["rasterYSize"])
    return ordered_extent(
        west=origin_x,
        east=origin_x + pixel_width * width,
        north=origin_y,
        south=origin_y + pixel_height * length,
    )


def read_extent_from_xml(xml_file: Path) -> dict[str, float] | None:
    root = ET.parse(xml_file).getroot()
    coord1 = component_by_name(root, "coordinate1")
    coord2 = component_by_name(root, "coordinate2")
    if coord1 is None or coord2 is None:
        return None
    x0 = component_property_float(coord1, "startingvalue")
    x1 = component_property_float(coord1, "endingvalue")
    y0 = component_property_float(coord2, "startingvalue")
    y1 = component_property_float(coord2, "endingvalue")
    if None in {x0, x1, y0, y1}:
        return None
    return ordered_extent(west=x0, east=x1, south=y1, north=y0)


def xml_property_value(root: ET.Element, name: str) -> str | None:
    for prop in root.findall(".//property"):
        if prop.attrib.get("name", "").lower() == name.lower():
            value = prop.findtext("value")
            if value is None and prop.text:
                value = prop.text.strip()
            return None if value is None else value.strip()
    return None


def component_by_name(root: ET.Element, name: str) -> ET.Element | None:
    for component in root.findall("component"):
        if component.attrib.get("name") == name:
            return component
    return None


def component_property_float(component: ET.Element, name: str) -> float | None:
    for prop in component.findall("property"):
        if prop.attrib.get("name") == name:
            value = prop.findtext("value")
            return None if value is None else float(value)
    return None


def ordered_extent(*, west: float, east: float, south: float, north: float) -> dict[str, float]:
    return {
        "west": min(float(west), float(east)),
        "east": max(float(west), float(east)),
        "south": min(float(south), float(north)),
        "north": max(float(south), float(north)),
    }


def render_png_with_colorbar(rgba, output_png: Path, *, cmap: Any, vmin: float, vmax: float) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "isce-geo-mpl"))
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8), dpi=150)
    ax.imshow(rgba)
    ax.set_axis_off()
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.035)
    fig.savefig(output_png, transparent=True, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def escape_xml(value: str) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def safe_output_name(value: str) -> str:
    return str(value).strip("/").replace("/", "_").replace(" ", "_")


def parse_percentile(value: str) -> tuple[float, float] | None:
    if value.lower() == "none":
        return None
    parts = [float(part.strip()) for part in value.split(",")]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Percentile must be LOW,HIGH or none")
    return parts[0], parts[1]


def expand_inputs(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            files.extend(Path(match) for match in matches)
        else:
            files.append(Path(pattern))
    return sorted(set(files))


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render geocoded ISCE .geo rasters to PNG, KML, or KMZ.",
    )
    parser.add_argument("inputs", nargs="+", help="Input .geo files, HDF5 packages, or shell globs.")
    parser.add_argument("-o", "--output-dir", default=None, help="Output directory.")
    parser.add_argument(
        "--format",
        choices=("png", "kml", "kmz"),
        default="kmz",
        help="Output type. kml/kmz also write PNG. Default: kmz",
    )
    parser.add_argument("--band", type=int, default=None, help="Zero-based band index.")
    parser.add_argument("--h5-product", default=None, help="Product alias to read from a topsApp HDF5 package. Default for .h5 inputs: wrapped_phase.")
    parser.add_argument("--h5-dataset", default=None, help="Exact HDF5 dataset path to read instead of a product alias.")
    parser.add_argument("--h5-group", default=None, help="HDF5 product group, usually geocoded or radar. Default: package product.")
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=None,
        help="Downsample HDF5 input before rendering. Use 0 or omit to keep all pixels.",
    )
    parser.add_argument(
        "--value-mode",
        choices=("auto", "real", "imag", "magnitude", "phase"),
        default="auto",
        help="How to render complex or multiband values. Default: auto",
    )
    parser.add_argument("--cmap", default=None, help="Matplotlib or insar_tools colormap name, e.g. cmy.")
    parser.add_argument(
        "--cpt",
        default=None,
        help="GMT .cpt colormap file or built-in alias, e.g. cmy. If vmin/vmax are omitted, CPT limits are used.",
    )
    parser.add_argument("--alpha", type=float, default=1.0, help="Overlay opacity. Default: 1.0")
    parser.add_argument(
        "--percentile",
        type=parse_percentile,
        default=(2.0, 98.0),
        help="Display percentile clip LOW,HIGH, or none. Default: 2,98",
    )
    parser.add_argument("--vmin", type=float, default=None, help="Display minimum.")
    parser.add_argument("--vmax", type=float, default=None, help="Display maximum.")
    parser.add_argument("--colorbar", action="store_true", help="Render PNG with colorbar.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    files = expand_inputs(args.inputs)
    if not files:
        print("ERROR: No input files found", file=sys.stderr)
        return 1
    if args.cpt:
        print(f"Using CPT colormap: {args.cpt} -> {resolve_cpt_path(args.cpt)}")

    status = 0
    for input_file in files:
        try:
            result = export_geo(
                input_file,
                output_dir=args.output_dir,
                format_name=args.format,
                band=args.band,
                value_mode=args.value_mode,
                cmap=args.cmap,
                cpt=args.cpt,
                alpha=args.alpha,
                percentile=args.percentile,
                vmin=args.vmin,
                vmax=args.vmax,
                colorbar=args.colorbar,
                h5_product=args.h5_product,
                h5_dataset=args.h5_dataset,
                h5_group=args.h5_group,
                max_pixels=args.max_pixels,
            )
            outputs = ", ".join(str(path) for path in result.values())
            print(f"{input_file} -> {outputs}")
        except Exception as exc:
            print(f"ERROR processing {input_file}: {exc}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
