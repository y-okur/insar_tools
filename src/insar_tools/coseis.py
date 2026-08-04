"""Notebook-friendly reader for ARIA COSEIS SAR NetCDF products."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import h5py
    import matplotlib.pyplot as plt
    import numpy as np


DATA_ROOT = "science/grids/data"
RADAR_METADATA_ROOT = "science/radarMetaData"


PRODUCT_LABELS = {
    "los_displacement": "LOS displacement",
    "coherence": "Filtered coherence",
    "unfiltered_coherence": "Unfiltered coherence",
    "amplitude": "Amplitude",
    "connected_components": "Connected components",
    "range_offsets": "Range offsets",
    "azimuth_offsets": "Azimuth offsets",
    "dense_offsets_snr": "Dense offsets SNR",
    "ionosphere": "Ionosphere phase correction",
    "ionosphere_burst_ramps": "Ionosphere burst ramps",
}


DEFAULT_PRODUCTS = (
    "los_displacement",
    "coherence",
    "unfiltered_coherence",
    "amplitude",
    "connected_components",
    "range_offsets",
    "azimuth_offsets",
    "dense_offsets_snr",
    "ionosphere",
    "ionosphere_burst_ramps",
)


class CoseisProduct:
    """Reader for ARIA COSEIS SAR geocoded interferogram NetCDF products."""

    def __init__(self, nc_path: str | Path) -> None:
        self.nc_path = Path(nc_path)
        self._info: dict[str, Any] | None = None

    @property
    def info(self) -> dict[str, Any]:
        if self._info is None:
            self._info = read_coseis_info(self.nc_path)
        return self._info

    def print_info(self) -> dict[str, Any]:
        return print_coseis_info(self.nc_path)

    def product_paths(self) -> dict[str, str]:
        return product_paths()

    def dataset_paths(self) -> list[str]:
        h5py, _, _ = _require_dependencies()
        paths: list[str] = []
        with h5py.File(self.nc_path, "r") as nc:

            def collect(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    paths.append(name)

            nc.visititems(collect)
        return paths

    def read_dataset(self, path: str, *, masked: bool = True) -> Any:
        h5py, _, _ = _require_dependencies()
        with h5py.File(self.nc_path, "r") as nc:
            data = nc[path][()]
            if masked and getattr(data, "ndim", 0) > 0:
                data = _apply_fill_value(data, nc[path].attrs.get("_FillValue"))
            return data

    def read_product(
        self,
        product: str,
        *,
        max_pixels: int | None = None,
        masked: bool = True,
    ) -> Any:
        h5py, _, _ = _require_dependencies()
        paths = product_paths()
        if product not in paths:
            valid = ", ".join(paths)
            raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")

        with h5py.File(self.nc_path, "r") as nc:
            path = paths[product]
            if path not in nc:
                raise KeyError(f"Dataset not found in COSEIS file: {path}")
            data, _ = _read_2d(nc[path], max_pixels=max_pixels)
            if masked:
                data = _apply_fill_value(data, nc[path].attrs.get("_FillValue"))
                if product == "connected_components":
                    data = _mask_connected_components(data)
            return data

    def product_info(self, product: str) -> dict[str, Any]:
        h5py, _, _ = _require_dependencies()
        paths = product_paths()
        if product not in paths:
            valid = ", ".join(paths)
            raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")

        with h5py.File(self.nc_path, "r") as nc:
            path = paths[product]
            if path not in nc:
                raise KeyError(f"Dataset not found in COSEIS file: {path}")
            dataset = nc[path]
            return {
                "product": product,
                "path": path,
                "label": PRODUCT_LABELS.get(product, product),
                "description": _read_attr(dataset.attrs.get("description")),
                "long_name": _read_attr(dataset.attrs.get("long_name")),
                "standard_name": _read_attr(dataset.attrs.get("standard_name")),
                "units": _read_attr(dataset.attrs.get("units")),
                "fill_value": _read_attr(dataset.attrs.get("_FillValue")),
            }

    def coordinates(self, product: str | None = None) -> tuple[Any, Any]:
        h5py, _, _ = _require_dependencies()
        paths = product_paths()
        if product is not None and product not in paths:
            valid = ", ".join(paths)
            raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")

        with h5py.File(self.nc_path, "r") as nc:
            dataset_path = paths[product] if product is not None else f"{DATA_ROOT}/amplitude"
            return _read_coordinates(nc, dataset_path)

    def extent(self, product: str | None = None) -> tuple[float, float, float, float]:
        _, _, np = _require_dependencies()
        lon, lat = self.coordinates(product)
        return (
            float(np.nanmin(lon)),
            float(np.nanmax(lon)),
            float(np.nanmin(lat)),
            float(np.nanmax(lat)),
        )

    def plot(
        self,
        products: list[str] | tuple[str, ...] = DEFAULT_PRODUCTS,
        *,
        max_pixels: int | None = 1_500_000,
        figsize: tuple[float, float] | None = None,
        percentile: tuple[float, float] = (2, 98),
        vmin: float | None = None,
        vmax: float | None = None,
        color_limits: dict[str, tuple[float | None, float | None]] | None = None,
        cmap_components: str = "tab20",
        colorbar_shrink: float = 0.82,
        mask_by_coherence: bool = False,
        coherence_mask_threshold: float = 0.3,
        coherence_mask_product: str = "coherence",
        mask_by_connected_component: bool = False,
        connected_component_mask_ids: tuple[int, ...] = (0,),
        mask_offsets_by_quality: bool = False,
        offset_snr_min: float = 5.0,
        offset_coherence_min: float = 0.4,
    ):
        return plot_coseis_products(
            self.nc_path,
            products=products,
            max_pixels=max_pixels,
            figsize=figsize,
            percentile=percentile,
            vmin=vmin,
            vmax=vmax,
            color_limits=color_limits,
            cmap_components=cmap_components,
            colorbar_shrink=colorbar_shrink,
            mask_by_coherence=mask_by_coherence,
            coherence_mask_threshold=coherence_mask_threshold,
            coherence_mask_product=coherence_mask_product,
            mask_by_connected_component=mask_by_connected_component,
            connected_component_mask_ids=connected_component_mask_ids,
            mask_offsets_by_quality=mask_offsets_by_quality,
            offset_snr_min=offset_snr_min,
            offset_coherence_min=offset_coherence_min,
        )

    def write_geotiff(
        self,
        product: str,
        output_path: str | Path,
        *,
        max_pixels: int | None = None,
        dtype: str = "float32",
        nodata: float | int | None = None,
        creation_options: list[str] | tuple[str, ...] = (
            "COMPRESS=DEFLATE",
            "TILED=YES",
        ),
    ) -> Path:
        return write_coseis_product_geotiff(
            self.nc_path,
            product,
            output_path,
            max_pixels=max_pixels,
            dtype=dtype,
            nodata=nodata,
            creation_options=creation_options,
        )


def product_paths() -> dict[str, str]:
    return {
        "los_displacement": f"{DATA_ROOT}/losDisplacement",
        "coherence": f"{DATA_ROOT}/coherence",
        "unfiltered_coherence": f"{DATA_ROOT}/unfilteredCoherence",
        "amplitude": f"{DATA_ROOT}/amplitude",
        "connected_components": f"{DATA_ROOT}/connectedComponents",
        "range_offsets": f"{DATA_ROOT}/rangePixelOffsets",
        "azimuth_offsets": f"{DATA_ROOT}/azimuthPixelOffsets",
        "dense_offsets_snr": f"{DATA_ROOT}/denseOffsetsSNR",
        "ionosphere": "science/grids/corrections/derived/ionosphere/ionosphere",
        "ionosphere_burst_ramps": (
            "science/grids/corrections/derived/ionosphereBurstRamps/"
            "ionosphereBurstRamps"
        ),
    }


def read_coseis_info(nc_path: str | Path) -> dict[str, Any]:
    h5py, _, _ = _require_dependencies()
    with h5py.File(nc_path, "r") as nc:
        grids = nc.get("science/grids")
        info = {
            "path": str(Path(nc_path)),
            "product_type": _read_attr(nc.attrs.get("product_type")),
            "title": _read_attr(nc.attrs.get("title")),
            "source": _read_attr(nc.attrs.get("source")),
            "reference_scenes": _read_attr(grids.attrs.get("reference_scenes"))
            if grids
            else None,
            "secondary_scenes": _read_attr(grids.attrs.get("secondary_scenes"))
            if grids
            else None,
            "output_resolution": _read_attr(grids.attrs.get("output_resolution"))
            if grids
            else None,
            "dense_offsets": _read_attr(grids.attrs.get("dense_offsets"))
            if grids
            else None,
            "estimate_ionosphere_delay": _read_attr(
                grids.attrs.get("estimate_ionosphere_delay")
            )
            if grids
            else None,
            "mean_filtered_coherence_with_water_mask": _read_attr(
                nc.attrs.get("mean_filtered_coherence_with_water_mask")
            ),
            "mean_incidence_angle": _read_attr(nc.attrs.get("mean_incidence_angle")),
            "mean_azimuth_angle": _read_attr(nc.attrs.get("mean_azimuth_angle")),
            "mean_parallel_baseline": _read_attr(
                nc.attrs.get("mean_parallel_baseline")
            ),
            "mean_perpendicular_baseline": _read_attr(
                nc.attrs.get("mean_perpendicular_baseline")
            ),
            "product_geometry_wkt": _read_attr(nc.attrs.get("product_geometry_wkt")),
        }
        for key, path in {
            "wavelength": f"{RADAR_METADATA_ROOT}/wavelength",
            "center_frequency": f"{RADAR_METADATA_ROOT}/centerFrequency",
            "unwrap_method": f"{RADAR_METADATA_ROOT}/unwrapMethod",
            "reference_orbit_type": (
                f"{RADAR_METADATA_ROOT}/inputSLC/reference/orbitType"
            ),
            "secondary_orbit_type": (
                f"{RADAR_METADATA_ROOT}/inputSLC/secondary/orbitType"
            ),
        }.items():
            if path in nc:
                info[key] = _read_value(nc[path])
        return info


def print_coseis_info(nc_path: str | Path) -> dict[str, Any]:
    info = read_coseis_info(nc_path)
    for key, value in info.items():
        print(f"{key}: {value}")
    return info


def _colorbar_label(product: str, product_info: dict[str, Any]) -> str:
    units = product_info.get("units")
    if isinstance(units, bytes):
        units = units.decode("utf-8")
    if product == "connected_components":
        return "component id"
    if units and str(units).lower() != "unitless":
        return str(units)
    return ""


def plot_coseis_products(
    nc_path: str | Path,
    products: list[str] | tuple[str, ...] = DEFAULT_PRODUCTS,
    *,
    max_pixels: int | None = 1_500_000,
    figsize: tuple[float, float] | None = None,
    percentile: tuple[float, float] = (2, 98),
    vmin: float | None = None,
    vmax: float | None = None,
    color_limits: dict[str, tuple[float | None, float | None]] | None = None,
    cmap_components: str = "tab20",
    colorbar_shrink: float = 0.82,
    mask_by_coherence: bool = False,
    coherence_mask_threshold: float = 0.3,
    coherence_mask_product: str = "coherence",
    mask_by_connected_component: bool = False,
    connected_component_mask_ids: tuple[int, ...] = (0,),
    mask_offsets_by_quality: bool = False,
    offset_snr_min: float = 5.0,
    offset_coherence_min: float = 0.4,
):
    _, plt, np = _require_dependencies()
    paths = product_paths()
    missing = [product for product in products if product not in paths]
    if missing:
        valid = ", ".join(paths)
        raise ValueError(f"Unknown products {missing!r}. Use one of: {valid}")

    product_count = len(products)
    cols = min(3, product_count)
    rows = int(np.ceil(product_count / cols))
    figsize = figsize or (5.2 * cols, 4.4 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()

    product_reader = CoseisProduct(nc_path)
    title = product_reader.info.get("title") or Path(nc_path).name
    coherence_mask = None
    if mask_by_coherence:
        coherence_mask = _coherence_mask(
            product_reader,
            max_pixels=max_pixels,
            threshold=coherence_mask_threshold,
            coherence_product=coherence_mask_product,
        )
    component_mask = None
    if mask_by_connected_component:
        component_mask = _connected_component_mask(
            product_reader,
            max_pixels=max_pixels,
            mask_ids=connected_component_mask_ids,
        )

    for ax, product in zip(axes_flat, products):
        product_info = product_reader.product_info(product)
        data = product_reader.read_product(product, max_pixels=max_pixels)
        if coherence_mask is not None:
            data = _apply_optional_mask(data, coherence_mask)
        if component_mask is not None:
            data = _apply_optional_mask(data, component_mask)
        if mask_offsets_by_quality and product in {"range_offsets", "azimuth_offsets"}:
            data = _mask_offsets_by_quality(
                product_reader,
                data,
                max_pixels=max_pixels,
                snr_min=offset_snr_min,
                coherence_min=offset_coherence_min,
            )
        extent = product_reader.extent(product)
        image_kwargs = _image_kwargs(
            product,
            data,
            percentile,
            color_limit=_product_color_limit(
                product,
                vmin=vmin,
                vmax=vmax,
                color_limits=color_limits,
            ),
            cmap_components=cmap_components,
        )
        ticks = image_kwargs.pop("ticks", None)
        image = ax.imshow(
            data,
            extent=extent,
            origin="upper",
            interpolation="nearest",
            **image_kwargs,
        )
        ax.set_title(PRODUCT_LABELS.get(product, product))
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        colorbar_kwargs = {
            "ax": ax,
            "shrink": colorbar_shrink,
            "label": _colorbar_label(product, product_info),
        }
        if ticks is not None:
            colorbar_kwargs["ticks"] = ticks
        fig.colorbar(image, **colorbar_kwargs)

    for ax in axes_flat[product_count:]:
        ax.axis("off")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return fig, axes


def write_coseis_product_geotiff(
    nc_path: str | Path,
    product: str,
    output_path: str | Path,
    *,
    max_pixels: int | None = None,
    dtype: str = "float32",
    nodata: float | int | None = None,
    creation_options: list[str] | tuple[str, ...] = ("COMPRESS=DEFLATE", "TILED=YES"),
) -> Path:
    h5py, _, np = _require_dependencies()
    gdal, osr = _require_gdal()
    paths = product_paths()
    if product not in paths:
        valid = ", ".join(paths)
        raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")

    output_path = Path(output_path)
    if output_path.suffix.lower() not in {".tif", ".tiff"}:
        output_path = output_path.with_suffix(".tif")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(nc_path, "r") as nc:
        dataset = nc[paths[product]]
        data, stride = _read_2d(dataset, max_pixels=max_pixels)
        data = _apply_fill_value(data, dataset.attrs.get("_FillValue"))
        if product == "connected_components":
            data = _mask_connected_components(data)
        lon, lat = _read_coordinates(nc, paths[product], stride=stride)

    if lat[0] < lat[-1]:
        data = np.flipud(data)
        lat = lat[::-1]

    fill = np.nan if nodata is None and np.issubdtype(np.dtype(dtype), np.floating) else nodata
    if fill is not None:
        data = np.where(np.isfinite(data), data, fill)
    output_data = data.astype(dtype, copy=False)

    left, right = _coordinate_outer_edges(lon)
    top, bottom = _coordinate_outer_edges(lat)
    x_size = (right - left) / output_data.shape[1]
    y_size = (top - bottom) / output_data.shape[0]

    driver = gdal.GetDriverByName("GTiff")
    if driver is None:
        raise RuntimeError("GDAL was found, but the GTiff driver is unavailable")
    dataset = driver.Create(
        str(output_path),
        output_data.shape[1],
        output_data.shape[0],
        1,
        _gdal_dtype(dtype),
        options=list(creation_options),
    )
    if dataset is None:
        raise RuntimeError("GDAL could not create the GeoTIFF")

    dataset.SetGeoTransform((left, x_size, 0.0, top, 0.0, -abs(y_size)))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(4326)
    dataset.SetProjection(srs.ExportToWkt())
    dataset.SetMetadataItem("PRODUCT", product)
    band = dataset.GetRasterBand(1)
    band.WriteArray(output_data)
    if fill is not None:
        band.SetNoDataValue(float(fill))
    band.FlushCache()
    dataset = None
    return output_path


def _read_2d(dataset: "h5py.Dataset", *, max_pixels: int | None) -> tuple[Any, int]:
    _, _, np = _require_dependencies()
    if dataset.ndim != 2:
        return dataset[()], 1

    rows, cols = dataset.shape
    if max_pixels is None:
        return dataset[()], 1

    stride = max(1, int(np.ceil(np.sqrt((rows * cols) / max_pixels))))
    return dataset[::stride, ::stride], stride


def _read_coordinates(
    nc: "h5py.File",
    dataset_path: str,
    *,
    stride: int = 1,
) -> tuple[Any, Any]:
    parent = dataset_path.rsplit("/", 1)[0]
    lon_path = f"{parent}/longitude"
    lat_path = f"{parent}/latitude"
    if lon_path not in nc or lat_path not in nc:
        lon_path = f"{DATA_ROOT}/longitude"
        lat_path = f"{DATA_ROOT}/latitude"
    return nc[lon_path][::stride], nc[lat_path][::stride]


def _apply_fill_value(data: Any, fill_value: Any) -> Any:
    _, _, np = _require_dependencies()
    data = np.asarray(data)
    if data.dtype.kind in {"S", "U", "O"}:
        return data

    output = data.astype(float, copy=False)
    fill = _first_attr_value(fill_value)
    if fill is None:
        return output
    if np.isfinite(fill):
        output = np.where(output == fill, np.nan, output)
    return output


def _mask_connected_components(data: Any) -> Any:
    _, _, np = _require_dependencies()
    data = np.asarray(data, dtype=float)
    return np.where(data >= 0, data, np.nan)


def _coherence_mask(
    product_reader: CoseisProduct,
    *,
    max_pixels: int | None,
    threshold: float,
    coherence_product: str,
) -> Any:
    _, _, np = _require_dependencies()
    coherence = product_reader.read_product(coherence_product, max_pixels=max_pixels)
    return np.isfinite(coherence) & (coherence >= threshold)


def _connected_component_mask(
    product_reader: CoseisProduct,
    *,
    max_pixels: int | None,
    mask_ids: tuple[int, ...],
) -> Any:
    _, _, np = _require_dependencies()
    components = product_reader.read_product("connected_components", max_pixels=max_pixels)
    valid = np.isfinite(components)
    component_ids = np.full(components.shape, -999999, dtype=int)
    component_ids[valid] = components[valid].astype(int)
    return valid & ~np.isin(component_ids, mask_ids)


def _apply_optional_mask(data: Any, mask: Any) -> Any:
    _, _, np = _require_dependencies()
    if getattr(data, "shape", None) != getattr(mask, "shape", None):
        return data
    return np.where(mask, data, np.nan)


def _image_kwargs(
    product: str,
    data: Any,
    percentile: tuple[float, float],
    *,
    color_limit: tuple[float | None, float | None] | None,
    cmap_components: str,
) -> dict[str, Any]:
    _, plt, np = _require_dependencies()
    if product in {"coherence", "unfiltered_coherence"}:
        limits = color_limit or (0, 1)
        return {"cmap": "viridis", "vmin": limits[0], "vmax": limits[1]}
    if product in {"dense_offsets_snr", "amplitude"}:
        valid = data[np.isfinite(data)]
        auto_vmax = float(np.nanpercentile(valid, 98)) if valid.size else 1.0
        limits = color_limit or (0, auto_vmax)
        return {"cmap": "magma", "vmin": limits[0], "vmax": limits[1]}
    if product == "connected_components":
        cmap, norm, ticks = _component_colormap(data, cmap_components)
        return {"cmap": cmap, "norm": norm, "ticks": ticks}

    if color_limit is not None:
        plot_vmin, plot_vmax = color_limit
    else:
        valid = data[np.isfinite(data)]
        if valid.size:
            auto_vmin, auto_vmax = np.nanpercentile(valid, percentile)
            limit = max(abs(float(auto_vmin)), abs(float(auto_vmax)))
        else:
            limit = 1.0
        plot_vmin, plot_vmax = -limit, limit
    return {"cmap": "RdBu_r", "vmin": plot_vmin, "vmax": plot_vmax}


def _product_color_limit(
    product: str,
    *,
    vmin: float | None,
    vmax: float | None,
    color_limits: dict[str, tuple[float | None, float | None]] | None,
) -> tuple[float | None, float | None] | None:
    if color_limits and product in color_limits:
        return color_limits[product]
    if vmin is not None or vmax is not None:
        return vmin, vmax
    return None


def _mask_offsets_by_quality(
    product_reader: CoseisProduct,
    data: Any,
    *,
    max_pixels: int | None,
    snr_min: float,
    coherence_min: float,
) -> Any:
    _, _, np = _require_dependencies()
    snr = product_reader.read_product("dense_offsets_snr", max_pixels=max_pixels)
    coherence = product_reader.read_product("coherence", max_pixels=max_pixels)
    if snr.shape != data.shape or coherence.shape != data.shape:
        return data

    quality_mask = (
        np.isfinite(data)
        & np.isfinite(snr)
        & np.isfinite(coherence)
        & (snr >= snr_min)
        & (coherence >= coherence_min)
    )
    return np.where(quality_mask, data, np.nan)


def _component_colormap(data: Any, cmap_name: str):
    _, plt, np = _require_dependencies()
    from matplotlib.colors import BoundaryNorm

    components = np.unique(np.asarray(data))
    components = components[np.isfinite(components)]
    if components.size == 0:
        cmap = plt.get_cmap(cmap_name, 1)
        return cmap, BoundaryNorm([-0.5, 0.5], cmap.N), [0]

    components = np.sort(components.astype(int))
    lower = components - 0.5
    upper = components[-1] + 0.5
    boundaries = np.concatenate([lower, [upper]])
    cmap = plt.get_cmap(cmap_name, max(1, len(components)))
    norm = BoundaryNorm(boundaries, cmap.N)
    return cmap, norm, _component_ticks(components)


def _component_ticks(components: Any, max_ticks: int = 12) -> list[int]:
    _, _, np = _require_dependencies()
    if len(components) <= max_ticks:
        return [int(value) for value in components]
    indices = np.linspace(0, len(components) - 1, max_ticks, dtype=int)
    return [int(components[index]) for index in np.unique(indices)]


def _coordinate_outer_edges(values: Any) -> tuple[float, float]:
    _, _, np = _require_dependencies()
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return float(values[0] - 0.5), float(values[0] + 0.5)
    spacing_start = values[1] - values[0]
    spacing_end = values[-1] - values[-2]
    return float(values[0] - spacing_start / 2), float(values[-1] + spacing_end / 2)


def _read_value(dataset: "h5py.Dataset") -> Any:
    return _decode_value(dataset[()])


def _read_attr(value: Any) -> Any:
    return _decode_value(value)


def _decode_value(value: Any) -> Any:
    _, _, np = _require_dependencies()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            decoded = [_decode_value(item) for item in value.tolist()]
        else:
            decoded = value.tolist()
        if len(decoded) == 1:
            return decoded[0]
        return decoded
    return value


def _first_attr_value(value: Any) -> float | None:
    _, _, np = _require_dependencies()
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return None
    try:
        return float(arr.ravel()[0])
    except (TypeError, ValueError):
        return None


def _gdal_dtype(dtype: str) -> int:
    gdal, _ = _require_gdal()
    dtype_map = {
        "byte": gdal.GDT_Byte,
        "uint8": gdal.GDT_Byte,
        "int16": gdal.GDT_Int16,
        "uint16": gdal.GDT_UInt16,
        "int32": gdal.GDT_Int32,
        "uint32": gdal.GDT_UInt32,
        "float32": gdal.GDT_Float32,
        "float64": gdal.GDT_Float64,
    }
    dtype_key = dtype.lower()
    if dtype_key not in dtype_map:
        valid = ", ".join(dtype_map)
        raise ValueError(f"Unsupported GeoTIFF dtype {dtype!r}. Use one of: {valid}")
    return dtype_map[dtype_key]


def _require_dependencies():
    try:
        import h5py
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "COSEIS product support requires h5py, matplotlib, and numpy."
        ) from exc
    return h5py, plt, np


def _require_gdal():
    try:
        from osgeo import gdal, osr
    except ImportError as exc:
        raise ImportError(
            "GeoTIFF export requires GDAL with Python bindings. In the insar_tools "
            "conda environment, install it with: conda env update -f environment.yml"
        ) from exc
    gdal.UseExceptions()
    return gdal, osr
