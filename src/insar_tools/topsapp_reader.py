"""Notebook-friendly reader for insar-package-topsapp HDF5 products."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from insar_tools.colormaps import get_colormap, is_builtin_colormap

if TYPE_CHECKING:
    import h5py
    import matplotlib.pyplot as plt
    import numpy as np


DEFAULT_PRODUCTS = (
    "wrapped_phase",
    "unwrapped_phase",
    "coherence",
    "los_incidence",
    "range_offsets",
    "azimuth_offsets",
)


PRODUCT_LABELS = {
    "wrapped_phase": "Filtered wrapped phase",
    "unfiltered_wrapped_phase": "Wrapped phase",
    "original_wrapped_phase": "Original wrapped phase",
    "unwrapped_phase": "Unwrapped phase",
    "unwrapped_amplitude": "Unwrapped amplitude",
    "coherence": "Coherence",
    "correlation_amplitude": "Correlation amplitude",
    "phase_sigma": "Phase sigma / coherence",
    "los_incidence": "Incidence angle",
    "los_azimuth": "LOS azimuth angle",
    "range_offsets": "Range offsets",
    "azimuth_offsets": "Azimuth offsets",
    "filtered_range_offsets": "Filtered range offsets",
    "filtered_azimuth_offsets": "Filtered azimuth offsets",
    "range_offsets_m": "Range offsets",
    "azimuth_offsets_m": "Azimuth offsets",
    "filtered_range_offsets_m": "Filtered range offsets",
    "filtered_azimuth_offsets_m": "Filtered azimuth offsets",
    "dense_offsets_snr": "Dense offsets SNR",
    "dense_offsets_covariance_1": "Dense offsets covariance 1",
    "dense_offsets_covariance_2": "Dense offsets covariance 2",
    "dense_offsets_covariance_3": "Dense offsets covariance 3",
    "ionosphere": "Ionosphere phase",
    "dem": "DEM",
    "connected_components": "Connected components",
}


PRODUCT_UNITS = {
    "wrapped_phase": "rad",
    "unfiltered_wrapped_phase": "rad",
    "original_wrapped_phase": "rad",
    "unwrapped_phase": "rad",
    "coherence": "",
    "correlation_amplitude": "",
    "phase_sigma": "",
    "los_incidence": "deg",
    "los_azimuth": "deg",
    "range_offsets": "pixels",
    "azimuth_offsets": "pixels",
    "filtered_range_offsets": "pixels",
    "filtered_azimuth_offsets": "pixels",
    "range_offsets_m": "m",
    "azimuth_offsets_m": "m",
    "filtered_range_offsets_m": "m",
    "filtered_azimuth_offsets_m": "m",
    "dense_offsets_snr": "",
    "ionosphere": "rad",
    "dem": "m",
    "connected_components": "component id",
}


PRODUCT_SPECS = {
    "wrapped_phase": {
        "dataset": "filt_topophase.flat.geo",
        "radar_dataset": "filt_topophase.flat",
        "value_mode": "phase",
    },
    "unfiltered_wrapped_phase": {
        "dataset": "topophase.flat.geo",
        "radar_dataset": "topophase.flat",
        "value_mode": "phase",
    },
    "original_wrapped_phase": {
        "dataset": "topophase_ori.flat.geo",
        "radar_dataset": "topophase_ori.flat",
        "value_mode": "phase",
    },
    "unwrapped_phase": {
        "dataset": "filt_topophase.unw.geo",
        "radar_dataset": "filt_topophase.unw",
        "band": 1,
        "value_mode": "real",
    },
    "unwrapped_amplitude": {
        "dataset": "filt_topophase.unw.geo",
        "radar_dataset": "filt_topophase.unw",
        "band": 0,
        "value_mode": "real",
    },
    "coherence": {
        "dataset": "topophase.cor.geo",
        "radar_dataset": "topophase.cor",
        "band": 1,
        "value_mode": "real",
    },
    "correlation_amplitude": {
        "dataset": "topophase.cor.geo",
        "radar_dataset": "topophase.cor",
        "band": 0,
        "value_mode": "real",
    },
    "phase_sigma": {
        "dataset": "phsig.cor.geo",
        "radar_dataset": "phsig.cor",
        "value_mode": "real",
    },
    "los_incidence": {
        "dataset": "los.rdr.geo",
        "radar_dataset": "los.rdr",
        "band": 0,
        "value_mode": "real",
    },
    "los_azimuth": {
        "dataset": "los.rdr.geo",
        "radar_dataset": "los.rdr",
        "band": 1,
        "value_mode": "real",
    },
    "range_offsets": {
        "dataset": "dense_offsets.bil.geo",
        "radar_dataset": "dense_offsets.bil",
        "band": 1,
        "value_mode": "real",
    },
    "azimuth_offsets": {
        "dataset": "dense_offsets.bil.geo",
        "radar_dataset": "dense_offsets.bil",
        "band": 0,
        "value_mode": "real",
    },
    "filtered_range_offsets": {
        "dataset": "filt_dense_offsets.bil.geo",
        "radar_dataset": "filt_dense_offsets.bil",
        "band": 1,
        "value_mode": "real",
    },
    "filtered_azimuth_offsets": {
        "dataset": "filt_dense_offsets.bil.geo",
        "radar_dataset": "filt_dense_offsets.bil",
        "band": 0,
        "value_mode": "real",
    },
    "range_offsets_m": {
        "dataset": "dense_offsets_m.bil.geo",
        "radar_dataset": "dense_offsets_m.bil",
        "band": 1,
        "value_mode": "real",
    },
    "azimuth_offsets_m": {
        "dataset": "dense_offsets_m.bil.geo",
        "radar_dataset": "dense_offsets_m.bil",
        "band": 0,
        "value_mode": "real",
    },
    "filtered_range_offsets_m": {
        "dataset": "filt_dense_offsets_m.bil.geo",
        "radar_dataset": "filt_dense_offsets_m.bil",
        "band": 1,
        "value_mode": "real",
    },
    "filtered_azimuth_offsets_m": {
        "dataset": "filt_dense_offsets_m.bil.geo",
        "radar_dataset": "filt_dense_offsets_m.bil",
        "band": 0,
        "value_mode": "real",
    },
    "dense_offsets_snr": {
        "dataset": "dense_offsets_snr.bil.geo",
        "radar_dataset": "dense_offsets_snr.bil",
        "value_mode": "real",
    },
    "dense_offsets_covariance_1": {
        "dataset": "dense_offsets_cov.bil.geo",
        "radar_dataset": "dense_offsets_cov.bil",
        "band": 0,
        "value_mode": "real",
    },
    "dense_offsets_covariance_2": {
        "dataset": "dense_offsets_cov.bil.geo",
        "radar_dataset": "dense_offsets_cov.bil",
        "band": 1,
        "value_mode": "real",
    },
    "dense_offsets_covariance_3": {
        "dataset": "dense_offsets_cov.bil.geo",
        "radar_dataset": "dense_offsets_cov.bil",
        "band": 2,
        "value_mode": "real",
    },
    "ionosphere": {
        "dataset": "topophase.ion.geo",
        "radar_dataset": "topophase.ion",
        "value_mode": "real",
    },
    "dem": {
        "dataset": "dem.crop",
        "radar_dataset": "dem.crop",
        "group": "auxiliary",
        "value_mode": "real",
    },
    "connected_components": {
        "dataset": "filt_topophase.unw.conncomp",
        "radar_dataset": "filt_topophase.unw.conncomp",
        "value_mode": "real",
    },
}


class TopsAppProduct:
    """Reader for HDF5 packages created by ``insar-package-topsapp``."""

    def __init__(self, h5_path: str | Path, *, group: str | None = None) -> None:
        self.h5_path = Path(h5_path)
        self.group = group or default_topsapp_group(self.h5_path)
        self._info: dict[str, Any] | None = None

    @property
    def info(self) -> dict[str, Any]:
        if self._info is None:
            self._info = read_topsapp_info(self.h5_path)
        return self._info

    def print_info(self) -> dict[str, Any]:
        return print_topsapp_info(self.h5_path)

    def product_paths(self, *, group: str | None = None) -> dict[str, str]:
        return topsapp_product_paths(self.h5_path, group=group or self.group)

    def dataset_paths(self) -> list[str]:
        h5py, _, _ = _require_dependencies()
        paths: list[str] = []
        with h5py.File(self.h5_path, "r") as h5:

            def collect(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    paths.append(name)

            h5.visititems(collect)
        return paths

    def read_dataset(self, path: str, *, max_pixels: int | None = None) -> Any:
        h5py, _, _ = _require_dependencies()
        with h5py.File(self.h5_path, "r") as h5:
            data, _ = _read_dataset_2d_or_3d(h5[path], max_pixels=max_pixels)
            return data

    def read_product(
        self,
        product: str,
        *,
        group: str | None = None,
        band: int | None = None,
        value_mode: str | None = None,
        max_pixels: int | None = None,
        masked: bool = True,
    ) -> Any:
        h5py, _, _ = _require_dependencies()
        group_name = group or self.group
        with h5py.File(self.h5_path, "r") as h5:
            path, spec = _resolve_product_path(h5, product, group_name)
            dataset = h5[path]
            data, _ = _read_dataset_2d_or_3d(dataset, max_pixels=max_pixels)
            selected_band = band if band is not None else spec.get("band")
            if getattr(data, "ndim", 0) == 3:
                if selected_band is None:
                    selected_band = 0
                data = data[selected_band]
            mode = value_mode or spec.get("value_mode", "auto")
            data = _prepare_values(data, value_mode=mode)
            if masked:
                data = _mask_invalid(data, product)
            return data

    def product_info(self, product: str, *, group: str | None = None) -> dict[str, Any]:
        h5py, _, _ = _require_dependencies()
        group_name = group or self.group
        with h5py.File(self.h5_path, "r") as h5:
            path, spec = _resolve_product_path(h5, product, group_name)
            dataset = h5[path]
            return {
                "product": product,
                "path": path,
                "label": PRODUCT_LABELS.get(product, product),
                "units": PRODUCT_UNITS.get(product, ""),
                "group": group_name,
                "source_path": _read_attr(dataset.attrs.get("source_path")),
                "shape": dataset.shape,
                "dtype": str(dataset.dtype),
                "band": spec.get("band"),
                "value_mode": spec.get("value_mode", "auto"),
                "extent": _dataset_extent(dataset),
            }

    def extent(self, product: str, *, group: str | None = None) -> tuple[float, float, float, float]:
        h5py, _, _ = _require_dependencies()
        group_name = group or self.group
        with h5py.File(self.h5_path, "r") as h5:
            path, _ = _resolve_product_path(h5, product, group_name)
            extent = _dataset_extent(h5[path])
            if extent is not None:
                return extent
            shape = h5[path].shape[-2:]
            return (0.0, float(shape[1]), float(shape[0]), 0.0)

    def plot(
        self,
        products: list[str] | tuple[str, ...] = DEFAULT_PRODUCTS,
        *,
        group: str | None = None,
        max_pixels: int | None = 1_500_000,
        figsize: tuple[float, float] | None = None,
        percentile: tuple[float, float] = (2, 98),
        color_limits: dict[str, tuple[float | None, float | None]] | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        cmap_phase: str = "twilight",
        cmap_default: str = "viridis",
        cmap_offsets: str = "RdBu_r",
        cmap_components: str = "tab20",
        colorbar_shrink: float = 0.82,
        interpolation: str = "nearest",
        wrap: bool | list[str] | tuple[str, ...] | set[str] = False,
    ):
        return plot_topsapp_products(
            self.h5_path,
            products=products,
            group=group or self.group,
            max_pixels=max_pixels,
            figsize=figsize,
            percentile=percentile,
            color_limits=color_limits,
            vmin=vmin,
            vmax=vmax,
            cmap_phase=cmap_phase,
            cmap_default=cmap_default,
            cmap_offsets=cmap_offsets,
            cmap_components=cmap_components,
            colorbar_shrink=colorbar_shrink,
            interpolation=interpolation,
            wrap=wrap,
        )


def topsapp_product_paths(h5_path: str | Path, *, group: str | None = None) -> dict[str, str]:
    h5py, _, _ = _require_dependencies()
    group = group or default_topsapp_group(h5_path)
    paths: dict[str, str] = {}
    with h5py.File(h5_path, "r") as h5:
        for product in PRODUCT_SPECS:
            try:
                path, _ = _resolve_product_path(h5, product, group)
            except KeyError:
                continue
            paths[product] = path
    return paths


def read_topsapp_info(h5_path: str | Path) -> dict[str, Any]:
    h5py, _, _ = _require_dependencies()
    with h5py.File(h5_path, "r") as h5:
        products = h5.get("products")
        groups = sorted(products.keys()) if products is not None else []
        info = {
            "path": str(Path(h5_path)),
            "package_type": _read_attr(h5.attrs.get("package_type")),
            "package_product": _read_attr(h5.attrs.get("package_product")),
            "created_utc": _read_attr(h5.attrs.get("created_utc")),
            "source_run_dir": _read_attr(h5.attrs.get("source_run_dir")),
            "compression": _read_attr(h5.attrs.get("compression")),
            "groups": groups,
            "dataset_count": _dataset_count(h5),
        }
        for key, value in h5.attrs.items():
            info.setdefault(key, _read_attr(value))
        for group in groups:
            info[f"{group}_products"] = len(_dataset_paths_under(h5, f"products/{group}"))
        return info


def default_topsapp_group(h5_path: str | Path) -> str:
    h5py, _, _ = _require_dependencies()
    with h5py.File(h5_path, "r") as h5:
        package_product = _read_attr(h5.attrs.get("package_product"))
        products = h5.get("products")
        groups = set(products.keys()) if products is not None else set()
    if package_product in groups:
        return str(package_product)
    if "geocoded" in groups:
        return "geocoded"
    if "radar" in groups:
        return "radar"
    if "auxiliary" in groups:
        return "auxiliary"
    return "geocoded"


def print_topsapp_info(h5_path: str | Path) -> dict[str, Any]:
    info = read_topsapp_info(h5_path)
    for key, value in info.items():
        print(f"{key}: {value}")
    return info


def plot_topsapp_products(
    h5_path: str | Path,
    products: list[str] | tuple[str, ...] = DEFAULT_PRODUCTS,
    *,
    group: str = "geocoded",
    max_pixels: int | None = 1_500_000,
    figsize: tuple[float, float] | None = None,
    percentile: tuple[float, float] = (2, 98),
    color_limits: dict[str, tuple[float | None, float | None]] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap_phase: str = "twilight",
    cmap_default: str = "viridis",
    cmap_offsets: str = "RdBu_r",
    cmap_components: str = "tab20",
    colorbar_shrink: float = 0.82,
    interpolation: str = "nearest",
    wrap: bool | list[str] | tuple[str, ...] | set[str] = False,
):
    _, plt, np = _require_dependencies()
    reader = TopsAppProduct(h5_path, group=group)
    product_count = len(products)
    cols = min(3, product_count)
    rows = int(np.ceil(product_count / cols))
    figsize = figsize or (5.2 * cols, 4.4 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    axes_flat = axes.ravel()

    for ax, product in zip(axes_flat, products):
        data = reader.read_product(product, group=group, max_pixels=max_pixels)
        wrapped_for_plot = _should_wrap_product(product, wrap)
        if wrapped_for_plot:
            data = _wrap_phase(data)
        extent = reader.extent(product, group=group)
        image_kwargs = _image_kwargs(
            product,
            data,
            percentile=percentile,
            color_limit=(-math.pi, math.pi) if wrapped_for_plot else _product_color_limit(product, vmin=vmin, vmax=vmax, color_limits=color_limits),
            cmap_phase=cmap_phase,
            cmap_default=cmap_default,
            cmap_offsets=cmap_offsets,
            cmap_components=cmap_components,
        )
        ticks = image_kwargs.pop("ticks", None)
        image = ax.imshow(data, extent=extent, origin="upper", interpolation=interpolation, **image_kwargs)
        title = PRODUCT_LABELS.get(product, product)
        if wrapped_for_plot and product not in {"wrapped_phase", "unfiltered_wrapped_phase", "original_wrapped_phase"}:
            title = f"Wrapped {title.lower()}"
        ax.set_title(title)
        if group == "geocoded" and _has_geographic_extent(extent):
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
        else:
            ax.set_xlabel("Range pixel")
            ax.set_ylabel("Azimuth line")
        colorbar_kwargs = {
            "ax": ax,
            "shrink": colorbar_shrink,
            "label": PRODUCT_UNITS.get(product, ""),
        }
        if ticks is not None:
            colorbar_kwargs["ticks"] = ticks
        fig.colorbar(image, **colorbar_kwargs)

    for ax in axes_flat[product_count:]:
        ax.axis("off")
    title = reader.info.get("package_type") or Path(h5_path).name
    fig.suptitle(f"{title} ({group})", y=1.02)
    fig.tight_layout()
    return fig, axes


def _resolve_product_path(h5: "h5py.File", product: str, group: str) -> tuple[str, dict[str, Any]]:
    if product in h5:
        return product, {}
    if product.startswith("products/") and product in h5:
        return product, {}
    specs = PRODUCT_SPECS
    if product not in specs:
        valid = ", ".join(sorted(specs))
        raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")

    spec = dict(specs[product])
    group_name = spec.get("group", group)
    if group_name == "radar":
        dataset = spec.get("radar_dataset", spec["dataset"])
    elif group_name == "auxiliary":
        dataset = spec["dataset"]
    else:
        dataset = spec["dataset"]

    candidates = [
        f"products/{group_name}/{dataset}",
        f"products/{group_name}/{safe_hdf5_name(dataset)}",
    ]
    for candidate in candidates:
        if candidate in h5:
            return candidate, spec
    raise KeyError(f"Could not find product {product!r} in group {group_name!r}")


def _read_dataset_2d_or_3d(dataset: "h5py.Dataset", *, max_pixels: int | None) -> tuple[Any, int]:
    shape = dataset.shape
    if len(shape) < 2:
        return dataset[()], 1
    rows, cols = shape[-2], shape[-1]
    stride = _stride(rows, cols, max_pixels)
    if len(shape) == 2:
        return dataset[::stride, ::stride], stride
    if len(shape) == 3:
        return dataset[:, ::stride, ::stride], stride
    raise ValueError(f"Expected 2D or 3D dataset, got shape {shape}")


def _stride(rows: int, cols: int, max_pixels: int | None) -> int:
    if max_pixels is None or max_pixels <= 0:
        return 1
    return max(1, int(math.ceil(math.sqrt((rows * cols) / max_pixels))))


def _prepare_values(data: Any, *, value_mode: str):
    _, _, np = _require_dependencies()
    valid_modes = {"auto", "real", "imag", "magnitude", "phase"}
    if value_mode not in valid_modes:
        raise ValueError(f"value_mode must be one of {sorted(valid_modes)}")
    is_complex = np.iscomplexobj(data)
    mode = "phase" if value_mode == "auto" and is_complex else value_mode
    if mode == "auto":
        mode = "real"
    if mode == "real":
        return np.real(data).astype(np.float32, copy=False)
    if mode == "imag":
        return np.imag(data).astype(np.float32, copy=False)
    if mode == "magnitude":
        return np.abs(data).astype(np.float32, copy=False)
    if mode == "phase":
        return np.angle(data).astype(np.float32, copy=False)
    raise AssertionError("unreachable")


def _mask_invalid(data: Any, product: str):
    _, _, np = _require_dependencies()
    arr = np.asarray(data, dtype=np.float32).copy()
    arr[~np.isfinite(arr)] = np.nan
    if product not in {"connected_components", "dem"}:
        arr[np.isclose(arr, 0.0, atol=1e-8)] = np.nan
    return arr


def _should_wrap_product(product: str, wrap: bool | list[str] | tuple[str, ...] | set[str]) -> bool:
    if isinstance(wrap, bool):
        return wrap and PRODUCT_UNITS.get(product) == "rad"
    return product in set(wrap)


def _wrap_phase(data: Any):
    _, _, np = _require_dependencies()
    return ((np.asarray(data, dtype=np.float32) + np.pi) % (2.0 * np.pi)) - np.pi


def _image_kwargs(
    product: str,
    data: Any,
    *,
    percentile: tuple[float, float],
    color_limit: tuple[float | None, float | None],
    cmap_phase: str,
    cmap_default: str,
    cmap_offsets: str,
    cmap_components: str,
) -> dict[str, Any]:
    _, _, np = _require_dependencies()
    finite = np.isfinite(data)
    vmin, vmax = color_limit
    kwargs: dict[str, Any] = {}
    if product in {"wrapped_phase", "unfiltered_wrapped_phase"}:
        kwargs.update(cmap=_resolve_cmap(cmap_phase), vmin=-np.pi if vmin is None else vmin, vmax=np.pi if vmax is None else vmax)
    elif product == "connected_components":
        values = np.unique(data[finite]).astype(int) if finite.any() else np.array([], dtype=int)
        ticks = values[:20] if values.size <= 20 else None
        kwargs.update(cmap=cmap_components)
        if values.size:
            kwargs.update(vmin=float(values.min() - 0.5), vmax=float(values.max() + 0.5))
        if ticks is not None:
            kwargs["ticks"] = ticks
    elif "offset" in product:
        if (vmin is None or vmax is None) and finite.any():
            limit = float(np.nanpercentile(np.abs(data[finite]), percentile[1]))
            vmin = -limit if vmin is None else vmin
            vmax = limit if vmax is None else vmax
        kwargs.update(cmap=_resolve_cmap(cmap_offsets), vmin=vmin, vmax=vmax)
    else:
        if (vmin is None or vmax is None) and finite.any():
            low, high = np.nanpercentile(data[finite], percentile)
            vmin = float(low) if vmin is None else vmin
            vmax = float(high) if vmax is None else vmax
        kwargs.update(cmap=_resolve_cmap(cmap_default), vmin=vmin, vmax=vmax)
    return kwargs


def _resolve_cmap(cmap: str) -> Any:
    return get_colormap(cmap) if is_builtin_colormap(cmap) else cmap


def _product_color_limit(
    product: str,
    *,
    vmin: float | None,
    vmax: float | None,
    color_limits: dict[str, tuple[float | None, float | None]] | None,
) -> tuple[float | None, float | None]:
    if color_limits and product in color_limits:
        return color_limits[product]
    return vmin, vmax


def _dataset_extent(dataset: "h5py.Dataset") -> tuple[float, float, float, float] | None:
    keys = ("west", "east", "south", "north")
    if all(key in dataset.attrs for key in keys):
        return (
            float(dataset.attrs["west"]),
            float(dataset.attrs["east"]),
            float(dataset.attrs["south"]),
            float(dataset.attrs["north"]),
        )
    return None


def _has_geographic_extent(extent: tuple[float, float, float, float]) -> bool:
    west, east, south, north = extent
    return -180 <= west <= 180 and -180 <= east <= 180 and -90 <= south <= 90 and -90 <= north <= 90


def _dataset_count(h5: "h5py.File") -> int:
    h5py, _, _ = _require_dependencies()
    count = 0

    def collect(_: str, obj: Any) -> None:
        nonlocal count
        if isinstance(obj, h5py.Dataset):
            count += 1

    h5.visititems(collect)
    return count


def _dataset_paths_under(h5: "h5py.File", prefix: str) -> list[str]:
    h5py, _, _ = _require_dependencies()
    if prefix not in h5:
        return []
    paths: list[str] = []

    def collect(name: str, obj: Any) -> None:
        if isinstance(obj, h5py.Dataset):
            paths.append(f"{prefix}/{name}")

    h5[prefix].visititems(collect)
    return paths


def _read_attr(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return value


def safe_hdf5_name(name: str) -> str:
    return name.replace("/", "_")


def _require_dependencies():
    import h5py
    import matplotlib.pyplot as plt
    import numpy as np

    return h5py, plt, np
