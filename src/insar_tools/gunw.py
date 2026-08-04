"""Utilities for inspecting and plotting NISAR GUNW HDF5 products."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from insar_tools.colormaps import get_colormap, is_builtin_colormap

if TYPE_CHECKING:
    import h5py
    import matplotlib.pyplot as plt
    import numpy as np


GUNW_ROOT = "science/LSAR/GUNW"
IDENTIFICATION = "science/LSAR/identification"


INFO_PATHS = {
    "granuleId": f"{IDENTIFICATION}/granuleId",
    "productType": f"{IDENTIFICATION}/productType",
    "productLevel": f"{IDENTIFICATION}/productLevel",
    "productVersion": f"{IDENTIFICATION}/productVersion",
    "processingDateTime": f"{IDENTIFICATION}/processingDateTime",
    "processingType": f"{IDENTIFICATION}/processingType",
    "processingCenter": f"{IDENTIFICATION}/processingCenter",
    "trackNumber": f"{IDENTIFICATION}/trackNumber",
    "frameNumber": f"{IDENTIFICATION}/frameNumber",
    "orbitPassDirection": f"{IDENTIFICATION}/orbitPassDirection",
    "lookDirection": f"{IDENTIFICATION}/lookDirection",
    "referenceZeroDopplerStartTime": f"{IDENTIFICATION}/referenceZeroDopplerStartTime",
    "referenceZeroDopplerEndTime": f"{IDENTIFICATION}/referenceZeroDopplerEndTime",
    "secondaryZeroDopplerStartTime": f"{IDENTIFICATION}/secondaryZeroDopplerStartTime",
    "secondaryZeroDopplerEndTime": f"{IDENTIFICATION}/secondaryZeroDopplerEndTime",
    "referenceAbsoluteOrbitNumber": f"{IDENTIFICATION}/referenceAbsoluteOrbitNumber",
    "secondaryAbsoluteOrbitNumber": f"{IDENTIFICATION}/secondaryAbsoluteOrbitNumber",
    "referenceListOfObservationModes": f"{IDENTIFICATION}/referenceListOfObservationModes",
    "secondaryListOfObservationModes": f"{IDENTIFICATION}/secondaryListOfObservationModes",
    "referencePlannedObservationId": f"{IDENTIFICATION}/referencePlannedObservationId",
    "secondaryPlannedObservationId": f"{IDENTIFICATION}/secondaryPlannedObservationId",
    "temporalBaseline": f"{GUNW_ROOT}/metadata/orbit/temporalBaseline",
    "referenceOrbitType": f"{GUNW_ROOT}/metadata/orbit/reference/orbitType",
    "secondaryOrbitType": f"{GUNW_ROOT}/metadata/orbit/secondary/orbitType",
    "referenceSlcGranules": (
        f"{GUNW_ROOT}/metadata/processingInformation/inputs/l1ReferenceSlcGranules"
    ),
    "secondarySlcGranules": (
        f"{GUNW_ROOT}/metadata/processingInformation/inputs/l1SecondarySlcGranules"
    ),
    "orbitFiles": f"{GUNW_ROOT}/metadata/processingInformation/inputs/orbitFiles",
    "demSource": f"{GUNW_ROOT}/metadata/processingInformation/inputs/demSource",
    "softwareVersion": (
        f"{GUNW_ROOT}/metadata/processingInformation/algorithms/softwareVersion"
    ),
    "coregistrationMethod": (
        f"{GUNW_ROOT}/metadata/processingInformation/algorithms/coregistration/"
        "coregistrationMethod"
    ),
    "multilooking": (
        f"{GUNW_ROOT}/metadata/processingInformation/algorithms/"
        "interferogramFormation/multilooking"
    ),
    "unwrappingAlgorithm": (
        f"{GUNW_ROOT}/metadata/processingInformation/algorithms/unwrapping/"
        "unwrappingAlgorithm"
    ),
    "ionosphereAlgorithm": (
        f"{GUNW_ROOT}/metadata/processingInformation/algorithms/"
        "ionosphereEstimation/ionosphereAlgorithm"
    ),
    "rangeIonosphericCorrectionApplied": (
        f"{GUNW_ROOT}/metadata/processingInformation/parameters/geocoding/"
        "rangeIonosphericCorrectionApplied"
    ),
    "azimuthIonosphericCorrectionApplied": (
        f"{GUNW_ROOT}/metadata/processingInformation/parameters/geocoding/"
        "azimuthIonosphericCorrectionApplied"
    ),
}


PRODUCT_LABELS = {
    "wrapped_phase": "Wrapped phase",
    "wrapped_coherence": "Wrapped coherence magnitude",
    "unwrapped_phase": "Unwrapped phase",
    "iono_phase": "Ionosphere phase screen",
    "corrected_unwrapped_phase": "Corrected unwrapped phase",
    "iono_uncertainty": "Ionosphere phase uncertainty",
    "coherence": "Coherence magnitude",
    "connected_components": "Connected components",
}


class GunwProduct:
    """Notebook-friendly reader for a NISAR GUNW HDF5 product."""

    def __init__(
        self,
        h5_path: str | Path,
        *,
        frequency: str = "A",
        polarization: str | None = None,
    ) -> None:
        self.h5_path = Path(h5_path)
        self.frequency = frequency
        self.polarization = polarization
        self._info: dict[str, Any] | None = None

    @property
    def info(self) -> dict[str, Any]:
        if self._info is None:
            self._info = read_gunw_info(self.h5_path, frequency=self.frequency)
        return self._info

    def print_info(self) -> dict[str, Any]:
        return print_gunw_info(self.h5_path, frequency=self.frequency)

    def product_paths(
        self,
        *,
        frequency: str | None = None,
        polarization: str | None = None,
    ) -> dict[str, str]:
        freq = _frequency_name(frequency or self.frequency)
        pol = polarization or self.polarization or self.first_polarization(freq)
        return _product_paths(freq, pol)

    def dataset_paths(self) -> list[str]:
        h5py, _, _ = _require_plot_dependencies()
        paths: list[str] = []
        with h5py.File(self.h5_path, "r") as h5:
            def collect(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    paths.append(name)

            h5.visititems(collect)
        return paths

    def first_polarization(self, frequency: str | None = None) -> str:
        h5py, _, _ = _require_plot_dependencies()
        freq = _frequency_name(frequency or self.frequency)
        with h5py.File(self.h5_path, "r") as h5:
            return _first_polarization(h5, freq)

    def read_dataset(self, path: str) -> Any:
        h5py, _, _ = _require_plot_dependencies()
        with h5py.File(self.h5_path, "r") as h5:
            return h5[path][()]

    def read_product(
        self,
        product: str,
        *,
        max_pixels: int | None = None,
        connected_component_correction: str | None = None,
        reference_component: int = 1,
        boundary_search_pixels: int = 20,
        boundary_min_samples: int = 200,
        boundary_largest_patch_only: bool = True,
    ) -> Any:
        h5py, _, _ = _require_plot_dependencies()
        freq = _frequency_name(self.frequency)
        pol = self.polarization
        with h5py.File(self.h5_path, "r") as h5:
            pol = pol or _first_polarization(h5, freq)
            paths = _product_paths(freq, pol)
            if product not in paths:
                valid = ", ".join(paths)
                raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")
            data, _, _ = _read_product_data(
                h5,
                product,
                paths,
                max_pixels=max_pixels,
                connected_component_correction=connected_component_correction,
                reference_component=reference_component,
                boundary_search_pixels=boundary_search_pixels,
                boundary_min_samples=boundary_min_samples,
                boundary_largest_patch_only=boundary_largest_patch_only,
            )
            return data

    def plot(self, **kwargs: Any):
        kwargs.setdefault("frequency", self.frequency)
        kwargs.setdefault("polarization", self.polarization)
        return plot_gunw_products(self.h5_path, **kwargs)

    def write_kmz(
        self,
        product: str,
        output_path: str | Path,
        *,
        max_pixels: int | None = None,
        percentile: tuple[float, float] = (2, 98),
        cmap_phase: str = "RdBu_r",
        cmap_coherence: str = "viridis",
        cmap_components: str = "tab20",
        connected_component_correction: str | None = None,
        reference_component: int = 1,
        boundary_search_pixels: int = 20,
        boundary_min_samples: int = 200,
        boundary_largest_patch_only: bool = True,
        title: str | None = None,
    ) -> Path:
        """Write a geocoded product as a transparent KMZ image overlay."""

        return write_gunw_product_kmz(
            self.h5_path,
            product,
            output_path,
            frequency=self.frequency,
            polarization=self.polarization,
            max_pixels=max_pixels,
            percentile=percentile,
            cmap_phase=cmap_phase,
            cmap_coherence=cmap_coherence,
            cmap_components=cmap_components,
            connected_component_correction=connected_component_correction,
            reference_component=reference_component,
            boundary_search_pixels=boundary_search_pixels,
            boundary_min_samples=boundary_min_samples,
            boundary_largest_patch_only=boundary_largest_patch_only,
            title=title,
        )

    def write_geotiff(
        self,
        product: str,
        output_path: str | Path,
        *,
        max_pixels: int | None = None,
        dtype: str | None = None,
        nodata: float | int | None = None,
        creation_options: list[str] | tuple[str, ...] = (
            "COMPRESS=DEFLATE",
            "TILED=YES",
        ),
        connected_component_correction: str | None = None,
        reference_component: int = 1,
        boundary_search_pixels: int = 20,
        boundary_min_samples: int = 200,
        boundary_largest_patch_only: bool = True,
    ) -> Path:
        """Write a geocoded product as a numeric GeoTIFF."""

        return write_gunw_product_geotiff(
            self.h5_path,
            product,
            output_path,
            frequency=self.frequency,
            polarization=self.polarization,
            max_pixels=max_pixels,
            dtype=dtype,
            nodata=nodata,
            creation_options=creation_options,
            connected_component_correction=connected_component_correction,
            reference_component=reference_component,
            boundary_search_pixels=boundary_search_pixels,
            boundary_min_samples=boundary_min_samples,
            boundary_largest_patch_only=boundary_largest_patch_only,
        )


def read_gunw_info(h5_path: str | Path, frequency: str = "A") -> dict[str, Any]:
    """Read useful identification and processing metadata from a GUNW file."""

    h5py, _, _ = _require_plot_dependencies()
    freq = _frequency_name(frequency)
    info_paths = {
        **INFO_PATHS,
        "unwrappedProjection": f"{GUNW_ROOT}/grids/{freq}/unwrappedInterferogram/projection",
        "wrappedProjection": f"{GUNW_ROOT}/grids/{freq}/wrappedInterferogram/projection",
        "pixelOffsetsProjection": f"{GUNW_ROOT}/grids/{freq}/pixelOffsets/projection",
        "wrappedNumberOfAzimuthLooks": (
            f"{GUNW_ROOT}/metadata/processingInformation/parameters/"
            f"wrappedInterferogram/{freq}/numberOfAzimuthLooks"
        ),
        "wrappedNumberOfRangeLooks": (
            f"{GUNW_ROOT}/metadata/processingInformation/parameters/"
            f"wrappedInterferogram/{freq}/numberOfRangeLooks"
        ),
        "unwrappedNumberOfAzimuthLooks": (
            f"{GUNW_ROOT}/metadata/processingInformation/parameters/"
            f"unwrappedInterferogram/{freq}/numberOfAzimuthLooks"
        ),
        "unwrappedNumberOfRangeLooks": (
            f"{GUNW_ROOT}/metadata/processingInformation/parameters/"
            f"unwrappedInterferogram/{freq}/numberOfRangeLooks"
        ),
    }

    with h5py.File(h5_path, "r") as h5:
        info = {
            label: _read_value(h5[path]) if path in h5 else None
            for label, path in info_paths.items()
        }
    info["unwrappedProjectionDescription"] = _projection_description(
        info.get("unwrappedProjection")
    )
    info["wrappedProjectionDescription"] = _projection_description(
        info.get("wrappedProjection")
    )
    return info


def print_gunw_info(h5_path: str | Path, frequency: str = "A") -> dict[str, Any]:
    """Print a compact summary of useful GUNW processing details."""

    info = read_gunw_info(h5_path, frequency=frequency)

    print(f"File: {Path(h5_path).name}")
    _print_section(
        "Product",
        info,
        [
            "granuleId",
            "productType",
            "productLevel",
            "productVersion",
            "processingType",
            "processingCenter",
            "processingDateTime",
            "softwareVersion",
        ],
    )
    _print_section(
        "Scene",
        info,
        [
            "trackNumber",
            "frameNumber",
            "orbitPassDirection",
            "lookDirection",
            "temporalBaseline",
            "referenceAbsoluteOrbitNumber",
            "secondaryAbsoluteOrbitNumber",
            "referenceOrbitType",
            "secondaryOrbitType",
            "unwrappedProjection",
            "unwrappedProjectionDescription",
            "wrappedProjection",
            "wrappedProjectionDescription",
        ],
    )
    _print_section(
        "Reference Image",
        info,
        [
            "referenceZeroDopplerStartTime",
            "referenceZeroDopplerEndTime",
            "referenceListOfObservationModes",
            "referencePlannedObservationId",
            "referenceSlcGranules",
        ],
    )
    _print_section(
        "Secondary Image",
        info,
        [
            "secondaryZeroDopplerStartTime",
            "secondaryZeroDopplerEndTime",
            "secondaryListOfObservationModes",
            "secondaryPlannedObservationId",
            "secondarySlcGranules",
        ],
    )
    _print_section(
        "Processing",
        info,
        [
            "wrappedNumberOfAzimuthLooks",
            "wrappedNumberOfRangeLooks",
            "unwrappedNumberOfAzimuthLooks",
            "unwrappedNumberOfRangeLooks",
            "coregistrationMethod",
            "multilooking",
            "unwrappingAlgorithm",
            "ionosphereAlgorithm",
            "rangeIonosphericCorrectionApplied",
            "azimuthIonosphericCorrectionApplied",
            "orbitFiles",
            "demSource",
        ],
    )
    return info


def plot_gunw_products(
    h5_path: str | Path,
    *,
    frequency: str = "A",
    polarization: str | None = None,
    products: list[str] | tuple[str, ...] | None = None,
    max_pixels: int = 2_000_000,
    percentile: tuple[float, float] = (2, 98),
    cmap_phase: str = "RdBu_r",
    cmap_coherence: str = "viridis",
    cmap_components: str = "tab20",
    figsize: tuple[float, float] | None = None,
    print_info: bool = True,
    use_geocoordinates: bool = True,
    connected_component_correction: str | None = None,
    reference_component: int = 1,
    boundary_search_pixels: int = 20,
    boundary_min_samples: int = 200,
    boundary_largest_patch_only: bool = True,
    plot_boundary_samples: bool = False,
):
    """Plot important GUNW layers.

    Parameters
    ----------
    h5_path
        Path to a NISAR GUNW HDF5 file.
    frequency
        Frequency letter, usually ``"A"``.
    polarization
        Polarization such as ``"HH"``. If omitted, the first polarization in
        ``listOfPolarizations`` is used.
    products
        Products to plot. Defaults to wrapped phase, unwrapped phase,
        ionosphere phase, coherence, and connected components.
    max_pixels
        Maximum number of pixels to load per plotted layer. Large layers are
        read with a regular stride for notebook-friendly plotting.
    percentile
        Color limits for continuous layers.
    use_geocoordinates
        Plot with the product x/y coordinate arrays when available. If false,
        plots are shown in pixel coordinates.
    connected_component_correction
        Optional correction for constant phase jumps between connected
        components in the corrected unwrapped phase. Use ``"median"`` for a
        component-median offset or ``"boundary"`` for a nearest-boundary median
        offset. Default is no connected-component offset correction.
    reference_component
        Connected component ID used as the phase reference.
    boundary_search_pixels
        Maximum plotted-pixel distance searched by the ``"boundary"``
        connected-component correction.
    boundary_min_samples
        Minimum number of valid reference/target pixel pairs required before a
        boundary offset is applied.
    boundary_largest_patch_only
        If true, boundary correction uses only the largest spatial patch within
        each connected-component ID. This avoids tiny isolated islands driving
        the offset estimate.
    plot_boundary_samples
        If true and ``connected_component_correction="boundary"``, also return
        a diagnostic figure showing the pixels used to estimate offsets.
    """

    h5py, plt, np = _require_plot_dependencies()
    selected_products = list(
        products
        or [
            "wrapped_phase",
            "unwrapped_phase",
            "iono_phase",
            "corrected_unwrapped_phase",
            "coherence",
            "connected_components",
        ]
    )

    if print_info:
        print_gunw_info(h5_path, frequency=frequency)

    info = read_gunw_info(h5_path, frequency=frequency)
    with h5py.File(h5_path, "r") as h5:
        freq = _frequency_name(frequency)
        pol = polarization or _first_polarization(h5, freq)
        plot_items = [
            _load_product(
                h5,
                product,
                freq,
                pol,
                max_pixels=max_pixels,
                use_geocoordinates=use_geocoordinates,
                connected_component_correction=connected_component_correction,
                reference_component=reference_component,
                boundary_search_pixels=boundary_search_pixels,
                boundary_min_samples=boundary_min_samples,
                boundary_largest_patch_only=boundary_largest_patch_only,
            )
            for product in selected_products
        ]

    ncols = min(3, len(plot_items))
    nrows = int(np.ceil(len(plot_items) / ncols))
    if figsize is None:
        figsize = (5.5 * ncols, 4.8 * nrows)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
    flat_axes = axes.ravel()

    for index, (ax, item) in enumerate(zip(flat_axes, plot_items)):
        data = item["data"]
        product = item["product"]
        title = item["title"]
        extent = item["extent"]
        origin = item["origin"]
        projection = item["projection"]
        offset_summary = item["offset_summary"]
        imshow_kwargs = {
            "extent": extent,
            "origin": origin,
            "interpolation": "nearest",
        }

        if product == "connected_components":
            cmap, norm, ticks = _component_colormap(data, cmap_components)
            image = ax.imshow(data, cmap=cmap, norm=norm, **imshow_kwargs)
            colorbar_label = "component id"
        elif product in {"coherence", "wrapped_coherence"}:
            image = ax.imshow(
                data,
                cmap=cmap_coherence,
                vmin=0,
                vmax=1,
                **imshow_kwargs,
            )
            colorbar_label = "coherence"
        else:
            vmin, vmax = _robust_limits(data, percentile)
            image = ax.imshow(
                data,
                cmap=_resolve_cmap(cmap_phase),
                vmin=vmin,
                vmax=vmax,
                **imshow_kwargs,
            )
            colorbar_label = "radians"

        ax.set_title(title)
        if extent is None:
            ax.set_xlabel("x pixel")
            ax.set_ylabel("y pixel")
        else:
            ax.set_xlabel("Easting (m)")
            ax.set_ylabel("Northing (m)")
            ax.set_aspect("equal", adjustable="box")
            _format_projected_axis(ax)
            if projection and index == 0:
                ax.text(
                    0.02,
                    0.02,
                    projection,
                    transform=ax.transAxes,
                    ha="left",
                    va="bottom",
                    fontsize=8,
                    color="black",
                    bbox={
                        "boxstyle": "round,pad=0.25",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.75,
                    },
                )
            if offset_summary:
                ax.text(
                    0.02,
                    0.98,
                    offset_summary,
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=8,
                    color="black",
                    bbox={
                        "boxstyle": "round,pad=0.25",
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.75,
                    },
                )
            if plot_boundary_samples and product == "corrected_unwrapped_phase":
                _overlay_boundary_samples(ax, item)
        colorbar_kwargs = {"ax": ax, "shrink": 0.82, "label": colorbar_label}
        if product == "connected_components":
            colorbar_kwargs["ticks"] = ticks
        fig.colorbar(image, **colorbar_kwargs)

    for ax in flat_axes[len(plot_items) :]:
        ax.axis("off")

    fig.suptitle(_plot_title(h5_path, info, freq, pol), y=1.02)
    fig.tight_layout()
    return fig, axes


def write_gunw_product_kmz(
    h5_path: str | Path,
    product: str,
    output_path: str | Path,
    *,
    frequency: str = "A",
    polarization: str | None = None,
    max_pixels: int | None = None,
    percentile: tuple[float, float] = (2, 98),
    cmap_phase: str = "RdBu_r",
    cmap_coherence: str = "viridis",
    cmap_components: str = "tab20",
    connected_component_correction: str | None = None,
    reference_component: int = 1,
    boundary_search_pixels: int = 20,
    boundary_min_samples: int = 200,
    boundary_largest_patch_only: bool = True,
    title: str | None = None,
) -> Path:
    """Write a selected geocoded GUNW product to a Google Earth KMZ overlay."""

    h5py, _, np = _require_plot_dependencies()
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".kmz":
        output_path = output_path.with_suffix(".kmz")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as h5:
        freq = _frequency_name(frequency)
        pol = polarization or _first_polarization(h5, freq)
        paths = _product_paths(freq, pol)
        if product not in paths:
            valid = ", ".join(paths)
            raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")

        dataset_path = paths[product]
        if dataset_path not in h5:
            raise KeyError(f"Dataset not found in GUNW file: {dataset_path}")

        data, stride, _ = _read_product_data(
            h5,
            product,
            paths,
            max_pixels=max_pixels,
            connected_component_correction=connected_component_correction,
            reference_component=reference_component,
            boundary_search_pixels=boundary_search_pixels,
            boundary_min_samples=boundary_min_samples,
            boundary_largest_patch_only=boundary_largest_patch_only,
        )
        if product == "wrapped_phase":
            data = np.angle(data)
        else:
            data = np.asarray(data)
        if product != "connected_components":
            data = data.astype(float, copy=False)
            data = np.where(np.isfinite(data), data, np.nan)

        geo = _dataset_geo(h5, dataset_path, stride)
        epsg = _dataset_projection_epsg(h5, dataset_path.rsplit("/", 1)[0])

    if not geo.get("extent") or not epsg:
        raise ValueError(
            f"Product {product!r} does not have enough geocoding metadata for KMZ export"
        )

    overlay_title = title or PRODUCT_LABELS.get(product, product)
    return _write_rgba_kmz(
        data,
        output_path,
        extent=geo["extent"],
        origin=geo.get("origin", "upper"),
        epsg=epsg,
        product=product,
        title=overlay_title,
        percentile=percentile,
        cmap_phase=cmap_phase,
        cmap_coherence=cmap_coherence,
        cmap_components=cmap_components,
    )


def write_gunw_product_geotiff(
    h5_path: str | Path,
    product: str,
    output_path: str | Path,
    *,
    frequency: str = "A",
    polarization: str | None = None,
    max_pixels: int | None = None,
    dtype: str | None = None,
    nodata: float | int | None = None,
    creation_options: list[str] | tuple[str, ...] = ("COMPRESS=DEFLATE", "TILED=YES"),
    connected_component_correction: str | None = None,
    reference_component: int = 1,
    boundary_search_pixels: int = 20,
    boundary_min_samples: int = 200,
    boundary_largest_patch_only: bool = True,
) -> Path:
    """Write a selected geocoded GUNW product to a numeric GeoTIFF."""

    h5py, _, np = _require_plot_dependencies()
    output_path = Path(output_path)
    if output_path.suffix.lower() not in {".tif", ".tiff"}:
        output_path = output_path.with_suffix(".tif")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as h5:
        freq = _frequency_name(frequency)
        pol = polarization or _first_polarization(h5, freq)
        paths = _product_paths(freq, pol)
        if product not in paths:
            valid = ", ".join(paths)
            raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")

        dataset_path = paths[product]
        if dataset_path not in h5:
            raise KeyError(f"Dataset not found in GUNW file: {dataset_path}")

        data, stride, _ = _read_product_data(
            h5,
            product,
            paths,
            max_pixels=max_pixels,
            connected_component_correction=connected_component_correction,
            reference_component=reference_component,
            boundary_search_pixels=boundary_search_pixels,
            boundary_min_samples=boundary_min_samples,
            boundary_largest_patch_only=boundary_largest_patch_only,
        )
        if product == "wrapped_phase":
            data = np.angle(data)
        else:
            data = np.asarray(data)
        if product != "connected_components":
            data = data.astype(float, copy=False)
            data = np.where(np.isfinite(data), data, np.nan)

        geo = _dataset_geo(h5, dataset_path, stride)
        epsg = _dataset_projection_epsg(h5, dataset_path.rsplit("/", 1)[0])

    if not geo.get("extent") or not epsg:
        raise ValueError(
            f"Product {product!r} does not have enough geocoding metadata for GeoTIFF export"
        )

    return _write_numeric_geotiff(
        data,
        output_path,
        extent=geo["extent"],
        origin=geo.get("origin", "upper"),
        epsg=epsg,
        product=product,
        dtype=dtype,
        nodata=nodata,
        creation_options=creation_options,
    )


def _load_product(
    h5: "h5py.File",
    product: str,
    frequency: str,
    polarization: str,
    *,
    max_pixels: int | None,
    use_geocoordinates: bool,
    connected_component_correction: str | None,
    reference_component: int,
    boundary_search_pixels: int,
    boundary_min_samples: int,
    boundary_largest_patch_only: bool,
) -> dict[str, Any]:
    _, _, np = _require_plot_dependencies()
    paths = _product_paths(frequency, polarization)
    if product not in paths:
        valid = ", ".join(paths)
        raise ValueError(f"Unknown product {product!r}. Use one of: {valid}")

    path = paths[product]
    if path not in h5:
        raise KeyError(f"Dataset not found in GUNW file: {path}")

    dataset = h5[path]
    data, stride, offsets = _read_product_data(
        h5,
        product,
        paths,
        max_pixels=max_pixels,
        connected_component_correction=connected_component_correction,
        reference_component=reference_component,
        boundary_search_pixels=boundary_search_pixels,
        boundary_min_samples=boundary_min_samples,
        boundary_largest_patch_only=boundary_largest_patch_only,
    )
    geo = _dataset_geo(h5, path, stride) if use_geocoordinates else {}
    if product == "wrapped_phase":
        data = np.angle(data)
    else:
        data = np.asarray(data)
    if product != "connected_components":
        data = data.astype(float, copy=False)
        data = np.where(np.isfinite(data), data, np.nan)

    return {
        "product": product,
        "path": path,
        "title": PRODUCT_LABELS[product],
        "data": data,
        "extent": geo.get("extent"),
        "origin": geo.get("origin", "upper"),
        "projection": geo.get("projection", ""),
        "offset_summary": _offset_summary(offsets),
        "boundary_samples": offsets.get("boundary_samples", {}),
    }


def _product_paths(frequency: str, polarization: str) -> dict[str, str]:
    grid = f"{GUNW_ROOT}/grids/{frequency}"
    wrapped = f"{grid}/wrappedInterferogram/{polarization}"
    unwrapped = f"{grid}/unwrappedInterferogram/{polarization}"
    unwrapped_root = f"{grid}/unwrappedInterferogram"
    return {
        "wrapped_phase": f"{wrapped}/wrappedInterferogram",
        "wrapped_coherence": f"{wrapped}/coherenceMagnitude",
        "unwrapped_phase": f"{unwrapped}/unwrappedPhase",
        "iono_phase": f"{unwrapped}/ionospherePhaseScreen",
        "corrected_unwrapped_phase": f"{unwrapped}/unwrappedPhase",
        "iono_uncertainty": f"{unwrapped}/ionospherePhaseScreenUncertainty",
        "coherence": f"{unwrapped}/coherenceMagnitude",
        "connected_components": f"{unwrapped}/connectedComponents",
        "unwrapped_mask": f"{unwrapped_root}/mask",
    }


def _read_product_data(
    h5: "h5py.File",
    product: str,
    paths: dict[str, str],
    *,
    max_pixels: int | None,
    connected_component_correction: str | None,
    reference_component: int,
    boundary_search_pixels: int,
    boundary_min_samples: int,
    boundary_largest_patch_only: bool,
) -> tuple["np.ndarray", int, dict[Any, Any]]:
    if product != "corrected_unwrapped_phase":
        data, stride = _read_2d(h5[paths[product]], max_pixels=max_pixels)
        return data, stride, {}

    unwrapped, stride = _read_2d(h5[paths["unwrapped_phase"]], max_pixels=max_pixels)
    ionosphere = h5[paths["iono_phase"]][::stride, ::stride]
    corrected = unwrapped - ionosphere
    corrected = _apply_zero_mask(corrected, unwrapped)
    if paths["unwrapped_mask"] in h5:
        mask_dataset = h5[paths["unwrapped_mask"]]
        mask = mask_dataset[::stride, ::stride]
        corrected = _apply_mask(corrected, mask, mask_dataset.attrs.get("_FillValue"))
    if paths["connected_components"] in h5:
        connected_components = h5[paths["connected_components"]][::stride, ::stride]
        corrected = _apply_zero_mask(corrected, connected_components)
        valid_connected_components = _mask_components_to_data(
            connected_components,
            corrected,
        )
        corrected, offsets = _correct_component_offsets(
            corrected,
            valid_connected_components,
            method=connected_component_correction,
            reference_component=reference_component,
            boundary_search_pixels=boundary_search_pixels,
            boundary_min_samples=boundary_min_samples,
            boundary_largest_patch_only=boundary_largest_patch_only,
        )
    else:
        offsets = {}
    return corrected, stride, offsets


def _apply_mask(
    data: "np.ndarray",
    mask: "np.ndarray",
    fill_value: Any = None,
) -> "np.ndarray":
    _, _, np = _require_plot_dependencies()
    masked = np.asarray(data, dtype=float).copy()
    mask = np.asarray(mask)
    invalid = mask == 0
    if fill_value is not None:
        invalid |= mask == fill_value
    masked[invalid] = np.nan
    return masked


def _apply_zero_mask(data: "np.ndarray", mask: "np.ndarray") -> "np.ndarray":
    _, _, np = _require_plot_dependencies()
    masked = np.asarray(data, dtype=float).copy()
    masked[np.isclose(np.asarray(mask, dtype=float), 0.0, atol=1e-8)] = np.nan
    return masked


def _mask_components_to_data(
    connected_components: "np.ndarray",
    data: "np.ndarray",
) -> "np.ndarray":
    _, _, np = _require_plot_dependencies()
    masked_components = np.asarray(connected_components).copy()
    masked_components[~np.isfinite(data)] = 0
    return masked_components


def _correct_component_offsets(
    data: "np.ndarray",
    connected_components: "np.ndarray",
    *,
    method: str | None,
    reference_component: int,
    boundary_search_pixels: int,
    boundary_min_samples: int,
    boundary_largest_patch_only: bool,
) -> tuple["np.ndarray", dict[Any, Any]]:
    if method is None:
        return data, {}

    method = method.lower()
    if method not in {"median", "boundary"}:
        raise ValueError(
            "connected_component_correction must be None, 'median', or 'boundary'"
        )

    if method == "median":
        offsets = _component_median_offsets(data, connected_components, reference_component)
    else:
        offsets, boundary_samples = _component_boundary_offsets(
            data,
            connected_components,
            reference_component,
            search_pixels=boundary_search_pixels,
            min_samples=boundary_min_samples,
            largest_patch_only=boundary_largest_patch_only,
        )
        offsets["boundary_samples"] = boundary_samples
    return _apply_component_offsets(data, connected_components, offsets), offsets


def _component_median_offsets(
    data: "np.ndarray",
    connected_components: "np.ndarray",
    reference_component: int,
) -> dict[int, float]:
    _, _, np = _require_plot_dependencies()
    components = _valid_component_ids(connected_components)
    reference_values = data[connected_components == reference_component]
    reference_values = reference_values[np.isfinite(reference_values)]
    if reference_values.size == 0:
        raise ValueError(f"reference_component {reference_component} has no valid pixels")

    reference_median = float(np.nanmedian(reference_values))
    offsets: dict[int, float] = {}
    for component in components:
        if component == reference_component:
            continue
        values = data[connected_components == component]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        offsets[int(component)] = float(np.nanmedian(values) - reference_median)
    return offsets


def _component_boundary_offsets(
    data: "np.ndarray",
    connected_components: "np.ndarray",
    reference_component: int,
    *,
    search_pixels: int,
    min_samples: int,
    largest_patch_only: bool,
) -> tuple[dict[int, float], dict[int, dict[str, "np.ndarray"]]]:
    _, _, np = _require_plot_dependencies()
    offsets: dict[int, float] = {}
    boundary_samples: dict[int, dict[str, "np.ndarray"]] = {}
    components = _valid_component_ids(connected_components)
    reference = connected_components == reference_component
    if largest_patch_only:
        reference = _largest_patch(reference)
    if not np.any(reference & np.isfinite(data)):
        raise ValueError(f"reference_component {reference_component} has no valid pixels")

    for component in components:
        if component == reference_component:
            continue
        target = connected_components == component
        if largest_patch_only:
            target = _largest_patch(target)
        differences, samples = _nearest_component_differences(
            data,
            reference,
            target,
            search_pixels=search_pixels,
            min_samples=min_samples,
        )
        if differences.size > 0:
            offsets[int(component)] = float(np.nanmedian(differences))
            boundary_samples[int(component)] = samples
    return offsets, boundary_samples


def _nearest_component_differences(
    data: "np.ndarray",
    reference: "np.ndarray",
    target: "np.ndarray",
    *,
    search_pixels: int,
    min_samples: int,
) -> tuple["np.ndarray", dict[str, "np.ndarray"]]:
    _, _, np = _require_plot_dependencies()
    for radius in range(1, max(1, search_pixels) + 1):
        differences: list["np.ndarray"] = []
        reference_rows: list["np.ndarray"] = []
        reference_cols: list["np.ndarray"] = []
        target_rows: list["np.ndarray"] = []
        target_cols: list["np.ndarray"] = []
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dy), abs(dx)) != radius:
                    continue
                ref_slice, target_slice = _shifted_slices(data.shape, dy, dx)
                pairs = reference[ref_slice] & target[target_slice]
                if not np.any(pairs):
                    continue
                reference_values = data[ref_slice][pairs]
                target_values = data[target_slice][pairs]
                valid = np.isfinite(reference_values) & np.isfinite(target_values)
                if np.any(valid):
                    differences.append(target_values[valid] - reference_values[valid])
                    pair_rows, pair_cols = np.where(pairs)
                    pair_rows = pair_rows[valid]
                    pair_cols = pair_cols[valid]
                    reference_rows.append(pair_rows + ref_slice[0].start)
                    reference_cols.append(pair_cols + ref_slice[1].start)
                    target_rows.append(pair_rows + target_slice[0].start)
                    target_cols.append(pair_cols + target_slice[1].start)
        if differences:
            combined_differences = np.concatenate(differences)
            if combined_differences.size < min_samples:
                continue
            return combined_differences, {
                "reference_rows": np.concatenate(reference_rows),
                "reference_cols": np.concatenate(reference_cols),
                "target_rows": np.concatenate(target_rows),
                "target_cols": np.concatenate(target_cols),
                "radius": np.array([radius]),
            }
    empty = np.array([], dtype=int)
    return np.array([], dtype=float), {
        "reference_rows": empty,
        "reference_cols": empty,
        "target_rows": empty,
        "target_cols": empty,
        "radius": np.array([], dtype=int),
    }


def _largest_patch(mask: "np.ndarray") -> "np.ndarray":
    _, _, np = _require_plot_dependencies()
    mask = np.asarray(mask, dtype=bool)
    visited = np.zeros(mask.shape, dtype=bool)
    best_pixels: list[tuple[int, int]] = []
    rows, cols = mask.shape

    for row, col in zip(*np.where(mask & ~visited)):
        if visited[row, col]:
            continue
        stack = [(int(row), int(col))]
        visited[row, col] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            current_row, current_col = stack.pop()
            pixels.append((current_row, current_col))
            for next_row in range(max(0, current_row - 1), min(rows, current_row + 2)):
                for next_col in range(max(0, current_col - 1), min(cols, current_col + 2)):
                    if visited[next_row, next_col] or not mask[next_row, next_col]:
                        continue
                    visited[next_row, next_col] = True
                    stack.append((next_row, next_col))
        if len(pixels) > len(best_pixels):
            best_pixels = pixels

    largest = np.zeros(mask.shape, dtype=bool)
    if best_pixels:
        patch_rows, patch_cols = zip(*best_pixels)
        largest[patch_rows, patch_cols] = True
    return largest


def _shifted_slices(
    shape: tuple[int, int],
    dy: int,
    dx: int,
) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    rows, cols = shape
    ref_y_start = max(0, -dy)
    ref_y_end = min(rows, rows - dy)
    target_y_start = max(0, dy)
    target_y_end = min(rows, rows + dy)

    ref_x_start = max(0, -dx)
    ref_x_end = min(cols, cols - dx)
    target_x_start = max(0, dx)
    target_x_end = min(cols, cols + dx)

    return (
        (slice(ref_y_start, ref_y_end), slice(ref_x_start, ref_x_end)),
        (slice(target_y_start, target_y_end), slice(target_x_start, target_x_end)),
    )


def _apply_component_offsets(
    data: "np.ndarray",
    connected_components: "np.ndarray",
    offsets: dict[int, float],
) -> "np.ndarray":
    _, _, np = _require_plot_dependencies()
    corrected = np.asarray(data, dtype=float).copy()
    for component, offset in offsets.items():
        if not isinstance(component, int):
            continue
        corrected[connected_components == component] -= offset
    return corrected


def _valid_component_ids(connected_components: "np.ndarray") -> "np.ndarray":
    _, _, np = _require_plot_dependencies()
    components = np.unique(connected_components)
    return components[components != 0].astype(int)


def _offset_summary(offsets: dict[int, float], max_lines: int = 4) -> str:
    numeric_offsets = {
        component: offset
        for component, offset in offsets.items()
        if isinstance(component, int)
    }
    if not numeric_offsets:
        return ""
    boundary_samples = offsets.get("boundary_samples", {})
    lines = []
    for component, offset in numeric_offsets.items():
        sign = "-" if offset >= 0 else "+"
        sample_text = ""
        if component in boundary_samples:
            sample_count = len(boundary_samples[component].get("reference_rows", []))
            sample_text = f", n={sample_count}"
        lines.append(f"cc {component}: {sign}{abs(offset):.2f} rad{sample_text}")
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"+{len(numeric_offsets) - max_lines} more"]
    return "offsets\n" + "\n".join(lines)


def _plot_boundary_samples(plot_items: list[dict[str, Any]]):
    _, plt, np = _require_plot_dependencies()
    corrected_item = next(
        (
            item
            for item in plot_items
            if item["product"] == "corrected_unwrapped_phase"
        ),
        None,
    )
    if not corrected_item:
        raise ValueError(
            "plot_boundary_samples=True requires 'corrected_unwrapped_phase' "
            "in products"
        )

    samples_by_component = corrected_item.get("boundary_samples", {})
    if not samples_by_component:
        raise ValueError(
            "No boundary samples are available. Use "
            "connected_component_correction='boundary'."
        )

    data = corrected_item["data"]
    extent = corrected_item["extent"]
    origin = corrected_item["origin"]
    fig, ax = plt.subplots(figsize=(7, 6))
    vmin, vmax = _robust_limits(data, (2, 98))
    image = ax.imshow(
        data,
        cmap="RdBu_r",
        vmin=vmin,
        vmax=vmax,
        extent=extent,
        origin=origin,
        interpolation="nearest",
    )
    fig.colorbar(image, ax=ax, shrink=0.82, label="radians")

    for component, samples in samples_by_component.items():
        ref_x, ref_y = _sample_coordinates(
            samples["reference_rows"],
            samples["reference_cols"],
            data.shape,
            extent,
            origin,
        )
        target_x, target_y = _sample_coordinates(
            samples["target_rows"],
            samples["target_cols"],
            data.shape,
            extent,
            origin,
        )
        ax.scatter(
            ref_x,
            ref_y,
            s=9,
            c="black",
            marker=".",
            label=f"reference samples for cc {component}",
        )
        ax.scatter(
            target_x,
            target_y,
            s=9,
            c="yellow",
            marker=".",
            label=f"component {component} samples",
        )
        radius = samples.get("radius", np.array([]))
        radius_text = f" radius={int(radius[0])} px" if len(radius) else ""
        sample_count = len(samples["reference_rows"])
        ax.set_title(f"Boundary offset samples{radius_text}, n={sample_count}")

    if extent is None:
        ax.set_xlabel("x pixel")
        ax.set_ylabel("y pixel")
    else:
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.set_aspect("equal", adjustable="box")
        _format_projected_axis(ax)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def _overlay_boundary_samples(ax: "plt.Axes", item: dict[str, Any]) -> None:
    samples_by_component = item.get("boundary_samples", {})
    if not samples_by_component:
        return

    data = item["data"]
    extent = item["extent"]
    origin = item["origin"]
    for component, samples in samples_by_component.items():
        ref_x, ref_y = _sample_coordinates(
            samples["reference_rows"],
            samples["reference_cols"],
            data.shape,
            extent,
            origin,
        )
        target_x, target_y = _sample_coordinates(
            samples["target_rows"],
            samples["target_cols"],
            data.shape,
            extent,
            origin,
        )
        ax.scatter(
            ref_x,
            ref_y,
            s=12,
            c="black",
            marker=".",
            label=f"reference samples for cc {component}",
            zorder=5,
        )
        ax.scatter(
            target_x,
            target_y,
            s=12,
            c="yellow",
            marker=".",
            label=f"component {component} samples",
            zorder=6,
        )
    ax.legend(loc="best", fontsize=7)


def _sample_coordinates(
    rows: "np.ndarray",
    cols: "np.ndarray",
    shape: tuple[int, int],
    extent: tuple[float, float, float, float] | None,
    origin: str,
) -> tuple["np.ndarray", "np.ndarray"]:
    _, _, np = _require_plot_dependencies()
    rows = np.asarray(rows, dtype=float)
    cols = np.asarray(cols, dtype=float)
    if extent is None:
        return cols, rows

    left, right, bottom, top = extent
    nrows, ncols = shape
    x = left + (cols + 0.5) * ((right - left) / ncols)
    if origin == "upper":
        y = top - (rows + 0.5) * ((top - bottom) / nrows)
    else:
        y = bottom + (rows + 0.5) * ((top - bottom) / nrows)
    return x, y


def _read_2d(dataset: h5py.Dataset, *, max_pixels: int | None) -> tuple["np.ndarray", int]:
    _, _, np = _require_plot_dependencies()
    if dataset.ndim != 2:
        data = dataset[()]
        return np.squeeze(data), 1

    rows, cols = dataset.shape
    if max_pixels is None:
        return dataset[()], 1

    stride = max(1, int(np.ceil(np.sqrt((rows * cols) / max_pixels))))
    return dataset[::stride, ::stride], stride


def _dataset_geo(h5: "h5py.File", dataset_path: str, stride: int) -> dict[str, Any]:
    parent = dataset_path.rsplit("/", 1)[0]
    x_path = f"{parent}/xCoordinates"
    y_path = f"{parent}/yCoordinates"
    if x_path not in h5 or y_path not in h5:
        return {}

    x = h5[x_path][::stride]
    y = h5[y_path][::stride]
    if len(x) == 0 or len(y) == 0:
        return {}

    left, right = _coordinate_outer_edges(x)
    y_first, y_last = _coordinate_outer_edges(y)
    if y[0] <= y[-1]:
        bottom, top = y_first, y_last
        origin = "lower"
    else:
        bottom, top = y_last, y_first
        origin = "upper"

    return {
        "extent": (left, right, bottom, top),
        "origin": origin,
        "projection": _dataset_projection_label(h5, parent),
    }


def _coordinate_outer_edges(values: "np.ndarray") -> tuple[float, float]:
    _, _, np = _require_plot_dependencies()
    values = np.asarray(values, dtype=float)
    if len(values) == 1:
        return float(values[0] - 0.5), float(values[0] + 0.5)
    spacing_start = values[1] - values[0]
    spacing_end = values[-1] - values[-2]
    return float(values[0] - spacing_start / 2), float(values[-1] + spacing_end / 2)


def _dataset_projection_label(h5: "h5py.File", parent_path: str) -> str:
    projection_path = f"{parent_path}/projection"
    if projection_path not in h5:
        parent_parent = parent_path.rsplit("/", 1)[0]
        projection_path = f"{parent_parent}/projection"
    if projection_path not in h5:
        return ""

    projection = h5[projection_path]
    epsg = projection.attrs.get("epsg_code")
    if epsg is None:
        epsg = _read_value(projection)
    return _projection_description(epsg)


def _dataset_projection_epsg(h5: "h5py.File", parent_path: str) -> int | None:
    projection_path = f"{parent_path}/projection"
    if projection_path not in h5:
        parent_parent = parent_path.rsplit("/", 1)[0]
        projection_path = f"{parent_parent}/projection"
    if projection_path not in h5:
        return None

    epsg = h5[projection_path].attrs.get("epsg_code")
    if epsg is None:
        epsg = _read_value(h5[projection_path])
    if isinstance(epsg, bytes):
        epsg = epsg.decode("utf-8")
    try:
        return int(epsg)
    except (TypeError, ValueError):
        return None


def _write_rgba_kmz(
    data: "np.ndarray",
    output_path: Path,
    *,
    extent: tuple[float, float, float, float],
    origin: str,
    epsg: int,
    product: str,
    title: str,
    percentile: tuple[float, float],
    cmap_phase: str,
    cmap_coherence: str,
    cmap_components: str,
) -> Path:
    import tempfile

    gdal, osr = _require_gdal(require_kmz_driver=True)
    _, _, np = _require_plot_dependencies()

    rgba = _product_rgba(
        data,
        product,
        percentile=percentile,
        cmap_phase=cmap_phase,
        cmap_coherence=cmap_coherence,
        cmap_components=cmap_components,
    )
    if origin == "lower":
        rgba = np.flipud(rgba)

    left, right, bottom, top = extent
    rows, cols = rgba.shape[:2]
    x_size = (right - left) / cols
    y_size = (top - bottom) / rows

    with tempfile.TemporaryDirectory(prefix="insar_tools_kmz_") as tmp_dir:
        src_tif = Path(tmp_dir) / "overlay_projected.tif"
        wgs84_tif = Path(tmp_dir) / "overlay_wgs84.tif"

        driver = gdal.GetDriverByName("GTiff")
        dataset = driver.Create(
            str(src_tif),
            cols,
            rows,
            4,
            gdal.GDT_Byte,
            options=["COMPRESS=DEFLATE", "INTERLEAVE=PIXEL"],
        )
        if dataset is None:
            raise RuntimeError("GDAL could not create the temporary GeoTIFF")

        dataset.SetGeoTransform((left, x_size, 0.0, top, 0.0, -y_size))
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(epsg)
        dataset.SetProjection(srs.ExportToWkt())
        for band_index in range(4):
            band = dataset.GetRasterBand(band_index + 1)
            band.WriteArray(rgba[:, :, band_index])
            if band_index == 3:
                band.SetColorInterpretation(gdal.GCI_AlphaBand)
        dataset.SetMetadataItem("DESCRIPTION", title)
        dataset = None

        warped = gdal.Warp(
            str(wgs84_tif),
            str(src_tif),
            dstSRS="EPSG:4326",
            format="GTiff",
            resampleAlg="near",
            dstAlpha=True,
            multithread=True,
        )
        if warped is None:
            raise RuntimeError("GDAL could not reproject the overlay to EPSG:4326")
        warped = None

        translated = gdal.Translate(
            str(output_path),
            str(wgs84_tif),
            options=gdal.TranslateOptions(
                format="KMLSUPEROVERLAY",
                creationOptions=["FORMAT=PNG", f"NAME={title}"],
            ),
        )
        if translated is None:
            raise RuntimeError("GDAL could not write the KMZ overlay")
        translated = None

    return output_path


def _write_numeric_geotiff(
    data: "np.ndarray",
    output_path: Path,
    *,
    extent: tuple[float, float, float, float],
    origin: str,
    epsg: int,
    product: str,
    dtype: str | None,
    nodata: float | int | None,
    creation_options: list[str] | tuple[str, ...],
) -> Path:
    gdal, osr = _require_gdal()
    _, _, np = _require_plot_dependencies()

    data = np.asarray(data)
    if data.ndim != 2:
        data = np.squeeze(data)
    if data.ndim != 2:
        raise ValueError(f"Product {product!r} is not a 2D raster")

    if origin == "lower":
        data = np.flipud(data)

    gdal_dtype = _gdal_dtype(product, dtype)
    output_data = _prepare_geotiff_data(
        data,
        product=product,
        dtype=dtype,
        nodata=nodata,
    )

    left, right, bottom, top = extent
    rows, cols = output_data.shape
    x_size = (right - left) / cols
    y_size = (top - bottom) / rows

    driver = gdal.GetDriverByName("GTiff")
    if driver is None:
        raise RuntimeError("GDAL was found, but the GTiff driver is unavailable")

    dataset = driver.Create(
        str(output_path),
        cols,
        rows,
        1,
        gdal_dtype,
        options=list(creation_options),
    )
    if dataset is None:
        raise RuntimeError("GDAL could not create the GeoTIFF")

    dataset.SetGeoTransform((left, x_size, 0.0, top, 0.0, -y_size))
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    dataset.SetProjection(srs.ExportToWkt())
    dataset.SetMetadataItem("PRODUCT", product)

    band = dataset.GetRasterBand(1)
    band.WriteArray(output_data)
    nodata_value = _geotiff_nodata_value(product, output_data, nodata)
    if nodata_value is not None:
        band.SetNoDataValue(float(nodata_value))
    band.FlushCache()
    dataset = None
    return output_path


def _gdal_dtype(product: str, dtype: str | None) -> int:
    gdal, _ = _require_gdal()
    if dtype is None:
        if product == "connected_components":
            return gdal.GDT_Int32
        return gdal.GDT_Float32

    dtype_key = dtype.lower()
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
    if dtype_key not in dtype_map:
        valid = ", ".join(dtype_map)
        raise ValueError(f"Unsupported GeoTIFF dtype {dtype!r}. Use one of: {valid}")
    return dtype_map[dtype_key]


def _prepare_geotiff_data(
    data: "np.ndarray",
    *,
    product: str,
    dtype: str | None,
    nodata: float | int | None,
) -> "np.ndarray":
    _, _, np = _require_plot_dependencies()
    if dtype is None:
        if product == "connected_components":
            return np.asarray(data, dtype=np.int32)
        return np.asarray(data, dtype=np.float32)

    output = np.asarray(data)
    np_dtype = _numpy_geotiff_dtype(dtype)
    if np.issubdtype(np_dtype, np.integer):
        fill_value = 0 if nodata is None else nodata
        output = np.where(np.isfinite(output), output, fill_value)
    return output.astype(np_dtype, copy=False)


def _numpy_geotiff_dtype(dtype: str) -> "np.dtype":
    _, _, np = _require_plot_dependencies()
    dtype_map = {
        "byte": np.dtype("uint8"),
        "uint8": np.dtype("uint8"),
        "int16": np.dtype("int16"),
        "uint16": np.dtype("uint16"),
        "int32": np.dtype("int32"),
        "uint32": np.dtype("uint32"),
        "float32": np.dtype("float32"),
        "float64": np.dtype("float64"),
    }
    dtype_key = dtype.lower()
    if dtype_key not in dtype_map:
        valid = ", ".join(dtype_map)
        raise ValueError(f"Unsupported GeoTIFF dtype {dtype!r}. Use one of: {valid}")
    return dtype_map[dtype_key]


def _geotiff_nodata_value(
    product: str,
    data: "np.ndarray",
    nodata: float | int | None,
) -> float | int | None:
    _, _, np = _require_plot_dependencies()
    if nodata is not None:
        return nodata
    if product == "connected_components":
        return 0
    if np.issubdtype(data.dtype, np.floating):
        return np.nan
    return None


def _product_rgba(
    data: "np.ndarray",
    product: str,
    *,
    percentile: tuple[float, float],
    cmap_phase: str,
    cmap_coherence: str,
    cmap_components: str,
) -> "np.ndarray":
    _, plt, np = _require_plot_dependencies()

    data = np.asarray(data)
    valid = np.isfinite(data)
    if product == "connected_components":
        valid &= data != 0
        cmap, norm, _ = _component_colormap(np.where(valid, data, np.nan), cmap_components)
        rgba = cmap(norm(np.where(valid, data, 0)), bytes=True)
    elif product in {"coherence", "wrapped_coherence"}:
        cmap = _resolve_cmap(cmap_coherence, plt=plt)
        rgba = cmap(np.clip(np.where(valid, data, 0), 0, 1), bytes=True)
    else:
        from matplotlib.colors import Normalize

        vmin, vmax = _robust_limits(data, percentile)
        cmap = _resolve_cmap(cmap_phase, plt=plt)
        norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
        rgba = cmap(norm(np.where(valid, data, vmin)), bytes=True)

    rgba = np.asarray(rgba, dtype=np.uint8)
    rgba[~valid, 3] = 0
    return rgba


def _require_gdal(*, require_kmz_driver: bool = False):
    try:
        from osgeo import gdal, osr
    except ImportError as exc:
        raise ImportError(
            "GDAL export requires GDAL with Python bindings. In the insar_tools "
            "conda environment, install it with: conda env update -f environment.yml"
        ) from exc
    gdal.UseExceptions()
    if require_kmz_driver and gdal.GetDriverByName("KMLSUPEROVERLAY") is None:
        raise RuntimeError("GDAL was found, but the KMLSUPEROVERLAY driver is unavailable")
    return gdal, osr


def _format_projected_axis(ax: "plt.Axes") -> None:
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))

    x_formatter = ScalarFormatter(useOffset=True)
    x_formatter.set_scientific(False)
    y_formatter = ScalarFormatter(useOffset=True)
    y_formatter.set_scientific(False)
    ax.xaxis.set_major_formatter(x_formatter)
    ax.yaxis.set_major_formatter(y_formatter)

    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    ax.xaxis.get_offset_text().set_fontsize(8)
    ax.yaxis.get_offset_text().set_fontsize(8)


def _component_colormap(data: "np.ndarray", cmap_name: str):
    _, plt, np = _require_plot_dependencies()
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


def _resolve_cmap(cmap_name: str, *, plt: Any | None = None) -> Any:
    if is_builtin_colormap(cmap_name):
        return get_colormap(cmap_name)
    if plt is not None:
        return plt.get_cmap(cmap_name)
    return cmap_name


def _component_ticks(components: "np.ndarray", max_ticks: int = 12) -> list[int]:
    _, _, np = _require_plot_dependencies()
    if len(components) <= max_ticks:
        return [int(value) for value in components]
    indices = np.linspace(0, len(components) - 1, max_ticks, dtype=int)
    return [int(components[index]) for index in np.unique(indices)]


def _read_value(dataset: "h5py.Dataset") -> Any:
    value = dataset[()]
    return _decode_value(value)


def _decode_value(value: Any) -> Any:
    _, _, np = _require_plot_dependencies()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return value.astype(str).item()
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return _decode_value(value.item())
        return [_decode_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _frequency_name(frequency: str) -> str:
    frequency = frequency.strip()
    if frequency.lower().startswith("frequency"):
        return frequency
    return f"frequency{frequency.upper()}"


def _plot_title(
    h5_path: str | Path,
    info: dict[str, Any],
    frequency: str,
    polarization: str,
) -> str:
    date_pair = _date_pair(info)
    scene = _scene_label(info)
    product = _short_title_value(info.get("productType")) or "GUNW"
    parts = [part for part in [date_pair, scene, f"{frequency} {polarization}"] if part]
    title = " | ".join(parts)
    if date_pair:
        return f"{title}\n{product}"
    return f"{title} | {product}" if title else product


def _scene_label(info: dict[str, Any]) -> str:
    labels = [
        ("pathNumber", info.get("trackNumber")),
        ("frameNumber", info.get("frameNumber")),
        ("flightDirection", _upper_or_none(info.get("orbitPassDirection"))),
        ("lookDirection", _upper_or_none(info.get("lookDirection"))),
    ]
    return " ".join(
        f"{label}={_short_title_value(value)}"
        for label, value in labels
        if value is not None and value != ""
    )


def _short_title_value(value: Any) -> str:
    if isinstance(value, list):
        if not value:
            return ""
        return str(value[0])
    return str(value) if value is not None else ""


def _upper_or_none(value: Any) -> str:
    text = _short_title_value(value)
    return text.upper() if text else ""


def _date_pair(info: dict[str, Any]) -> str:
    reference = _date_from_time(info.get("referenceZeroDopplerStartTime"))
    secondary = _date_from_time(info.get("secondaryZeroDopplerStartTime"))
    if reference and secondary:
        return f"{reference}_{secondary}"
    return ""


def _date_from_time(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    if len(text) < 10:
        return ""
    return text[:10]


def _projection_description(value: Any) -> str:
    if value is None:
        return ""
    try:
        epsg = int(value)
    except (TypeError, ValueError):
        return str(value)

    if 32601 <= epsg <= 32660:
        return f"EPSG:{epsg} WGS 84 / UTM zone {epsg - 32600}N"
    if 32701 <= epsg <= 32760:
        return f"EPSG:{epsg} WGS 84 / UTM zone {epsg - 32700}S"
    if epsg == 4326:
        return "EPSG:4326 WGS 84 geographic longitude/latitude"
    return f"EPSG:{epsg}"


def _first_polarization(h5: "h5py.File", frequency: str) -> str:
    path = f"{GUNW_ROOT}/grids/{frequency}/listOfPolarizations"
    if path not in h5:
        return "HH"
    polarizations = _decode_value(h5[path][()])
    if isinstance(polarizations, list) and polarizations:
        return str(polarizations[0])
    return str(polarizations)


def _robust_limits(
    data: "np.ndarray",
    percentile: tuple[float, float],
) -> tuple[float | None, float | None]:
    _, _, np = _require_plot_dependencies()
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return None, None
    vmin, vmax = np.nanpercentile(finite, percentile)
    if np.isclose(vmin, vmax):
        return None, None
    return float(vmin), float(vmax)


def _print_section(title: str, info: dict[str, Any], keys: list[str]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    for key in keys:
        value = info.get(key)
        if value is None or value == "":
            continue
        print(f"{key}: {_shorten(value)}")


def _shorten(value: Any, limit: int = 180) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _require_plot_dependencies():
    try:
        import h5py
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "GUNW plotting needs h5py, numpy, and matplotlib. Install them with "
            "`pip install -e .` from the insar_tools folder."
        ) from exc
    return h5py, plt, np
