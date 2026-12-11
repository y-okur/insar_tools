# insar_tools

Small Python utilities for working with SAR-InSAR products, maps, and processing outputs.

For runnable examples, see [EXAMPLES.md](EXAMPLES.md).

## Install

From this folder:

```bash
pip install -e .
```

This installs `insar_tools` in editable mode along with `asf_search`, `h5py`,
`numpy`, `matplotlib`, and `pandas`.

Python 3.8 or newer is supported. To install inside an existing ISCE/GDAL
environment without disturbing its compiled dependencies, use:

```bash
pip install -e . --no-deps
```

If you are installing into an existing ISCE/GDAL environment, such as an
`isce2` processing environment, skip the conda environment update step. That
environment should already provide the compiled GDAL stack, including the HDF5
plugin.

Use the conda environment file only when creating or updating a separate
dedicated `insar_tools` environment:

```bash
conda env update -f environment.yml
```

The HDF5 plugin for GDAL comes from conda-forge's `libgdal-hdf5` package.
GDAL is intentionally not listed as a pip dependency because its Python package
must match the native `libgdal` version installed in the conda environment.

## Python API

These names are exported directly from `insar_tools`.

| Name | Type | Purpose |
| --- | --- | --- |
| `Observation` | dataclass | One NISAR planned acquisition from an observation-plan KMZ. |
| `GunwProduct` | class | Notebook-friendly reader, plotter, KMZ exporter, and GeoTIFF exporter for NISAR GUNW HDF5 products. |
| `CoseisProduct` | class | Notebook-friendly reader, plotter, and GeoTIFF exporter for ARIA COSEIS SAR NetCDF products. |
| `TopsAppProduct` | class | Notebook-friendly reader and plotter for HDF5 packages created from ISCE2 `topsApp.py` outputs. |
| `list_observations()` | function | Return matching NISAR planned observations from a KMZ. |
| `iter_observations()` | function | Iterate matching NISAR planned observations from a KMZ. |
| `read_gunw_info()` | function | Read GUNW metadata into a dictionary. |
| `print_gunw_info()` | function | Print and return GUNW metadata. |
| `plot_gunw_products()` | function | Functional wrapper for plotting GUNW products. |
| `write_gunw_product_kmz()` | function | Functional wrapper for exporting a colored GUNW KMZ overlay. |
| `write_gunw_product_geotiff()` | function | Functional wrapper for exporting numeric GUNW GeoTIFF data. |
| `read_coseis_info()` | function | Read ARIA COSEIS metadata into a dictionary. |
| `print_coseis_info()` | function | Print and return ARIA COSEIS metadata. |
| `read_topsapp_info()` | function | Read packaged TOPSApp HDF5 metadata into a dictionary. |
| `print_topsapp_info()` | function | Print and return packaged TOPSApp HDF5 metadata. |
| `read_isce_raster_metadata()` | function | Read ISCE raster sidecar XML metadata. |
| `read_isce_raster()` | function | Read an ISCE raster into a NumPy array. |
| `read_geo_extent()` | function | Read geographic extent from ISCE `.vrt` or `.xml` metadata. |
| `parse_s1_safe_name()` | function | Parse Sentinel-1 SAFE filename metadata. |
| `download_s1_orbit()` | function | Find and download a matching Sentinel-1 orbit file. |
| `prepare_isce2_wbd()` | function | Prepare an ISCE/SRTMSWBD water-body mask for fast ocean masking. |
| `apply_wbd_land_mask()` | function | Mask raster arrays using an ISCE/SRTMSWBD water-body file. |
| `cmy` | object | Built-in modified CMY wrapped-phase colormap. |
| `get_colormap()` | function | Return an insar_tools or matplotlib colormap by name, including `cmy`. |
| `cmy_colormap()` | function | Construct the built-in modified CMY phase colormap. |
| `register_insar_colormaps()` | function | Register built-in colormaps with matplotlib. |

## Product Class Methods

| Class | Common methods/properties |
| --- | --- |
| `GunwProduct` | `info`, `print_info()`, `dataset_paths()`, `product_paths()`, `first_polarization()`, `read_dataset()`, `read_product()`, `plot()`, `write_kmz()`, `write_geotiff()` |
| `CoseisProduct` | `info`, `print_info()`, `dataset_paths()`, `product_paths()`, `read_dataset()`, `read_product()`, `plot()`, `write_geotiff()` |
| `TopsAppProduct` | `info`, `print_info()`, `dataset_paths()`, `product_paths()`, `read_dataset()`, `read_product()`, `product_info()`, `extent()`, `plot()` |

## CLI

After `pip install -e .`, these command-line tools are available.

| Command | Purpose |
| --- | --- |
| `insar-observations` | List planned NISAR observations from an observation-plan KMZ. |
| `insar-download-s1-orbit` | Download the matching Sentinel-1 orbit file for a SAFE name or path. |
| `insar-prepare-topsappxml` | Prepare a `topsApp.xml` file for a Sentinel-1 pair, including orbit download and optional DEM preparation. |
| `insar-export-isce-geo` | Export ISCE `.geo` rasters or packaged topsApp HDF5 products to PNG, KML, or KMZ overlays. |
| `insar-plot-isce-phase-map` | Create a publication-style phase map from geocoded ISCE outputs or packaged topsApp HDF5 products. |
| `insar-monitor-asf` | Monitor ASF Search for new products matching platform, orbit, frame, and date filters; interval mode keeps running after transient ASF/CMR errors. |
| `insar-package-topsapp` | Package completed ISCE2 `topsApp.py` outputs into compact HDF5 files. |

Use `--help` with any command to see its options:

```bash
insar-package-topsapp --help
insar-export-isce-geo --help
```

## Built-In Colormaps

| Name | Purpose |
| --- | --- |
| `cmy` | Modified CMY wrapped-phase colormap with limits `-pi` to `+pi`. |

### RINC ionosphere comparison

Plot the two multilooked subbands, masked unwrapped full band, initial ionosphere,
outlier-masked ionosphere, filtered ionosphere, and the original/corrected
interferograms. All eight panels use the built-in CMY colormap and wrapped
phase limits −π to π.

```python
from insar_tools import plot_rinc_ionosphere
import matplotlib.pyplot as plt

fig, axes = plot_rinc_ionosphere(
    'rinc_example/20170408_20170909/insar',
    output='outputs/rinc_ionosphere.png',
)
plt.show()
```

The function reads `NINFX`/`NINFY` from `insar/interf.par` and `rglk2`/`azlk2`
from the pair's `AutoRinc.par`. Override with `parameter_file=...` or
`looks=(11, 11)`. The second-look dimensions use integer division, checked
against every input file's byte count. Inputs default to little-endian float32
or complex64; use `byte_order='>'` for big-endian data. Zero-valued samples
are displayed white as no-data; use `mask_zeros=False` to retain true zero
phase. Panel widths are standardized in radar coordinates for comparison.
The function returns the figure and eight axes without opening a window.

```bash
insar-plot-rinc-ion rinc_example/20170408_20170909/insar \
  --output outputs/rinc_ionosphere.png
```
