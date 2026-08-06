# insar_tools Examples

This file contains runnable Python and command-line examples. The README keeps
the API and CLI inventory lightweight.

## List Observations From a NISAR Observation-Plan KMZ

From Python:

```python
from insar_tools import list_observations

observations = list_observations(
    "/Users/yagizalp/Downloads/NISAR_ROP358_TFDB_ObservationPlan_CY2026-20260305.kmz",
    relativeOrbit=1,
    frame=4,
    flightDirection="asc",
    start="2026-01-01",
    end="2026-01-31",
)

for observation in observations:
    print(
        observation.flightDirection,
        observation.pathNumber,
        observation.frameNumber,
        observation.acquisition_date,
        observation.radar_mode_mnemonic,
    )
```

From the command line:

```bash
insar-observations /Users/yagizalp/Downloads/NISAR_ROP358_TFDB_ObservationPlan_CY2026-20260305.kmz \
  --relativeOrbit 1 \
  --frame 4 \
  --flightDirection asc \
  --start 2026-01-01 \
  --end 2026-01-31
```

The command also supports `--format csv`, `--format json`, and `--output path`.

## Plot GUNW Products

```python
from insar_tools import GunwProduct

gunw = GunwProduct("/path/to/NISAR_L2_PR_GUNW_....h5")

gunw.info
gunw.dataset_paths()
gunw.product_paths()

unwrapped = gunw.read_product("unwrapped_phase", max_pixels=2_000_000)

fig, axes = gunw.plot()
```

By default this prints product and processing details, then plots wrapped phase,
unwrapped phase, ionosphere phase screen, corrected unwrapped phase, coherence,
and connected components.

To only print the metadata summary:

```python
info = gunw.print_info()
```

To plot boundary samples used for connected-component correction on the
corrected phase:

```python
fig, axes = gunw.plot(
    connected_component_correction="boundary",
    reference_component=1,
    plot_boundary_samples=True,
)
```

## Export a GUNW Product to KMZ

KMZ export uses GDAL's `KMLSUPEROVERLAY` driver. The product is written as a
colored, transparent image overlay for Google Earth or GIS browsing.

```python
from insar_tools import GunwProduct

gunw = GunwProduct("/path/to/NISAR_L2_PR_GUNW_....h5")

kmz_path = gunw.write_kmz(
    "unwrapped_phase",
    "unwrapped_phase.kmz",
    max_pixels=2_000_000,
)
```

For the corrected phase with connected-component offset correction:

```python
kmz_path = gunw.write_kmz(
    "corrected_unwrapped_phase",
    "corrected_unwrapped_phase.kmz",
    connected_component_correction="boundary",
    reference_component=1,
    boundary_search_pixels=40,
)
```

## Export a GUNW Product to GeoTIFF

GeoTIFF export uses GDAL's `GTiff` driver. Unlike KMZ export, this writes the
numeric raster values in the product's projected coordinate system.

```python
from insar_tools import GunwProduct

gunw = GunwProduct("/path/to/NISAR_L2_PR_GUNW_....h5")

tif_path = gunw.write_geotiff(
    "corrected_unwrapped_phase",
    "corrected_unwrapped_phase.tif",
    connected_component_correction="boundary",
    reference_component=1,
    boundary_search_pixels=40,
)
```

## Read an ARIA COSEIS SAR NetCDF Product

COSEIS products are HDF5-backed NetCDF files. `CoseisProduct` uses `h5py` so it
works with the same lightweight dependency stack as the GUNW tools.

```python
from insar_tools import CoseisProduct

coseis = CoseisProduct("/path/to/S1-COSEIS_....nc")

coseis.info
coseis.dataset_paths()
coseis.product_paths()

los = coseis.read_product("los_displacement")

fig, axes = coseis.plot(colorbar_shrink=0.75)
```

To use filtered coherence as a simple ocean/low-coherence display mask:

```python
fig, axes = coseis.plot(
    mask_by_coherence=True,
    coherence_mask_threshold=0.3,
)
```

To mask areas labeled as connected component ID `0`:

```python
fig, axes = coseis.plot(mask_by_connected_component=True)
```

To choose the connected component IDs to mask:

```python
fig, axes = coseis.plot(
    mask_by_connected_component=True,
    connected_component_mask_ids=(0, 3),
)
```

To set explicit color limits:

```python
fig, axes = coseis.plot(
    products=["range_offsets", "azimuth_offsets"],
    color_limits={
        "range_offsets": (-2, 2),
        "azimuth_offsets": (-5, 5),
    },
    mask_by_connected_component=True,
)
```

Named products include `los_displacement`, `coherence`,
`unfiltered_coherence`, `amplitude`, `connected_components`, `range_offsets`,
`azimuth_offsets`, `dense_offsets_snr`, `ionosphere`, and
`ionosphere_burst_ramps`.

## Sentinel-1 and ISCE Helper Commands

Download a Sentinel-1 orbit file:

```bash
insar-download-s1-orbit S1D_IW_SLC__1SDV_20260716T211628_20260716T211655_003704_006A0F_6D30.SAFE
```

Prepare a `topsApp.xml` file:

```bash
insar-prepare-topsappxml REF.SAFE SEC.SAFE --download-dem srtm3
```

Zipped Sentinel-1 products can be passed directly too:

```bash
insar-prepare-topsappxml REF.zip SEC.zip --download-dem srtm3
```

Export a geocoded ISCE raster to KMZ:

```bash
insar-export-isce-geo merged/filt_topophase.flat.geo \
  --format kmz \
  --value-mode phase \
  --cmap cmy
```

The same command can read a packaged topsApp HDF5 product:

```bash
insar-export-isce-geo topsapp_S1D_20260716_20260728_track163_descending_geocoded.h5 \
  --format kmz \
  --h5-product wrapped_phase \
  --value-mode phase \
  --cmap cmy
```

Create a publication-style phase map:

```bash
insar-plot-isce-phase-map merged/filt_topophase.flat.geo \
  --los merged/los.rdr.geo \
  --orbit-direction descending \
  --look-direction right \
  --output kumamoto_phase_map.png \
  --kmz-output kumamoto_phase_map.kmz
```

Or read the phase and LOS products from a packaged topsApp HDF5 file:

```bash
insar-plot-isce-phase-map topsapp_S1D_20260716_20260728_track163_descending_geocoded.h5 \
  --h5-product wrapped_phase \
  --orbit-direction descending \
  --look-direction right \
  --cpt cmy \
  --output kumamoto_phase_map.png \
  --kmz-output kumamoto_phase_map.kmz
```

Faults, coastline vectors, and ocean masking are off by default. For fast ocean
masking, use an existing ISCE/SRTMSWBD file:

```bash
insar-plot-isce-phase-map topsapp_S1D_20260716_20260728_track163_descending_geocoded.h5 \
  --h5-product wrapped_phase \
  --mask-ocean \
  --wbd dem/wbd_1_arcsec/swbdLat_N31_N34_Lon_E129_E133.wbd \
  --output kumamoto_phase_map.png
```

Or let the command download/mosaic NASA SRTMSWBD tiles using Earthdata
credentials from `~/.netrc`. Tiles that NASA CMR does not return are filled as
no-data and masked out; add `--wbd-fail-missing-tiles` if you prefer a hard
failure.

```bash
insar-plot-isce-phase-map topsapp_S1D_20260716_20260728_track163_descending_geocoded.h5 \
  --h5-product wrapped_phase \
  --mask-ocean \
  --download-wbd \
  --wbd-dir dem/wbd_1_arcsec \
  --output kumamoto_phase_map.png
```

## Built-In CMY Colormap

The modified CMY phase colormap is built into `insar_tools` as `cmy`, so it can
be used without an external CPT file.

```python
from insar_tools import get_colormap

cmap = get_colormap("cmy")
```

For the ISCE export and phase-map commands, both forms work:

```bash
insar-export-isce-geo merged/filt_topophase.flat.geo --format kmz --value-mode phase --cmap cmy
insar-plot-isce-phase-map merged/filt_topophase.flat.geo --cpt cmy
```

## Package a Completed topsApp.py Run Into HDF5

```bash
# Compact package: only geocoded products plus metadata.
insar-package-topsapp new_run --product geocoded

# Radar-coordinate package.
insar-package-topsapp new_run --product radar
```

Use `--dry-run` first to list the rasters and raw input size without writing the
HDF5 file. If the output path is omitted, the filename is derived from metadata,
for example `topsapp_S1D_20260716_20260728_track163_descending_geocoded.h5`.
Real package writes show an overall progress bar by default; add
`--no-progress` when redirecting output to a log and you want quieter text.
The packager excludes the large `reference.slc.full` and
`secondary.slc.full` files by default. Add `--include-geom-reference` only when
you need burst-level geometry rasters; it can add tens of GB before compression.

Read a packaged TOPSApp HDF5 file in Python:

```python
from insar_tools import TopsAppProduct

tops = TopsAppProduct("kumamoto_geocoded.h5")
tops.info
tops.product_paths()

wrapped = tops.read_product("wrapped_phase", max_pixels=1_500_000)
fig, axes = tops.plot(["wrapped_phase", "unwrapped_phase", "coherence"])
```

For a radar-coordinate package, the reader now defaults to the `radar` group
from package metadata:

```python
tops = TopsAppProduct("kumamoto_radar.h5")
fig, axes = tops.plot(["wrapped_phase", "ionosphere", "range_offsets"])
```

## Monitor ASF for New Products

`insar-monitor-asf` searches ASF with `asf_search` and records seen products in
a local JSON state file. Use `--bootstrap` the first time to mark existing
matches as already seen.

```bash
insar-monitor-asf \
  --platform NISAR \
  --processing-level GUNW_STD \
  --relative-orbit 24 \
  --frame 25 \
  --start 2026-07-01 \
  --end 2026-08-01 \
  --bootstrap
```

Later checks report only new products:

```bash
insar-monitor-asf \
  --platform NISAR \
  --processing-level GUNW_STD \
  --relative-orbit 24 \
  --frame 25 \
  --start 2026-07-01 \
  --end 2026-08-01
```

For a long-running check every hour:

```bash
insar-monitor-asf \
  --platform NISAR \
  --processing-level GUNW_STD \
  --relative-orbit 24 \
  --frame 25 \
  --start 2026-07-01 \
  --end 2026-08-01 \
  --interval-minutes 60
```

In interval mode, transient ASF/CMR/network errors are logged and the monitor
continues after the next sleep interval. If CMR is consistently slow, increase
the timeout:

```bash
insar-monitor-asf ... --interval-minutes 60 --cmr-timeout 120
```
