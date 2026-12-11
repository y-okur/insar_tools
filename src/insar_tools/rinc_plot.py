"""Display RINC ionosphere estimation stages on a common wrapped phase scale."""

import argparse
from pathlib import Path

import numpy as np

from insar_tools.colormaps import get_colormap


PRODUCTS = (
    ('sub.1/interf.flt.sub.sm.mlt', 'Lower subband', True, False),
    ('sub.2/interf.flt.sub.sm.mlt', 'Upper subband', True, False),
    ('temp.mlt.unw.mask', 'Unwrapped full band\n(masked)', False, False),
    ('temp.ion', 'Initial ionosphere', False, False),
    ('temp.ion.mask', 'Ionosphere\n(outlier masked)', False, False),
    ('temp.ion.mask.filt', 'Filtered ionosphere', False, False),
    ('interf.flt.sub.sm', 'Before correction', True, True),
    ('interf.flt.sub.sm.ion', 'After correction', True, True),
)


def plot_rinc_ionosphere(insar_dir, output=None, *, parameter_file=None,
                         looks=None, cmap='cmy', mask_zeros=True,
                         byte_order='<', figsize=(18, 7), dpi=180):
    """Return (figure, axes) for eight RINC phase products, optionally saving.

    Read NINFX/NINFY from interf.par and second range/azimuth looks from
    ../AutoRinc.par (or supply ``looks=(range, azimuth)``). Real rasters are
    float32 radians; interferograms are complex64. Zero values are treated as
    RINC no-data by default; set mask_zeros=False to retain real zero phase.
    All panels use standardized widths in radar coordinates, without geocoding.
    Missing products and incorrect file sizes raise errors. The caller owns
    the returned figure and can display it with plt.show().
    """
    import matplotlib.pyplot as plt

    directory = Path(insar_dir).expanduser()
    parameters = {}
    for line in (directory / 'interf.par').read_text().splitlines():
        fields = line.split('!')[0].split()
        if len(fields) >= 2:
            parameters[fields[1]] = fields[0]
    full_shape = (int(parameters['NINFY']), int(parameters['NINFX']))
    if looks is None:
        path = Path(parameter_file).expanduser() if parameter_file else directory.parent / 'AutoRinc.par'
        config = {}
        for line in path.read_text().splitlines():
            key, sep, value = line.split('#')[0].partition('=')
            if sep:
                config[key.strip()] = value.strip()
        looks = (int(config['rglk2']), int(config['azlk2']))
    if len(looks) != 2 or any(int(v) != v or v <= 0 for v in looks):
        raise ValueError('looks must contain positive integer range and azimuth factors')
    if byte_order not in ('<', '>'):
        raise ValueError("byte_order must be '<' or '>'")
    coarse_shape = (full_shape[0] // int(looks[1]), full_shape[1] // int(looks[0]))
    if min(coarse_shape) <= 0:
        raise ValueError('Second looks exceed the raster dimensions')

    panels = []
    for filename, title, complex_data, full in PRODUCTS:
        shape = full_shape if full else coarse_shape
        dtype = np.dtype(byte_order + ('c8' if complex_data else 'f4'))
        path = directory / filename
        expected = shape[0] * shape[1] * dtype.itemsize
        if path.stat().st_size != expected:
            raise ValueError(f'{path}: expected {expected} bytes for shape {shape}, found {path.stat().st_size}')
        data = np.fromfile(path, dtype=dtype).reshape(shape)
        invalid = ~np.isfinite(data)
        if mask_zeros:
            invalid |= data == 0
        phase = np.angle(data) if complex_data else (data.astype(float) + np.pi) % (2 * np.pi) - np.pi
        panels.append(np.ma.array(phase, mask=invalid))

    fig, axes = plt.subplots(1, 8, figsize=figsize)
    fig.subplots_adjust(left=.015, right=.99, top=.83, bottom=.20, wspace=.10)
    colormap = get_colormap(cmap).copy()
    colormap.set_bad('white')
    for ax, (_, title, _, _), phase in zip(axes, PRODUCTS, panels):
        im = ax.imshow(phase, cmap=colormap, vmin=-np.pi, vmax=np.pi,
                       origin='upper', interpolation='nearest', aspect='auto')
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f'RINC ionosphere estimation — {directory.parent.name}', fontsize=15)
    cax = fig.add_axes([.36, .105, .28, .025])
    colorbar = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-np.pi, 0, np.pi])
    colorbar.ax.set_xticklabels(['−π', '0', 'π'])
    colorbar.set_label('Wrapped phase (rad)')
    fig.text(.5, .025, 'Radar coordinates; panel widths standardized for display. '
             + ('White: zero or nonfinite samples.' if mask_zeros else 'White: nonfinite samples.'),
             ha='center', fontsize=9)
    if output is not None:
        target = Path(output).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=dpi)
    return fig, axes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('insar_dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parameter-file', type=Path)
    parser.add_argument('--looks', nargs=2, type=int, metavar=('RANGE', 'AZIMUTH'))
    parser.add_argument('--keep-zeros', action='store_true')
    parser.add_argument('--byte-order', choices=['<', '>'], default='<')
    args = parser.parse_args(argv)
    fig, _ = plot_rinc_ionosphere(args.insar_dir, args.output,
                                 parameter_file=args.parameter_file, looks=args.looks,
                                 mask_zeros=not args.keep_zeros, byte_order=args.byte_order)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
