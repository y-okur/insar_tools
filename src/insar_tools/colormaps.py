"""Built-in colormaps for InSAR visualization."""

from __future__ import annotations

from typing import Any


CMY_PHASE_LIMITS = (-3.1415926536, 3.1415926536)


CMY_RGB_STOPS = (
    (0.00000, (242, 79, 243)),
    (0.03125, (249, 81, 234)),
    (0.06250, (253, 88, 223)),
    (0.09375, (254, 99, 210)),
    (0.12500, (255, 114, 195)),
    (0.15625, (255, 130, 179)),
    (0.18750, (255, 145, 164)),
    (0.21875, (255, 159, 150)),
    (0.25000, (255, 174, 134)),
    (0.28125, (255, 190, 119)),
    (0.31250, (255, 204, 105)),
    (0.34375, (252, 219, 92)),
    (0.37500, (244, 231, 89)),
    (0.40625, (231, 240, 94)),
    (0.43750, (211, 247, 106)),
    (0.46875, (186, 252, 126)),
    (0.50000, (155, 254, 154)),
    (0.53125, (126, 252, 185)),
    (0.56250, (105, 248, 210)),
    (0.59375, (93, 242, 230)),
    (0.62500, (87, 232, 244)),
    (0.65625, (90, 221, 252)),
    (0.68750, (102, 207, 255)),
    (0.71875, (116, 193, 255)),
    (0.75000, (132, 178, 255)),
    (0.78125, (147, 162, 255)),
    (0.81250, (162, 147, 255)),
    (0.84375, (177, 132, 255)),
    (0.87500, (192, 117, 255)),
    (0.90625, (207, 102, 255)),
    (0.93750, (221, 90, 253)),
    (0.96875, (232, 82, 250)),
    (1.00000, (241, 79, 244)),
)


def cmy_colormap(name: str = "cmy") -> Any:
    """Return the built-in modified CMY phase colormap."""

    import matplotlib.colors as mcolors

    colors = [(position, tuple(channel / 255.0 for channel in rgb)) for position, rgb in CMY_RGB_STOPS]
    return mcolors.LinearSegmentedColormap.from_list(name, colors)


cmy = cmy_colormap("cmy")


def register_insar_colormaps() -> None:
    """Register built-in colormaps with matplotlib if they are not present."""

    import matplotlib as mpl

    if "cmy" in mpl.colormaps:
        return
    mpl.colormaps.register(cmy, name="cmy")


def get_colormap(name: str) -> Any:
    """Return an insar_tools or matplotlib colormap by name."""

    import matplotlib as mpl

    if name == "cmy":
        register_insar_colormaps()
    return mpl.colormaps[name]


def is_builtin_colormap(name: str) -> bool:
    return name == "cmy"
