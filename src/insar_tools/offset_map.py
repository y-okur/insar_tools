#!/usr/bin/env python3
"""Compatibility wrapper for offset-map plotting."""

from __future__ import annotations

import sys

from insar_tools.map_plot import main as map_main


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return map_main(["--preset", "offset", *args])


if __name__ == "__main__":
    raise SystemExit(main())
