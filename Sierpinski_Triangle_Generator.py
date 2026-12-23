#!/usr/bin/env python3
"""Legacy entry point: draws the Sierpiński triangle.

This script is kept so old commands keep working. It forwards to the
``fraktinator`` package, which also knows a dozen other fractals and can
animate them. Run ``fraktinator --help`` to see everything.

Examples
--------
    python Sierpinski_Triangle_Generator.py
    python Sierpinski_Triangle_Generator.py -n 50000000 --seed 7 --cmap magma -o tri.png --no-show
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

DEFAULT_ITERATIONS = 1_000_000


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="Sierpinski_Triangle_Generator.py",
        description="Render the Sierpiński triangle via the chaos game (legacy wrapper around fraktinator).",
    )
    parser.add_argument("-n", "--iterations", type=int, default=DEFAULT_ITERATIONS, metavar="N")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--render", choices=("scatter", "hist"), default="scatter",
                        help="scatter = colour by corner, hist = colour by density")
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--background", default="black")
    parser.add_argument("--point-size", type=float, default=0.05, help="ignored (kept for compatibility)")
    parser.add_argument("--size", type=int, default=2048, metavar="BINS", help="image width in pixels")
    parser.add_argument("--dpi", type=int, default=300, help="ignored (kept for compatibility)")
    parser.add_argument("-o", "--output", type=Path, default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        from fraktinator import get, render_points, save_image
        from fraktinator.render import show_image
    except ImportError:
        print("fraktinator is not installed; run: pip install -e .", file=sys.stderr)
        return 1

    spec = get("sierpinski")
    start = time.perf_counter()
    pts = spec.generate(args.iterations, seed=args.seed)
    print(f"Generated {len(pts):,} points in {time.perf_counter() - start:.2f}s")

    img = render_points(
        pts, spec, size=args.size, cmap=args.cmap, background=args.background,
        color_by="map" if args.render == "scatter" else "density",
    )
    if args.output:
        save_image(img, args.output)
        print(f"Saved {args.output}")
    if not args.no_show:
        show_image(img, title="Sierpiński triangle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
