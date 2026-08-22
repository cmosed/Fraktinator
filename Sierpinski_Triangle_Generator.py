#!/usr/bin/env python3
"""Draws the Sierpiński triangle.

How it works: pick a random corner of a triangle, move halfway toward it,
and repeat. After millions of points, the famous fractal appears.

Examples
--------
    python Sierpinski_Triangle_Generator.py
    python Sierpinski_Triangle_Generator.py -n 50000000
    python Sierpinski_Triangle_Generator.py -n 50000000 --seed 7 --cmap magma -o tri.png
    python Sierpinski_Triangle_Generator.py -n 50000000 --render hist --size 4096 -o tri.png

Note: 1e9 points needs ~30 GB of RAM. Keep ``n`` small unless you have a big machine.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# Height of a triangle with side length 1.
HEIGHT = np.sqrt(3.0) / 2.0

# The three corners of our triangle.
VERTICES = np.array(
    [[0.0, 0.0], [1.0, 0.0], [0.5, HEIGHT]],
    dtype=np.float32,
)

DEFAULT_ITERATIONS = 1_000_000
BURN_IN = 20  # skip the first few points so the pattern starts clean


def generate_sierpinski(
    n: int = DEFAULT_ITERATIONS, seed: int | None = None, burn_in: int = BURN_IN
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``n`` points. Returns (x, y, vertex), where vertex is the
    corner each point last aimed at (used to color it)."""
    rng = np.random.default_rng(seed)
    kappa = rng.integers(0, 3, size=n).astype(np.int8)

    # Each step: move halfway toward a random corner.
    # This chain can be computed all at once with a filter.
    offset = VERTICES[kappa] * np.float32(0.5)  # halfway offsets, shape (n, 2)
    x, y = _iir_filter(offset[:, 0], offset[:, 1], decay=np.float32(0.5))

    return x[burn_in:], y[burn_in:], kappa[burn_in:]


def _iir_filter(
    x_in: np.ndarray, y_in: np.ndarray, decay: np.float32
) -> tuple[np.ndarray, np.ndarray]:
    """One fast pass computing out[i] = decay * out[i-1] + in[i]."""
    try:
        from scipy.signal import lfilter

        b = np.array([1.0], dtype=np.float32)
        a = np.array([1.0, -decay], dtype=np.float32)
        return lfilter(b, a, x_in), lfilter(b, a, y_in)
    except ImportError:  # if scipy is missing, use a plain loop instead
        x = np.empty_like(x_in)
        y = np.empty_like(y_in)
        ax = ay = 0.0
        for i in range(x_in.size):
            ax = decay * ax + x_in[i]
            ay = decay * ay + y_in[i]
            x[i] = ax
            y[i] = ay
        return x, y


def render_scatter(
    x: np.ndarray,
    y: np.ndarray,
    vertex: np.ndarray,
    cmap: str,
    background: str,
    point_size: float,
    output: Path | None,
    dpi: int,
    show: bool,
) -> None:
    """Plot every point as a tiny colored dot."""
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor(background)
    ax.set_facecolor(background)
    ax.scatter(
        x,
        y,
        c=vertex,
        cmap=cmap,
        s=point_size,
        marker=".",
        linewidths=0,
        edgecolors="none",
    )
    _finish(fig, ax, output, dpi, show)


def render_histogram(
    x: np.ndarray,
    y: np.ndarray,
    cmap: str,
    background: str,
    bins: int,
    output: Path | None,
    dpi: int,
    show: bool,
) -> None:
    """Color each pixel by how many points land in it (log scale)."""
    counts, _, _ = np.histogram2d(
        x, y, bins=bins, range=[[0.0, 1.0], [0.0, HEIGHT]]
    )
    image = np.log1p(counts)  # log scale so thin parts stay visible
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor(background)
    ax.imshow(
        image.T,
        origin="lower",
        extent=[0.0, 1.0, 0.0, HEIGHT],
        cmap=cmap,
        aspect="equal",
        interpolation="bilinear",
    )
    _finish(fig, ax, output, dpi, show)


def _finish(fig, ax, output: Path | None, dpi: int, show: bool) -> None:
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.1)
    if output:
        fig.savefig(
            output, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor()
        )
    if show:
        plt.show()
    else:
        plt.close(fig)


def _ensure_backend(show: bool, output: Path | None) -> None:
    """When only saving (no window), use the non-interactive backend."""
    if output and not show:
        matplotlib.use("Agg", force=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="Sierpinski_Triangle_Generator.py",
        description="Render the Sierpiński triangle via the chaos game.",
        epilog="Tip: for >1e8 points you'll want at least ~8 GB of free RAM.",
    )
    parser.add_argument(
        "-n",
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        metavar="N",
        help=f"number of points to generate (default: {DEFAULT_ITERATIONS:,})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="random seed for reproducible output",
    )
    parser.add_argument(
        "--render",
        choices=("scatter", "hist"),
        default="scatter",
        help="rendering style: raw points or density heatmap (default: scatter)",
    )
    parser.add_argument(
        "--cmap",
        default="viridis",
        help="Matplotlib colormap name (default: viridis)",
    )
    parser.add_argument(
        "--background",
        default="black",
        help="figure background color (default: black)",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=0.05,
        help="scatter marker area (default: 0.05)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=2048,
        metavar="BINS",
        help="histogram resolution in bins per axis (default: 2048)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="output DPI when saving (default: 300)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="save figure to this path (format inferred from extension, e.g. tri.png/.svg/.pdf)",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="do not open an interactive window",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    show = not args.no_show
    _ensure_backend(show, args.output)

    start = time.perf_counter()
    x, y, vertex = generate_sierpinski(args.iterations, args.seed)
    print(f"Generated {x.size:,} points in {time.perf_counter() - start:.2f}s")

    if args.render == "hist":
        render_histogram(
            x, y, args.cmap, args.background, args.size, args.output, args.dpi, show
        )
    else:
        render_scatter(
            x,
            y,
            vertex,
            args.cmap,
            args.background,
            args.point_size,
            args.output,
            args.dpi,
            show,
        )

    if args.output:
        print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())