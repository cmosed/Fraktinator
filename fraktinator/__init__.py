"""Fraktinator: a small fractal toolkit.

Two families of fractals are supported:

* **IFS attractors** drawn with the chaos game (Sierpiński triangle, Barnsley
  fern, dragon curve, ...). See :mod:`fraktinator.ifs`.
* **Escape-time sets** on the complex plane (Mandelbrot, Julia, burning ship).
  See :mod:`fraktinator.escape`.

Both are rendered to RGB images and GIFs by :mod:`fraktinator.render`. Every
built-in fractal lives in :mod:`fraktinator.fractals` and is reachable by
name through :func:`get`.

Quick example::

    from fraktinator import get, render_points, save_image
    spec = get("fern")
    pts = spec.generate(n=500_000, seed=1)
    img = render_points(pts, spec, size=800, cmap="viridis")
    save_image(img, "fern.png")
"""

from __future__ import annotations

from .escape import EscapeSpec, escape_time
from .fractals import FractalSpec, get, names, register, specs
from .ifs import IFS, Points, chaos_game
from .render import render_escape, render_points, save_image

__version__ = "0.2.0"

__all__ = [
    "IFS",
    "Points",
    "chaos_game",
    "EscapeSpec",
    "escape_time",
    "FractalSpec",
    "get",
    "names",
    "register",
    "specs",
    "render_points",
    "render_escape",
    "save_image",
    "__version__",
]
