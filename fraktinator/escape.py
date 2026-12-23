"""Escape-time fractals on the complex plane.

For every pixel ``c`` (or every starting point ``z0`` for Julia sets) the map
``z -> z**power + c`` is iterated until ``|z|`` exceeds a bailout radius or
the iteration budget is spent. The number of iterations needed to escape is
the pixel value; points that never escape belong to the set.

The iteration count is smoothed with the classic fractional estimate so the
colour bands blend instead of showing hard steps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

Step = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def _step_mandelbrot(z: np.ndarray, c: np.ndarray, power: float) -> np.ndarray:
    return z**power + c


def _step_burning_ship(z: np.ndarray, c: np.ndarray, power: float) -> np.ndarray:
    z = np.abs(z.real) + 1j * np.abs(z.imag)
    return z**power + c


STEPS: dict[str, Step] = {
    "mandelbrot": _step_mandelbrot,
    "burning_ship": _step_burning_ship,
}


@dataclass(frozen=True)
class EscapeSpec:
    """Parameters of an escape-time fractal.

    ``center`` and ``zoom`` define the viewport: at ``zoom = 1`` the image is
    ``base_width`` units wide. ``julia_c`` switches to Julia mode, where the
    pixel is the start value and ``julia_c`` is the constant.
    """

    step: str = "mandelbrot"
    power: float = 2.0
    center: tuple[float, float] = (-0.75, 0.0)
    zoom: float = 1.0
    base_width: float = 3.5
    max_iter: int = 256
    bailout: float = 4.0
    julia_c: complex | None = None
    flip_y: bool = False  # imaginary axis pointing down (the usual burning-ship view)

    def with_view(self, center: tuple[float, float] | None = None, zoom: float | None = None) -> "EscapeSpec":
        from dataclasses import replace

        return replace(
            self,
            center=center if center is not None else self.center,
            zoom=zoom if zoom is not None else self.zoom,
        )


def grid(spec: EscapeSpec, width: int, height: int) -> np.ndarray:
    """Complex coordinates of every pixel, shape ``(height, width)``."""
    w = spec.base_width / spec.zoom
    h = w * height / width
    cx, cy = spec.center
    xs = np.linspace(cx - w / 2, cx + w / 2, width, dtype=np.float64)
    ys = np.linspace(cy + h / 2, cy - h / 2, height, dtype=np.float64)
    if spec.flip_y:
        ys = ys[::-1]
    return xs[np.newaxis, :] + 1j * ys[:, np.newaxis]


def escape_time(spec: EscapeSpec, width: int, height: int) -> np.ndarray:
    """Smoothed escape iteration per pixel, shape ``(height, width)``.

    Points inside the set get ``max_iter``.
    """
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if spec.step not in STEPS:
        raise ValueError(f"unknown step {spec.step!r}; choose from {sorted(STEPS)}")
    step = STEPS[spec.step]

    pts = grid(spec, width, height)
    if spec.julia_c is None:
        c = pts
        z = np.zeros_like(pts)
    else:
        c = np.full_like(pts, spec.julia_c)
        z = pts.copy()

    result = np.full(pts.shape, float(spec.max_iter), dtype=np.float64)
    active = np.ones(pts.shape, dtype=bool)
    bailout_sq = spec.bailout**2

    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(spec.max_iter):
            z_act = z[active]
            c_act = c[active]
            z_act = step(z_act, c_act, spec.power)
            z[active] = z_act

            mag_sq = (z_act.real**2 + z_act.imag**2)
            escaped = mag_sq > bailout_sq
            if escaped.any():
                idx = np.flatnonzero(active)[escaped]
                # Smooth iteration count: i + 1 - log(log|z|)/log(power).
                mag = np.sqrt(mag_sq[escaped])
                frac = np.log(np.log(mag) / np.log(spec.bailout)) / np.log(spec.power)
                result.flat[idx] = i + 1 - frac
                active.flat[idx] = False
            if not active.any():
                break

    return result
