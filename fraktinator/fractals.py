"""Fractal registry and built-in definitions.

A :class:`FractalSpec` bundles a name, a description and either an
:class:`~fraktinator.ifs.IFS` or an :class:`~fraktinator.escape.EscapeSpec`.
Built-ins below register themselves on import; callers add their own with
:func:`register`.

IFS coefficients follow the ``(a, b, c, d, e, f)`` convention of
:class:`~fraktinator.ifs.IFS`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .escape import EscapeSpec, escape_time
from .ifs import IFS, Points, chaos_game


@dataclass(frozen=True)
class FractalSpec:
    name: str
    description: str
    ifs: IFS | None = None
    escape: EscapeSpec | None = None

    def __post_init__(self) -> None:
        if (self.ifs is None) == (self.escape is None):
            raise ValueError("a FractalSpec needs exactly one of ifs or escape")

    @property
    def kind(self) -> str:
        return "ifs" if self.ifs is not None else "escape"

    # Convenience wrappers so callers can go spec -> data in one call.

    def generate(self, n: int = 1_000_000, seed: int | None = None, **kw) -> Points:
        if self.ifs is None:
            raise TypeError(f"{self.name} is an escape-time fractal; use compute()")
        return chaos_game(self.ifs, n, seed=seed, **kw)

    def compute(self, width: int, height: int, **overrides) -> np.ndarray:
        if self.escape is None:
            raise TypeError(f"{self.name} is an IFS fractal; use generate()")
        spec = self.escape
        if overrides:
            spec = replace(spec, **overrides)
        return escape_time(spec, width, height)


_REGISTRY: dict[str, FractalSpec] = {}


def register(spec: FractalSpec, *, overwrite: bool = False) -> FractalSpec:
    key = spec.name.lower()
    if key in _REGISTRY and not overwrite:
        raise ValueError(f"fractal {spec.name!r} is already registered")
    _REGISTRY[key] = spec
    return spec


def get(name: str) -> FractalSpec:
    try:
        return _REGISTRY[name.lower()]
    except KeyError:
        raise KeyError(
            f"unknown fractal {name!r}; available: {', '.join(names())}"
        ) from None


def names() -> list[str]:
    return sorted(_REGISTRY)


def specs() -> list[FractalSpec]:
    return [_REGISTRY[k] for k in names()]


SQRT3_2 = math.sqrt(3.0) / 2.0


def _regular_polygon(sides: int, radius: float = 1.0) -> list[tuple[float, float]]:
    start = math.pi / 2  # first vertex straight up
    return [
        (radius * math.cos(start + 2 * math.pi * i / sides),
         radius * math.sin(start + 2 * math.pi * i / sides))
        for i in range(sides)
    ]


# --- IFS attractors --------------------------------------------------------

register(FractalSpec(
    name="sierpinski",
    description="Sierpinski triangle: jump halfway towards one of three corners.",
    ifs=IFS.from_polygon(
        [(0.0, 0.0), (1.0, 0.0), (0.5, SQRT3_2)],
        ratio=0.5,
        bounds=(-0.02, 1.02, -0.02, SQRT3_2 + 0.02),
    ),
))

register(FractalSpec(
    name="carpet",
    description="Sierpinski carpet: eight copies at one third scale around a hole.",
    ifs=IFS(
        maps=tuple(
            (1 / 3, 0.0, 0.0, 1 / 3, i / 3, j / 3)
            for i in range(3) for j in range(3) if not (i == 1 and j == 1)
        ),
        bounds=(-0.02, 1.02, -0.02, 1.02),
    ),
))

register(FractalSpec(
    name="pentagon",
    description="Pentagon chaos game (ratio 0.382): a pentaflake-like snowflake.",
    ifs=IFS.from_polygon(_regular_polygon(5), ratio=(3 - math.sqrt(5)) / 2 + 0.0),
))

register(FractalSpec(
    name="hexagon",
    description="Hexagon chaos game with ratio 1/3: a Koch-snowflake-like lattice.",
    ifs=IFS.from_polygon(_regular_polygon(6), ratio=1 / 3),
))

register(FractalSpec(
    name="fern",
    description="Barnsley fern: four maps, one of them chosen 85% of the time.",
    ifs=IFS(
        maps=(
            (0.0, 0.0, 0.0, 0.16, 0.0, 0.0),
            (0.85, 0.04, -0.04, 0.85, 0.0, 1.6),
            (0.2, -0.26, 0.23, 0.22, 0.0, 1.6),
            (-0.15, 0.28, 0.26, 0.24, 0.0, 0.44),
        ),
        probabilities=(0.01, 0.85, 0.07, 0.07),
        bounds=(-2.3, 2.8, -0.1, 10.1),
    ),
))

register(FractalSpec(
    name="dragon",
    description="Heighway dragon curve as a two-map IFS.",
    ifs=IFS(
        maps=(
            (0.5, -0.5, 0.5, 0.5, 0.0, 0.0),
            (-0.5, -0.5, 0.5, -0.5, 1.0, 0.0),
        ),
    ),
))

register(FractalSpec(
    name="levy",
    description="Levy C curve: two rotated half-scale copies.",
    ifs=IFS(
        maps=(
            (0.5, -0.5, 0.5, 0.5, 0.0, 0.0),
            (0.5, 0.5, -0.5, 0.5, 0.5, 0.5),
        ),
    ),
))

register(FractalSpec(
    name="koch",
    description="Koch curve: four maps at one third scale, middle two rotated +/-60 degrees.",
    ifs=IFS(
        maps=(
            (1 / 3, 0.0, 0.0, 1 / 3, 0.0, 0.0),
            (1 / 6, -SQRT3_2 / 3, SQRT3_2 / 3, 1 / 6, 1 / 3, 0.0),
            (1 / 6, SQRT3_2 / 3, -SQRT3_2 / 3, 1 / 6, 0.5, SQRT3_2 / 3),
            (1 / 3, 0.0, 0.0, 1 / 3, 2 / 3, 0.0),
        ),
        bounds=(-0.02, 1.02, -0.05, SQRT3_2 / 3 + 0.05),
    ),
))

register(FractalSpec(
    name="maple",
    description="Maple leaf IFS (four maps).",
    ifs=IFS(
        maps=(
            (0.14, 0.01, 0.0, 0.51, -0.08, -1.31),
            (0.43, 0.52, -0.45, 0.5, 1.49, -0.75),
            (0.45, -0.49, 0.47, 0.47, -1.62, -0.74),
            (0.49, 0.0, 0.0, 0.51, 0.02, 1.62),
        ),
        probabilities=(0.1, 0.35, 0.35, 0.2),
    ),
))

register(FractalSpec(
    name="spiral",
    description="A swirling IFS: one rotating map plus two small copies.",
    ifs=IFS(
        maps=(
            (0.787879, -0.424242, 0.242424, 0.859848, 1.758647, 1.408065),
            (-0.121212, 0.257576, 0.151515, 0.053030, -6.721654, 1.377236),
            (0.181818, -0.136364, 0.090909, 0.181818, 6.086107, 1.568035),
        ),
        probabilities=(0.9, 0.05, 0.05),
    ),
))


# --- Escape-time sets ------------------------------------------------------

register(FractalSpec(
    name="mandelbrot",
    description="The Mandelbrot set: z -> z^2 + c.",
    escape=EscapeSpec(step="mandelbrot", center=(-0.75, 0.0), base_width=3.5),
))

register(FractalSpec(
    name="multibrot",
    description="Mandelbrot with z -> z^3 + c (override --power for other exponents).",
    escape=EscapeSpec(step="mandelbrot", power=3.0, center=(0.0, 0.0), base_width=3.0),
))

register(FractalSpec(
    name="julia",
    description="Julia set for c = -0.8 + 0.156i (override with --julia-c).",
    escape=EscapeSpec(
        step="mandelbrot", center=(0.0, 0.0), base_width=3.2, julia_c=complex(-0.8, 0.156)
    ),
))

register(FractalSpec(
    name="burning-ship",
    description="Burning ship: like Mandelbrot, but with |Re z| + i|Im z| each step.",
    escape=EscapeSpec(step="burning_ship", center=(-0.45, -0.45), base_width=3.4, flip_y=True),
))
