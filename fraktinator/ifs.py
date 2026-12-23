"""Iterated function systems and the chaos game.

An IFS is a list of affine maps ``f_k(p) = A_k @ p + b_k`` with probabilities
``p_k``. The chaos game starts at any point and repeatedly applies a randomly
chosen map. The visited points trace the attractor of the system.

The implementation runs many independent chains side by side, so every step
is one vectorised numpy operation over all chains instead of a Python loop
over every point. Any single chain converges to the same attractor, so the
union of all chains is the same picture, just computed much faster.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

Bounds = tuple[float, float, float, float]  # xmin, xmax, ymin, ymax


@dataclass(frozen=True)
class Points:
    """Points produced by the chaos game.

    ``xy`` has shape ``(n, 2)``. ``map_index`` has shape ``(n,)`` and says
    which map produced each point, which is handy for colouring.
    """

    xy: np.ndarray
    map_index: np.ndarray

    def __len__(self) -> int:
        return int(self.xy.shape[0])

    @property
    def x(self) -> np.ndarray:
        return self.xy[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self.xy[:, 1]

    def bounds(self, pad: float = 0.02) -> Bounds:
        """Axis-aligned bounds of the points with a relative margin."""
        xmin, ymin = self.xy.min(axis=0)
        xmax, ymax = self.xy.max(axis=0)
        w = max(xmax - xmin, 1e-9)
        h = max(ymax - ymin, 1e-9)
        return (
            float(xmin - pad * w),
            float(xmax + pad * w),
            float(ymin - pad * h),
            float(ymax + pad * h),
        )

    def head(self, n: int) -> "Points":
        return Points(self.xy[:n], self.map_index[:n])


@dataclass(frozen=True)
class IFS:
    """A set of affine maps with selection probabilities.

    Each map is given as six numbers ``(a, b, c, d, e, f)`` meaning::

        x' = a*x + b*y + e
        y' = c*x + d*y + f

    ``probabilities`` may be omitted; then every map is picked with the same
    chance. ``bounds`` is an optional fixed viewport so that renders of the
    same fractal always share the same framing.
    """

    maps: tuple[tuple[float, float, float, float, float, float], ...]
    probabilities: tuple[float, ...] | None = None
    bounds: Bounds | None = None

    def __post_init__(self) -> None:
        if not self.maps:
            raise ValueError("an IFS needs at least one map")
        for m in self.maps:
            if len(m) != 6:
                raise ValueError(f"each map needs 6 coefficients, got {m!r}")
        if self.probabilities is not None:
            if len(self.probabilities) != len(self.maps):
                raise ValueError("probabilities must match the number of maps")
            if any(p < 0 for p in self.probabilities) or sum(self.probabilities) <= 0:
                raise ValueError("probabilities must be non-negative and not all zero")

    # --- numpy views ---------------------------------------------------

    @property
    def matrices(self) -> np.ndarray:
        """Shape ``(k, 2, 2)`` linear parts."""
        m = np.asarray(self.maps, dtype=np.float64)
        return m[:, :4].reshape(-1, 2, 2)

    @property
    def offsets(self) -> np.ndarray:
        """Shape ``(k, 2)`` translations."""
        return np.asarray(self.maps, dtype=np.float64)[:, 4:6]

    @property
    def weights(self) -> np.ndarray:
        """Normalised probabilities, shape ``(k,)``."""
        if self.probabilities is None:
            return np.full(len(self.maps), 1.0 / len(self.maps))
        p = np.asarray(self.probabilities, dtype=np.float64)
        return p / p.sum()

    # --- helpers -------------------------------------------------------

    @classmethod
    def from_polygon(
        cls,
        vertices: Sequence[tuple[float, float]],
        ratio: float = 0.5,
        bounds: Bounds | None = None,
    ) -> "IFS":
        """Classic chaos game: jump a fraction ``ratio`` towards a random vertex."""
        maps = tuple(
            (ratio, 0.0, 0.0, ratio, (1 - ratio) * vx, (1 - ratio) * vy)
            for vx, vy in vertices
        )
        return cls(maps=maps, bounds=bounds)

    def to_dict(self) -> dict:
        d: dict = {"maps": [list(m) for m in self.maps]}
        if self.probabilities is not None:
            d["probabilities"] = list(self.probabilities)
        if self.bounds is not None:
            d["bounds"] = list(self.bounds)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "IFS":
        maps = tuple(tuple(float(v) for v in m) for m in d["maps"])
        probs = d.get("probabilities")
        bounds = d.get("bounds")
        return cls(
            maps=maps,
            probabilities=tuple(float(p) for p in probs) if probs else None,
            bounds=tuple(float(b) for b in bounds) if bounds else None,  # type: ignore[arg-type]
        )


def chaos_game(
    ifs: IFS,
    n: int,
    seed: int | None = None,
    chains: int = 4096,
    burn_in: int = 32,
    dtype=np.float32,
) -> Points:
    """Run the chaos game and return ``n`` points on the attractor.

    ``chains`` independent walkers advance together; ``burn_in`` initial steps
    of every chain are discarded so that the starting point does not show.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    chains = max(1, min(chains, n))
    steps = -(-n // chains)  # ceil division
    total = steps + burn_in

    rng = np.random.default_rng(seed)
    A = ifs.matrices
    b = ifs.offsets
    cdf = np.cumsum(ifs.weights)
    cdf[-1] = 1.0  # guard against floating-point drift

    pos = np.zeros((chains, 2), dtype=np.float64)
    out = np.empty((total, chains, 2), dtype=dtype)
    idx = np.empty((total, chains), dtype=np.int16)

    for s in range(total):
        k = np.searchsorted(cdf, rng.random(chains), side="right")
        k = np.minimum(k, len(cdf) - 1)
        pos = np.einsum("nij,nj->ni", A[k], pos) + b[k]
        out[s] = pos
        idx[s] = k

    xy = out[burn_in:].reshape(-1, 2)[:n]
    mi = idx[burn_in:].reshape(-1)[:n]
    return Points(xy=xy, map_index=mi)


def _as_tuple(values: Iterable[float]) -> tuple[float, ...]:
    return tuple(float(v) for v in values)
