"""Turn fractal data into RGB images and animated GIFs.

* :func:`render_points` rasterises chaos-game points into a density image.
  Pixels can be coloured by how many points land in them (``color_by="density"``)
  or by which IFS map produced them (``color_by="map"``).
* :func:`render_escape` colours an escape-time array with a colormap.
* :func:`growth_frames` / :func:`zoom_frames` build GIF frame lists and
  :func:`save_gif` writes them.

Images are ``uint8`` arrays of shape ``(height, width, 3)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable, Literal

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_rgb

from .fractals import FractalSpec
from .ifs import Bounds, Points


ColorBy = Literal["density", "map"]


def _cmap(name: str):
    try:
        return colormaps[name]
    except KeyError:
        raise ValueError(f"unknown colormap {name!r}") from None


def image_shape(bounds: Bounds, size: int) -> tuple[int, int]:
    """``(width, height)`` for a given bounds box, with ``size`` as the width."""
    xmin, xmax, ymin, ymax = bounds
    aspect = (ymax - ymin) / max(xmax - xmin, 1e-12)
    height = max(1, int(round(size * aspect)))
    return size, height


def resolve_bounds(points: Points, spec: FractalSpec | None) -> Bounds:
    if spec is not None and spec.ifs is not None and spec.ifs.bounds is not None:
        return spec.ifs.bounds
    return points.bounds()


def _histogram(points: Points, bounds: Bounds, width: int, height: int, mask=None) -> np.ndarray:
    xy = points.xy if mask is None else points.xy[mask]
    xmin, xmax, ymin, ymax = bounds
    counts, _, _ = np.histogram2d(
        xy[:, 1].astype(np.float64),
        xy[:, 0].astype(np.float64),
        bins=(height, width),
        range=[[ymin, ymax], [xmin, xmax]],
    )
    return counts[::-1]  # row 0 at the top of the image


def _tone(counts: np.ndarray, gamma: float, clip_percentile: float = 99.5) -> np.ndarray:
    """Log-compress and normalise counts to [0, 1].

    The white point is a high percentile of the lit pixels rather than the
    single densest pixel, so a dense stem or core does not drown the rest.
    """
    v = np.log1p(counts)
    lit = v[v > 0]
    if lit.size:
        peak = float(np.percentile(lit, clip_percentile))
        if peak > 0:
            v = np.minimum(v / peak, 1.0)
    if gamma != 1.0:
        v = v ** (1.0 / gamma)
    return v


def render_points(
    points: Points,
    spec: FractalSpec | None = None,
    *,
    size: int = 1024,
    cmap: str = "viridis",
    background: str = "black",
    color_by: ColorBy = "density",
    gamma: float = 1.0,
    bounds: Bounds | None = None,
) -> np.ndarray:
    """Rasterise chaos-game points.

    ``size`` is the image width; the height follows the bounds' aspect ratio.
    """
    if bounds is None:
        bounds = resolve_bounds(points, spec)
    width, height = image_shape(bounds, size)
    bg = np.asarray(to_rgb(background), dtype=np.float64)
    cm = _cmap(cmap)

    if color_by == "density":
        counts = _histogram(points, bounds, width, height)
        v = _tone(counts, gamma)
        rgba = cm(v)[..., :3]
        alpha = v[..., np.newaxis]
        rgb = rgba * alpha + bg * (1 - alpha)
    elif color_by == "map":
        k = int(points.map_index.max()) + 1
        total = np.zeros((height, width), dtype=np.float64)
        colour = np.zeros((height, width, 3), dtype=np.float64)
        for i in range(k):
            counts = _histogram(points, bounds, width, height, mask=points.map_index == i)
            total += counts
            colour += counts[..., np.newaxis] * np.asarray(cm(i / max(k - 1, 1))[:3])
        with np.errstate(invalid="ignore", divide="ignore"):
            colour = np.where(total[..., np.newaxis] > 0, colour / total[..., np.newaxis], 0.0)
        alpha = _tone(total, gamma)[..., np.newaxis]
        rgb = colour * alpha + bg * (1 - alpha)
    else:
        raise ValueError("color_by must be 'density' or 'map'")

    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def render_escape(
    iterations: np.ndarray,
    max_iter: int,
    *,
    cmap: str = "magma",
    inside: str = "black",
    cycles: float = 1.0,
) -> np.ndarray:
    """Colour an escape-time array.

    ``cycles`` > 1 repeats the colormap several times across the iteration
    range, which brings out detail near the boundary.
    """
    cm = _cmap(cmap)
    inside_rgb = np.asarray(to_rgb(inside), dtype=np.float64)
    t = np.clip(iterations / max_iter, 0.0, 1.0)
    t = np.sqrt(t)  # spread the early iterations, where most pixels live
    if cycles != 1.0:
        t = np.mod(t * cycles, 1.0)
    rgb = cm(t)[..., :3]
    is_inside = iterations >= max_iter
    rgb[is_inside] = inside_rgb
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)


def save_image(image: np.ndarray, path: str | Path) -> Path:
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image, mode="RGB").save(path)
    return path


def show_image(image: np.ndarray, title: str = "") -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 8 * image.shape[0] / image.shape[1]))
    ax.imshow(image)
    ax.axis("off")
    if title:
        fig.canvas.manager.set_window_title(title)
    fig.tight_layout(pad=0)
    plt.show()


Progress = Callable[[int, int], None] | None


def save_gif(frames: Iterable[np.ndarray], path: str | Path, fps: float = 20, loop: int = 0) -> Path:
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(f, mode="RGB") for f in frames]
    if not images:
        raise ValueError("no frames to save")
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(round(1000 / fps)),
        loop=loop,
        optimize=False,
    )
    return path


def growth_frames(
    points: Points,
    spec: FractalSpec | None,
    frames: int,
    *,
    size: int = 512,
    hold: int = 10,
    progress: Progress = None,
    **render_kw,
) -> list[np.ndarray]:
    """Render ``frames`` images with a geometrically growing number of points.

    The last frame is repeated ``hold`` times so the finished picture lingers.
    """
    if frames < 1:
        raise ValueError("frames must be >= 1")
    n = len(points)
    bounds = resolve_bounds(points, spec)
    counts = np.unique(np.geomspace(max(1, min(n, 64)), n, num=frames).astype(int))
    out: list[np.ndarray] = []
    for i, m in enumerate(counts):
        out.append(render_points(points.head(int(m)), spec, size=size, bounds=bounds, **render_kw))
        if progress:
            progress(i + 1, len(counts))
    out.extend([out[-1]] * hold)
    return out


def zoom_frames(
    spec: FractalSpec,
    frames: int,
    *,
    center: tuple[float, float] | None = None,
    zoom_from: float = 1.0,
    zoom_to: float = 1e3,
    width: int = 480,
    height: int = 360,
    max_iter: int | None = None,
    progress: Progress = None,
    **render_kw,
) -> list[np.ndarray]:
    """Render a zoom sequence into an escape-time fractal."""
    if spec.escape is None:
        raise TypeError(f"{spec.name} is not an escape-time fractal")
    zooms = np.geomspace(zoom_from, zoom_to, num=frames)
    out: list[np.ndarray] = []
    base = spec.escape
    for i, z in enumerate(zooms):
        overrides = {"zoom": float(z)}
        if center is not None:
            overrides["center"] = center
        if max_iter is not None:
            overrides["max_iter"] = max_iter
        iters = spec.compute(width, height, **overrides)
        mi = max_iter if max_iter is not None else base.max_iter
        out.append(render_escape(iters, mi, **render_kw))
        if progress:
            progress(i + 1, frames)
    return out
