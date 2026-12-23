import json

import numpy as np
import pytest

import fraktinator
from fraktinator import (
    IFS,
    EscapeSpec,
    chaos_game,
    escape_time,
    get,
    render_escape,
    render_points,
    save_image,
)
from fraktinator.cli import main
from fraktinator.fractals import FractalSpec
from fraktinator.render import growth_frames, save_gif, zoom_frames


def test_sierpinski_points_stay_inside_triangle():
    spec = get("sierpinski")
    pts = spec.generate(n=50_000, seed=0)
    assert len(pts) == 50_000
    x, y = pts.x, pts.y
    h = np.sqrt(3) / 2
    assert x.min() >= -1e-5 and x.max() <= 1 + 1e-5
    assert y.min() >= -1e-5 and y.max() <= h + 1e-5
    # Below both slanted edges of the big triangle.
    assert np.all(y <= np.sqrt(3) * x + 1e-4)
    assert np.all(y <= np.sqrt(3) * (1 - x) + 1e-4)


def test_sierpinski_avoids_central_hole():
    pts = get("sierpinski").generate(n=100_000, seed=1)
    # The inverted middle triangle has no points; sample its centroid area.
    cx, cy = 0.5, np.sqrt(3) / 6
    d = np.hypot(pts.x - cx, pts.y - cy)
    assert np.sum(d < 0.1) == 0


def test_seed_is_reproducible():
    ifs = get("fern").ifs
    a = chaos_game(ifs, 10_000, seed=42)
    b = chaos_game(ifs, 10_000, seed=42)
    c = chaos_game(ifs, 10_000, seed=43)
    assert np.array_equal(a.xy, b.xy)
    assert np.array_equal(a.map_index, b.map_index)
    assert not np.array_equal(a.xy, c.xy)


def test_probabilities_are_respected():
    ifs = get("fern").ifs
    pts = chaos_game(ifs, 200_000, seed=3)
    freq = np.bincount(pts.map_index, minlength=4) / len(pts)
    assert np.allclose(freq, ifs.weights, atol=0.01)


def test_small_n_and_many_chains():
    pts = chaos_game(get("dragon").ifs, 10, seed=0, chains=4096)
    assert len(pts) == 10


def test_ifs_validation():
    with pytest.raises(ValueError):
        IFS(maps=())
    with pytest.raises(ValueError):
        IFS(maps=((1, 0, 0, 1, 0),))
    with pytest.raises(ValueError):
        IFS(maps=((0.5, 0, 0, 0.5, 0, 0),), probabilities=(0.5, 0.5))


def test_dict_roundtrip():
    ifs = get("fern").ifs
    again = IFS.from_dict(ifs.to_dict())
    assert again == ifs


def test_every_builtin_ifs_is_bounded():
    for spec in fraktinator.specs():
        if spec.ifs is None:
            continue
        pts = spec.generate(n=20_000, seed=0)
        assert np.isfinite(pts.xy).all(), spec.name
        xmin, xmax, ymin, ymax = pts.bounds()
        assert xmax - xmin < 1e3 and ymax - ymin < 1e3, spec.name


def test_known_points_of_mandelbrot():
    # 0 is inside, 1 escapes very fast, -1 is inside (period 2 cycle).
    spec = EscapeSpec(center=(0.0, 0.0), base_width=4.0, max_iter=100)
    it = escape_time(spec, 5, 5)
    # Grid: columns -2, -1, 0, 1, 2 ; rows (top to bottom) 2, 1, 0, -1, -2.
    assert it[2, 2] == 100  # c = 0
    assert it[2, 1] == 100  # c = -1
    assert it[2, 3] < 10  # c = 1
    assert it[0, 0] < 5  # c = -2+2i


def test_inside_fraction_is_plausible():
    spec = get("mandelbrot").escape
    it = escape_time(spec, 120, 90)
    frac = np.mean(it >= spec.max_iter)
    # The set covers roughly 1.5 of the 3.5 x 2.6 viewport.
    assert 0.1 < frac < 0.3


def test_zoom_narrows_viewport():
    spec = get("mandelbrot").escape
    wide = escape_time(spec.with_view(zoom=1), 64, 48)
    narrow = escape_time(spec.with_view(center=(-0.75, 0.0), zoom=1e6), 64, 48)
    assert wide.std() > 0
    # Deep inside the set near the main cardioid everything is "inside".
    assert np.all(narrow >= spec.max_iter)


def test_julia_mode_uses_constant():
    spec = get("julia").escape
    it = escape_time(spec, 80, 60)
    assert it.shape == (60, 80)
    assert 0 < np.mean(it >= spec.max_iter) < 1


def test_burning_ship_and_multibrot_run():
    for name in ("burning-ship", "multibrot"):
        spec = get(name)
        it = spec.compute(40, 30)
        assert it.shape == (30, 40)
        assert np.isfinite(it).all()


def test_bad_step_rejected():
    with pytest.raises(ValueError):
        escape_time(EscapeSpec(step="nope"), 4, 4)


def test_render_points_density_shape_and_background():
    spec = get("sierpinski")
    pts = spec.generate(n=20_000, seed=0)
    img = render_points(pts, spec, size=200, background="white")
    assert img.dtype == np.uint8
    assert img.shape[1] == 200 and img.shape[2] == 3
    # Central hole is background (white).
    h, w = img.shape[:2]
    assert tuple(img[int(h * 0.6), w // 2]) == (255, 255, 255)
    # The bottom-left corner region is drawn (something is not white there).
    corner = img[h - 10 : h, 0 : 16]
    assert (corner < 255).any()


def test_render_points_by_map_uses_three_colours():
    spec = get("sierpinski")
    pts = spec.generate(n=50_000, seed=0)
    img = render_points(pts, spec, size=120, color_by="map", cmap="hsv")
    lit = img[img.sum(axis=2) > 60]
    colours = {tuple(c) for c in lit}
    assert len(colours) >= 3


def test_render_escape_inside_colour():
    spec = get("mandelbrot")
    it = spec.compute(60, 45)
    img = render_escape(it, spec.escape.max_iter, inside="black")
    assert img.shape == (45, 60, 3)
    assert tuple(img[22, 30]) == (0, 0, 0)  # c≈-0.75 is inside


def test_save_image_and_gif(tmp_path):
    spec = get("fern")
    pts = spec.generate(n=5_000, seed=0)
    img = render_points(pts, spec, size=64)
    p = save_image(img, tmp_path / "fern.png")
    assert p.exists() and p.stat().st_size > 0

    frames = growth_frames(pts, spec, frames=4, size=32, hold=1)
    assert len(frames) == 5
    g = save_gif(frames, tmp_path / "fern.gif", fps=10)
    assert g.exists() and g.stat().st_size > 0


def test_zoom_frames():
    frames = zoom_frames(get("mandelbrot"), 3, width=32, height=24, zoom_to=10, max_iter=50)
    assert len(frames) == 3
    assert frames[0].shape == (24, 32, 3)


def test_cli_list_and_info(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "sierpinski" in out and "mandelbrot" in out
    assert main(["info", "fern"]) == 0
    assert '"probabilities"' in capsys.readouterr().out


def test_cli_render_ifs_and_escape(tmp_path):
    out = tmp_path / "s.png"
    assert main(["render", "sierpinski", "-n", "20000", "--size", "64", "-o", str(out)]) == 0
    assert out.exists()
    out2 = tmp_path / "m.png"
    assert main(["render", "mandelbrot", "--size", "48", "--max-iter", "40", "-o", str(out2)]) == 0
    assert out2.exists()


def test_cli_custom_ifs_roundtrip(tmp_path):
    exported = tmp_path / "fern.json"
    assert main(["export-ifs", "fern", "-o", str(exported)]) == 0
    data = json.loads(exported.read_text())
    assert len(data["maps"]) == 4
    out = tmp_path / "custom.png"
    assert main(["render", "--ifs-file", str(exported), "-n", "5000", "--size", "32", "-o", str(out)]) == 0
    assert out.exists()


def test_cli_megapixels_sets_pixel_budget(tmp_path):
    from PIL import Image

    out = tmp_path / "s.png"
    assert main(["render", "sierpinski", "-n", "20000", "--megapixels", "0.05", "-o", str(out)]) == 0
    w, h = Image.open(out).size
    assert abs(w * h - 50_000) / 50_000 < 0.05
    assert abs(h / w - 0.866 / 1.04) < 0.05  # Sierpinski aspect incl. 2% margins

    out2 = tmp_path / "m.png"
    assert main(["render", "mandelbrot", "--megapixels", "0.02", "--max-iter", "30", "-o", str(out2)]) == 0
    w, h = Image.open(out2).size
    assert abs(w * h - 20_000) / 20_000 < 0.05
    assert abs(h / w - 0.75) < 0.02


def test_wizard_builds_and_runs_a_render(tmp_path, monkeypatch, capsys):
    out = tmp_path / "wiz.png"
    answers = iter([
        "1",            # family: IFS
        "fern",         # fractal
        "1",            # still image
        "0.02",         # megapixels
        "5000",         # points
        "7",            # seed
        "map",          # colour by
        "",             # gamma default
        "plasma",       # colormap
        "white",        # background
        str(out),       # output file
        "n",            # no window
    ])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main(["wizard"]) == 0
    assert out.exists()
    shown = capsys.readouterr().out
    assert "Equivalent command:" in shown
    assert "--megapixels 0.02" in shown and "--seed 7" in shown and "--color-by map" in shown


def test_wizard_escape_animation(tmp_path, monkeypatch):
    out = tmp_path / "wiz.gif"
    answers = iter([
        "2",            # family: escape-time
        "mandelbrot",
        "2",            # GIF
        "0.005",        # megapixels per frame
        "",             # center default
        "",             # zoom default
        "20",           # max iter
        "",             # cycles
        "50",           # zoom-to
        "",             # colormap default
        "",             # inside colour
        "3",            # frames
        "10",           # fps
        str(out),
    ])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert main(["wizard"]) == 0
    assert out.exists()


def test_no_arguments_means_wizard(monkeypatch):
    called = {}
    monkeypatch.setattr("fraktinator.cli.cmd_wizard", lambda args: called.setdefault("ok", 0))
    assert main([]) == 0
    assert "ok" in called


def test_cli_unknown_name():
    with pytest.raises(SystemExit):
        main(["render", "does-not-exist", "-o", "x.png"])


def test_spec_requires_exactly_one_kind():
    with pytest.raises(ValueError):
        FractalSpec(name="x", description="")
