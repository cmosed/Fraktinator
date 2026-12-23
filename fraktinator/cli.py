"""Command-line interface.

    fraktinator list
    fraktinator info fern
    fraktinator render fern -n 2000000 --cmap viridis -o fern.png
    fraktinator render mandelbrot --center -0.7435 0.1314 --zoom 200 -o m.png
    fraktinator render --ifs-file my_fractal.json -o custom.png
    fraktinator animate sierpinski --frames 60 -o grow.gif
    fraktinator animate mandelbrot --zoom-to 1e4 --frames 80 -o zoom.gif
    fraktinator export-ifs fern -o fern.json
    fraktinator wizard                      # answer questions step by step
    fraktinator                             # same as wizard

Resolution can be given as a pixel width (``--size``) or as a pixel budget
in megapixels (``--megapixels 8``); the aspect ratio of the fractal decides
the exact width and height.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from . import __version__
from .fractals import FractalSpec, get, names, specs
from .ifs import IFS


# --- helpers ---------------------------------------------------------------

def _load_spec(args: argparse.Namespace) -> FractalSpec:
    if getattr(args, "ifs_file", None):
        path = Path(args.ifs_file)
        data = json.loads(path.read_text(encoding="utf-8"))
        ifs = IFS.from_dict(data)
        return FractalSpec(
            name=data.get("name", path.stem),
            description=data.get("description", f"custom IFS from {path}"),
            ifs=ifs,
        )
    if not args.name:
        raise SystemExit("error: give a fractal name or --ifs-file (see `fraktinator list`)")
    try:
        return get(args.name)
    except KeyError as e:
        raise SystemExit(f"error: {e}")


def _escape_overrides(args: argparse.Namespace) -> dict:
    o: dict = {}
    if args.center is not None:
        o["center"] = (args.center[0], args.center[1])
    if args.zoom is not None:
        o["zoom"] = args.zoom
    if args.max_iter is not None:
        o["max_iter"] = args.max_iter
    if args.power is not None:
        o["power"] = args.power
    if args.julia_c is not None:
        o["julia_c"] = complex(args.julia_c.replace("i", "j"))
    return o


def _dimensions(args: argparse.Namespace, aspect: float) -> tuple[int, int]:
    """``(width, height)`` from ``--megapixels`` if given, else ``--size``/``--height``.

    ``aspect`` is height divided by width.
    """
    mp = getattr(args, "megapixels", None)
    if mp:
        if mp <= 0:
            raise SystemExit("error: --megapixels must be positive")
        width = max(16, int(round(math.sqrt(mp * 1e6 / aspect))))
    else:
        width = args.size
    height = max(1, int(round(width * aspect)))
    return width, height


def _escape_aspect(args: argparse.Namespace) -> float:
    if getattr(args, "height", None) and not getattr(args, "megapixels", None):
        return args.height / args.size
    return 0.75


def _progress(label: str):
    def cb(done: int, total: int) -> None:
        print(f"\r{label}: {done}/{total}", end="", file=sys.stderr, flush=True)
        if done == total:
            print(file=sys.stderr)
    return cb


def _add_common_view_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("IFS options")
    g.add_argument("-n", "--iterations", type=int, default=1_000_000, metavar="N",
                   help="points to generate (default: 1,000,000)")
    g.add_argument("--seed", type=int, default=None, help="random seed for reproducible output")
    g.add_argument("--color-by", choices=("density", "map"), default="density",
                   help="colour pixels by point density or by the IFS map that produced them")
    g.add_argument("--gamma", type=float, default=1.0, help="brightness curve (>1 brightens thin areas)")
    g.add_argument("--ifs-file", type=Path, default=None, metavar="JSON",
                   help="load a custom IFS from a JSON file instead of a built-in name")

    e = p.add_argument_group("escape-time options")
    e.add_argument("--center", type=float, nargs=2, metavar=("RE", "IM"), default=None)
    e.add_argument("--zoom", type=float, default=None, help="magnification (1 = whole set)")
    e.add_argument("--max-iter", type=int, default=None)
    e.add_argument("--power", type=float, default=None, help="exponent in z -> z^power + c")
    e.add_argument("--julia-c", default=None, metavar="C",
                   help="Julia constant, e.g. '-0.8+0.156j'")
    e.add_argument("--cycles", type=float, default=1.0, help="repeat the colormap this many times")

    c = p.add_argument_group("colour")
    c.add_argument("--cmap", default=None, help="matplotlib colormap (default: viridis / magma)")
    c.add_argument("--background", default="black", help="background colour (IFS) / inside colour (escape)")


# --- commands ----------------------------------------------------------------

def cmd_list(args: argparse.Namespace) -> int:
    width = max(len(s.name) for s in specs())
    for s in specs():
        print(f"{s.name:<{width}}  [{s.kind:^6}]  {s.description}")
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    spec = _load_spec(args)
    print(f"{spec.name} ({spec.kind})\n{spec.description}\n")
    if spec.ifs is not None:
        print(json.dumps(spec.ifs.to_dict(), indent=2))
    else:
        e = spec.escape
        print(json.dumps({
            "step": e.step, "power": e.power, "center": list(e.center), "zoom": e.zoom,
            "base_width": e.base_width, "max_iter": e.max_iter, "bailout": e.bailout,
            "julia_c": str(e.julia_c) if e.julia_c is not None else None,
        }, indent=2))
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    from .render import render_escape, render_points, resolve_bounds, save_image, show_image

    spec = _load_spec(args)
    t0 = time.perf_counter()

    if spec.ifs is not None:
        pts = spec.generate(args.iterations, seed=args.seed)
        print(f"Generated {len(pts):,} points in {time.perf_counter() - t0:.2f}s", file=sys.stderr)
        xmin, xmax, ymin, ymax = resolve_bounds(pts, spec)
        width, _ = _dimensions(args, (ymax - ymin) / (xmax - xmin))
        img = render_points(
            pts, spec, size=width, cmap=args.cmap or "viridis",
            background=args.background, color_by=args.color_by, gamma=args.gamma,
        )
    else:
        overrides = _escape_overrides(args)
        width, height = _dimensions(args, _escape_aspect(args))
        iters = spec.compute(width, height, **overrides)
        mi = overrides.get("max_iter", spec.escape.max_iter)
        print(f"Computed {width}x{height} escape map in {time.perf_counter() - t0:.2f}s", file=sys.stderr)
        img = render_escape(iters, mi, cmap=args.cmap or "magma", inside=args.background, cycles=args.cycles)

    h, w = img.shape[:2]
    print(f"Image {w}x{h} ({w * h / 1e6:.2f} MP)", file=sys.stderr)
    if args.output:
        path = save_image(img, args.output)
        print(f"Saved {path}", file=sys.stderr)
    if args.show or not args.output:
        show_image(img, title=f"fraktinator: {spec.name}")
    return 0


def cmd_animate(args: argparse.Namespace) -> int:
    from .render import growth_frames, resolve_bounds, save_gif, zoom_frames

    spec = _load_spec(args)
    t0 = time.perf_counter()
    if spec.ifs is not None:
        pts = spec.generate(args.iterations, seed=args.seed)
        xmin, xmax, ymin, ymax = resolve_bounds(pts, spec)
        width, _ = _dimensions(args, (ymax - ymin) / (xmax - xmin))
        frames = growth_frames(
            pts, spec, args.frames, size=width, hold=args.hold,
            cmap=args.cmap or "viridis", background=args.background,
            color_by=args.color_by, gamma=args.gamma, progress=_progress("rendering"),
        )
    else:
        overrides = _escape_overrides(args)
        width, height = _dimensions(args, _escape_aspect(args))
        frames = zoom_frames(
            spec, args.frames,
            center=overrides.get("center"),
            zoom_from=overrides.get("zoom", 1.0),
            zoom_to=args.zoom_to,
            width=width,
            height=height,
            max_iter=overrides.get("max_iter"),
            cmap=args.cmap or "magma", inside=args.background, cycles=args.cycles,
            progress=_progress("rendering"),
        )
        if "power" in overrides or "julia_c" in overrides:
            print("note: --power/--julia-c are ignored by animate; put them in the fractal spec", file=sys.stderr)
    path = save_gif(frames, args.output, fps=args.fps)
    print(f"Saved {path} ({len(frames)} frames) in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
    return 0


def cmd_export_ifs(args: argparse.Namespace) -> int:
    spec = _load_spec(args)
    if spec.ifs is None:
        raise SystemExit(f"error: {spec.name} is not an IFS fractal")
    data = {"name": spec.name, "description": spec.description, **spec.ifs.to_dict()}
    text = json.dumps(data, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(f"Saved {args.output}", file=sys.stderr)
    else:
        print(text)
    return 0


# --- wizard --------------------------------------------------------------------

def _ask(prompt: str, default=None, *, choices: list[str] | None = None, parse=str):
    """Ask one question on the terminal.

    Enter accepts ``default``. With ``choices`` the answer may also be the
    1-based number of the choice. ``parse`` converts the text and may raise
    ``ValueError`` to ask again.
    """
    shown = "" if default is None or default == "" else f" [{default}]"
    while True:
        try:
            raw = input(f"{prompt}{shown}: ").strip()
        except EOFError:
            raise SystemExit("\naborted") from None
        if not raw:
            if default is None:
                print("  a value is required")
                continue
            if isinstance(default, str) and default and parse is not str and choices is None:
                return parse(default)
            return default
        if choices is not None:
            if raw in choices:
                return raw
            if raw.isdigit() and 1 <= int(raw) <= len(choices):
                return choices[int(raw) - 1]
            print(f"  choose one of: {', '.join(choices)}")
            continue
        try:
            return parse(raw)
        except ValueError as e:
            print(f"  {e or 'not a valid value'}")


def _parse_int(text: str) -> int:
    return int(float(text.replace("_", "")))  # accepts 5e6, 5_000_000


def _parse_pair(text: str) -> tuple[float, float]:
    parts = text.replace(",", " ").split()
    if len(parts) != 2:
        raise ValueError("give two numbers, e.g. -0.75 0")
    return float(parts[0]), float(parts[1])


def _parse_existing_path(text: str) -> Path:
    p = Path(text.strip('"'))
    if not p.is_file():
        raise ValueError(f"no such file: {p}")
    return p


def cmd_wizard(args: argparse.Namespace) -> int:
    """Build a render/animate command line by asking questions, then run it."""
    print("Fraktinator wizard. Enter accepts the value in [brackets]; Ctrl+C aborts.\n")
    try:
        argv = _wizard_argv()
    except KeyboardInterrupt:
        print("\naborted")
        return 1
    print("\nEquivalent command:\n  fraktinator " + " ".join(_quote(a) for a in argv) + "\n")
    return main(argv)


def _quote(a: str) -> str:
    return f'"{a}"' if " " in a else a


def _wizard_argv() -> list[str]:
    ifs_names = [s.name for s in specs() if s.ifs is not None]
    esc_names = [s.name for s in specs() if s.escape is not None]

    print("Step 1  What to draw")
    print("  1) IFS attractor (chaos game): triangles, ferns, dragons")
    print("  2) escape-time set: Mandelbrot family")
    print("  3) a custom IFS from a JSON file (see `fraktinator export-ifs`)")
    family = _ask("Family", "1", choices=["1", "2", "3"])
    argv: list[str] = []
    if family == "3":
        path = _ask("Path to the JSON file", parse=_parse_existing_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        spec = FractalSpec(name=data.get("name", path.stem), description="", ifs=IFS.from_dict(data))
        argv += ["--ifs-file", str(path)]
    else:
        options = ifs_names if family == "1" else esc_names
        for i, n in enumerate(options, 1):
            print(f"  {i}) {n:<13} {get(n).description}")
        name = _ask("Fractal", options[0], choices=options)
        spec = get(name)
        argv.append(name)

    print("\nStep 2  Output type and resolution")
    mode = _ask("Still image (1) or animated GIF (2)", "1", choices=["1", "2"])
    animate = mode == "2"
    default_mp = 0.3 if animate else 2.0
    mp = _ask("Resolution in megapixels (e.g. 2 = about 1600x1200)", default_mp, parse=float)
    argv += ["--megapixels", f"{mp:g}"]

    print("\nStep 3  Fractal parameters")
    if spec.ifs is not None:
        n = _ask("Points to generate", 1_000_000 if not animate else 300_000, parse=_parse_int)
        argv += ["-n", str(n)]
        seed = _ask("Random seed (blank = different every run)", "", parse=_parse_int)
        if seed != "":
            argv += ["--seed", str(seed)]
        color_by = _ask("Colour by point density (density) or by IFS map (map)", "density",
                        choices=["density", "map"])
        argv += ["--color-by", color_by]
        gamma = _ask("Gamma (>1 brightens thin areas)", 1.0, parse=float)
        if gamma != 1.0:
            argv += ["--gamma", f"{gamma:g}"]
    else:
        e = spec.escape
        cx, cy = _ask("Center as RE IM", f"{e.center[0]:g} {e.center[1]:g}", parse=_parse_pair)
        argv += ["--center", f"{cx:g}", f"{cy:g}"]
        zoom = _ask("Zoom (1 = whole set, 100 = deep)", 1.0, parse=float)
        argv += ["--zoom", f"{zoom:g}"]
        max_iter = _ask("Max iterations (raise when zooming in)", e.max_iter, parse=_parse_int)
        argv += ["--max-iter", str(max_iter)]
        if e.julia_c is not None:
            c = _ask("Julia constant c", f"{e.julia_c.real:g}{e.julia_c.imag:+g}j")
            argv += ["--julia-c", c]
        if spec.name == "multibrot":
            power = _ask("Exponent in z -> z^p + c", e.power, parse=float)
            argv += ["--power", f"{power:g}"]
        cycles = _ask("Colormap cycles (more = more boundary detail)", 1.0, parse=float)
        if cycles != 1.0:
            argv += ["--cycles", f"{cycles:g}"]
        if animate:
            zoom_to = _ask("Final zoom of the animation", max(zoom * 1000, 10.0), parse=float)
            argv += ["--zoom-to", f"{zoom_to:g}"]

    print("\nStep 4  Colours")
    print("  colormaps: viridis, magma, inferno, plasma, cividis, twilight, hsv, turbo, Greys ...")
    cmap = _ask("Colormap", "viridis" if spec.ifs is not None else "magma")
    argv += ["--cmap", cmap]
    background = _ask("Background colour" if spec.ifs is not None else "Colour inside the set", "black")
    argv += ["--background", background]

    if animate:
        print("\nStep 5  Animation")
        frames = _ask("Frames", 48, parse=_parse_int)
        fps = _ask("Frames per second", 20.0, parse=float)
        argv += ["--frames", str(frames), "--fps", f"{fps:g}"]

    print(f"\nStep {6 if animate else 5}  Where to save")
    ext = "gif" if animate else "png"
    default_out = f"{spec.name}.{ext}"
    if animate:
        out = _ask("Output file", default_out)
        return ["animate", *argv, "-o", out]
    out = _ask("Output file (blank = only show a window)", "", parse=str)
    cmd = ["render", *argv]
    if out:
        cmd += ["-o", out]
        if _ask("Also open a window? (y/n)", "n", choices=["y", "n"]) == "y":
            cmd.append("--show")
    return cmd


# --- parser ------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fraktinator",
        description="Fractal generator: chaos-game IFS attractors and escape-time sets.",
    )
    parser.add_argument("--version", action="version", version=f"fraktinator {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("list", help="list built-in fractals")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("info", help="show a fractal's definition")
    p.add_argument("name", nargs="?")
    p.add_argument("--ifs-file", type=Path, default=None)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("render", help="render a still image")
    p.add_argument("name", nargs="?", help=f"one of: {', '.join(names())}")
    p.add_argument("-o", "--output", type=Path, default=None, help="output image (.png, .jpg, ...)")
    p.add_argument("--size", type=int, default=1024, help="image width in pixels (default: 1024)")
    p.add_argument("--megapixels", type=float, default=None, metavar="MP",
                   help="total pixel budget in millions, e.g. 8; overrides --size, keeps the aspect ratio")
    p.add_argument("--height", type=int, default=None, help="image height for escape-time sets (default: 3:4 of width)")
    p.add_argument("--show", action="store_true", help="open a window (default when no -o is given)")
    _add_common_view_args(p)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("animate", help="write an animated GIF")
    p.add_argument("name", nargs="?")
    p.add_argument("-o", "--output", type=Path, required=True, help="output .gif")
    p.add_argument("--frames", type=int, default=48)
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--size", type=int, default=480, help="frame width (default: 480)")
    p.add_argument("--megapixels", type=float, default=None, metavar="MP",
                   help="pixel budget per frame in millions, e.g. 0.3; overrides --size")
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--hold", type=int, default=15, help="repeat the final IFS frame this many times")
    p.add_argument("--zoom-to", type=float, default=1e3, help="final magnification for escape-time zooms")
    _add_common_view_args(p)
    p.set_defaults(func=cmd_animate)

    p = sub.add_parser("export-ifs", help="dump an IFS definition as JSON you can edit and reload")
    p.add_argument("name", nargs="?")
    p.add_argument("--ifs-file", type=Path, default=None)
    p.add_argument("-o", "--output", type=Path, default=None)
    p.set_defaults(func=cmd_export_ifs)

    p = sub.add_parser("wizard", help="choose everything step by step (default with no arguments)")
    p.set_defaults(func=cmd_wizard)

    return parser


def _utf8_console() -> None:
    """Never crash on a console that cannot show a character (legacy Windows code pages)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, AttributeError):
                pass


def main(argv: list[str] | None = None) -> int:
    _utf8_console()
    if argv is None:
        argv = sys.argv[1:]
    if not argv:
        argv = ["wizard"]
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
