# Fraktinator

A small fractal toolkit. It started as a one-file Sierpiński triangle script
and grew into a package with a library API, a command-line tool and an
animator.

Two families of fractals are built in:

| Family | How it works | Built-ins |
|--------|--------------|-----------|
| **IFS attractors** (chaos game) | Jump towards a random affine map, millions of times. The visited points trace the attractor. | `sierpinski`, `carpet`, `pentagon`, `hexagon`, `fern`, `dragon`, `levy`, `koch`, `maple`, `spiral` |
| **Escape-time sets** | Iterate `z -> z^p + c` per pixel and colour by how fast it escapes. | `mandelbrot`, `multibrot`, `julia`, `burning-ship` |

You can also load your own IFS from a JSON file, so new shapes need no code.

## Install

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

On Linux/macOS use `.venv/bin/python` instead. This installs the `fraktinator`
command into the venv.

## Step by step

Run `fraktinator` with no arguments (or `fraktinator wizard`) and answer the
questions: which fractal, still image or GIF, resolution in megapixels,
points or zoom, colours, output file. The wizard prints the equivalent
command line before it runs, so you can tweak and repeat it later.

## Command line

```powershell
fraktinator list                                   # what is available
fraktinator info fern                              # the maps and probabilities behind a fractal
fraktinator render sierpinski                      # opens a window
fraktinator render fern -n 5000000 --megapixels 8 -o fern.png      # ~8 million pixels
fraktinator render fern -n 5000000 --size 2048 -o fern.png         # or a width in pixels
fraktinator render sierpinski --color-by map --cmap hsv -o tri.png
fraktinator render mandelbrot --center -0.7435 0.1314 --zoom 300 --max-iter 1000 --cycles 4 -o seahorse.png
fraktinator render julia --julia-c "-0.4+0.6j" -o julia.png
fraktinator render --ifs-file my_fern.json -o custom.png
fraktinator animate sierpinski --frames 60 -o grow.gif          # attractor emerging
fraktinator animate mandelbrot --center -0.7435 0.1314 --zoom-to 1e4 --frames 80 -o zoom.gif
fraktinator export-ifs fern -o my_fern.json        # edit the numbers, then --ifs-file my_fern.json
```

Run `fraktinator render --help` for every flag.

### Useful flags

| Flag | Applies to | What it does |
|------|-----------|--------------|
| `-n, --iterations N` | IFS | points to generate (default 1,000,000) |
| `--seed N` | IFS | reproducible output |
| `--color-by density\|map` | IFS | colour by point density, or by which map produced the point |
| `--gamma G` | IFS | brightness curve; >1 lifts thin regions |
| `--center RE IM`, `--zoom Z` | escape | viewport (zoom 1 shows the whole set) |
| `--max-iter N` | escape | iteration budget; raise it when zooming in |
| `--power P`, `--julia-c C` | escape | exponent and Julia constant |
| `--cycles K` | escape | repeat the colormap K times for more boundary detail |
| `--cmap NAME` | both | any Matplotlib colormap (`viridis`, `magma`, `plasma`, `hsv`, `twilight`, ...) |
| `--background COLOR` | both | background (IFS) or inside colour (escape) |
| `--size W` | both | image width in pixels; height follows the fractal's aspect ratio |
| `--megapixels MP` | both | total pixel budget in millions (e.g. `8`); overrides `--size`, keeps the aspect ratio |

## Library

```python
from fraktinator import get, render_points, render_escape, save_image

fern = get("fern")
pts = fern.generate(n=2_000_000, seed=1)          # Points(xy, map_index)
save_image(render_points(pts, fern, size=1200, cmap="viridis"), "fern.png")

mandel = get("mandelbrot")
iters = mandel.compute(1600, 1200, center=(-0.7435, 0.1314), zoom=300, max_iter=1000)
save_image(render_escape(iters, 1000, cmap="twilight", cycles=4), "seahorse.png")
```

Define a fractal of your own and register it by name:

```python
from fraktinator import IFS, FractalSpec, register

register(FractalSpec(
    name="my-triangle",
    description="chaos game on a skewed triangle",
    ifs=IFS.from_polygon([(0, 0), (1, 0), (0.2, 0.9)], ratio=0.5),
))
```

A custom IFS JSON file uses the same six-number convention per map:
`x' = a*x + b*y + e`, `y' = c*x + d*y + f`, given as `[a, b, c, d, e, f]`,
with optional `probabilities` and `bounds`. Start from `fraktinator export-ifs fern`
or write one by hand, for example a branching twig:

```json
{
  "name": "twig",
  "maps": [
    [0.05, 0.0, 0.0, 0.6, 0.0, 0.0],
    [0.05, 0.0, 0.0, -0.5, 0.0, 1.0],
    [0.46, -0.32, 0.39, 0.38, 0.0, 0.6],
    [0.47, -0.15, 0.17, 0.42, 0.0, 1.1],
    [0.43, 0.28, -0.25, 0.45, 0.0, 1.0],
    [0.42, 0.26, -0.35, 0.31, 0.0, 0.7]
  ],
  "probabilities": [0.05, 0.05, 0.225, 0.225, 0.225, 0.225]
}
```

## How it is fast

The chaos game is inherently sequential, but the attractor does not care
which walker visited a point. Fraktinator runs 4096 walkers side by side, so
each step is one vectorised NumPy operation. One million points take well
under a second; ten million take about half a second on a laptop.

Escape-time sets iterate only the pixels that have not escaped yet, and use
the smooth iteration count so colour bands blend.

## Project layout

```
fraktinator/
  ifs.py        IFS dataclass + vectorised chaos game
  escape.py     Mandelbrot / Julia / burning ship iteration
  fractals.py   FractalSpec, the name registry and the built-in definitions
  render.py     points / iterations -> RGB images, growth and zoom GIFs
  cli.py        the fraktinator command
tests/          pytest suite (run: .venv\Scripts\python -m pytest)
Sierpinski_Triangle_Generator.py   legacy entry point, forwards to the package
```

## Tests

```powershell
.venv\Scripts\python -m pytest
```

## Memory tip

Points are stored as float32, so `-n 100000000` (100 million) needs about
1 GB of RAM. Keep it lower on small machines, or render at a smaller `-n`
and a larger `--size`: density rendering stays sharp.
