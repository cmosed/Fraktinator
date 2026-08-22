# Sierpiński Triangle Generator

A tiny program that draws one of math's most famous fractals — by making
millions of *terrible* decisions.

## What it does

1. Pick a random corner of a triangle.
2. Walk halfway toward it.
3. Do that a few million times.
4. Somehow, out of pure randomness, a perfect fractal appears. (Chaos is weird.)

The result is the **Sierpiński triangle**: a triangle made of triangles made of
triangles… forever.

## Quick start

```bash
# Make sure you're in the project folder, then:
.venv/bin/python Sierpinski_Triangle_Generator.py
```

1 million points, on screen. That's it.

Want a picture instead of a window?

```bash
.venv/bin/python Sierpinski_Triangle_Generator.py -o tri.png --no-show
```

## Options

| Flag | What it does | Default |
|------|-------------|---------|
| `-n, --iterations N` | How many points to throw at it | `1000000` |
| `--seed N` | Same result every time (reproducible chaos!) | random |
| `--render scatter` | One tiny dot per point |  |
| `--render hist` | Smooth heatmap (looks sharper) | — |
| `--cmap NAME` | Colormap (`viridis`, `magma`, `plasma`, `hsv`, …) | `viridis` |
| `--background COLOR` | Background color | `black` |
| `--point-size N` | Scatter dot size | `0.05` |
| `--size BINS` | Heatmap resolution | `2048` |
| `--dpi N` | Save resolution | `300` |
| `-o, --output FILE` | Save to `.png` / `.svg` / `.pdf` | — |
| `--no-show` | Don't open a window | — |

## Ways to have fun with it

```bash
# Neon vibes
.venv/bin/python Sierpinski_Triangle_Generator.py -n 50000000 --cmap magma -o neon.png

# Every run is unique — leave out --seed and see what chaos gives you
.venv/bin/python Sierpinski_Triangle_Generator.py -n 50000000 --cmap hsv -o unique.png

# Giant crispy wallpaper
.venv/bin/python Sierpinski_Triangle_Generator.py -n 100000000 --render hist --size 4096 -o wallpaper.png

# Purple on white, just to be different
.venv/bin/python Sierpinski_Triangle_Generator.py --background white --cmap plasma -o invert.png

# Vector version you can zoom into forever (no pixels, no problem)
.venv/bin/python Sierpinski_Triangle_Generator.py -n 20000000 --render scatter -o tri.svg
```

**Zoom tip:** generate a big one, open it in an image viewer, and zoom in.
There are triangles all the way down. 

**Memory tip:** `-n 1000000000` (1 billion) wants ~30 GB of RAM. If your
computer starts sweating, use a smaller `-n`.

## How the magic works

The *chaos game*: start anywhere, then repeatedly jump halfway toward a random
corner. Each point lands inside the triangle, but the pattern they trace out is
the fractal itself. The math behind it (affine contractions) is why "random"
somehow draws "ordered."
