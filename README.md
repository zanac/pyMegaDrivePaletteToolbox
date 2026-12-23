# pyMegaDrivePaletteToolbox

Mega Drive / Genesis palette quantizer in Python: converts any image to 8×8 tiles that use 1–4
hardware palettes (15 colours + transparent, 3 bits per channel) and writes an indexed PNG for SGDK.

It is a port of [MegaDrivePaletteToolbox](https://github.com/RicardoFR/MegaDrivePaletteToolbox) by
RicardoFR, with the same features and one correction: the original compares colours with two wrong
coefficients, here they are right. See [OKLab](#original_lab). With `ORIGINAL_LAB=1` the output is **the same as
the original's**: palettes, colour order, tile assignment and every pixel. See [Parity](#parity-with-the-original).

## Why it is useful

A game shares its four palettes between sprites, HUD and backgrounds. The tool takes that into account:

- **Fixed palettes** already used by the game are kept as they are, and tiles use them where they fit.
- **Partial palettes** keep their first *n* colours and get the others generated.
- **Generated palettes** are created from what the fixed ones do not cover.

## Install

Python 3.9 or later.

```bash
pip install .            # NumPy only: PNG and JPEG
pip install ".[images]"  # adds Pillow for BMP, GIF, TIFF, WebP
```

It also runs from a clone without installing, as long as NumPy is available.

## Command line

```bash
python -m mdpalette <input> [pal1.png pal2.png ...] <output_dir>
```

Arguments, environment variables, defaults, messages and output files are those of the original
`cli.js`, so existing scripts only need to change the command (and set `ORIGINAL_LAB=1` if they need the
original's exact output).

```bash
python -m mdpalette bg.png examples/example_PAL1.png examples/example_PAL2.png out
GENERATE=2 DITHER_MODE=fs DITHER=75 python -m mdpalette bg.png sprites.png out
PARTIAL_PAL=0:8 python -m mdpalette bg.png hud.png out      # keep the first 8 colours of hud.png
```

On Windows set the variables first: `set GENERATE=2` (cmd) or `$env:GENERATE=2` (PowerShell).

### Palettes

| Variable | Default | Description |
|---|---|---|
| `GENERATE` | `1` | Palettes to create, 0–4. Limited to the slots left free by the palette files; `0` uses only those |
| `PARTIAL_PAL` | | `index:reserved` pairs, e.g. `0:8,1:4`: keep the first `reserved` colours (1–14) of that palette file and generate the others. Files are counted from 0 |
| `RESIDUAL` | `3600` | How far a pixel may be from a fixed colour and still count as covered (squared distance). Lower: the new palettes repeat more shades close to the fixed ones. Higher: they concentrate on what is really missing |
| `FIXED_BIAS` | `80` | 0–100, how easily fixed palettes claim tiles while the new ones are being built. The last step gives each tile the palette with the lowest error anyway, so the effect is indirect |
| `ITERS` | `6` | Refinement rounds: tiles choose a palette, palettes are rebuilt from their tiles |
| `SMOOTH` | `1` | Avoid isolated tiles with a palette different from their neighbours; `0` = off |
| `SEED` | `1` | Only matters for images with very few pixels |

### Colours

| Variable | Default | Description |
|---|---|---|
| `SNAP` | `0` | **Not in the original.** `1` = generate only colours that the console can show, see [below](#snap) |
| `TRANSPARENT` | off | **Not in the original.** `1` = alpha channel, `FF00FF` = this colour, see [below](#transparent) |
| `ORIGINAL_LAB` | `0` | **Not in the original.** `1` = compare colours as the original does, two wrong coefficients included, see [below](#original_lab) |
| `QUANT_METHOD` | `wuquant` | How colours are chosen: `wuquant`, `neuquant`, `neuquant-float`, `rgbquant` |
| `QUANT_DISTANCE` | `euclidean` | Colour difference used by the quantizer: `euclidean`, `euclidean-bt709`, `euclidean-bt709-noalpha`, `cie94-graphic-arts`, `cie94-textiles`, `ciede2000`, `color-metric`, `manhattan`, `manhattan-bt709`, `manhattan-nommyde`, `pngquant` |

### Dithering

| Variable | Default | Description |
|---|---|---|
| `DITHER_MODE` | `none` | `none`; `bayer` (regular pattern, stable in animations); error diffusion: `fs` (Floyd-Steinberg), `atkinson`, `stucki`, `jarvis`, `sierra` |
| `DITHER` | `20` | Strength. Error diffusion: 0–100 (`0` means 75, as in the original). Bayer: size of the pattern, try 10–60 |

Dithering makes more tiles different from each other, so it costs VRAM.

### SNAP

The Mega Drive has eight levels per channel. The original picks colours by averaging, so some fall
between two levels (136, for example). SGDK then *cuts* them to 3 bits instead of taking the nearest
level, and the ROM does not look like the preview.

With `SNAP=1`:

- generated colours only use the levels 0, 36, 73, 109, 146, 182, 219, 255, which SGDK keeps as they are;
- tiles are assigned and dithered with the real colours, so the preview shows what the ROM contains;
- when several colours become equal, the free slots go to the hardware colours that lower the error most.

Fixed palettes are never changed. If yours use another scale (0, 32, 64 … 224) the preview shows them
in that scale. The reserved colours of `PARTIAL_PAL` are rounded to the nearest level with or without
`SNAP`, as in the original, so save those files with the levels listed above: 160, for example, means
level 5 for SGDK but is nearest to level 4.

`SNAP=1` is recommended for anything that goes in a ROM. It is off by default, as nothing like it is in
the original tool.

### ORIGINAL_LAB

Tiles and pixels choose their colours by distance in [OKLab](https://bottosson.github.io/posts/oklab/).
In the original's `core.js` the last row of the matrix (the blue-yellow axis) has two wrong numbers:

| | Original | OKLab |
|---|---:|---:|
| second | 0.4784205430 | 0.7827717662 |
| third | -0.5043165098 | -0.8086757660 |

Blue-yellow differences count about 0.6 of what they should, so grey stone may turn yellowish, for example.
Since version 1.2.0 the right numbers are the default. On thirteen game backgrounds (320x224, two partial
palettes, `SNAP=1`) the mean OKLab distance from the source went from 0.0637 to 0.0623: eleven were
closer, two were not.

`ORIGINAL_LAB=1` brings the original's numbers back, for the same output as `cli.js` or as version 1.1.0.

### TRANSPARENT

- `TRANSPARENT=1` uses the alpha channel: pixels with alpha below 128 are transparent.
- `TRANSPARENT=FF00FF` makes pixels of exactly this colour transparent. Any `RRGGBB` value works.

Transparent pixels become colour 0 of their tile's palette and do not influence palettes, tile
assignment or dithering. Empty tiles are all index 0 of the first palette, so `rescomp` stores them
once, and are not counted in the usage figures. The preview PNG is transparent too.

### Experimenting

Compare the same image with and without `SNAP`, with several palettes and dithers:

```bash
for snap in 0 1; do for gen in 1 2 3; do for dither in none fs bayer; do
  SNAP=$snap GENERATE=$gen DITHER_MODE=$dither DITHER=50 \
    python -m mdpalette bg.png out/snap$snap-gen$gen-$dither
done; done; done
```

Then look at the `output_preview.png` files side by side. To judge `SNAP`, remember that the preview
made *without* it shows colours that the console will change. `palette_report.txt` marks with `·` the
colours that no pixel uses: many of them mean that one palette less may be enough.

### Files

Palette images are 16×1 or 1×16 pixels. Pixel 0 is ignored (transparent).

| Output | Content |
|---|---|
| `output.png` | Indexed PNG, pixel = palette × 16 + colour |
| `output_preview.png` | RGB preview |
| `debug.png` | Which palette each tile uses |
| `palette_report.txt` | Colours and usage of each palette |

Palettes are numbered **generated, partial, fixed**, whatever slot they have in the game.

## Web interface

```bash
python -m mdpalette serve          # then open http://localhost:8000
```

This is the page of the original web app, with drag and drop, resizing and downloads; the conversion
runs in Python. It listens on this computer only. The page starts from different defaults than the
command line (12 iterations, CIE94 distance), as in the original. It has the two new options too (*Snap to
Mega Drive colors*, *Transparency*). One fix: the *Palette report*
button works (in the original it fails with `palLabel is not defined`).

## From Python

```python
from mdpalette import process_image, read_image

result = process_image(
    read_image('bg.png'),                       # (h, w, 3) uint8 array
    fixed_palettes=[hud],                       # lists of 15 [r, g, b]
    partial_palettes=[enemies[:6]],
    num_generate=2,
    snap=True,                                  # hardware colours only
    # opaque=mask,                              # (h, w) bool array, False = transparent
    # original_lab=True,                        # the original's exact output
)
result.palettes      # 16 [r, g, b] per palette
result.indices       # (h, w) array, palette * 16 + colour
result.tile_map      # palette of each 8x8 tile
open('out.png', 'wb').write(result.indexed_png())
```

## Limits inherited from the original

They are kept on purpose, because changing them would change the output.

- Width and height must be multiples of 8 (the original crashes, here there is a clear message).
- Unless the options above are used, transparency is ignored and colours may be off the hardware grid.
- Shadow/highlight is not supported and tiles are not deduplicated (`rescomp` does that).

## Performance

Compared with the original command line on the same machine (2 cores of an Intel Xeon at 2.10 GHz,
Node.js 22, Python 3.13, NumPy 2.5). Times are for the whole command, start-up included, median of three
runs. Every pair of results was checked to be identical (with `ORIGINAL_LAB=1`, which does not change the times).

| Case | Original | This port | Speed | This port, `SNAP=1` |
|---|---:|---:|---:|---:|
| 160x112, 1 palette | 2.85 s | 0.15 s | 19x faster | 0.15 s |
| 320x224, 1 palette | 3.85 s | 0.19 s | 20x faster | 0.19 s |
| 320x224, 4 palettes | 14.45 s | 0.43 s | 34x faster | 0.48 s |
| 320x224, 4 palettes, Floyd-Steinberg | 13.88 s | 0.81 s | 17x faster | 0.85 s |
| 512x512, 4 palettes | 25.36 s | 0.63 s | 40x faster | 0.68 s |
| 160x112, 2 palettes, wuquant, ciede2000 | 7.37 s | 0.30 s | 25x faster | 0.29 s |
| 160x112, 2 palettes, rgbquant, euclidean | 0.90 s | 0.16 s | 5.6x faster | 0.16 s |
| 160x112, 2 palettes, neuquant, euclidean | 0.92 s | 0.95 s | 1.0x slower | 0.83 s |
| 160x112, 2 palettes, neuquant, cie94-graphic-arts | 2.18 s | 2.60 s | 1.2x slower | 2.20 s |
| 160x112, 2 palettes, neuquant, ciede2000 | 2.53 s | 9.38 s | 3.7x slower | 10.53 s |
| 160x112, 2 palettes, neuquant-float, ciede2000 | 2.82 s | 12.93 s | 4.6x slower | 15.70 s |

- **With the default quantizer the port is about 17 to 40 times faster**, and the gap grows with the
  number of palettes. The original spends most of the time rebuilding a large four-dimensional colour
  histogram for every palette and iteration; here it is three-dimensional (alpha is always the same)
  and computed by NumPy.
- **NeuQuant is as fast or slower**: it learns one pixel at a time, which Python does worse than
  JavaScript. With the CIE distances the gap reaches 4–5 times.
- `SNAP=1` costs little or nothing with the default quantizer.

Repeat it on your machine, also with your own images:

```bash
python tests/benchmark.py MegaDrivePaletteToolbox
python tests/benchmark.py MegaDrivePaletteToolbox my_image.png
```

## Parity with the original

JavaScript and Python disagree on the last bit of functions such as `pow` and `cbrt`, enough to swap
two nearly equal colours. `mdpalette/jsmath.py` reproduces V8's versions bit for bit, and
`mdpalette/jpeg.py` reproduces the original's JPEG decoder.

```bash
git clone https://github.com/RicardoFR/MegaDrivePaletteToolbox && (cd MegaDrivePaletteToolbox && npm install)
python tests/parity.py MegaDrivePaletteToolbox --full       # synthetic cases
python tests/parity.py MegaDrivePaletteToolbox my_image.png # your own images
pytest                                                      # quick tests, no Node.js needed
```

The tests run this port with `ORIGINAL_LAB=1`. They compare console text, report, pixels and palette tables. What can differ is the size of
the PNG files, because Node.js and Python compress the same data with different zlib builds.
## Credits and licence

See [NOTICE.md](NOTICE.md).
