# pyMegaDrivePaletteToolbox

Mega Drive / Genesis palette quantizer in Python: converts any image to 8×8 tiles that use 1–4
hardware palettes (15 colours + transparent, 3 bits per channel) and writes an indexed PNG for SGDK.

It is a port of [MegaDrivePaletteToolbox](https://github.com/RicardoFR/MegaDrivePaletteToolbox) by
RicardoFR, with the same features. **Same input and options, same output**: palettes, colour order,
tile assignment and every pixel. See [Parity](#parity-with-the-original).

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
`cli.js`, so existing scripts only need to change the command.

```bash
python -m mdpalette bg.png examples/example_PAL1.png examples/example_PAL2.png out
GENERATE=2 DITHER_MODE=fs DITHER=75 python -m mdpalette bg.png sprites.png out
PARTIAL_PAL=0:8 python -m mdpalette bg.png hud.png out      # keep the first 8 colours of hud.png
```

On Windows set the variables first: `set GENERATE=2` (cmd) or `$env:GENERATE=2` (PowerShell).

| Variable | Default | Description |
|---|---|---|
| `GENERATE` | `1` | Palettes to generate; limited to the free slots out of 4 |
| `DITHER_MODE` | `none` | `none`, `bayer`, `fs`, `atkinson`, `stucki`, `jarvis`, `sierra` |
| `DITHER` | `20` | 0–100 for error diffusion (`0` means 75, as in the original), pixel offset for Bayer |
| `RESIDUAL` | `3600` | Squared distance beyond which a pixel is not covered by a fixed colour |
| `ITERS` | `6` | Refinement iterations |
| `SMOOTH` | `1` | Tile smoothing and row majority (`0` = off) |
| `FIXED_BIAS` | `80` | 0–100, how easily fixed palettes claim tiles |
| `SEED` | `1` | RNG seed; only matters for images with very few pixels |
| `QUANT_METHOD` | `wuquant` | `wuquant`, `neuquant`, `neuquant-float`, `rgbquant` |
| `QUANT_DISTANCE` | `euclidean` | also `euclidean-bt709`, `euclidean-bt709-noalpha`, `cie94-graphic-arts`, `cie94-textiles`, `ciede2000`, `color-metric`, `manhattan`, `manhattan-bt709`, `manhattan-nommyde`, `pngquant` |
| `PARTIAL_PAL` | | `index:reserved` pairs, e.g. `0:8,1:4` |

Two options are not in the original. They are off by default, so that the output stays the same:

| Variable | Description |
|---|---|
| `SNAP=1` | Generate only colours that the console can show (levels 0, 36, 73, 109, 146, 182, 219, 255) |
| `TRANSPARENT=1` | Use the alpha channel: pixels with alpha below 128 become colour 0 |
| `TRANSPARENT=FF00FF` | The same, for the pixels of exactly this colour |

```bash
SNAP=1 python -m mdpalette bg.png hud.png out                      # recommended for real use
SNAP=1 TRANSPARENT=FF00FF python -m mdpalette sprites.png out
```

**`SNAP`**: without it, generated colours may fall between two hardware levels, because quantizers
average several colours. SGDK then cuts them to 3 bits, so the ROM does not look like the preview.
With it, tiles are assigned and dithered using the real colours, and slots left free by colours that
become equal are filled again. Fixed palettes are never changed.

**`TRANSPARENT`**: transparent pixels do not influence palettes, tile assignment or dithering. Empty
tiles are all index 0 of the first palette, so `rescomp` stores them once, and are not counted in the
usage figures. The preview PNG is transparent too.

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
)
result.palettes      # 16 [r, g, b] per palette
result.indices       # (h, w) array, palette * 16 + colour
result.tile_map      # palette of each 8x8 tile
open('out.png', 'wb').write(result.indexed_png())
```

## Limits inherited from the original

By default they are kept on purpose, because changing them would change the output.

- Width and height must be multiples of 8 (the original crashes, here there is a clear message).
- Unless the options above are used, transparency is ignored and colours may be off the hardware grid.
- Shadow/highlight is not supported and tiles are not deduplicated (`rescomp` does that).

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

The test compares console text, report, pixels and palette tables. What can differ is the size of
the PNG files, because Node.js and Python compress the same data with different zlib builds.
## Credits and licence

See [NOTICE.md](NOTICE.md).
