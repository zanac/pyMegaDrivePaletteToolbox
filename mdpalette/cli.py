"""Command line, compatible with `node cli.js` of the original tool."""
import math
import os
import re
import sys

from .core import process_image
from .imageio import encode_png, read_image

USAGE = """\
Usage: python -m mdpalette <input> [pal1.png pal2.png ...] <output_dir>
       python -m mdpalette serve [port]        web interface (default port 8000)

Options are environment variables:
  GENERATE=1        Number of palettes to generate (0 = only fixed palettes)
  DITHER_MODE=none  none, bayer, fs, atkinson, stucki, jarvis, sierra
  DITHER=20         Strength: 0-100 for error diffusion, pixel offset for bayer
  RESIDUAL=3600     Residual threshold, squared
  ITERS=6           Refinement iterations
  SMOOTH=1          Tile smoothing (0 = off)
  FIXED_BIAS=80     Fixed palette affinity, 0-100
  SEED=1            RNG seed
  QUANT_METHOD      wuquant (default), neuquant, neuquant-float, rgbquant
  QUANT_DISTANCE    euclidean (default), euclidean-bt709, euclidean-bt709-noalpha,
                    cie94-graphic-arts, cie94-textiles, ciede2000, color-metric,
                    manhattan, manhattan-bt709, manhattan-nommyde, pngquant
  PARTIAL_PAL=0:8   index:reserved pairs, comma separated: keep the first
                    `reserved` colours of that palette file, generate the rest

Not in the original, off by default:
  SNAP=1            Generate only colours that the Mega Drive can show
  TRANSPARENT=1     Use the alpha channel: transparent pixels become colour 0
  TRANSPARENT=FF00FF  The same for the pixels of this colour
  ORIGINAL_LAB=1    Compare colours with the original's OKLab matrix, which has
                    two wrong coefficients, to get exactly its output
"""


def _parse_int(text):
    """JavaScript parseInt: leading integer, or NaN."""
    m = re.match(r'\s*([+-]?\d+)', text)
    return int(m.group(1)) if m else math.nan


def _env_int(name, default):
    return _parse_int(os.environ.get(name, default))


def _show(v):
    if isinstance(v, bool):
        return str(v).lower()
    return 'NaN' if v != v else str(v)


def _or_zero(v):
    return 0 if v != v else v


def _partial_map(text):
    out = {}
    for part in filter(None, (text or '').split(',')):
        try:
            index, reserved = (float(v.strip() or 0) for v in part.split(':')[:2])
            out[index] = max(1, min(14, int(reserved)))
        except ValueError:
            pass                        # malformed pairs are ignored
    return out


def read_palette(path):
    """The 15 usable colours of a 16x1 or 1x16 palette image."""
    img = read_image(path)
    h, w = img.shape[:2]
    flat = img.reshape(-1, 3).tolist()
    step = 1 if w >= h else w
    # Entries beyond the end of a shorter image are left undefined (NaN).
    return [flat[i * step] if i * step < len(flat) else [math.nan] * 3 for i in range(1, 16)]


def _transparent_key(text):
    """None (off), 'alpha', or an (r, g, b) colour key."""
    if text in ('', '0'):
        return None
    if text == '1':
        return 'alpha'
    m = re.fullmatch(r'#?([0-9a-fA-F]{6})', text)
    if not m:
        raise ValueError(f'TRANSPARENT={text}: use 1 for the alpha channel or a colour such as FF00FF')
    return tuple(bytes.fromhex(m.group(1)))


def convert(args, out=None):
    out = out or sys.stdout
    input_path, pal_paths, out_dir = args[0], args[1:-1], args[-1]
    env = os.environ.get
    dither_mode = env('DITHER_MODE', 'none')
    dither = _env_int('DITHER', '20')
    residual = _env_int('RESIDUAL', '3600')
    residual_thr = math.sqrt(residual) if residual >= 0 else math.nan
    iters = _env_int('ITERS', '6')
    smooth = env('SMOOTH', '1') != '0'
    generate = _env_int('GENERATE', '1')
    seed = _env_int('SEED', '1')
    method, distance = env('QUANT_METHOD', 'wuquant'), env('QUANT_DISTANCE', 'euclidean')
    partial_map = _partial_map(env('PARTIAL_PAL'))
    snap = env('SNAP', '0') not in ('', '0')
    original_lab = env('ORIGINAL_LAB', '0') not in ('', '0')
    key = _transparent_key(env('TRANSPARENT', ''))

    print(f'Input:    {input_path}', file=out)
    for i, p in enumerate(pal_paths):
        tag = f'Partial[{i}] ({partial_map[i]} reserved)' if i in partial_map else f'Fixed[{i}]'
        print(f'{tag}: {p}', file=out)
    print(f'Output:   {out_dir}', file=out)
    print(f"Generate: {_show(generate)}  Dither: {dither_mode}{f'({_show(dither)})' if dither_mode == 'bayer' else ''}  "
          f'Residual: {_show(residual_thr) if residual_thr != residual_thr else format(residual_thr, ".0f")}  '
          f'Iters: {_show(iters)}  Smooth: {_show(smooth)}  Seed: {_show(seed)}', file=out)
    print(f'Quant: {method}  Distance: {distance}', file=out)
    if snap or key:
        shown = 'off' if key is None else key if key == 'alpha' else '#%02X%02X%02X' % key
        print(f'Snap: {_show(snap)}  Transparent: {shown}', file=out)
    print(file=out)

    print('Loading images...', end='', file=out, flush=True)
    rgba = read_image(input_path, alpha=True)
    image, opaque = rgba[:, :, :3], None
    if key == 'alpha':
        opaque = rgba[:, :, 3] >= 128
    elif key:
        opaque = (image != key).any(axis=2)
    pals = [read_palette(p) for p in pal_paths]
    print(f' {image.shape[1]}×{image.shape[0]}', file=out)

    last = None

    def progress(pct, text):
        nonlocal last
        if pct != last:
            print(f'\r{text:<50}', end='', file=out, flush=True)
            last = pct

    result = process_image(
        image,
        fixed_palettes=[p for i, p in enumerate(pals) if i not in partial_map],
        partial_palettes=[p[:partial_map[i]] for i, p in enumerate(pals) if i in partial_map],
        num_generate=_or_zero(generate), dither_mode=dither_mode, dither_strength=_or_zero(dither),
        residual_thr=residual_thr, max_iter=_or_zero(iters), smooth=smooth,
        fixed_bias=_env_int('FIXED_BIAS', '80') / 100, seed=_or_zero(seed),
        quant_method=method, quant_distance=distance, on_progress=progress, snap=snap, opaque=opaque,
        original_lab=original_lab)
    print('\nDone.', file=out)

    print('Saving outputs...', end='', file=out, flush=True)
    os.makedirs(out_dir, exist_ok=True)
    report_path = os.path.normpath(os.path.join(out_dir, 'palette_report.txt'))
    for name, data in (('output_preview.png', result.preview_png()), ('output.png', result.indexed_png()),
                       ('debug.png', encode_png(result.debug)), ('palette_report.txt', result.report().encode())):
        with open(os.path.join(out_dir, name), 'wb') as f:
            f.write(data)
    print(' done', file=out)

    usage = '  '.join(f'{result.label(p)} {result.percent(p)}%' for p in range(len(result.palettes)))
    print(f'\nTile usage: {usage}  ({sum(result.usage)} tiles)', file=out)
    print(f'\nSaved → {out_dir}/output.png  output_preview.png  debug.png', file=out)
    print(f'       → {report_path}', file=out)
    return result


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):     # the Windows console may not be UTF-8
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace', newline='\n')
    if args and args[0] == 'serve' and len(args) <= 2:
        from .server import serve
        return serve(int(args[1]) if len(args) > 1 else 8000)
    if len(args) < 2 or args[0] in ('-h', '--help'):
        print(USAGE, file=sys.stderr, end='')
        return 1
    try:
        convert(args)
    except (ValueError, OSError) as err:
        print(f'\nError: {err}', file=sys.stderr)
        return 1
    return 0
