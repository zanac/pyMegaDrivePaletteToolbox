#!/usr/bin/env python3
"""Time this port against the original JavaScript tool.

    python tests/benchmark.py path/to/MegaDrivePaletteToolbox [--runs 3] [images...]

Whole command line runs are timed (start-up, loading and saving included), one
at a time, and the median is shown as a Markdown table.  Every pair of results
is also checked to be identical (this port runs with ORIGINAL_LAB=1).  Set up the original as for parity.py.
"""
import argparse
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import make_images as mk                                        # noqa: E402
from mdpalette.imageio import encode_png                        # noqa: E402
from parity import FILES, png_parts                             # noqa: E402


def timed(cmd, cwd, env, runs):
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        subprocess.run(cmd, cwd=cwd, env={**os.environ, **env}, check=True, stdout=subprocess.DEVNULL)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def result(out):
    return [png_parts(out / f) if f.endswith('png') else (out / f).read_bytes() for f in FILES]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('original', type=Path)
    ap.add_argument('images', type=Path, nargs='*')
    ap.add_argument('--runs', type=int, default=3)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, size in (('small', (160, 112)), ('screen', (320, 224)), ('large', (512, 512))):
            (tmp / f'{name}.png').write_bytes(encode_png(mk.scene(*size)))
        small, screen, large = (tmp / f'{n}.png' for n in ('small', 'screen', 'large'))
        g1, g4 = {'GENERATE': '1'}, {'GENERATE': '4'}
        cases = [('160x112, 1 palette', small, g1), ('320x224, 1 palette', screen, g1),
                 ('320x224, 4 palettes', screen, g4),
                 ('320x224, 4 palettes, Floyd-Steinberg', screen, {**g4, 'DITHER_MODE': 'fs', 'DITHER': '75'}),
                 ('512x512, 4 palettes', large, g4)]
        for m, d in (('wuquant', 'ciede2000'), ('rgbquant', 'euclidean'), ('neuquant', 'euclidean'),
                     ('neuquant', 'cie94-graphic-arts'), ('neuquant', 'ciede2000'), ('neuquant-float', 'ciede2000')):
            cases.append((f'160x112, 2 palettes, {m}, {d}', small,
                          {'GENERATE': '2', 'QUANT_METHOD': m, 'QUANT_DISTANCE': d}))
        if a.images:
            cases = [(f"{i.name}, {g['GENERATE']} palette(s)", i.resolve(), g) for i in a.images for g in (g1, g4)]
        print('| Case | Original | This port | Speed | This port, `SNAP=1` |\n|---|---:|---:|---:|---:|')
        for name, image, env in cases:
            js, py, snap = (tmp / n for n in ('js', 'py', 'snap'))
            js.mkdir(exist_ok=True)
            cmd = [sys.executable, '-m', 'mdpalette', str(image)]
            t_js = timed(['node', 'cli.js', str(image), str(js)], a.original, env, a.runs)
            t_py = timed([*cmd, str(py)], ROOT, {**env, 'ORIGINAL_LAB': '1'}, a.runs)
            if result(js) != result(py):
                sys.exit(f'{name}: results differ')
            t_snap = timed([*cmd, str(snap)], ROOT, {**env, 'SNAP': '1'}, a.runs)
            ratio = f'{t_js / t_py:.0f}x faster' if t_js > 9.5 * t_py else f'{t_js / t_py:.1f}x faster' \
                if t_js >= t_py else f'{t_py / t_js:.1f}x slower'
            print(f'| {name} | {t_js:.2f} s | {t_py:.2f} s | {ratio} | {t_snap:.2f} s |', flush=True)


if __name__ == '__main__':
    main()
