#!/usr/bin/env python3
"""Compare this port with the original JavaScript tool, file by file.

    python tests/parity.py path/to/MegaDrivePaletteToolbox [--full] [images...]

The path must be a clone of https://github.com/RicardoFR/MegaDrivePaletteToolbox
where `npm install` has been run.  For every case both command lines run with
the same inputs (this port with ORIGINAL_LAB=1) and these must be equal: console output, palette report, the
three images after decompression (pixels, palette table and size).
"""
import itertools
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
import make_images as mk                                        # noqa: E402
from mdpalette.imageio import encode_png, read_png              # noqa: E402

FILES = ('output.png', 'output_preview.png', 'debug.png', 'palette_report.txt')


def png_parts(path):
    data = path.read_bytes()
    parts, pos = {}, 8
    while pos < len(data):
        size, kind = struct.unpack('>I4s', data[pos:pos + 8])
        parts[kind] = parts.get(kind, b'') + data[pos + 8:pos + 8 + size]
        pos += size + 12
    if parts[b'IHDR'][9] == 3:                                  # indexed: raw scanlines
        return parts[b'IHDR'], parts[b'PLTE'], zlib.decompress(parts[b'IDAT'])
    return parts[b'IHDR'], read_png(data).tobytes()


def run(cmd, env, cwd):
    p = subprocess.run(cmd, env={**os.environ, 'ORIGINAL_LAB': '1', **env}, cwd=cwd, capture_output=True)
    return p.returncode, p.stdout


def compare(original, image, pals, env, out):
    out.mkdir()
    outs = []
    for name, cmd in (('js', ['node', str(original / 'cli.js')]), ('py', [sys.executable, '-m', 'mdpalette'])):
        for f in FILES:
            (out / f).unlink(missing_ok=True)
        code, text = run([*cmd, str(image), *map(str, pals), str(out)], env, original if name == 'js' else ROOT)
        files = {}
        if code == 0:
            for f in FILES:
                files[f] = png_parts(out / f) if f.endswith('png') else (out / f).read_bytes()
        outs.append((code, text, files))
    (jc, jt, jf), (pc, pt, pf) = outs
    if jc or pc:
        return None if jc and pc else f'exit codes differ: js {jc}, py {pc}'
    bad = [f for f in FILES if jf[f] != pf[f]] + (['console'] if jt != pt else [])
    return ', '.join(bad) + ' differ' if bad else None


def cases(tmp, full):
    def save(name, arr):
        p = tmp / f'{name}.png'
        p.write_bytes(encode_png(arr))
        return p

    images = {'scene': save('scene', mk.scene(96, 72)), 'art': save('art', mk.pixel_art(96, 64)),
              'noise': save('noise', mk.noise(64, 48)), 'flat': save('flat', mk.noise(8, 8)[:1, :1].repeat(16, 0).repeat(24, 1)),
              'tile': save('tile', mk.scene(8, 8))}
    p = [save(f'pal{i}', mk.palette(10 + i)) for i in range(5)]
    column = save('column', mk.palette(20).swapaxes(0, 1))
    short = save('short', mk.palette(21)[:, :9])
    methods = ('wuquant', 'neuquant', 'neuquant-float', 'rgbquant')
    distances = ('euclidean', 'euclidean-bt709-noalpha', 'cie94-graphic-arts', 'cie94-textiles', 'ciede2000',
                 'manhattan', 'pngquant')

    for name in images:                                         # defaults, 1-4 generated palettes
        for g in '1234':
            yield images[name], [], {'GENERATE': g}
    for m, d in itertools.product(methods, distances):          # every quantizer with every distance
        for name, extra in (('scene', {'GENERATE': '2'}), ('art', {'GENERATE': '4'})):
            yield images[name], [p[0]] if name == 'art' else [], {'QUANT_METHOD': m, 'QUANT_DISTANCE': d, **extra}
    for d in ('euclidean-bt709', 'manhattan-bt709', 'manhattan-nommyde', 'color-metric'):
        for m in methods:
            yield images['scene'], [], {'QUANT_DISTANCE': d, 'QUANT_METHOD': m}
    for mode in ('fs', 'atkinson', 'stucki', 'jarvis', 'sierra', 'bayer', 'unknown'):
        for strength in ('0', '20', '75', '100'):
            yield images['scene'], [p[1]], {'DITHER_MODE': mode, 'DITHER': strength, 'GENERATE': '2'}
    for n in range(1, 6):                                       # fixed palettes, more than fit too
        for g in '013':
            yield images['art'], p[:n], {'GENERATE': g}
    for partial in ('0:8', '0:1', '0:14', '0:8,1:4', '1:3,2:12', '9:3', 'x:y,0:5', '0'):
        for g in '02':
            yield images['scene'], p[:3], {'PARTIAL_PAL': partial, 'GENERATE': g}
    yield images['scene'], [column], {}
    yield images['scene'], [short], {'PARTIAL_PAL': '0:8'}
    yield images['scene'], [short], {'DITHER_MODE': 'fs'}
    for env in ({'RESIDUAL': '0'}, {'RESIDUAL': '500'}, {'RESIDUAL': '5000'}, {'RESIDUAL': '15000'}, {'RESIDUAL': '-1'},
                {'RESIDUAL': 'abc'}, {'ITERS': '0'}, {'ITERS': '1'}, {'ITERS': '12'}, {'SMOOTH': '0'},
                {'FIXED_BIAS': '0'}, {'FIXED_BIAS': '50'}, {'FIXED_BIAS': '100'}, {'SEED': '7'}, {'GENERATE': 'x'},
                {'QUANT_METHOD': 'nope'}, {'DITHER': 'x', 'DITHER_MODE': 'bayer'}):
        yield images['scene'], p[:2], env
        yield images['noise'], p[2:4], {'GENERATE': '2', **env}
    yield save('odd', mk.scene(60, 48)), [], {}                 # both must refuse it

    yield from decoder_cases(tmp)
    if full:
        rnd = __import__('random').Random(5)
        for i in range(150):
            w, h = rnd.randrange(8, 200, 8), rnd.randrange(8, 160, 8)
            img = save(f'r{i}', rnd.choice([mk.scene, mk.pixel_art, mk.noise])(w, h, i))
            n = rnd.randrange(0, 4)
            env = {'GENERATE': str(rnd.randrange(0, 5)), 'QUANT_METHOD': rnd.choice(methods),
                   'QUANT_DISTANCE': rnd.choice(distances), 'ITERS': str(rnd.randrange(1, 13)),
                   'RESIDUAL': str(rnd.randrange(0, 15000)), 'FIXED_BIAS': str(rnd.randrange(0, 101)),
                   'DITHER_MODE': rnd.choice(['none', 'fs', 'bayer', 'atkinson', 'stucki', 'jarvis', 'sierra']),
                   'DITHER': str(rnd.randrange(0, 101)), 'SMOOTH': rnd.choice('01')}
            if n and rnd.random() < .4:
                env['PARTIAL_PAL'] = f'{rnd.randrange(n)}:{rnd.randrange(1, 15)}'
            yield img, rnd.sample(p, n), env
        yield save('screen', mk.scene(320, 224)), p[:1], {'GENERATE': '3', 'DITHER_MODE': 'fs', 'DITHER': '60'}


def decoder_cases(tmp):
    """The same picture through every input format."""
    try:
        from PIL import Image
    except ImportError:
        print('Pillow not installed: input format cases skipped')
        return
    im = Image.fromarray(mk.scene(88, 64, 4))
    alpha = im.convert('RGBA')
    alpha.putalpha(Image.fromarray(mk.noise(88, 64)[:, :, 0]))
    indexed = im.quantize(200)
    variants = {
        'rgb.png': (im, {}), 'rgba.png': (alpha, {}), 'indexed.png': (indexed, {}), 'grey.png': (im.convert('L'), {}),
        'la.png': (alpha.convert('LA'), {}), 'bit1.png': (im.convert('1'), {}),
        'pal4.png': (im.quantize(13), {'bits': 4}), 'pal2.png': (im.quantize(4), {'bits': 2}),
        'key.png': (im.quantize(8).convert('RGB'), {'transparency': im.quantize(8).convert('RGB').getpixel((0, 0))}),
        'q90.jpg': (im, {'quality': 90, 'subsampling': 0}), 'q60.jpg': (im, {'quality': 60}),
        'q20.jpg': (im, {'quality': 20, 'subsampling': 1}), 'progressive.jpg': (im, {'progressive': True}),
        'grey.jpg': (im.convert('L'), {}), 'cmyk.jpg': (im.convert('CMYK'), {}),
        'restart.jpg': (im, {'restart_marker_blocks': 3}), 'prog444.jpg': (im, {'progressive': True, 'subsampling': 0}),
        'rgb.bmp': (im, {}), 'indexed.bmp': (indexed, {}), 'grey.bmp': (im.convert('L'), {}),
        'indexed.gif': (indexed, {}), 'transparent.gif': (indexed, {'transparency': 3}),
        'rgb.tif': (im, {}), 'lzw.tif': (im, {'compression': 'tiff_lzw'}),
    }
    for o in range(2, 9):
        exif = Image.Exif()
        exif[0x0112] = o
        variants[f'exif{o}.jpg'] = (im, {'exif': exif})
    for name, (img, opts) in variants.items():
        img.save(tmp / name, **opts)
        yield tmp / name, [], {'GENERATE': '3'}
    for color, channels in ((0, 1), (2, 3), (4, 2), (6, 4)):    # 16-bit, plain and interlaced
        for interlace in (0, 1):
            path = tmp / f'deep{color}{interlace}.png'
            path.write_bytes(deep_png(color, channels, interlace))
            yield path, [], {'GENERATE': '3'}


def deep_png(color, channels, interlace):
    import numpy as np
    w, h = 48, 40
    base = np.repeat(mk.scene(w, h, 6).astype(int), 2, axis=2)[:, :, :channels] * 257
    img = np.clip(base + np.random.default_rng(1).integers(-128, 128, base.shape), 0, 65535).astype('>u2')
    passes = ((0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)) \
        if interlace else ((0, 0, 1, 1),)
    raw = b''.join(b'\0' + row.tobytes() for x, y, dx, dy in passes for row in img[y::dy, x::dx] if row.size)
    chunk = lambda k, b: struct.pack('>I', len(b)) + k + b + struct.pack('>I', zlib.crc32(k + b))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 16, color, 0, 0, interlace))
            + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def main():
    args = [a for a in sys.argv[1:] if a != '--full']
    if not args:
        sys.exit(__doc__)
    original, own = Path(args[0]).resolve(), [Path(a).resolve() for a in args[1:]]
    failed = total = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        todo = ((i, [], {'GENERATE': g, 'DITHER_MODE': d}) for i in own for g in '14' for d in ('none', 'fs')) \
            if own else cases(tmp, '--full' in sys.argv)
        todo = list(todo)

        def job(i):
            image, pals, env = todo[i]
            return compare(original, image, pals, env, tmp / f'out{i}')

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            for (image, pals, env), problem in zip(todo, pool.map(job, range(len(todo)))):
                total += 1
                if problem:
                    failed += 1
                    print(f'FAIL {image.name} {[x.name for x in pals]} {env}: {problem}', flush=True)
    print(f'{total - failed}/{total} cases identical')
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
