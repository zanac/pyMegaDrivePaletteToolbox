"""Quick checks against results recorded from the original JavaScript tool."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import make_images as mk                                        # noqa: E402
from mdpalette import cli, process_image, read_image            # noqa: E402
from mdpalette.imageio import encode_png, read_png              # noqa: E402

OPTIONS = ('GENERATE', 'DITHER_MODE', 'DITHER', 'RESIDUAL', 'ITERS', 'SMOOTH', 'FIXED_BIAS', 'SEED',
           'QUANT_METHOD', 'QUANT_DISTANCE', 'PARTIAL_PAL')
RECORDED = json.loads((HERE / 'golden.json').read_text(encoding='utf-8'))


def digest(out):
    """Fingerprint of decoded pixels and report, independent of PNG compression."""
    h = hashlib.sha256()
    for name in ('output.png', 'output_preview.png', 'debug.png'):
        h.update(read_png((out / name).read_bytes()).tobytes())
    h.update((out / 'palette_report.txt').read_bytes())
    return h.hexdigest()


def write_inputs(tmp):
    for name, arr in {'scene': mk.scene(96, 72), 'art': mk.pixel_art(96, 64),
                      **{f'pal{i}': mk.palette(10 + i) for i in range(3)}}.items():
        (tmp / f'{name}.png').write_bytes(encode_png(arr))


@pytest.mark.parametrize('case', RECORDED, ids=lambda c: f"{c['image']} {c['env']}")
def test_same_as_original(case, tmp_path, monkeypatch, capsys):
    for name in OPTIONS:
        monkeypatch.delenv(name, raising=False)
    for name, value in case['env'].items():
        monkeypatch.setenv(name, value)
    write_inputs(tmp_path)
    args = [str(tmp_path / f'{n}.png') for n in [case['image'], *case['palettes']]]
    assert cli.main([*args, str(tmp_path / 'out')]) == 0
    assert digest(tmp_path / 'out') == case['digest']


def test_api_and_indexed_png(tmp_path):
    r = process_image(mk.scene(64, 48), fixed_palettes=[mk.palette(1)[0, 1:].tolist()], num_generate=2)
    assert [r.label(p) for p in range(3)] == ['GEN0', 'GEN1', 'FIX0']
    assert r.indices.shape == (48, 64) and sum(r.usage) == 48
    assert not (r.indices % 16 == 0).any()                      # colour 0 is never used
    assert (r.indices[::8, ::8] // 16 == r.tile_map).all()      # one palette per tile
    (tmp_path / 'x.png').write_bytes(r.indexed_png())
    assert (read_image(tmp_path / 'x.png') == r.rgb).all()


def test_rejects_bad_sizes():
    with pytest.raises(ValueError, match='multiples of 8'):
        process_image(np.zeros((10, 16, 3), np.uint8))


def test_web_job():
    from mdpalette.server import run_job
    rgb = mk.scene(32, 24)
    rgba = np.concatenate([rgb, np.full((24, 32, 1), 255, np.uint8)], axis=2)
    job = {'fixedPaletteColors': [], 'partialPaletteConfigs': [{'colors': [[0, 0, 0], [255, 255, 255]]}],
           'numGenerate': 1, 'options': {'W': 32, 'H': 24, 'ditherMode': 'none', 'ditherStrength': 75,
                                         'residualThr': 60, 'maxIter': 2, 'fixedBias': .8, 'doSmooth': True,
                                         'quantMethod': 'wuquant', 'quantDistance': 'cie94-graphic-arts'}}
    msg = run_job(job, rgba.tobytes(), lambda *a: None)
    assert msg['type'] == 'done' and msg['numPartial'] == 1
    json.dumps(msg)


def record(original):
    """Rebuild golden.json:  python tests/test_core.py path/to/MegaDrivePaletteToolbox"""
    import subprocess
    import tempfile
    cases = [('scene', [], {}), ('scene', [], {'GENERATE': '4'}), ('art', ['pal0', 'pal1'], {'GENERATE': '2'}),
             ('scene', ['pal0'], {'GENERATE': '2', 'DITHER_MODE': 'fs', 'DITHER': '75'}),
             ('scene', ['pal1', 'pal2'], {'PARTIAL_PAL': '0:8', 'DITHER_MODE': 'bayer'}),
             ('scene', ['pal0'], {'DITHER_MODE': 'jarvis', 'SMOOTH': '0', 'FIXED_BIAS': '100'}),
             ('art', [], {'GENERATE': '3', 'QUANT_METHOD': 'rgbquant', 'QUANT_DISTANCE': 'ciede2000'}),
             ('scene', [], {'ITERS': '1', 'QUANT_METHOD': 'neuquant', 'QUANT_DISTANCE': 'manhattan'}),
             ('scene', [], {'ITERS': '1', 'QUANT_METHOD': 'neuquant-float', 'QUANT_DISTANCE': 'cie94-textiles'}),
             ('scene', [], {'GENERATE': '2', 'QUANT_DISTANCE': 'pngquant', 'RESIDUAL': '500'})]
    out = []
    for image, palettes, env in cases:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_inputs(tmp)
            (tmp / 'out').mkdir()
            subprocess.run(['node', 'cli.js', *[str(tmp / f'{n}.png') for n in [image, *palettes]], str(tmp / 'out')],
                           cwd=original, env={**os.environ, **env}, check=True, stdout=subprocess.DEVNULL)
            out.append({'image': image, 'palettes': palettes, 'env': env, 'digest': digest(tmp / 'out')})
    (HERE / 'golden.json').write_text('[\n' + ',\n'.join(json.dumps(c) for c in out) + '\n]\n', encoding='utf-8')


if __name__ == '__main__':
    record(sys.argv[1])
