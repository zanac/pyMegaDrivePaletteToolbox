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
from mdpalette.core import rgb_to_oklab, snap_to_md           # noqa: E402
from mdpalette.imageio import encode_png, read_png              # noqa: E402

OPTIONS = ('GENERATE', 'DITHER_MODE', 'DITHER', 'RESIDUAL', 'ITERS', 'SMOOTH', 'FIXED_BIAS', 'SEED',
           'QUANT_METHOD', 'QUANT_DISTANCE', 'PARTIAL_PAL', 'SNAP', 'TRANSPARENT', 'ORIGINAL_LAB')
RECORDED = json.loads((HERE / 'golden.json').read_text(encoding='utf-8'))


def digest(out):
    """Fingerprint of decoded pixels and report, independent of PNG compression."""
    h = hashlib.sha256()
    for name in ('output.png', 'output_preview.png', 'debug.png'):
        h.update(read_png((out / name).read_bytes())[:, :, :3].tobytes())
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
    for name, value in {**case['env'], 'ORIGINAL_LAB': '1'}.items():
        monkeypatch.setenv(name, value)
    write_inputs(tmp_path)
    args = [str(tmp_path / f'{n}.png') for n in [case['image'], *case['palettes']]]
    assert cli.main([*args, str(tmp_path / 'out')]) == 0
    assert digest(tmp_path / 'out') == case['digest']


def test_oklab():
    """Reference values of the published matrices (https://bottosson.github.io/posts/oklab/)."""
    lab = rgb_to_oklab([[255, 255, 255], [255, 0, 0], [0, 0, 255], [255, 255, 0]]).T
    assert np.abs(lab - [[1, 0, 0], [.6280, .2249, .1258], [.4520, -.0325, -.3115], [.9680, -.0714, .1986]]).max() < 1e-3


def test_original_lab_does_not_leak():
    img = mk.scene(96, 72)
    plain = process_image(img, num_generate=2)
    original = process_image(img, num_generate=2, original_lab=True)
    assert (plain.indices != original.indices).any()
    assert (process_image(img, num_generate=2).indices == plain.indices).all()


def test_api_and_indexed_png(tmp_path):
    r = process_image(mk.scene(64, 48), fixed_palettes=[mk.palette(1)[0, 1:].tolist()], num_generate=2)
    assert [r.label(p) for p in range(3)] == ['GEN0', 'GEN1', 'FIX0']
    assert r.indices.shape == (48, 64) and sum(r.usage) == 48
    assert not (r.indices % 16 == 0).any()                      # colour 0 is never used
    assert (r.indices[::8, ::8] // 16 == r.tile_map).all()      # one palette per tile
    (tmp_path / 'x.png').write_bytes(r.indexed_png())
    assert (read_image(tmp_path / 'x.png') == r.rgb).all()


MD_LEVELS = {0, 36, 73, 109, 146, 182, 219, 255}


@pytest.mark.parametrize('method', ['wuquant', 'neuquant', 'rgbquant'])
def test_snap_gives_hardware_colours_only(method):
    img = mk.scene(96, 72)
    args = dict(num_generate=2, max_iter=2, quant_method=method)
    plain, snapped = process_image(img, **args), process_image(img, snap=True, **args)
    assert {v for p in snapped.palettes for c in p for v in c} <= MD_LEVELS
    assert set(np.unique(snapped.rgb).tolist()) <= MD_LEVELS

    # No worse than rounding the colours of the unsnapped result afterwards.
    def error(rgb):
        return float(((rgb_to_oklab(rgb.reshape(-1, 3)) - rgb_to_oklab(img.reshape(-1, 3))) ** 2).sum())
    assert error(snapped.rgb) <= error(snap_to_md(plain.rgb).astype(np.uint8)) * 1.02


@pytest.mark.parametrize('dither', ['none', 'bayer', 'fs'])
def test_transparency(dither):
    img = mk.scene(64, 48)
    y, x = np.mgrid[0:48, 0:64]
    opaque = (x - 30) ** 2 + (y - 22) ** 2 < 18 ** 2
    r = process_image(img, num_generate=2, dither_mode=dither, dither_strength=60, opaque=opaque)
    assert ((r.indices % 16 == 0) == ~opaque).all()
    assert (r.indices[::8, ::8] // 16 == r.tile_map).all()
    assert sum(r.usage) == opaque.reshape(6, 8, 8, 8).any(axis=(1, 3)).sum()
    assert (read_png(r.preview_png())[:, :, 3] == opaque * 255).all()
    # Hidden pixels have no influence on the result.
    other = np.where(opaque[..., None], img, mk.noise(64, 48))
    again = process_image(other, num_generate=2, dither_mode=dither, dither_strength=60, opaque=opaque)
    assert again.palettes == r.palettes and (again.indices == r.indices).all()
    # An all-opaque mask is the same as no mask.
    full = process_image(img, dither_mode=dither, opaque=np.ones((48, 64), bool))
    assert (full.indices == process_image(img, dither_mode=dither).indices).all()


@pytest.mark.parametrize('pixels', [0, 1, 5, 40])
def test_almost_empty_images(pixels):
    opaque = np.zeros((16, 16), bool)
    opaque.reshape(-1)[:pixels] = True
    r = process_image(mk.noise(16, 16), num_generate=2, partial_palettes=[[[0, 0, 0]]], opaque=opaque, snap=True)
    assert (r.indices % 16 != 0).sum() == pixels


def test_transparency_from_command_line(tmp_path, monkeypatch, capsys):
    img = mk.scene(32, 32)
    opaque = np.zeros((32, 32), bool)
    opaque[5:20, 7:30] = True
    keyed = np.where(opaque[..., None], img, [255, 0, 255])
    (tmp_path / 'alpha.png').write_bytes(encode_png(img, alpha=opaque))
    (tmp_path / 'key.png').write_bytes(encode_png(keyed))
    results = []
    for name, value in (('alpha', '1'), ('key', '#ff00ff')):
        monkeypatch.setenv('TRANSPARENT', value)
        assert cli.main([str(tmp_path / f'{name}.png'), str(tmp_path / name)]) == 0
        results.append(digest(tmp_path / name))
        assert ((read_png((tmp_path / name / 'output_preview.png').read_bytes())[:, :, 3] > 0) == opaque).all()
    assert results[0] == results[1]
    monkeypatch.setenv('TRANSPARENT', 'pink')
    assert cli.main([str(tmp_path / 'key.png'), str(tmp_path / 'x')]) == 1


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
