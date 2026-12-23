"""The scalar and array math must agree, and match values recorded from Node.js."""
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdpalette import jsmath as jm      # noqa: E402

RECORDED = Path(__file__).with_name('js_math.json')


def _samples(n=20000):
    rng = np.random.default_rng(1)
    x = rng.random(n) * 10.0 ** rng.integers(-6, 3, n)
    return x, (rng.random(n) - .5) * 60


def _same(a, b):
    assert np.array_equal(np.asarray(a).view(np.int64), np.asarray(b).view(np.int64))


def test_scalar_matches_array():
    x, z = _samples()
    xs, zs = x.tolist(), z.tolist()
    _same(jm.cbrt(x), [jm.cbrt1(v) for v in xs])
    for y in (2.4, 1 / 3, 1 / 2.4, 7.0):
        _same(jm.pow_(x, y), [jm.pow1(v, y) for v in xs])
    _same(jm.exp_neg(-x[x < 600]), [jm.exp_neg1(-v) for v in xs if v < 600])
    _same(jm.sin(z), [jm.sin1(v) for v in zs])
    _same(jm.cos(z), [jm.cos1(v) for v in zs])
    _same(jm.atan2(z, x - 1), [jm.atan2_1(a, b) for a, b in zip(zs, (x - 1).tolist())])


def test_recorded_values():
    import json
    fns = {'cbrt': jm.cbrt1, 'pow': jm.pow1, 'exp': jm.exp_neg1, 'sin': jm.sin1, 'cos': jm.cos1, 'atan2': jm.atan2_1}
    for name, *args, expected in json.loads(RECORDED.read_text()):
        args = [struct.unpack('>d', bytes.fromhex(a))[0] for a in args]
        assert struct.pack('>d', fns[name](*args)).hex() == expected, (name, args)
