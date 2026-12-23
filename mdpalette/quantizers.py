"""Palette quantizers and colour distances, ported from image-q 4.0.0.

Only the parts used by the toolbox are here: building a palette of at most 15
colours from fully opaque samples.  Arithmetic follows the JavaScript source
operation by operation, so the result is the same colour list in the same
order.

image-q is Copyright 2015-2018 Igor Bezkrovnyi, MIT licensed (see NOTICE.md).
"""
import functools
import math

import numpy as np

from . import jsmath as jm

METHODS = ('wuquant', 'neuquant', 'neuquant-float', 'rgbquant')


# ── Colour distances ──────────────────────────────────────────────────────── #
#
# A distance works in two steps: `prepare` turns colours into features (for the
# CIE formulas, Lab coordinates) and `raw` combines two feature sets, so that
# the expensive part is not repeated for every pair.

class _Distance:
    def __init__(self):
        self.set_white_point(255)

    def set_white_point(self, w):
        self.scale = 255 / w
        white, black = self.prepare(*[np.array([float(w)])] * 4), self.prepare(*[np.zeros(1)] * 4)
        self.max_distance = float(self.raw(white, black)[0])

    def prepare(self, r, g, b, a):
        return np.stack([r, g, b, a])

    # Scalar counterparts, for NeuQuant.
    def prepare1(self, r, g, b, a):
        return r, g, b, a

    def raw1(self, p, q):
        return float(self.raw(np.array(p)[:, None], np.array(q)[:, None])[0])


class _Euclidean(_Distance):
    def __init__(self, kr, kg, kb, ka):
        self.k = (kr, kg, kb, ka)
        super().__init__()

    def raw(self, p, q):
        kr, kg, kb, ka = self.k
        dr, dg, db, da = q[0] - p[0], q[1] - p[1], q[2] - p[2], q[3] - p[3]
        return np.sqrt(kr * dr * dr + kg * dg * dg + kb * db * db + ka * da * da)

    def raw1(self, p, q):
        kr, kg, kb, ka = self.k
        dr, dg, db, da = q[0] - p[0], q[1] - p[1], q[2] - p[2], q[3] - p[3]
        return math.sqrt(kr * dr * dr + kg * dg * dg + kb * db * db + ka * da * da)


class _Manhattan(_Distance):
    def __init__(self, kr, kg, kb, ka):
        self.k = (kr, kg, kb, ka)
        super().__init__()

    def raw(self, p, q):
        kr, kg, kb, ka = self.k
        return (kr * np.abs(q[0] - p[0]) + kg * np.abs(q[1] - p[1])
                + kb * np.abs(q[2] - p[2]) + ka * np.abs(q[3] - p[3]))

    raw1 = raw


class _PngQuant(_Distance):
    def raw(self, p, q):
        s = self.scale
        alphas = (q[3] - p[3]) * s
        total = 0.0
        for c in range(3):
            black = p[c] * s - q[c] * s
            white = black + alphas
            total = total + (black * black + white * white)
        return total

    raw1 = raw


class _Metric(_Distance):
    def raw(self, p, q):
        s = self.scale
        rmean = (p[0] + q[0]) / 2 * s
        r, g, b = (p[0] - q[0]) * s, (p[1] - q[1]) * s, (p[2] - q[2]) * s
        e = (_shr((512 + rmean) * r * r, 8) + 4 * g * g) + _shr((767 - rmean) * b * b, 8)
        da = (q[3] - p[3]) * s
        return np.sqrt(e + da * da)


def _shr(v, n):
    """JavaScript `v >> n` for doubles within the int32 range."""
    return np.right_shift(np.trunc(v).astype(np.int64), n).astype(np.float64)


def _gamma(n):
    return np.where(n > 0.04045, jm.pow_((n + 0.055) / 1.055, 2.4), n / 12.92)


def _pivot(n):
    return np.where(n > 8856e-6, jm.pow_(n, 1 / 3), 7.787 * n + 16 / 116)


def _rgb2lab(r, g, b):
    r, g, b = _gamma(r / 255), _gamma(g / 255), _gamma(b / 255)
    x = _pivot((r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047)
    y = _pivot((r * 0.2126 + g * 0.7152 + b * 0.0722) / 1)
    z = _pivot((r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883)
    return np.maximum(0.0, 116 * y - 16), 500 * (x - y), 200 * (y - z)


@functools.lru_cache(65536)
def _gamma1(n):
    return jm.pow1((n + 0.055) / 1.055, 2.4) if n > 0.04045 else n / 12.92


def _pivot1(n):
    return jm.pow1(n, 1 / 3) if n > 8856e-6 else 7.787 * n + 16 / 116


class _LabDistance(_Distance):
    def prepare1(self, r, g, b, a):
        s = self.scale
        r, g, b = (_gamma1(min(max(c * s, 0.0), 255.0) / 255) for c in (r, g, b))
        x = _pivot1((r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047)
        y = _pivot1((r * 0.2126 + g * 0.7152 + b * 0.0722) / 1)
        z = _pivot1((r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883)
        return max(0.0, 116 * y - 16), 500 * (x - y), 200 * (y - z), a

    def prepare(self, r, g, b, a):
        s = self.scale
        lab = _rgb2lab(*(np.clip(c * s, 0.0, 255.0) for c in (r, g, b)))
        return np.stack([*lab, a])


class _Cie94(_LabDistance):
    def __init__(self, kl, k1, k2, ka):
        self.kl, self.k1, self.k2, self.ka = kl, k1, k2, ka
        super().__init__()

    def raw(self, p, q):
        dl, da, db = p[0] - q[0], p[1] - q[1], p[2] - q[2]
        c1 = np.sqrt(p[1] * p[1] + p[2] * p[2])
        c2 = np.sqrt(q[1] * q[1] + q[2] * q[2])
        dc = c1 - c2
        dh = da * da + db * db - dc * dc
        dh = np.sqrt(np.where(dh < 0, 0.0, dh))
        alpha = (q[3] - p[3]) * self.scale * self.ka
        t1, t2, t3 = dl / self.kl, dc / (1 + self.k1 * c1), dh / (1 + self.k2 * c1)
        return np.sqrt(t1 * t1 + t2 * t2 + t3 * t3 + alpha * alpha)

    def raw1(self, p, q):
        dl, da, db = p[0] - q[0], p[1] - q[1], p[2] - q[2]
        c1 = math.sqrt(p[1] * p[1] + p[2] * p[2])
        dc = c1 - math.sqrt(q[1] * q[1] + q[2] * q[2])
        dh = da * da + db * db - dc * dc
        dh = math.sqrt(dh) if dh > 0 else 0.0
        alpha = (q[3] - p[3]) * self.scale * self.ka
        t1, t2, t3 = dl / self.kl, dc / (1 + self.k1 * c1), dh / (1 + self.k2 * c1)
        return math.sqrt(t1 * t1 + t2 * t2 + t3 * t3 + alpha * alpha)


def _rad(n):
    return n * (math.pi / 180)


class _CieDe2000(_LabDistance):
    KA = 0.25 * 100 / 255
    POW25_7 = 25.0 ** 7

    def raw(self, p, q):
        p, q = np.broadcast_arrays(p, q)
        da = (q[3] - p[3]) * self.scale * self.KA
        with np.errstate(invalid='ignore'):
            return np.sqrt(self._lab(p, q) + da * da)

    def _lab(self, p, q):
        l1, a1, b1 = p[:3]
        l2, a2, b2 = q[:3]
        c1, c2 = np.sqrt(a1 * a1 + b1 * b1), np.sqrt(a2 * a2 + b2 * b2)
        c7 = jm.pow_((c1 + c2) / 2, 7.0)
        g = 0.5 * (1 - np.sqrt(c7 / (c7 + self.POW25_7)))
        a1p, a2p = (1 + g) * a1, (1 + g) * a2
        c1p, c2p = np.sqrt(a1p * a1p + b1 * b1), np.sqrt(a2p * a2p + b2 * b2)
        cc = c1p * c2p
        d360, d180 = _rad(360), _rad(180)
        h1, h2 = jm.atan2(b1, a1p), jm.atan2(b2, a2p)
        h1, h2 = np.where(h1 >= 0, h1, h1 + d360), np.where(h2 >= 0, h2, h2 + d360)
        hbar = np.abs(h1 - h2)
        dlp, dcp = l2 - l1, c2p - c1p
        dh = np.where(cc == 0, 0.0, np.where(hbar <= d180, h2 - h1,
                      np.where(h2 <= h1, h2 - h1 + d360, h2 - h1 - d360)))
        dhp = 2 * np.sqrt(cc) * jm.sin(dh / 2)
        hs = h1 + h2
        ahp = np.where(cc == 0, hs, np.where(hbar <= d180, hs / 2,
                       np.where(hs < d360, (hs + d360) / 2, (hs - d360) / 2)))
        t = (1 - 0.17 * jm.cos(ahp - _rad(30)) + 0.24 * jm.cos(ahp * 2)
             + 0.32 * jm.cos(ahp * 3 + _rad(6)) - 0.2 * jm.cos(ahp * 4 - _rad(63)))
        acp = (c1p + c2p) / 2
        l50 = (l1 + l2) / 2 - 50
        l50 = l50 * l50
        sl = 1 + 0.015 * l50 / np.sqrt(20 + l50)
        sc = 1 + 0.045 * acp
        sh = 1 + 0.015 * t * acp
        a7 = jm.pow_(acp, 7.0)
        rc = 2 * np.sqrt(a7 / (a7 + self.POW25_7))
        e = (ahp - _rad(275)) / _rad(25)
        rt = -jm.sin(2 * (_rad(30) * jm.exp_neg(-(e * e)))) * rc
        x, y, z = dlp / sl, dcp / sc, dhp / sh
        return x * x + y * y + z * z + rt * y * z

    def raw1(self, p, q):
        (l1, a1, b1, o1), (l2, a2, b2, o2) = p, q
        c7 = jm.pow1((math.sqrt(a1 * a1 + b1 * b1) + math.sqrt(a2 * a2 + b2 * b2)) / 2, 7.0)
        g = 0.5 * (1 - math.sqrt(c7 / (c7 + self.POW25_7)))
        a1, a2 = (1 + g) * a1, (1 + g) * a2
        c1, c2 = math.sqrt(a1 * a1 + b1 * b1), math.sqrt(a2 * a2 + b2 * b2)
        cc = c1 * c2
        d360, d180 = _rad(360), _rad(180)
        h1, h2 = jm.atan2_1(b1, a1), jm.atan2_1(b2, a2)
        h1, h2 = h1 if h1 >= 0 else h1 + d360, h2 if h2 >= 0 else h2 + d360
        hs = ahp = h1 + h2
        dh = 0.0
        if cc != 0:
            if abs(h1 - h2) <= d180:
                dh, ahp = h2 - h1, hs / 2
            else:
                dh = h2 - h1 + d360 if h2 <= h1 else h2 - h1 - d360
                ahp = (hs + d360) / 2 if hs < d360 else (hs - d360) / 2
        dhp = 2 * math.sqrt(cc) * jm.sin1(dh / 2)
        t = (1 - 0.17 * jm.cos1(ahp - _rad(30)) + 0.24 * jm.cos1(ahp * 2)
             + 0.32 * jm.cos1(ahp * 3 + _rad(6)) - 0.2 * jm.cos1(ahp * 4 - _rad(63)))
        acp = (c1 + c2) / 2
        l50 = (l1 + l2) / 2 - 50
        l50 = l50 * l50
        a7 = jm.pow1(acp, 7.0)
        rc = 2 * math.sqrt(a7 / (a7 + self.POW25_7))
        e = (ahp - _rad(275)) / _rad(25)
        rt = -jm.sin1(2 * (_rad(30) * jm.exp_neg1(-(e * e)))) * rc
        x = (l2 - l1) / (1 + 0.015 * l50 / math.sqrt(20 + l50))
        y = (c2 - c1) / (1 + 0.045 * acp)
        z = dhp / (1 + 0.015 * t * acp)
        da = (o2 - o1) * self.scale * self.KA
        d = x * x + y * y + z * z + rt * y * z + da * da
        return math.sqrt(d) if d >= 0 else math.nan


_DISTANCES = {
    'euclidean':               lambda: _Euclidean(1, 1, 1, 1),
    'euclidean-bt709':         lambda: _Euclidean(0.2126, 0.7152, 0.0722, 1),
    'euclidean-bt709-noalpha': lambda: _Euclidean(0.2126, 0.7152, 0.0722, 0),
    'manhattan':               lambda: _Manhattan(1, 1, 1, 1),
    'manhattan-bt709':         lambda: _Manhattan(0.2126, 0.7152, 0.0722, 1),
    'manhattan-nommyde':       lambda: _Manhattan(0.4984, 0.8625, 0.2979, 1),
    'cie94-graphic-arts':      lambda: _Cie94(1, 0.045, 0.015, 0.25 * 100 / 255),
    'cie94-textiles':          lambda: _Cie94(2, 0.048, 0.014, 0.25 * 50 / 255),
    'ciede2000':               _CieDe2000,
    'color-metric':            _Metric,
    'pngquant':                _PngQuant,
}
DISTANCES = tuple(_DISTANCES)


# ── Palette ordering ──────────────────────────────────────────────────────── #
def _hsl(r, g, b):
    lo, hi = min(r, g, b), max(r, g, b)
    delta = hi - lo
    l = (lo + hi) / 510
    s = h = 0
    if 0 < l < 1:
        s = delta / (hi + lo if l < 0.5 else 510 - hi - lo)
    if delta > 0:
        if hi == r:
            h = (g - b) / delta
        elif hi == g:
            h = 2 + (b - r) / delta
        else:
            h = 4 + (r - g) / delta
        h *= 60
        if h < 0:
            h += 360
    return h, s


def _hue_group(r, g, b):
    """0 for greys, otherwise 1 + one of ten 36-degree sectors."""
    if r == g == b:
        return 0
    h = _hsl(r, g, b)[0]
    for i in range(1, 10):
        if 36 * i - 18 <= h < 36 * i + 18:
            return 1 + i
    return 1


def _sorted_palette(points):
    """image-q Palette.sort(): hue group, then brightest first, then saturation."""
    def key(p):
        r, g, b, a = p
        lr, lg, lb = (min(255, 255 - a + a * c / 255) for c in (r, g, b))
        return _hue_group(r, g, b), -(lr * 0.2126 + lg * 0.7152 + lb * 0.0722), int(_hsl(r, g, b)[1] * 100)
    return [list(p[:3]) for p in sorted(points, key=key)]


# ── Wu ────────────────────────────────────────────────────────────────────── #
class _Cube:
    __slots__ = ('lo', 'hi')

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi       # per axis: red, green, blue


def _wu(samples, colors, dist):
    # Samples are opaque, so the alpha axis of the original 4-D histogram never
    # splits; the alpha moment is simply 255 * weight.
    uniq, counts = np.unique(samples, axis=0, return_counts=True)
    counts = counts.astype(np.int64)
    m = np.zeros((5, 33, 33, 33), dtype=np.int64)       # r, g, b, weight, squares
    i, j, k = ((uniq >> 3) + 1).T
    values = [*(uniq * counts[:, None]).T, counts, ((uniq * uniq).sum(axis=1) + 255 * 255) * counts]
    for moment, v in zip(m, values):
        np.add.at(moment, (i, j, k), v)
    m = m.cumsum(axis=1).cumsum(axis=2).cumsum(axis=3)

    def face(cube, axis):
        """Moments of the cube cross-section, cumulated along `axis`."""
        o1, o2 = [x for x in (0, 1, 2) if x != axis]
        f = np.moveaxis(m, axis + 1, 1)
        l1, h1, l2, h2 = cube.lo[o1], cube.hi[o1], cube.lo[o2], cube.hi[o2]
        return f[:, :, h1, h2] - f[:, :, l1, h2] - f[:, :, h1, l2] + f[:, :, l1, l2]

    def volume(cube):
        f = face(cube, 0)
        return [int(v) for v in f[:, cube.hi[0]] - f[:, cube.lo[0]]]

    def variance(cube):
        r, g, b, w, sq = volume(cube)
        a = 255 * w
        return sq - (r * r + g * g + b * b + a * a) / w

    def score(v):
        """Sum of squared moments over weight, for each candidate position."""
        d = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + (255 * v[3]) * (255 * v[3])
        return d.astype(np.float64) / np.where(v[3] == 0, 1, v[3])

    def maximize(cube, axis, whole):
        lo, hi = cube.lo[axis], cube.hi[axis]
        if hi - lo < 2:
            return 0.0, -1
        f = face(cube, axis)[:4]
        half = f[:, lo + 1:hi] - f[:, lo:lo + 1]
        rest = whole[:, None] - half
        t = np.where((half[3] != 0) & (rest[3] != 0), score(half) + score(rest), 0.0)
        best = int(np.argmax(t))
        return (float(t[best]), lo + 1 + best) if t[best] > 0 else (0.0, -1)

    def cut(cube):
        whole = np.array(volume(cube)[:4])
        red, green, blue = (maximize(cube, axis, whole) for axis in range(3))
        top = max(red[0], green[0], blue[0])
        if top <= 0:
            return None
        axis = 0 if red[0] == top else 1 if green[0] == top else 2
        pos = (red, green, blue)[axis][1]
        second = _Cube(list(cube.lo), list(cube.hi))
        second.lo[axis] = cube.hi[axis] = pos
        return second

    cubes, var, nxt = [_Cube([0, 0, 0], [32, 32, 32])], [0.0], 0
    while len(cubes) < colors:
        second = cut(cubes[nxt])
        if second:
            cubes.append(second)
            var[nxt] = variance(cubes[nxt])
            var.append(variance(second))
        else:
            var[nxt] = 0.0
        nxt = max(range(len(var)), key=var.__getitem__)
        if var[nxt] <= 0:
            break

    look = []
    for cube in cubes:
        r, g, b, w, _ = volume(cube)
        look.append([r // w, g // w, b // w, 255] if w > 0 else [0, 0, 0, 0])
    # Samples go to the nearest cube average; each entry is their plain mean.
    fl = np.array(look, dtype=np.float64).T
    fu = np.vstack([uniq.T, np.full(len(uniq), 255)]).astype(np.float64)
    d = dist.raw(dist.prepare(*fl)[:, :, None], dist.prepare(*fu)[:, None, :])
    d = np.where(np.isnan(d), np.inf, d)
    best = np.where(np.isinf(d.min(axis=0)), -1, d.argmin(axis=0))
    points = []
    for c in range(len(cubes)):
        n = int(counts[best == c].sum())
        if n:
            sums = (uniq[best == c] * counts[best == c][:, None]).sum(axis=0)
            points.append([int(s) // n for s in sums] + [255])
    return _sorted_palette(points)


# ── NeuQuant ──────────────────────────────────────────────────────────────── #
def _neu(samples, size, dist, use_float):
    """Both NeuQuant variants.

    With at most 15 neurons the neighbourhood radius is always zero, so the
    original's neighbour update never runs and is not reproduced.  It also means
    that one neuron moves per step: distances from the others can be reused.
    """
    integer = (lambda v: v) if use_float else math.trunc
    dist.set_white_point(255 << 3)
    n = len(samples)
    net = [[integer((i << 11) / size)] * 4 for i in range(size)]
    feats = [dist.prepare1(*v) for v in net]
    known = [{} for _ in net]           # neuron -> {sample colour: distance}
    freq, bias = [integer(65536 / size)] * size, [0] * size
    delta = max(1, n // 100)
    alpha, step, pos = 1024, 1, 0
    if n >= 503:
        step = next((p for p in (499, 491, 487) if n % p), 503)

    uniq, inv = np.unique(samples, axis=0, return_inverse=True)
    inv = inv.reshape(-1).tolist()
    points = [[8 * c for c in p] + [2040] for p in uniq.tolist()]
    point_feats = [dist.prepare1(*p) for p in points]
    for i in range(1, n + 1):
        u = inv[pos]
        best = best_biased = 2147483647
        win = moved = -1
        for c in range(size):
            d = known[c].get(u)
            if d is None:
                d = dist.raw1(feats[c], point_feats[u]) / dist.max_distance * 8160
                d = known[c][u] = d if use_float else 0 if d != d else int(d)
            if d < best:
                best, win = d, c
            d -= math.trunc(bias[c]) >> 13
            if d < best_biased:
                best_biased, moved = d, c
            beta = math.trunc(freq[c]) >> 10
            freq[c] -= beta
            bias[c] += beta << 10
        freq[win] += 64
        bias[win] -= 65536
        old, rate, target = net[moved], alpha / 1024, points[u]
        new = [v - integer(rate * (v - t)) for v, t in zip(old, target)]
        if new != old:
            net[moved] = new
            feats[moved] = dist.prepare1(*new)
            known[moved].clear()
        pos += step
        if pos >= n:
            pos -= n
        if i % delta == 0:
            alpha -= integer(alpha / 30)
    return _sorted_palette([[math.trunc(v) >> 3 for v in neuron] for neuron in net])


# ── RGBQuant ──────────────────────────────────────────────────────────────── #
def _rgbquant(samples, colors, dist):
    keys = (0xFF000000 | samples[:, 2] << 16 | samples[:, 1] << 8 | samples[:, 0]).tolist()
    min_cols = colors << 2
    groups = [[0, []] for _ in range(11)]
    full = 0
    group_of = {}
    hist = {}
    for start in range(0, len(keys), 64):           # one 64x1 box at a time
        local = {}
        for key in keys[start:start + 64]:
            if full <= 11:
                if full == 11:
                    full = 12                       # last sample that is still counted
                if key not in group_of:
                    group_of[key] = _hue_group(key & 255, key >> 8 & 255, key >> 16 & 255)
                g = groups[group_of[key]]
                g[0] += 1
                if g[0] <= min_cols:
                    if g[0] == min_cols:
                        full += 1
                    g[1].append(key)
            if key in hist:
                hist[key] += 1
            elif key in local:
                local[key] += 1
                if local[key] >= 2:
                    hist[key] = local[key]
            else:
                local[key] = 1
    for num, cols in groups:                        # keep rare hues alive
        if num <= min_cols:
            for key in cols:
                hist[key] = hist.get(key, 0) + 1
    order = sorted(sorted(hist), key=lambda c: -hist[c])
    if not order:
        raise ValueError('No colors in image')

    pts = np.array([[c & 255, c >> 8 & 255, c >> 16 & 255, 255] for c in order], dtype=np.float64).T
    f = dist.prepare(*pts)
    norm = dist.raw(f[:, :, None], f[:, None, :]) / dist.max_distance
    count = len(order)
    used = np.ones(count, dtype=bool)
    threshold, left, removed = 0.01, count, []
    while left > colors:
        removed = []
        for i in range(count):
            if used[i]:
                js = i + 1 + np.flatnonzero(used[i + 1:] & (norm[i, i + 1:] < threshold))
                used[js] = False
                left -= len(js)
                removed += [(int(j), float(norm[i, j])) for j in js]
        threshold += 0.01 if left > colors * 3 else 5e-3
    if left < colors:                               # overshot: bring back the most distant
        for j, _ in sorted(removed, key=lambda t: -t[1])[:colors - left]:
            used[j] = True
    entries = [[*(int(v) for v in pts[:3, i]), 255] for i in range(count)]
    size = count
    for i in range(count - 1, -1, -1):
        if not used[i]:
            entries[i] = entries[size - 1]
            size -= 1
    return _sorted_palette(entries[:size])


def build_palette(samples, colors, method='wuquant', distance='euclidean'):
    """Quantize an (n, 3) integer array to at most `colors` (<= 15) RGB colours."""
    if distance not in _DISTANCES:
        raise ValueError(f'Unknown colorDistanceFormula {distance}')
    if method not in METHODS:
        raise ValueError(f'Unknown paletteQuantization {method}')
    if not 1 <= colors <= 15:
        raise ValueError('colors must be between 1 and 15')
    samples = np.asarray(samples, dtype=np.int64)
    dist = _DISTANCES[distance]()
    if method == 'wuquant':
        return _wu(samples, colors, dist)
    if method == 'rgbquant':
        return _rgbquant(samples, colors, dist)
    return _neu(samples, colors, dist, method == 'neuquant-float')
