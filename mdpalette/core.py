"""The palette mapper: assigns 8x8 tiles to 1-4 Mega Drive palettes.

This is a port of core.js of MegaDrivePaletteToolbox by RicardoFR.  Given the
same pixels and options, and `original_lab`, it returns the same palettes,
indices and tile map.  Without `original_lab` colours are compared with the
right OKLab matrix: the original has two wrong coefficients in it (_lab_mix).
Sums are accumulated in the same order as in JavaScript, because floating-point
addition is not associative: do not replace `cumsum` with `sum` here.

Two options are not in the original and are off by default: `snap` and
`opaque` (see process_image).

Palettes are lists of 16 [r, g, b] entries; entry 0 is the transparent colour
and is only used for pixels that are not `opaque`.  Palette order is always generated, partial, fixed.
"""
import math
from array import array
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np

from . import jsmath as jm
from .imageio import encode_png
from .quantizers import build_palette

TILE = 8
N_COLORS = 15
MAX_SAMPLES = 8000

KERNELS = {     # name: (divisor, ((dx, dy, weight), ...))
    'fs':       (16, ((1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1))),
    'atkinson': (8, ((1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1))),
    'stucki':   (42, ((1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2),
                      (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1))),
    'jarvis':   (48, ((1, 0, 7), (2, 0, 5), (-2, 1, 3), (-1, 1, 5), (0, 1, 7), (1, 1, 5), (2, 1, 3),
                      (-2, 2, 1), (-1, 2, 3), (0, 2, 5), (1, 2, 3), (2, 2, 1))),
    'sierra':   (32, ((1, 0, 5), (2, 0, 3), (-2, 1, 2), (-1, 1, 4), (0, 1, 5), (1, 1, 4), (2, 1, 2),
                      (-1, 2, 2), (0, 2, 3), (1, 2, 2))),
}
_KERNEL_LABELS = {'fs': 'Floyd-Steinberg', 'atkinson': 'Atkinson', 'stucki': 'Stucki',
                  'jarvis': 'Jarvis', 'sierra': 'Sierra'}
_BAYER4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])

_v = np.arange(256) / 255
_LINEAR = np.where(_v <= 0.04045, _v / 12.92, jm.pow_((_v + 0.055) / 1.055, 2.4)).astype(np.float32).astype(np.float64)
_LINEAR_LIST = _LINEAR.tolist()


# ── Colour helpers ────────────────────────────────────────────────────────── #
_ORIGINAL_LAB = ContextVar('original_lab', default=False)     # set by process_image


def _lab_mix(l, m, s):
    # The original's core.js has 0.4784205430 and 0.5043165098 in the last row, which
    # makes blue-yellow differences count about 0.6 of what they should.
    bm, bs = (0.4784205430, 0.5043165098) if _ORIGINAL_LAB.get() else (0.7827717662, 0.8086757660)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + bm * m - bs * s)


def rgb_to_oklab(rgb):
    """OKLab coordinates, shape (3, n), of an (n, 3) array of 0-255 integers."""
    r, g, b = _LINEAR[np.asarray(rgb, dtype=np.int64)].T
    return np.stack(_lab_mix(jm.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b),
                             jm.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b),
                             jm.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)))


def _oklab1(r, g, b):
    r, g, b = _LINEAR_LIST[r], _LINEAR_LIST[g], _LINEAR_LIST[b]
    return _lab_mix(jm.cbrt1(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b),
                    jm.cbrt1(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b),
                    jm.cbrt1(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b))


def _oklab_to_rgb(l0, a, b):
    l = l0 + 0.3963377774 * a + 0.2158037573 * b
    m = l0 - 0.1055613458 * a - 0.0638541728 * b
    s = l0 - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l * l * l, m * m * m, s * s * s
    out = []
    for v in (4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
              -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
              -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s):
        v = max(0.0, min(1.0, v))
        out.append(jm.js_round(255 * (12.92 * v if v <= 0.0031308
                                      else 1.055 * jm.pow1(v, 1 / 2.4) - 0.055)))
    return out


def snap_to_md(rgb):
    """Nearest 9-bit Mega Drive colours (eight levels per channel)."""
    v = np.asarray(rgb, dtype=np.float64)
    return jm.js_round_array(jm.js_round_array(v * 7 / 255) * 255 / 7)


def _snap_list(colors):
    """Snapped colours as integer tuples; undefined entries become None."""
    return [None if any(v != v for v in c) else tuple(int(v) for v in snap_to_md(c)) for c in colors]


def _covered(pixels, colors, thr2):
    """Which pixels are within `thr2` of any of `colors` (weighted RGB)."""
    out = np.zeros(len(pixels), dtype=bool)
    for c in colors:
        d = pixels - np.asarray(c, dtype=np.float64)
        out |= 2 * d[:, 0] * d[:, 0] + 4 * d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2] <= thr2
    return out


class _Prng:
    """mulberry32"""

    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFF

    def __call__(self):
        self.s = self.s + 0x6D2B79F5
        s = self.s & 0xFFFFFFFF
        t = (s ^ s >> 15) * (1 | s) & 0xFFFFFFFF
        t ^= t + ((t ^ t >> 7) * (61 | t) & 0xFFFFFFFF) & 0xFFFFFFFF
        return ((t ^ t >> 14) & 0xFFFFFFFF) / 4294967296


# ── Palette generation ────────────────────────────────────────────────────── #
def _kmeans(samples, k, rng, max_iter=30):
    """k-means++ in OKLab; only reached when there are fewer samples than colours."""
    if not len(samples):
        return [[0, 0, 0] for _ in range(k)]
    lab = [tuple(p) for p in rgb_to_oklab(samples).T.tolist()]

    def dist(p, c):
        dl, da, db = p[0] - c[0], p[1] - c[1], p[2] - c[2]
        return dl * dl + da * da + db * db

    centers = [lab[int(rng() * len(lab))]]
    while len(centers) < k:
        dists = [min(dist(p, c) for c in centers) for p in lab]
        total = 0
        for d in dists:
            total += d
        if total == 0:
            centers.append(lab[0])
            continue
        r = rng() * total
        i = 0
        while i < len(dists) - 1 and r > 0:
            r -= dists[i]
            i += 1
        centers.append(lab[i])
    for _ in range(max_iter):
        sums, counts = [[0, 0, 0] for _ in range(k)], [0] * k
        for p in lab:
            ds = [dist(p, c) for c in centers]
            i = ds.index(min(ds))
            counts[i] += 1
            for n in range(3):
                sums[i][n] += p[n]
        new = [tuple(v / counts[i] for v in sums[i]) if counts[i] else centers[i] for i in range(k)]
        if new == centers:
            break
        centers = new
    return [_oklab_to_rgb(*c) for c in centers]


@dataclass
class _Quant:
    rng: _Prng
    thr2: float
    method: str
    distance: str
    snap: bool = False

    def colors(self, samples, k):
        if len(samples) < k:
            return [list(c) for c in _snap_list(_kmeans(samples, k, self.rng))]
        return build_palette(snap_to_md(samples).astype(np.int64), k, self.method, self.distance)

    def _fill(self, chosen, samples, uncovered):
        """Complete `chosen` with quantized colours, padding with black."""
        k = N_COLORS - len(chosen)
        if k > 0 and uncovered is not None:
            for c in self.colors(uncovered if len(uncovered) >= k else samples, k):
                c = tuple(int(v) for v in snap_to_md(c)) if self.snap else tuple(c)
                if c not in chosen:
                    chosen.append(c)
            if self.snap:
                self._refill(chosen, samples)
        chosen = [list(c) for c in chosen]
        return [[0, 0, 0]] + chosen + [[0, 0, 0] for _ in range(N_COLORS - len(chosen))]

    @staticmethod
    def _refill(chosen, samples):
        """Reuse the slots lost when several colours snap to the same one: keep
        adding the hardware colour that lowers the total error the most."""
        if len(chosen) >= N_COLORS or not len(samples):
            return
        colors, counts = np.unique(samples, axis=0, return_counts=True)
        grid = np.unique(snap_to_md(colors), axis=0).astype(np.int64)
        lab, grid_lab = rgb_to_oklab(colors), rgb_to_oklab(grid)
        cost = sum((g[:, None] - c[None, :]) ** 2 for g, c in zip(grid_lab, lab))
        error = np.full(len(colors), np.inf)
        if chosen:
            error = sum((g[:, None] - c[None, :]) ** 2 for g, c in zip(rgb_to_oklab(chosen), lab)).min(axis=0)
        while len(chosen) < N_COLORS:
            gain = np.maximum(error - cost, 0) @ counts
            best = int(gain.argmax())
            if not gain[best] > 0:
                break
            chosen.append(tuple(grid[best].tolist()))
            error = np.minimum(error, cost[best])

    @staticmethod
    def _thin(samples):
        return samples[::-(-len(samples) // MAX_SAMPLES)] if len(samples) > MAX_SAMPLES else samples

    def generated(self, samples, candidates):
        """A free palette.  Fixed colours that cover some samples come first, so
        that borders with tiles using the fixed palettes are seamless."""
        samples = self._thin(samples)
        chosen = []
        if candidates and self.thr2 > 0:
            scored = []
            for c in dict.fromkeys(_snap_list(candidates)):
                n = int(_covered(samples, [c], self.thr2).sum()) if c else 0
                if n:
                    scored.append((n, c))
            scored.sort(key=lambda t: -t[0])
            chosen = [c for _, c in scored[:N_COLORS]]
        thr2 = 0 if self.thr2 != self.thr2 else self.thr2
        uncovered = samples[~_covered(samples, chosen, thr2)] if chosen else samples
        return self._fill(chosen, samples, uncovered)

    def partial(self, reserved, samples):
        """A palette that starts with the `reserved` colours."""
        samples = self._thin(samples)
        chosen = [c for c in dict.fromkeys(_snap_list(reserved)) if c][:N_COLORS]
        uncovered = samples[~_covered(samples, chosen, self.thr2)] if self.thr2 > 0 else samples
        return self._fill(chosen, samples, uncovered if len(samples) else None)


# ── Image under conversion ────────────────────────────────────────────────── #
class _Image:
    """Input pixels plus, for each palette, a cached colour lookup."""

    def __init__(self, rgb, opaque=None):
        self.h, self.w = rgb.shape[:2]
        self.ty, self.tx = self.h // TILE, self.w // TILE
        self.pixels = rgb.reshape(-1, 3).astype(np.float64)
        flat = rgb.reshape(-1, 3).astype(np.int64) @ np.array([65536, 256, 1])
        self.keys, inverse = np.unique(flat, return_inverse=True)
        self.inverse = inverse.reshape(-1)
        colors = np.stack([self.keys >> 16, self.keys >> 8 & 255, self.keys & 255], axis=1)
        self.lab = rgb_to_oklab(colors)

        def tiles(a):
            a = a.reshape(self.ty, TILE, self.tx, TILE, *a.shape[1:])
            return a.swapaxes(1, 2).reshape(self.ty * self.tx, TILE * TILE, *a.shape[4:])
        self.tile_colors = tiles(self.inverse)
        self.tile_pixels = tiles(self.pixels)
        self.samples = self.pixels
        self.opaque = self.tile_opaque = None
        self.used_tiles = [True] * (self.ty * self.tx)      # tiles with visible pixels
        if opaque is not None and not opaque.all():
            self.opaque = opaque.reshape(-1)
            self.samples = self.pixels[self.opaque]
            self.tile_opaque = tiles(self.opaque)
            self.used_tiles = self.tile_opaque.any(axis=1).tolist()
        self._cache = {}

    def tile_costs(self, palettes):
        """Per palette, the OKLab error of every tile: list of lists of floats."""
        out, cache = [], {}
        for pal in palettes:
            key = str(pal)
            if key not in self._cache:
                d = _nearest(pal, self.lab)[1]
                d = d[self.tile_colors]
                if self.tile_opaque is not None:
                    d = np.where(self.tile_opaque, d, 0.0)
                self._cache[key] = d.cumsum(axis=1)[:, -1].tolist()
            cache[key] = self._cache[key]
            out.append(cache[key])
        self._cache = cache
        return out

    def pixels_of(self, tile_map, palette):
        chosen = np.asarray(tile_map) == palette
        px = self.tile_pixels[chosen].reshape(-1, 3)
        return px if self.tile_opaque is None else px[self.tile_opaque[chosen].reshape(-1)]


def _palette_lab(palette):
    # Entries missing from a short palette image behave as black in the lookup.
    return rgb_to_oklab([[0 if v != v else v for v in c] for c in palette[1:]])


def _nearest(palette, lab):
    """Index (1-15) and squared OKLab distance of the closest palette entry."""
    pl, pa, pb = _palette_lab(palette)[:, :, None]
    index, dist = np.empty(lab.shape[1], dtype=np.uint8), np.empty(lab.shape[1])
    for i in range(0, lab.shape[1], 65536):
        l, a, b = lab[:, None, i:i + 65536]
        d = (pl - l) * (pl - l) + (pa - a) * (pa - a) + (pb - b) * (pb - b)
        index[i:i + 65536] = d.argmin(axis=0) + 1
        dist[i:i + 65536] = d.min(axis=0)
    return index, dist


# ── Tile map ──────────────────────────────────────────────────────────────── #
def _assign(cost, n_tiles, n_free, bias):
    """Best palette per tile; a fixed palette must win by the `bias` factor."""
    out = []
    for t in range(n_tiles):
        best, dist = 0, math.inf
        for p in range(n_free):
            if cost[p][t] < dist:
                best, dist = p, cost[p][t]
        for p in range(n_free, len(cost)):
            if cost[p][t] < dist * bias:
                best, dist = p, cost[p][t]
        out.append(best)
    return out


def _row_majority(tile_map, cost, tx, ty, visible):
    out = list(tile_map)
    for y in range(ty):
        row = [t for t in range(y * tx, y * tx + tx) if visible[t]]
        if not row:
            continue
        used = [out[t] for t in row]
        winner = min(set(used), key=lambda p: (-used.count(p), p))
        votes = used.count(winner)
        if votes == len(row):
            continue
        mixed = whole = 0
        for t in row:
            mixed += cost[out[t]][t]
            whole += cost[winner][t]
        if votes / len(row) <= 0.6 or whole > mixed * 1.10:
            continue
        worst = 1.0
        for t in row:
            if out[t] != winner and cost[out[t]][t] > 0:
                worst = max(worst, cost[winner][t] / cost[out[t]][t])
        if worst <= 2.0:
            for t in row:
                out[t] = winner
    return out


def _smooth(tile_map, cost, tx, ty, visible):
    """Remove small palette islands, letting similar neighbours win."""
    m = list(tile_map)

    def neighbours(x, y):
        t = y * tx + x
        near = ([t - tx] if y > 0 else []) + ([t + tx] if y < ty - 1 else []) + \
               ([t - 1] if x > 0 else []) + ([t + 1] if x < tx - 1 else [])
        return [m[n] for n in near if visible[n]]

    for _ in range(8):
        changed = False
        for y in range(ty):
            for x in range(tx):
                t = y * tx + x
                if not visible[t]:
                    continue
                cur = m[t]
                others = [n for n in neighbours(x, y) if n != cur]
                if not others:
                    continue
                cand = min(set(others), key=lambda p: (-others.count(p), p))
                tolerance = {1: 1.2, 2: 1.4, 3: 1.8, 4: 2.0}[others.count(cand)]
                if cost[cand][t] <= cost[cur][t] * tolerance:
                    m[t] = cand
                    changed = True
        if not changed:
            break
    for y in range(ty):
        for x in range(tx):
            t = y * tx + x
            around = neighbours(x, y) if visible[t] else []
            if len(around) == 4 and len(set(around)) == 1 and around[0] != m[t]:
                if cost[around[0]][t] <= cost[m[t]][t] * 2.0:
                    m[t] = around[0]
    return m


# ── Rendering ─────────────────────────────────────────────────────────────── #
def _render_bayer(img, tile_map, palettes, strength):
    """Ordered dithering; with strength 0, plain nearest colour."""
    pal = _pixel_palettes(img, tile_map)
    if strength:
        off = (_BAYER4 / 16 - 0.5) * strength
        off = np.tile(off, (img.h // 4 + 1, img.w // 4 + 1))[:img.h, :img.w].reshape(-1, 1)
        rgb = np.floor(np.clip(img.pixels + off, 0, 255) + 0.5).astype(np.int64)
        keys, inverse = np.unique(rgb @ np.array([65536, 256, 1]), return_inverse=True)
        lab = rgb_to_oklab(np.stack([keys >> 16, keys >> 8 & 255, keys & 255], axis=1))
        inverse = inverse.reshape(-1)
    else:
        lab, inverse = img.lab, img.inverse
    table = np.stack([_nearest(p, lab)[0] for p in palettes])
    return pal * 16 + table[pal, inverse]


def _pixel_palettes(img, tile_map):
    tiles = np.array(tile_map, dtype=np.int64).reshape(img.ty, img.tx)
    return tiles.repeat(TILE, axis=0).repeat(TILE, axis=1).reshape(-1)


def _render_diffusion(img, tile_map, palettes, strength, kernel):
    """Error diffusion that never crosses into a tile with another palette."""
    div, points = KERNELS.get(kernel, KERNELS['fs'])
    s = max(0, min(1, strength))
    w, h = img.w, img.h
    n = w * h
    pal_of = _pixel_palettes(img, tile_map)
    if img.opaque is not None:
        pal_of = np.where(img.opaque, pal_of, -1)   # no error enters or leaves transparent pixels
    pal_of = pal_of.tolist()
    src = img.pixels.reshape(-1).tolist()
    # Errors are kept in single precision, as in the original.
    er, eg, eb = (array('f', bytes(4 * n)) for _ in range(3))
    points = [(dx, dy, dy * w + dx, weight / div) for dx, dy, weight in points]
    labs = [list(zip(*_palette_lab(p).tolist())) for p in palettes]
    caches = [{} for _ in palettes]
    out = np.zeros(n, dtype=np.int64)
    i = 0
    for y in range(h):
        for x in range(w):
            pi = pal_of[i]
            if pi < 0:
                i += 1
                continue
            r, g, b = src[3 * i] + er[i], src[3 * i + 1] + eg[i], src[3 * i + 2] + eb[i]
            r = 0 if r < 0 else 255 if r > 255 else r
            g = 0 if g < 0 else 255 if g > 255 else g
            b = 0 if b < 0 else 255 if b > 255 else b
            key = (int(r + 0.5) if r == r else 0, int(g + 0.5) if g == g else 0, int(b + 0.5) if b == b else 0)
            ci = caches[pi].get(key)
            if ci is None:
                l0, a0, b0 = _oklab1(*key)
                best = math.inf
                for c, (l1, a1, b1) in enumerate(labs[pi], 1):
                    d = (l1 - l0) * (l1 - l0) + (a1 - a0) * (a1 - a0) + (b1 - b0) * (b1 - b0)
                    if d < best:
                        best, ci = d, c
                caches[pi][key] = ci
            out[i] = pi * 16 + ci
            cr, cg, cb = palettes[pi][ci]
            dr, dg, db = (r - cr) * s, (g - cg) * s, (b - cb) * s
            for dx, dy, step, f in points:
                if 0 <= x + dx < w and y + dy < h:
                    j = i + step
                    if pal_of[j] == pi:
                        er[j] += dr * f
                        eg[j] += dg * f
                        eb[j] += db * f
            i += 1
    return out


def _debug_colors():
    s, l = 0.7, 0.55
    c = (1 - abs(2 * l - 1)) * s
    m = l - c / 2
    out = []
    for h in (0, 120, 240, 60, 180, 300, 30, 150):
        x = c * (1 - abs(math.fmod(h / 60, 2) - 1))
        rgb = ((c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x))[h // 60]
        out.append([jm.js_round((v + m) * 255) for v in rgb])
    return out


# ── Public API ────────────────────────────────────────────────────────────── #
@dataclass
class Result:
    width: int
    height: int
    indices: np.ndarray             # (h, w) uint8: palette * 16 + colour
    rgb: np.ndarray                 # (h, w, 3) uint8 preview
    debug: np.ndarray               # (h, w, 3) uint8, one hue per palette
    tile_map: np.ndarray            # (h / 8, w / 8) palette of each tile
    palettes: list                  # palettes[p][c] = [r, g, b]
    usage: list                     # tiles per palette
    color_used: list                # color_used[p][c] = 0 or 1
    num_generate: int
    num_partial: int
    num_fixed: int
    opaque: np.ndarray = None       # (h, w) bool, or None when every pixel is opaque

    def label(self, p):
        if p < self.num_generate:
            return f'GEN{p}'
        p -= self.num_generate
        return f'PART{p}' if p < self.num_partial else f'FIX{p - self.num_partial}'

    def percent(self, p):
        total = sum(self.usage)
        return jm.js_round(100 * self.usage[p] / total) if total else 0

    def indexed_png(self):
        """The SGDK-ready indexed PNG."""
        flat = np.nan_to_num(np.array(self.palettes, dtype=np.float64).reshape(-1, 3)).astype(np.uint8)
        return encode_png(self.indices, flat)

    def preview_png(self):
        """RGB preview, with transparent pixels if there are any."""
        return encode_png(self.rgb, alpha=self.opaque)

    def report(self):
        lines = []
        for p, pal in enumerate(self.palettes):
            used = self.color_used[p]
            lines.append(f'{self.label(p)} — {sum(used[1:])}/15 colors used  ({self.percent(p)}% of tiles)')
            for c in range(1, 16):
                r, g, b = ('undefined' if v != v else f'{v:3d}' for v in pal[c])
                lines.append(f"  [{c:2d}] {'✓' if used[c] else '·'}  RGB({r}, {g}, {b})")
            lines.append('')
        return '\n'.join(lines)


def process_image(rgb, *args, original_lab=False, **options):
    token = _ORIGINAL_LAB.set(bool(original_lab))
    try:
        return _process_image(rgb, *args, **options)
    finally:
        _ORIGINAL_LAB.reset(token)


def _process_image(rgb, fixed_palettes=(), partial_palettes=(), num_generate=1, dither_mode='none',
                   dither_strength=20, residual_thr=60.0, max_iter=6, smooth=True, fixed_bias=0.8, seed=1,
                   quant_method='wuquant', quant_distance='euclidean', on_progress=None,
                   snap=False, opaque=None):
    """Convert an (h, w, 3) uint8 image.  Width and height must be multiples of 8.

    fixed_palettes    lists of 15 [r, g, b] colours, used as they are
    partial_palettes  lists of 1-14 reserved colours; the rest is generated
    num_generate      how many palettes to create from scratch
    residual_thr      distance beyond which a pixel is not covered by a fixed colour
    fixed_bias        a fixed palette must cost less than this fraction of the best free one

    Not in the original:
    snap              generate only colours that the Mega Drive can show
    opaque            (h, w) bool array; other pixels become colour 0 of their tile's
                      palette and do not influence the conversion
    original_lab      use the original's OKLab matrix, two wrong coefficients included,
                      to get exactly its output
    """
    progress = on_progress or (lambda pct, text: None)
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('expected an (h, w, 3) RGB image')
    h, w = rgb.shape[:2]
    if w % TILE or h % TILE or not w or not h:
        raise ValueError(f'image is {w}x{h}: width and height must be multiples of 8')

    if opaque is not None:
        opaque = np.asarray(opaque, dtype=bool)
        if opaque.shape != (h, w):
            raise ValueError('`opaque` must have the size of the image')

    fixed = [[[0, 0, 0]] + [list(c) for c in p] for p in fixed_palettes]
    reserved = [p for p in partial_palettes if len(p)]
    num_generate = min(max(0, num_generate or 0), max(0, 4 - len(fixed) - len(reserved)))
    if not num_generate and not fixed and not reserved:
        num_generate = 1
    n_free = num_generate + len(reserved)
    total = n_free + len(fixed)
    thr2 = residual_thr * residual_thr
    fixed_colors = [c for p in fixed for c in p[1:]]
    quant = _Quant(_Prng(seed), thr2, quant_method, quant_distance, snap)

    progress(5, 'Analyzing coverage...')
    img = _Image(rgb, opaque)
    n_tiles = img.tx * img.ty
    residual = img.samples[~_covered(img.samples, fixed_colors, thr2)]
    initial = residual if len(residual) >= N_COLORS else img.samples

    generated = []
    if num_generate:
        progress(15, f'Building {num_generate} palette(s) ({len(residual)} residual px)...')
        by_light = initial[np.argsort(rgb_to_oklab(initial)[0], kind='stable')]
        size = -(-len(by_light) // num_generate)
        for g in range(num_generate):
            group = by_light[g * size:(g + 1) * size]
            generated.append(quant.generated(group if len(group) >= N_COLORS else initial, fixed_colors))
    partial = [quant.partial(p, initial) for p in reserved]

    def rebuild():
        nonlocal generated, partial, palettes, cost
        px = [img.pixels_of(tile_map, p) for p in range(n_free)]
        generated = [quant.generated(px[g], fixed_colors) if len(px[g]) else old
                     for g, old in enumerate(generated)]
        partial = [quant.partial(reserved[g], px[num_generate + g]) if len(px[num_generate + g]) else old
                   for g, old in enumerate(partial)]
        palettes = generated + partial + fixed
        cost = img.tile_costs(palettes)

    palettes = generated + partial + fixed
    cost = img.tile_costs(palettes)
    tile_map = None
    if n_free:
        for i in range(1, max_iter + 1):
            progress(15 + i / max_iter * 55, f'Iteration {i}/{max_iter}...')
            tile_map = _assign(cost, n_tiles, n_free, fixed_bias)
            rebuild()
    if tile_map is None:
        progress(70, 'Assigning tiles...')
        tile_map = _assign(cost, n_tiles, n_free, fixed_bias)

    if smooth:
        progress(73, 'Enforcing row palette bands...')
        tile_map = _row_majority(tile_map, cost, img.tx, img.ty, img.used_tiles)
        progress(77, 'Smoothing tile islands...')
        tile_map = _smooth(tile_map, cost, img.tx, img.ty, img.used_tiles)
        rebuild()

    progress(78, 'Correcting tiles…')
    corrected = False
    for t in range(n_tiles):
        best = min(range(total), key=lambda p: cost[p][t])
        if cost[best][t] < cost[tile_map[t]][t]:
            tile_map[t] = best
            corrected = True
    if corrected:
        rebuild()

    # Empty tiles all become index 0 of the first palette, so they are one tile in the ROM.
    tile_map = [p if seen else 0 for p, seen in zip(tile_map, img.used_tiles)]

    if dither_mode in ('none', 'bayer'):
        progress(80, 'Rendering (Bayer)...' if dither_mode == 'bayer' else 'Rendering...')
        indices = _render_bayer(img, tile_map, palettes, (dither_strength or 0) if dither_mode == 'bayer' else 0)
    else:
        progress(80, f'Rendering ({_KERNEL_LABELS.get(dither_mode, dither_mode)})...')
        indices = _render_diffusion(img, tile_map, palettes, (dither_strength or 75) / 100, dither_mode)

    if img.opaque is not None:
        indices = np.where(img.opaque, indices, _pixel_palettes(img, tile_map) * 16)

    progress(90, 'Encoding PNG...')
    flat = np.nan_to_num(np.array(palettes, dtype=np.float64).reshape(-1, 3)).astype(np.uint8)
    used = np.zeros(total * 16, dtype=int)
    used[np.unique(indices)] = 1
    hues = _debug_colors()
    debug = np.array([hues[p % 8] for p in range(total)], dtype=np.uint8)[_pixel_palettes(img, tile_map)]
    return Result(
        width=w, height=h,
        indices=indices.reshape(h, w).astype(np.uint8),
        rgb=flat[indices].reshape(h, w, 3),
        debug=debug.reshape(h, w, 3),
        tile_map=np.array(tile_map, dtype=np.uint8).reshape(img.ty, img.tx),
        palettes=palettes,
        usage=[sum(1 for q, seen in zip(tile_map, img.used_tiles) if seen and q == p) for p in range(total)],
        color_used=used.reshape(total, 16).tolist(),
        num_generate=num_generate, num_partial=len(reserved), num_fixed=len(fixed),
        opaque=img.opaque.reshape(h, w) if img.opaque is not None else None,
    )


process_image.__doc__ = _process_image.__doc__
