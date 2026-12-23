"""Bit-exact re-implementation of the JavaScript math used by the original tool.

V8 (Node.js / Chrome) ships its own fdlibm-derived ``Math.pow``, ``Math.cbrt``,
``Math.exp``, ``Math.sin``, ``Math.cos`` and ``Math.atan2``.  Their results
differ from the C library behind Python (and from NumPy) in the last bit for
several percent of the inputs, which is enough to flip a palette decision when
two colours are almost equally distant.  These versions return the same bits
on every platform.

The main functions work on float64 NumPy arrays; those ending in 1 do the same
on single Python floats.

The algorithms are those of fdlibm:
  Copyright (C) 1993-2004 by Sun Microsystems, Inc. All rights reserved.
  Permission to use, copy, modify, and distribute this software is freely
  granted, provided that this notice is preserved.
"""
import math
import struct

import numpy as np

_LOW0 = np.int64(-0x100000000)          # mask clearing the low 32 bits


def _arr(x):
    return np.atleast_1d(np.asarray(x, dtype=np.float64))


def _hi(x):
    """High 32 bits of each double, as a signed integer."""
    return x.view(np.int64) >> 32


def _from_hi(h):
    """Double with the given high word and a zero low word."""
    return (np.asarray(h, dtype=np.int64) << 32).view(np.float64)


def _cut(x):
    """x with its low word cleared."""
    return (x.view(np.int64) & _LOW0).view(np.float64)


def _with_hi(x, h):
    return ((h.astype(np.int64) << 32) | (x.view(np.int64) & 0xFFFFFFFF)).view(np.float64)


# ── scalar helpers with JavaScript semantics ─────────────────────────────── #
def js_round(v):
    """Math.round for a scalar: halves go towards +infinity."""
    f = math.floor(v)
    return f + 1 if v - f >= 0.5 else f


def js_round_array(v):
    f = np.floor(v)
    return np.where(v - f >= 0.5, f + 1.0, f)


# ── Math.cbrt ─────────────────────────────────────────────────────────────── #
def cbrt(x):
    """Math.cbrt for finite x >= 0 (zero or normal numbers)."""
    x = _arr(x)
    safe = np.where(x == 0, 1.0, x)
    t = _from_hi(_hi(safe) // 3 + 715094163)
    r = (t * t) * (t / safe)
    t = t * ((1.87595182427177009643 + r * (-1.88497979543377169875 + r * 1.621429720105354466140))
             + ((r * r) * r) * (-0.758397934778766047437 + r * 0.145996192886612446982))
    t = ((t.view(np.int64) + 0x80000000) & np.int64(-0x40000000)).view(np.float64)
    s = t * t
    r = safe / s
    w = t + t
    r = (r - t) / (w + r)
    return np.where(x == 0, 0.0, t + t * r)


# ── Math.pow ──────────────────────────────────────────────────────────────── #
def pow_(x, y):
    """x ** y for finite x >= 0 (zero or normal) and a scalar constant y > 0."""
    x = _arr(x)
    special = (x == 0) | (x == 1)
    ax = np.where(special, 2.0, x)
    ix = _hi(ax)
    n = (ix >> 20) - 0x3FF
    j = ix & 0xFFFFF
    ix = j | 0x3FF00000
    mid = (j > 0x3988E) & (j < 0xBB67A)
    top = j >= 0xBB67A
    k = mid.astype(np.int64)
    n = n + top
    ix = np.where(top, ix - 0x100000, ix)
    ax = _with_hi(ax, ix)
    bp = np.where(mid, 1.5, 1.0)
    dp_h = np.where(mid, 5.84962487220764160156e-01, 0.0)
    dp_l = np.where(mid, 1.35003920212974897128e-08, 0.0)

    u = ax - bp
    v = 1.0 / (ax + bp)
    ss = u * v
    s_h = _cut(ss)
    t_h = _from_hi(((ix >> 1) | 0x20000000) + 0x00080000 + (k << 18))
    t_l = ax - (t_h - bp)
    s_l = v * ((u - s_h * t_h) - s_h * t_l)
    s2 = ss * ss
    r = s2 * s2 * (5.99999999999994648725e-01 + s2 * (4.28571428578550184252e-01 + s2 * (
        3.33333329818377432918e-01 + s2 * (2.72728123808534006489e-01 + s2 * (
            2.30660745775561754067e-01 + s2 * 2.06975017800338417784e-01)))))
    r = r + s_l * (s_h + ss)
    s2 = s_h * s_h
    t_h = _cut(3.0 + s2 + r)
    t_l = r - ((t_h - 3.0) - s2)
    u = s_h * t_h
    v = s_l * t_h + t_l * ss
    p_h = _cut(u + v)
    p_l = v - (p_h - u)
    z_h = 9.61796700954437255859e-01 * p_h
    z_l = -7.02846165095275826516e-09 * p_h + p_l * 9.61796693925975554329e-01 + dp_l
    t = n.astype(np.float64)
    t1 = _cut(((z_h + z_l) + dp_h) + t)
    t2 = z_l - (((t1 - t) - dp_h) - z_h)

    y1 = float(_cut(_arr(y))[0])
    p_l = (y - y1) * t1 + y * t2
    p_h = y1 * t1
    z = p_l + p_h
    j = _hi(z)
    i = j & 0x7FFFFFFF
    k = (i >> 20) - 0x3FF
    big = i > 0x3FE00000
    kk = np.where(big, k, 0)
    m = j + (0x00100000 >> (kk + 1))
    k2 = np.where(big, ((m & 0x7FFFFFFF) >> 20) - 0x3FF, 0)
    t = np.where(big, _from_hi(m & ~(0x000FFFFF >> k2)), 0.0)
    m = ((m & 0x000FFFFF) | 0x00100000) >> (20 - k2)
    m = np.where(j < 0, -m, m)
    n = np.where(big, m, 0)
    p_h = p_h - t
    t = _cut(p_l + p_h)
    u = t * 6.93147182464599609375e-01
    v = (p_l - (t - p_h)) * 6.93147180559945286227e-01 + t * -1.90465429995776804525e-09
    z = u + v
    w = v - (z - u)
    t = z * z
    t1 = z - t * (1.66666666666666019037e-01 + t * (-2.77777777770155933842e-03 + t * (
        6.61375632143793436117e-05 + t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08))))
    # fdlibm has  (z*t1)/(t1-2) - (w+z*w).  V8 misplaces a parenthesis when it
    # wraps the division, so the correction ends up in the divisor.  Do the same.
    r = (z * t1) / ((t1 - 2.0) - (w + z * w))
    z = 1.0 - (r - z)
    z = _with_hi(z, _hi(z) + (n << 20))
    return np.where(special, x, z)


# ── Math.exp ──────────────────────────────────────────────────────────────── #
def exp_neg(x):
    """Math.exp for -700 < x <= 0."""
    x = _arr(x)
    hx = _hi(x) & 0x7FFFFFFF
    reduced = hx > 0x3FD62E42
    near = reduced & (hx < 0x3FF0A2B2)
    k = np.where(reduced, np.where(near, -1, np.trunc(1.44269504088896338700 * x - 0.5)), 0).astype(np.int64)
    t = k.astype(np.float64)
    hi = np.where(reduced, x - t * 6.93147180369123816490e-01, x)
    lo = np.where(reduced, t * 1.90821492927058770002e-10, 0.0)
    r = np.where(reduced, hi - lo, x)
    t = r * r
    c = r - t * (1.66666666666666019037e-01 + t * (-2.77777777770155933842e-03 + t * (
        6.61375632143793436117e-05 + t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08))))
    y0 = 1.0 - ((r * c) / (c - 2.0) - r)
    y1 = (1.0 - ((lo - (r * c) / (2.0 - c)) - hi)) * _from_hi(0x3FF00000 + (k << 20))
    return np.where(~reduced & (hx < 0x3E300000), 1.0 + x, np.where(reduced, y1, y0))


# ── Math.sin / Math.cos ───────────────────────────────────────────────────── #
def _ksin(x, y, iy):
    z = x * x
    v = z * x
    r = 8.33333333332248946124e-03 + z * (-1.98412698298579493134e-04 + z * (
        2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))
    s1 = -1.66666666666666324348e-01
    out = np.where(iy, x - ((z * (0.5 * y - v * r) - y) - v * s1), x + v * (s1 + z * r))
    return np.where((_hi(x) & 0x7FFFFFFF) < 0x3E400000, x, out)


def _kcos(x, y):
    ix = _hi(x) & 0x7FFFFFFF
    z = x * x
    r = z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (
        2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (
            2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))))
    small = 1.0 - (0.5 * z - (z * r - x * y))
    qx = np.where(ix > 0x3FE90000, 0.28125, _from_hi(ix - 0x00200000))
    iz = 0.5 * z - qx
    a = 1.0 - qx
    large = a - (iz - (z * r - x * y))
    out = np.where(ix < 0x3FD33333, small, large)
    return np.where(ix < 0x3E400000, 1.0, out)


def _rem_pio2(x):
    """Quadrant and remainder (high, low) for |x| up to about 1e6."""
    ix = _hi(x) & 0x7FFFFFFF
    neg = x < 0
    ax = np.abs(x)
    none = ix <= 0x3FE921FB
    p1, p1t = 1.57079632673412561417e+00, 6.07710050650619224932e-11
    p2, p2t = 6.07710050630396597660e-11, 2.02226624879595063154e-21
    p3, p3t = 2.02226624871116645580e-21, 8.47842766036889956997e-32

    n = np.trunc(ax * 6.36619772367581382433e-01 + 0.5)
    n = np.where(ix < 0x4002D97C, 1.0, n)
    r = ax - n * p1
    w = n * p1t
    y0 = r - w
    e0 = ix >> 20
    again = (e0 - ((_hi(y0) >> 20) & 0x7FF)) > 16
    t = r
    w2 = n * p2
    r2 = t - w2
    ww2 = n * p2t - ((t - r2) - w2)
    y2 = r2 - ww2
    again2 = again & ((e0 - ((_hi(y2) >> 20) & 0x7FF)) > 49)
    w3 = n * p3
    r3 = r2 - w3
    ww3 = n * p3t - ((r2 - r3) - w3)
    y3 = r3 - ww3
    rr = np.where(again2, r3, np.where(again, r2, r))
    ww = np.where(again2, ww3, np.where(again, ww2, w))
    y0 = np.where(again2, y3, np.where(again, y2, y0))
    y1 = (rr - y0) - ww
    n = np.where(neg, -n, n)
    y0 = np.where(neg, -y0, y0)
    y1 = np.where(neg, -y1, y1)
    return (np.where(none, 0, n).astype(np.int64), np.where(none, x, y0), np.where(none, 0.0, y1), ~none)


def sin(x):
    n, a, b, red = _rem_pio2(_arr(x))
    s, c, q = _ksin(a, b, red), _kcos(a, b), n & 3
    return np.where(q == 0, s, np.where(q == 1, c, np.where(q == 2, -s, -c)))


def cos(x):
    n, a, b, red = _rem_pio2(_arr(x))
    s, c, q = _ksin(a, b, red), _kcos(a, b), n & 3
    return np.where(q == 0, c, np.where(q == 1, -s, np.where(q == 2, -c, s)))


# ── Math.atan2 ────────────────────────────────────────────────────────────── #
_AT = (3.33333333333329318027e-01, -1.99999999998764832476e-01, 1.42857142725034663711e-01,
       -1.11111104054623557880e-01, 9.09088713343650656196e-02, -7.69187620504482999495e-02,
       6.66107313738753120669e-02, -5.83357013379057348645e-02, 4.97687799461593236017e-02,
       -3.65315727442169155270e-02, 1.62858201153657823623e-02)
_ATHI = np.array([4.63647609000806093515e-01, 7.85398163397448278999e-01,
                  9.82793723247329054082e-01, 1.57079632679489655800e+00])
_ATLO = np.array([2.26987774529616870924e-17, 3.06161699786838301793e-17,
                  1.39033110312309984516e-17, 6.12323399573676603587e-17])


def _atan_pos(x):
    """atan for finite x >= 0."""
    ix = _hi(x)
    ident = np.select([ix < 0x3FDC0000, ix < 0x3FE60000, ix < 0x3FF30000, ix < 0x40038000], [-1, 0, 1, 2], 3)
    with np.errstate(divide='ignore'):
        inv = -1.0 / x
    z0 = np.select([ident == -1, ident == 0, ident == 1, ident == 2],
                   [x, (2.0 * x - 1.0) / (2.0 + x), (x - 1.0) / (x + 1.0), (x - 1.5) / (1.0 + 1.5 * x)], inv)
    z = z0 * z0
    w = z * z
    s1 = z * (_AT[0] + w * (_AT[2] + w * (_AT[4] + w * (_AT[6] + w * (_AT[8] + w * _AT[10])))))
    s2 = w * (_AT[1] + w * (_AT[3] + w * (_AT[5] + w * (_AT[7] + w * _AT[9]))))
    i = np.maximum(ident, 0)
    out = np.where(ident < 0, z0 - z0 * (s1 + s2), _ATHI[i] - ((z0 * (s1 + s2) - _ATLO[i]) - z0))
    out = np.where(ix < 0x3E200000, x, out)
    return np.where(ix >= 0x44100000, _ATHI[3] + _ATLO[3], out)


def atan2(y, x):
    """Math.atan2 for finite arguments."""
    y, x = np.broadcast_arrays(_arr(y), _arr(x))
    y, x = y.copy(), x.copy()
    pi, pi_lo = 3.1415926535897931160e+00, 1.2246467991473531772e-16
    ysign, xsign = np.signbit(y), np.signbit(x)
    zero_x, zero_y = x == 0, y == 0
    k = ((_hi(y) & 0x7FFFFFFF) - (_hi(x) & 0x7FFFFFFF)) >> 20
    z = _atan_pos(np.abs(y / np.where(zero_x, 1.0, x)))
    z = np.where(xsign & (k < -60), 0.0, z)
    z = np.where(k > 60, pi / 2 + 0.5 * pi_lo, z)
    mirrored = np.where(ysign, (z - pi_lo) - pi, pi - (z - pi_lo))
    # x == 1 takes the plain atan path in fdlibm, which gives the same value.
    out = np.where(xsign, mirrored, np.where(ysign, -z, z))
    out = np.where(zero_x & ~zero_y, np.where(ysign, -(pi / 2), pi / 2), out)
    return np.where(zero_y, np.where(xsign, np.where(ysign, -pi, pi), y), out)


# ── Scalar versions ───────────────────────────────────────────────────────── #
# Same algorithms and same bits as above.  NumPy has a fixed cost per call that
# makes the array versions slow when values must be computed one at a time.
_PD, _UD = struct.Struct('<d').pack, struct.Struct('<d').unpack
_PQ, _UQ = struct.Struct('<q').pack, struct.Struct('<q').unpack


def _bits1(x):
    return _UQ(_PD(x))[0]


def _dbl1(n):
    return _UD(_PQ(n))[0]


def _cut1(x):
    return _UD(_PQ(_UQ(_PD(x))[0] & -0x100000000))[0]


def cbrt1(x):
    if x == 0:
        return 0.0
    t = _dbl1((_bits1(x) >> 32) // 3 + 715094163 << 32)
    r = (t * t) * (t / x)
    t = t * ((1.87595182427177009643 + r * (-1.88497979543377169875 + r * 1.621429720105354466140))
             + ((r * r) * r) * (-0.758397934778766047437 + r * 0.145996192886612446982))
    t = _dbl1(_bits1(t) + 0x80000000 & -0x40000000)
    r = x / (t * t)
    return t + t * ((r - t) / (t + t + r))


def pow1(x, y):
    if x == 0 or x == 1:
        return x
    q = _bits1(x)
    ix = q >> 32
    n = (ix >> 20) - 0x3FF
    j = ix & 0xFFFFF
    ix = j | 0x3FF00000
    k, bp, dp_h, dp_l = 0, 1.0, 0.0, 0.0
    if 0x3988E < j < 0xBB67A:
        k, bp, dp_h, dp_l = 1, 1.5, 5.84962487220764160156e-01, 1.35003920212974897128e-08
    elif j >= 0xBB67A:
        n += 1
        ix -= 0x100000
    ax = _dbl1(ix << 32 | q & 0xFFFFFFFF)
    u = ax - bp
    v = 1.0 / (ax + bp)
    ss = u * v
    s_h = _cut1(ss)
    t_h = _dbl1((ix >> 1 | 0x20000000) + 0x00080000 + (k << 18) << 32)
    t_l = ax - (t_h - bp)
    s_l = v * ((u - s_h * t_h) - s_h * t_l)
    s2 = ss * ss
    r = s2 * s2 * (5.99999999999994648725e-01 + s2 * (4.28571428578550184252e-01 + s2 * (
        3.33333329818377432918e-01 + s2 * (2.72728123808534006489e-01 + s2 * (
            2.30660745775561754067e-01 + s2 * 2.06975017800338417784e-01)))))
    r += s_l * (s_h + ss)
    s2 = s_h * s_h
    t_h = _cut1(3.0 + s2 + r)
    t_l = r - ((t_h - 3.0) - s2)
    u = s_h * t_h
    v = s_l * t_h + t_l * ss
    p_h = _cut1(u + v)
    p_l = v - (p_h - u)
    z_h = 9.61796700954437255859e-01 * p_h
    z_l = -7.02846165095275826516e-09 * p_h + p_l * 9.61796693925975554329e-01 + dp_l
    t1 = _cut1(((z_h + z_l) + dp_h) + n)
    t2 = z_l - (((t1 - n) - dp_h) - z_h)
    y1 = _cut1(y)
    p_l = (y - y1) * t1 + y * t2
    p_h = y1 * t1
    j = _bits1(p_l + p_h) >> 32
    i = j & 0x7FFFFFFF
    n = 0
    if i > 0x3FE00000:
        n = j + (0x00100000 >> ((i >> 20) - 0x3FE))
        k = ((n & 0x7FFFFFFF) >> 20) - 0x3FF
        t = _dbl1((n & ~(0x000FFFFF >> k)) << 32)
        n = (n & 0x000FFFFF | 0x00100000) >> (20 - k)
        if j < 0:
            n = -n
        p_h -= t
    t = _cut1(p_l + p_h)
    u = t * 6.93147182464599609375e-01
    v = (p_l - (t - p_h)) * 6.93147180559945286227e-01 + t * -1.90465429995776804525e-09
    z = u + v
    w = v - (z - u)
    t = z * z
    t1 = z - t * (1.66666666666666019037e-01 + t * (-2.77777777770155933842e-03 + t * (
        6.61375632143793436117e-05 + t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08))))
    r = (z * t1) / ((t1 - 2.0) - (w + z * w))       # V8's parenthesis, see pow_
    return _dbl1(_bits1(1.0 - (r - z)) + (n << 52))


def exp_neg1(x):
    hx = _bits1(x) >> 32 & 0x7FFFFFFF
    if hx < 0x3E300000:
        return 1.0 + x
    k, hi, lo, r = 0, x, 0.0, x
    if hx > 0x3FD62E42:
        k = -1 if hx < 0x3FF0A2B2 else int(1.44269504088896338700 * x - 0.5)
        hi, lo = x - k * 6.93147180369123816490e-01, k * 1.90821492927058770002e-10
        r = hi - lo
    t = r * r
    c = r - t * (1.66666666666666019037e-01 + t * (-2.77777777770155933842e-03 + t * (
        6.61375632143793436117e-05 + t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08))))
    if k == 0:
        return 1.0 - ((r * c) / (c - 2.0) - r)
    return (1.0 - ((lo - (r * c) / (2.0 - c)) - hi)) * _dbl1(0x3FF00000 + (k << 20) << 32)


def _sincos1(x, quadrant):
    """sin(x + quadrant * pi/2) the way fdlibm computes sin (0) and cos (1)."""
    ix = _bits1(x) >> 32 & 0x7FFFFFFF
    a, y, reduced = x, 0.0, ix > 0x3FE921FB
    if reduced:
        ax = abs(x)
        n = 1 if ix < 0x4002D97C else int(ax * 6.36619772367581382433e-01 + 0.5)
        r = ax - n * 1.57079632673412561417e+00
        w = n * 6.07710050650619224932e-11
        a = r - w
        e0 = ix >> 20
        if e0 - (_bits1(a) >> 52 & 0x7FF) > 16:
            t = r
            w = n * 6.07710050630396597660e-11
            r = t - w
            w = n * 2.02226624879595063154e-21 - ((t - r) - w)
            a = r - w
            if e0 - (_bits1(a) >> 52 & 0x7FF) > 49:
                t = r
                w = n * 2.02226624871116645580e-21
                r = t - w
                w = n * 8.47842766036889956997e-32 - ((t - r) - w)
                a = r - w
        y = (r - a) - w
        if x < 0:
            a, y, n = -a, -y, -n
        quadrant += n
    ia = _bits1(a) >> 32 & 0x7FFFFFFF
    z = a * a
    if quadrant & 1:
        if ia < 0x3E400000:
            v = 1.0
        else:
            r = z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (
                2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07 + z * (
                    2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))))
            if ia < 0x3FD33333:
                v = 1.0 - (0.5 * z - (z * r - a * y))
            else:
                qx = 0.28125 if ia > 0x3FE90000 else _dbl1(ia - 0x00200000 << 32)
                iz = 0.5 * z - qx
                v = (1.0 - qx) - (iz - (z * r - a * y))
    elif ia < 0x3E400000:
        v = a
    else:
        c = z * a
        r = 8.33333333332248946124e-03 + z * (-1.98412698298579493134e-04 + z * (
            2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)))
        if reduced:
            v = a - ((z * (0.5 * y - c * r) - y) - c * -1.66666666666666324348e-01)
        else:
            v = a + c * (-1.66666666666666324348e-01 + z * r)
    return -v if quadrant & 2 else v


def sin1(x):
    return _sincos1(x, 0)


def cos1(x):
    return _sincos1(x, 1)


_ATHI1, _ATLO1 = _ATHI.tolist(), _ATLO.tolist()


def _atan_pos1(x):
    ix = _bits1(x) >> 32
    if ix >= 0x44100000:
        return _ATHI1[3] + _ATLO1[3]
    if ix < 0x3E200000:
        return x
    i = -1
    if ix >= 0x3FDC0000:
        if ix < 0x3FE60000:
            i, x = 0, (2.0 * x - 1.0) / (2.0 + x)
        elif ix < 0x3FF30000:
            i, x = 1, (x - 1.0) / (x + 1.0)
        elif ix < 0x40038000:
            i, x = 2, (x - 1.5) / (1.0 + 1.5 * x)
        else:
            i, x = 3, -1.0 / x
    z = x * x
    w = z * z
    s1 = z * (_AT[0] + w * (_AT[2] + w * (_AT[4] + w * (_AT[6] + w * (_AT[8] + w * _AT[10])))))
    s2 = w * (_AT[1] + w * (_AT[3] + w * (_AT[5] + w * (_AT[7] + w * _AT[9]))))
    return x - x * (s1 + s2) if i < 0 else _ATHI1[i] - ((x * (s1 + s2) - _ATLO1[i]) - x)


def atan2_1(y, x):
    pi, pi_lo = 3.1415926535897931160e+00, 1.2246467991473531772e-16
    left = math.copysign(1.0, x) < 0
    if y == 0:
        return math.copysign(pi, y) if left else y
    if x == 0:
        return math.copysign(pi / 2, y)
    k = (_bits1(y) >> 32 & 0x7FFFFFFF) - (_bits1(x) >> 32 & 0x7FFFFFFF) >> 20
    if k > 60:
        z = pi / 2 + 0.5 * pi_lo
    elif left and k < -60:
        z = 0.0
    else:
        z = _atan_pos1(abs(y / x))
    if left:
        return (z - pi_lo) - pi if y < 0 else pi - (z - pi_lo)
    return -z if y < 0 else z
