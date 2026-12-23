"""JPEG decoder giving the same pixels as jpeg-js 0.4, used by the original CLI.

JPEG decoders legitimately disagree by a level or two (IDCT rounding, chroma
upsampling), so Pillow cannot be used when the output has to match.  Baseline
and progressive files are supported, as in jpeg-js.

Ported from jpeg-js (BSD-3-Clause) / notmasteryet's jpgjs (Apache-2.0),
Copyright 2011 notmasteryet.
"""
import numpy as np

_ZIGZAG = (0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,
           7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
           39, 46, 53, 60, 61, 54, 47, 55, 62, 63)


class _Component:
    pred = 0
    dc = ac = None

    def __init__(self, h, v, qid):
        self.h, self.v, self.qid = h, v, qid


class _Bits:
    def __init__(self, data, pos):
        self.data, self.pos, self.buf, self.count = data, pos, 0, 0

    def bit(self):
        if self.count:
            self.count -= 1
            return self.buf >> self.count & 1
        data, pos = self.data, self.pos
        self.buf = data[pos] if pos < len(data) else 0
        self.pos += 1
        if self.buf == 0xFF:
            nxt = data[pos + 1] if pos + 1 < len(data) else 0
            self.pos += 1
            if nxt:
                raise ValueError(f'unexpected marker: {0xFF00 | nxt:x}')
        self.count = 7
        return self.buf >> 7

    def receive(self, n):
        v = 0
        for _ in range(n):
            v = v << 1 | self.bit()
        return v

    def extend(self, n):
        v = self.receive(n)
        return v if v >= 1 << (n - 1) else v - (1 << n) + 1

    def symbol(self, table):
        code, length = 0, 0
        while length < 16:
            code = code << 1 | self.bit()
            length += 1
            value = table.get((length, code))
            if value is not None:
                return value
        raise ValueError('invalid huffman sequence')


def _huffman(lengths, values):
    table, code, k = {}, 0, 0
    for i, n in enumerate(lengths):
        for _ in range(n):
            table[i + 1, code] = values[k]
            code += 1
            k += 1
        code <<= 1
    return table


def _scan(data, pos, frame, comps, interval, ss, se, ah, al):
    bits = _Bits(data, pos)
    eobrun = 0
    state, next_value = 0, 0            # refinement state survives across blocks

    def baseline(c, zz):
        t = bits.symbol(c.dc)
        if t:
            c.pred += bits.extend(t)
        zz[0] = c.pred
        k = 1
        while k < 64:
            rs = bits.symbol(c.ac)
            s, r = rs & 15, rs >> 4
            if s == 0:
                if r < 15:
                    break
                k += 16
                continue
            k += r
            v = bits.extend(s)
            if k < 64:
                zz[_ZIGZAG[k]] = v
            k += 1

    def dc_first(c, zz):
        t = bits.symbol(c.dc)
        if t:
            c.pred += bits.extend(t) << al
        zz[0] = c.pred

    def dc_refine(c, zz):
        zz[0] |= bits.bit() << al

    def ac_first(c, zz):
        nonlocal eobrun
        if eobrun > 0:
            eobrun -= 1
            return
        k = ss
        while k <= se:
            rs = bits.symbol(c.ac)
            s, r = rs & 15, rs >> 4
            if s == 0:
                if r < 15:
                    eobrun = bits.receive(r) + (1 << r) - 1
                    break
                k += 16
                continue
            k += r
            v = bits.extend(s) * (1 << al)
            if k < 64:
                zz[_ZIGZAG[k]] = v
            k += 1

    def ac_refine(c, zz):
        nonlocal eobrun, state, next_value
        k, r = ss, 0
        while k <= se:
            z = _ZIGZAG[k]
            if state == 0:
                rs = bits.symbol(c.ac)
                s, r = rs & 15, rs >> 4
                if s == 0:
                    if r < 15:
                        eobrun = bits.receive(r) + (1 << r)
                        state = 4
                    else:
                        r, state = 16, 1
                else:
                    if s != 1:
                        raise ValueError('invalid ACn encoding')
                    next_value = bits.extend(s)
                    state = 2 if r else 3
                continue
            if zz[z]:
                zz[z] += (bits.bit() << al) * (-1 if zz[z] < 0 else 1)
            elif state in (1, 2):
                r -= 1
                if r == 0:
                    state = 3 if state == 2 else 0
            elif state == 3:
                zz[z] = next_value << al
                state = 0
            k += 1
        if state == 4:
            eobrun -= 1
            if eobrun == 0:
                state = 0

    if not frame['progressive']:
        decode = baseline
    elif ss == 0:
        decode = dc_refine if ah else dc_first
    else:
        decode = ac_refine if ah else ac_first

    per_line = frame['mcus_x']
    single = len(comps) == 1
    expected = comps[0].bx * comps[0].by if single else per_line * frame['mcus_y']
    interval = interval or expected
    mcu = 0
    while mcu < expected:
        for c in comps:
            c.pred = 0
        eobrun = 0
        if single:
            c = comps[0]
            for _ in range(interval):
                row, col = divmod(mcu, c.bx)
                if row < len(c.blocks):
                    decode(c, c.blocks[row][col])
                mcu += 1
        else:
            for _ in range(interval):
                my, mx = divmod(mcu, per_line)
                for c in comps:
                    for j in range(c.v):
                        for k in range(c.h):
                            if my * c.v + j < len(c.blocks):
                                decode(c, c.blocks[my * c.v + j][mx * c.h + k])
                mcu += 1
                if mcu == expected:
                    break
        pos = bits.pos
        if mcu == expected:             # skip padding up to the next marker
            while True:
                if data[pos] == 0xFF and data[pos + 1] != 0:
                    break
                pos += 1
                if pos >= len(data) - 2:
                    break
        bits.pos, bits.count = pos, 0
        marker = data[pos] << 8 | data[pos + 1]
        if marker < 0xFF00:
            raise ValueError('marker was not found')
        if not 0xFFD0 <= marker <= 0xFFD7:
            break
        bits.pos += 2
    return bits.pos


def _sh(v, n):
    """`(v) >> n` with JavaScript's wrap to 32 bits."""
    return (v.astype(np.int32) >> n).astype(np.int64)


def _idct(p, rows):
    """One 1-D pass of jpeg-js' integer IDCT over the last axis of (n, 8, 8)."""
    if rows:
        bias, shift, flat_bias, flat_shift = 128, 8, 512, 10
    else:
        bias, shift, flat_bias, flat_shift = 2048, 12, 8192, 14
    a = [p[..., i] for i in range(8)]
    flat = (p[..., 1:] == 0).all(axis=-1)
    v0 = _sh(5793 * a[0] + bias, shift)
    v1 = _sh(5793 * a[4] + bias, shift)
    v2, v3 = a[2], a[6]
    v4 = _sh(2896 * (a[1] - a[7]) + bias, shift)
    v7 = _sh(2896 * (a[1] + a[7]) + bias, shift)
    v5, v6 = (a[3] << 4, a[5] << 4) if rows else (a[3], a[5])

    v0, v1 = _sh(v0 + v1 + 1, 1), _sh(v0 - v1 + 1, 1)
    v2, v3 = _sh(v2 * 1567 - v3 * 3784 + bias, shift), _sh(v2 * 3784 + v3 * 1567 + bias, shift)
    v4, v6 = _sh(v4 + v6 + 1, 1), _sh(v4 - v6 + 1, 1)
    v5, v7 = _sh(v7 - v5 + 1, 1), _sh(v7 + v5 + 1, 1)

    v0, v3 = _sh(v0 + v3 + 1, 1), _sh(v0 - v3 + 1, 1)
    v1, v2 = _sh(v1 + v2 + 1, 1), _sh(v1 - v2 + 1, 1)
    v4, v7 = _sh(v4 * 3406 - v7 * 2276 + 2048, 12), _sh(v4 * 2276 + v7 * 3406 + 2048, 12)
    v5, v6 = _sh(v5 * 4017 - v6 * 799 + 2048, 12), _sh(v5 * 799 + v6 * 4017 + 2048, 12)

    out = np.stack([v0 + v7, v1 + v6, v2 + v5, v3 + v4, v3 - v4, v2 - v5, v1 - v6, v0 - v7], axis=-1)
    return np.where(flat[..., None], _sh(5793 * a[0] + flat_bias, flat_shift)[..., None], out)


def _plane(c, table):
    blocks = np.array([row[:c.bx] for row in c.blocks[:c.by]], dtype=np.int64)
    p = (blocks * table).reshape(-1, 8, 8)
    p = _idct(p, True)
    p = _idct(p.swapaxes(1, 2), False).swapaxes(1, 2)
    p = np.clip(128 + _sh(p + 8, 4), 0, 255)
    return p.reshape(c.by, c.bx, 8, 8).swapaxes(1, 2).reshape(c.by * 8, c.bx * 8)


def _clamp(v):
    return np.clip(v, 0.0, 255.0)


def decode(data):
    """Decode JPEG bytes to an (h, w, 3) uint8 array."""
    pos = 2
    tables, dc, ac = {}, {}, {}
    frame, adobe, interval = None, None, 0
    if data[:2] != b'\xff\xd8':
        raise ValueError('SOI not found')

    def u16():
        nonlocal pos
        pos += 2
        if pos > len(data):
            raise ValueError('truncated JPEG')
        return data[pos - 2] << 8 | data[pos - 1]

    marker = u16()
    while marker != 0xFFD9:
        if marker == 0xFF00:
            pass
        elif 0xFFE0 <= marker <= 0xFFEF or marker == 0xFFFE:
            n = u16() - 2
            if marker == 0xFFEE and data[pos:pos + 6] == b'Adobe\0':
                adobe = data[pos + 11]
            pos += n
        elif marker == 0xFFDB:
            end = u16() + pos - 2
            while pos < end:
                spec = data[pos]
                pos += 1
                t = [0] * 64
                for z in _ZIGZAG:
                    if spec >> 4:
                        t[z] = u16()
                    else:
                        t[z] = data[pos]
                        pos += 1
                tables[spec & 15] = np.array(t, dtype=np.int64)
        elif marker in (0xFFC0, 0xFFC1, 0xFFC2):
            if frame:
                raise ValueError('only single frame JPEGs supported')
            u16()
            pos += 1
            h, w = u16(), u16()
            order = {}
            count = data[pos]
            pos += 1
            for _ in range(count):
                order[data[pos]] = _Component(data[pos + 1] >> 4, data[pos + 1] & 15, data[pos + 2])
                pos += 3
            max_h, max_v = max(c.h for c in order.values()), max(c.v for c in order.values())
            bw, bh = -(-w // 8), -(-h // 8)
            mx, my = -(-w // (8 * max_h)), -(-h // (8 * max_v))
            for c in order.values():
                c.bx, c.by = -(-bw * c.h // max_h), -(-bh * c.v // max_v)
                c.blocks = [[[0] * 64 for _ in range(mx * c.h)] for _ in range(my * c.v)]
            frame = dict(w=w, h=h, comps=order, mcus_x=mx, mcus_y=my, max_h=max_h, max_v=max_v,
                         progressive=marker == 0xFFC2)
        elif marker == 0xFFC4:
            end = u16() + pos - 2
            while pos < end:
                spec, lengths = data[pos], data[pos + 1:pos + 17]
                pos += 17
                (ac if spec >> 4 else dc)[spec & 15] = _huffman(lengths, data[pos:pos + sum(lengths)])
                pos += sum(lengths)
        elif marker == 0xFFDD:
            u16()
            interval = u16()
        elif marker == 0xFFDC:
            u16()
            u16()
        elif marker == 0xFFDA:
            u16()
            comps = []
            count = data[pos]
            pos += 1
            for _ in range(count):
                c = frame['comps'][data[pos]]
                c.dc, c.ac = dc.get(data[pos + 1] >> 4), ac.get(data[pos + 1] & 15)
                comps.append(c)
                pos += 2
            ss, se, approx = data[pos:pos + 3]
            pos = _scan(data, pos + 3, frame, comps, interval, ss, se, approx >> 4, approx & 15)
        elif marker == 0xFFFF:
            if data[pos] != 0xFF:
                pos -= 1
        elif data[pos - 3] == 0xFF and 0xC0 <= data[pos - 2] <= 0xFE:
            pos -= 3
        else:
            raise ValueError(f'unknown JPEG marker {marker:x}')
        marker = u16()

    if not frame:
        raise ValueError('no image in JPEG')
    w, h = frame['w'], frame['h']
    planes = []
    for c in frame['comps'].values():
        ys = (np.arange(h) * (c.v / frame['max_v'])).astype(np.int64)
        xs = (np.arange(w) * (c.h / frame['max_h'])).astype(np.int64)
        planes.append(_plane(c, tables[c.qid])[ys[:, None], xs].astype(np.float64))

    if len(planes) == 1:
        return np.repeat(planes[0][:, :, None], 3, axis=2).astype(np.uint8)
    if len(planes) == 3:                # always treated as YCbCr, like jpeg-js
        y, cb, cr = planes
        return np.stack([_clamp(y + 1.402 * (cr - 128)),
                         _clamp(y - 0.3441363 * (cb - 128) - 0.71413636 * (cr - 128)),
                         _clamp(y + 1.772 * (cb - 128))], axis=2).astype(np.uint8)
    if len(planes) == 4 and adobe is not None:
        k = planes[3]
        if adobe:
            y, cb, cr = planes[:3]
            inks = [255 - _clamp(y + 1.402 * (cr - 128)),
                    255 - _clamp(y - 0.3441363 * (cb - 128) - 0.71413636 * (cr - 128)),
                    255 - _clamp(y + 1.772 * (cb - 128))]
        else:
            inks = planes[:3]
        k = np.trunc(255 - k)
        return np.stack([255 - _clamp(np.trunc(255 - i) * (1 - k / 255) + k) for i in inks], axis=2).astype(np.uint8)
    raise ValueError('Unsupported color mode')
