"""Reading and writing images.

PNG is decoded here, with the rounding and transparency rules of pngjs, and
written here too, so NumPy is the only requirement for PNG work.  JPEG has its
own module.  Everything else (BMP, GIF, TIFF, WebP...) goes through Pillow, if
it is installed.
"""
import struct
import zlib

import numpy as np

from . import jpeg

_SIG = b'\x89PNG\r\n\x1a\n'


# ── PNG ───────────────────────────────────────────────────────────────────── #
def _unfilter(raw, pos, rows, stride, bpp):
    out = np.zeros((rows, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    for y in range(rows):
        kind = raw[pos]
        line = np.frombuffer(raw, np.uint8, stride, pos + 1)
        pos += stride + 1
        if kind == 1:
            pad = -stride % bpp
            line = np.concatenate([line, np.zeros(pad, np.uint8)]).reshape(-1, bpp)
            line = line.cumsum(axis=0, dtype=np.uint8).reshape(-1)[:stride]
        elif kind == 2:
            line = line + prev
        elif kind in (3, 4):
            cur, up = [0] * bpp + line.tolist(), [0] * bpp + prev.tolist()
            for i in range(bpp, stride + bpp):
                a, b = cur[i - bpp], up[i]
                if kind == 3:
                    pred = a + b >> 1
                else:
                    c = up[i - bpp]
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    pred = a if pa <= pb and pa <= pc else b if pb <= pc else c
                cur[i] = cur[i] + pred & 255
            line = np.array(cur[bpp:], dtype=np.uint8)
        elif kind != 0:
            raise ValueError(f'Unrecognised filter type - {kind}')
        out[y] = prev = line
    return out, pos


def _samples(rows, width, channels, depth):
    if depth == 16:
        return rows.reshape(len(rows), width, channels, 2).astype(np.int64) @ np.array([256, 1])
    if depth < 8:
        bits = np.unpackbits(rows, axis=1).reshape(len(rows), -1, depth)
        rows = bits @ (1 << np.arange(depth)[::-1])
    return rows[:, :width * channels].reshape(len(rows), width, channels).astype(np.int64)


def read_png(data):
    """Decode to an (h, w, 4) uint8 array."""
    if data[:8] != _SIG:
        raise ValueError('not a PNG file')
    pos, idat, plte, trns, head = 8, [], None, None, None
    while pos + 8 <= len(data):
        size, kind = struct.unpack('>I4s', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + size]
        pos += size + 12
        if kind == b'IHDR':
            head = struct.unpack('>IIBBBBB', body)
        elif kind == b'PLTE':
            plte = np.frombuffer(body, np.uint8).reshape(-1, 3)
        elif kind == b'tRNS':
            trns = body
        elif kind == b'IDAT':
            idat.append(body)
        elif kind == b'IEND':
            break
    if head is None:
        raise ValueError('PNG header not found')
    w, h, depth, color, _, _, interlaced = head
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    raw = zlib.decompress(b''.join(idat))
    bpp = max(1, channels * depth // 8)
    img = np.zeros((h, w, channels), dtype=np.int64)
    passes = [(0, 0, 1, 1)]
    if interlaced:
        passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    p = 0
    for x0, y0, dx, dy in passes:
        pw, ph = -(-(w - x0) // dx), -(-(h - y0) // dy)
        if pw > 0 and ph > 0:
            rows, p = _unfilter(raw, p, ph, -(-pw * channels * depth // 8), bpp)
            img[y0::dy, x0::dx] = _samples(rows, pw, channels, depth)

    if color == 3:
        if plte is None or img.max(initial=0) >= len(plte):
            raise ValueError('PNG colour index not in palette')
        table = np.full((len(plte), 4), 255, np.uint8)
        table[:, :3] = plte
        known = np.frombuffer(trns or b'', np.uint8)[:len(plte)]
        table[:len(known), 3] = known
        return table[img[:, :, 0]]
    clear = None
    if trns and color in (0, 2):
        key = struct.unpack(f'>{channels}H', trns[:2 * channels])
        clear = (img == key).all(axis=2)
    if depth != 8:
        img = np.floor(img * 255 / (2 ** depth - 1) + 0.5).astype(np.int64)
    out = np.full((h, w, 4), 255, np.uint8)
    out[:, :, :3] = img[:, :, :3] if channels >= 3 else img[:, :, :1]
    if channels in (2, 4):
        out[:, :, 3] = img[:, :, -1]
    if clear is not None:
        out[clear] = 0                  # pngjs blanks colour-keyed pixels
    return out


def _chunk(kind, body):
    return struct.pack('>I', len(body)) + kind + body + struct.pack('>I', zlib.crc32(kind + body))


def encode_png(pixels, palette=None, alpha=None):
    """PNG bytes for an (h, w) index array with `palette`, or an (h, w, 3) RGB array.

    `alpha` is an optional (h, w) bool array, False where the RGB image is transparent.
    """
    h, w = pixels.shape[:2]
    pixels = np.asarray(pixels, dtype=np.uint8)
    if palette is None:                 # RGBA, like the previews of the original
        a = np.full((h, w), 255, np.uint8) if alpha is None else alpha * np.uint8(255)
        pixels = np.dstack([pixels, a])
    raw = np.zeros((h, pixels.size // h + 1 if h else 1), dtype=np.uint8)
    raw[:, 1:] = pixels.reshape(h, -1)
    out = _SIG + _chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6 if palette is None else 3, 0, 0, 0))
    if palette is not None:
        plte = np.zeros((256, 3), dtype=np.uint8)
        plte[:len(palette)] = palette[:256]
        out += _chunk(b'PLTE', plte.tobytes())
    return out + _chunk(b'IDAT', zlib.compress(raw.tobytes())) + _chunk(b'IEND', b'')


# ── Any format ────────────────────────────────────────────────────────────── #
def _orient(img, o):
    """Apply an EXIF orientation (1-8)."""
    if o in (5, 6, 7, 8):
        img = img.swapaxes(0, 1)
    if o in (2, 3, 6, 7):
        img = img[:, ::-1]
    if o in (3, 4, 7, 8):
        img = img[::-1]
    return img


def _jpeg_orientation(data):
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF and data[pos + 1] not in (0xDA, 0xD9):
        size = int.from_bytes(data[pos + 2:pos + 4], 'big')
        if data[pos + 1] == 0xE1 and data[pos + 4:pos + 10] == b'Exif\0\0':
            t = data[pos + 10:pos + 2 + size]
            try:
                e = '<' if t[:2] == b'II' else '>'
                ifd, = struct.unpack_from(e + 'I', t, 4)
                for i in range(struct.unpack_from(e + 'H', t, ifd)[0]):
                    tag, _, _, value = struct.unpack_from(e + 'HHIH', t, ifd + 2 + 12 * i)
                    if tag == 0x0112:
                        return value
            except struct.error:
                pass
            return 1
        pos += 2 + size
    return 1


def read_image(path, alpha=False):
    """Load an image file as an (h, w, 3) uint8 array, or (h, w, 4) with `alpha`."""
    rgba = _read_rgba(path)
    return rgba if alpha else rgba[:, :, :3].copy()


def _read_rgba(path):
    with open(path, 'rb') as f:
        data = f.read()
    if data[:8] == _SIG:
        return read_png(data)
    if data[:3] == b'\xff\xd8\xff':
        rgb = _orient(jpeg.decode(data), _jpeg_orientation(data))
        return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    try:
        from PIL import Image
    except ImportError:
        raise ValueError(f'{path}: formats other than PNG and JPEG need Pillow (pip install Pillow)') from None
    with Image.open(path) as im:
        rgba = np.array(im.convert('RGBA'))
        if im.format == 'GIF':          # transparent pixels are black in the original
            rgba[rgba[:, :, 3] == 0] = 0
        return rgba
