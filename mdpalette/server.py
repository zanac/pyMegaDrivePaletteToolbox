"""Local web interface.

Serves the page of the original web app; its worker.js is replaced by one that
sends the pixels here, so the conversion runs in Python.  Images are decoded and
resized by the browser, exactly as in the original.
"""
import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from .core import process_image

_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')
_FILES = {'/': ('index.html', 'text/html; charset=utf-8'), '/index.html': ('index.html', 'text/html; charset=utf-8'),
          '/worker.js': ('worker.js', 'text/javascript; charset=utf-8')}
_MAX_BODY = 256 * 1024 * 1024


def _rgba(rgb, opaque=None):
    alpha = np.full(rgb.shape[:2], 255, np.uint8) if opaque is None else opaque * np.uint8(255)
    return np.dstack([rgb, alpha]).tobytes()


def run_job(job, pixels, on_progress):
    """Run a request of worker.js and return the message for the page."""
    o = job['options']
    rgba = np.frombuffer(pixels, dtype=np.uint8).reshape(o['H'], o['W'], 4)
    opaque = rgba[:, :, 3] >= 128 if o.get('transparent') else None
    r = process_image(
        rgba[:, :, :3], fixed_palettes=job['fixedPaletteColors'],
        partial_palettes=[p['colors'] for p in job['partialPaletteConfigs']],
        num_generate=job['numGenerate'], dither_mode=o['ditherMode'], dither_strength=o['ditherStrength'],
        residual_thr=o['residualThr'], max_iter=o['maxIter'], smooth=o['doSmooth'], fixed_bias=o['fixedBias'],
        quant_method=o['quantMethod'], quant_distance=o['quantDistance'], on_progress=on_progress,
        snap=bool(o.get('snap')), opaque=opaque)
    binary = {'outRgb': _rgba(r.rgb, r.opaque), 'outIdx': r.indices.tobytes(), 'debugData': _rgba(r.debug),
              'indexedPng': r.indexed_png()}
    return {'type': 'done', 'W': r.width, 'H': r.height, 'palettes': r.palettes, 'usage': r.usage,
            'colorUsed': r.color_used, 'generatedPaletteColors': [p[1:] for p in r.palettes[:r.num_generate]],
            'numGenerate': r.num_generate, 'numPartial': r.num_partial, 'numFixed': r.num_fixed,
            'binary': {k: base64.b64encode(v).decode() for k, v in binary.items()}}


class _Handler(BaseHTTPRequestHandler):
    def _local(self):
        """Refuse requests that reached us through a foreign host name or page."""
        port = self.server.server_address[1]
        hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        origin = self.headers.get('Origin')
        if self.headers.get('Host') in hosts and (not origin or origin.removeprefix('http://') in hosts):
            return True
        self.send_error(403)
        return False

    def do_GET(self):
        if not self._local():
            return
        entry = _FILES.get(self.path.split('?')[0])
        if not entry:
            return self.send_error(404)
        with open(os.path.join(_WEB, entry[0]), 'rb') as f:
            body = f.read()
        self.send_response(200)
        self.send_header('Content-Type', entry[1])
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not self._local():
            return
        size = int(self.headers.get('Content-Length') or 0)
        if self.path != '/process':
            return self.send_error(404)
        if not 0 < size <= _MAX_BODY:
            return self.send_error(413)
        header, _, pixels = self.rfile.read(size).partition(b'\n')
        self.send_response(200)
        self.send_header('Content-Type', 'application/x-ndjson')
        self.end_headers()

        def send(message):
            self.wfile.write(json.dumps(message).encode() + b'\n')
            self.wfile.flush()

        try:
            send(run_job(json.loads(header), pixels,
                         lambda pct, text: send({'type': 'progress', 'pct': pct, 'text': text})))
        except ConnectionError:
            pass                        # the page started another conversion
        except Exception as err:        # shown in the page's console
            send({'type': 'error', 'message': str(err) or type(err).__name__})

    def log_message(self, *args):
        pass


def serve(port=8000):
    server = ThreadingHTTPServer(('127.0.0.1', port), _Handler)
    server.daemon_threads = True
    print(f'Mega Drive Palette Toolbox: http://localhost:{server.server_address[1]}/  (Ctrl+C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
