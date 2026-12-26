"""Serve the phone demo from this laptop to devices on the same Wi-Fi.

    python web/serve.py            # then open the printed http://<laptop-ip>:8000 on the phone

Only static files in web/ are served; the photo is processed in the phone's browser and
never sent back here. Explicit MIME types avoid Windows registry quirks for .mjs/.wasm.
"""
from __future__ import annotations

import functools
import http.server
import socket
from pathlib import Path

PORT = 8000
WEB = Path(__file__).resolve().parent


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript",
        ".json": "application/json", ".wasm": "application/wasm", ".onnx": "application/octet-stream",
        ".png": "image/png", "": "application/octet-stream",
    }

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def lan_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))   # no packet is sent; picks the Wi-Fi interface
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


if __name__ == "__main__":
    handler = functools.partial(Handler, directory=str(WEB))
    with http.server.ThreadingHTTPServer(("0.0.0.0", PORT), handler) as httpd:
        print(f"Laptop:  http://localhost:{PORT}")
        print(f"Phone:   http://{lan_ip()}:{PORT}   (same Wi-Fi; allow Python through the firewall if asked)")
        httpd.serve_forever()
