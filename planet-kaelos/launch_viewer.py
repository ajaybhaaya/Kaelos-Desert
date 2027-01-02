"""Tiny offline HTTP server for Web_Viewer/ (double-click or run with Python)."""

from __future__ import annotations
import functools
import http.server
import socketserver
import webbrowser
from pathlib import Path

DIR = Path(__file__).resolve().parent
PORT = 8765


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript",
        ".json": "application/json",
        ".vbin": "application/octet-stream",
        ".ibin": "application/octet-stream",
        ".f32": "application/octet-stream",
    }

    def log_message(self, format: str, *args) -> None:
        pass


def main() -> None:
    handler = functools.partial(QuietHandler, directory=str(DIR))
    socketserver.TCPServer.allow_reuse_address = True
    port = PORT
    for candidate in range(PORT, PORT + 20):
        try:
            httpd = socketserver.TCPServer(("127.0.0.1", candidate), handler)
            port = candidate
            break
        except OSError:
            continue
    url = f"http://127.0.0.1:{port}/index.html"
    print(f"Kaelos WebGL2 Viewer running at {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
