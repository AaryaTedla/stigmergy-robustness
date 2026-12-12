"""Serve only the comparison page and the two videos on loopback.

Run python3 output/demo/comparison/serve.py from the project root.
The replay runs in the browser. Byte-range requests allow video seeking
without exposing the worktree or needing any PPO installation. Use the
optional --port argument if 8766 is busy. Stop with Ctrl+C.
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
FILES = {"/": HERE / "index.html", "/index.html": HERE / "index.html",
         "/candidate_j_comparison.mp4": HERE / "candidate_j_comparison.mp4",
         "/capstone_demo.mp4": HERE.parent / "capstone_demo.mp4"}


class Viewer(BaseHTTPRequestHandler):
    """Serve static, allowlisted files. A missing or invalid range never reads outside a file."""

    def do_HEAD(self):
        """Respond with headers without streaming the file."""
        self.do_GET(headers_only=True)

    def do_GET(self, headers_only=False):
        """Serve the requested interval, including open-ended and suffix ranges."""
        path = FILES.get(urlsplit(self.path).path)
        if not path or not path.is_file():
            return self.send_error(404)
        size = path.stat().st_size
        start, stop = 0, size
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d{0,18})-(\d{0,18})", requested)
            if not match or not any(match.groups()):
                return self.send_error(416)
            a, b = match.groups()
            start = int(a) if a else max(0, size-int(b))
            if a and b:
                stop = min(int(b)+1, size)
            if start >= stop:
                return self.send_error(416)
        self.send_response(206 if requested else 200)
        self.send_header("Accept-Ranges", "bytes")
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{stop-1}/{size}")
        self.send_header("Content-Type", "video/mp4" if path.suffix == ".mp4" else "text/html; charset=utf-8")
        self.send_header("Content-Length", str(stop-start))
        self.end_headers()
        if headers_only:
            return
        try:
            with path.open("rb") as stream:
                stream.seek(start)
                while start < stop:
                    buf = stream.read(min(65536, stop-start))
                    if not buf:
                        break
                    self.wfile.write(buf)
                    start += len(buf)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Seeking or changing pages can close an open stream.


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8766)
    with ThreadingHTTPServer(("127.0.0.1", parser.parse_args().port), Viewer) as http:
        print(f"Open http://127.0.0.1:{http.server_port}/", flush=True)
        http.serve_forever()
