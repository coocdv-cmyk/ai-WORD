"""Shared pytest fixtures: project path setup and a loopback test website."""

from __future__ import annotations

import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


HOME_HTML = """<!doctype html>
<html><head><title>Omega Test Home</title></head>
<body>
<h1>Polite crawling test site</h1>
<p>Heat increases temperature. Temperature increases pressure in a closed gas.
Photosynthesis requires sunlight. Sleep improves memory consolidation.
This loopback site exists only for offline crawler tests.</p>
<a href="/research">Research notes</a>
<a href="/private/secret">Private notes</a>
<a href="/redirect">Redirect to research</a>
<a href="/payload">Payload with pdf content type</a>
<a href="/short">Short page</a>
<a href="/deep">Deep page</a>
<a href="/missing">Missing page</a>
</body></html>
"""

RESEARCH_HTML = """<!doctype html>
<html><head><title>Research Notes</title></head>
<body>
<article>
<h1>Retrieval notes</h1>
<p>Retrieval augmented generation improves factual grounding.
Grounded claims depend on cited evidence. Evidence requires careful curation.
</p>
<a href="/deep">Deep page from research</a>
</article>
</body></html>
"""

DEEP_HTML = """<!doctype html>
<html><head><title>Deep Page</title></head>
<body><main>
<p>Deep pages live one link below the research notes.
Neural networks contain layers of weights. Weights determine network outputs.
</p>
</main></body></html>
"""

PRIVATE_HTML = """<!doctype html>
<html><head><title>Private Secret</title></head>
<body><p>This private page must never be fetched by the crawler because robots disallow it.
Secret secret secret content that is long enough to pass any length threshold.</p></body></html>
"""

ROBOTS_TXT = """User-agent: *
Disallow: /private
Crawl-delay: 0
"""


class _SiteHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - silence test server
        return

    def _send(self, status: int, content_type: str, body: bytes,
              extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        path = self.path.split("?", 1)[0]
        if path == "/robots.txt":
            self._send(200, "text/plain; charset=utf-8", ROBOTS_TXT.encode("utf-8"))
        elif path == "/":
            self._send(200, "text/html; charset=utf-8", HOME_HTML.encode("utf-8"))
        elif path == "/research":
            self._send(200, "text/html; charset=utf-8", RESEARCH_HTML.encode("utf-8"))
        elif path == "/deep":
            self._send(200, "text/html; charset=utf-8", DEEP_HTML.encode("utf-8"))
        elif path == "/private/secret":
            self._send(200, "text/html; charset=utf-8", PRIVATE_HTML.encode("utf-8"))
        elif path == "/redirect":
            self._send(302, "text/plain; charset=utf-8", b"redirecting", {"Location": "/research"})
        elif path == "/payload":
            self._send(200, "application/pdf", b"%PDF-1.4 fake binary payload")
        elif path == "/short":
            self._send(200, "text/html; charset=utf-8", b"<html><body><p>Too short.</p></body></html>")
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")


@pytest.fixture(scope="session")
def local_site():
    """Serve a deterministic loopback website on an ephemeral port."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SiteHandler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
