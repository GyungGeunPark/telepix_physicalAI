"""Shared, allowlisted web assets. No robotics runtime is needed for the preview."""
from http.server import BaseHTTPRequestHandler
import json
import mimetypes
import re
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from lab_core.http import RequestError

ROOT = Path(__file__).resolve().parents[1]
STATIC = {"lab.js", "lab_eval.js", "lab_manual.js", "lab.css", "lab_manual.css", "app.css", "document.js"}
GUIDES = {"README.md", "docs/docker.md"}


def lab_language(query):
    params = parse_qs(query, keep_blank_values=True)
    langs = params.get("lang", ["ko"])
    if (len(langs) != 1 or langs[0] not in ("ko", "en")
            or params.get("suite", ["inspection"]) != ["inspection"]):
        raise RequestError("요청한 실험실을 찾지 못했습니다.", 404)
    return langs[0]


class StaticHandler(BaseHTTPRequestHandler):
    reports = frozenset()

    def end_headers(self):
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; "
                         "script-src 'self'; connect-src 'self'; form-action 'self'")
        super().end_headers()

    def json_response(self, status, value, head=False):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if not head:
            self.wfile.write(data)

    def file_response(self, path, head=False, mime_override=None):
        size = path.stat().st_size
        start, end = 0, size - 1
        requested = self.headers.get("Range")
        if requested:
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", requested)
            if m and (m[1] or m[2]):
                if m[1]:
                    start, end = int(m[1]), min(int(m[2]), size - 1) if m[2] else size - 1
                else:
                    start = max(0, size - int(m[2]))
            if not m or not (m[1] or m[2]) or end < start or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        mime = mime_override or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if mime.startswith("text/"):
            mime += "; charset=utf-8"
        self.send_response(206 if requested else 200)
        self.send_header("Content-Type", mime)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if requested:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if not head:
            with path.open("rb") as stream:
                stream.seek(start)
                left = end - start + 1
                while left > 0:
                    piece = stream.read(min(left, 262144))
                    if not piece:
                        return
                    self.wfile.write(piece)
                    left -= len(piece)

    def get(self, head=False):
        url = urlsplit(self.path)
        path = unquote(url.path)
        if "\x00" in path or ".." in path.split("/"):
            raise RequestError("요청한 경로를 찾지 못했습니다.", 404)
        if path == "/":
            language = lab_language(url.query)
            self.send_response(302)
            self.send_header("Location", "/lab?lang=" + language)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path in ("/lab", "/lab/"):
            lab_language(url.query)
            self.file_response(ROOT / "static/lab.html", head)
        elif path.startswith("/") and path[1:] in STATIC:
            self.file_response(ROOT / "static" / path[1:], head)
        elif path.startswith("/reader/") and path.removeprefix("/reader/") in GUIDES:
            self.file_response(ROOT / "static/document.html", head)
        elif path.startswith("/docs/"):
            name = "docs/docker.md" if path == "/docs/docker.md" else path.removeprefix("/docs/")
            if not (name in GUIDES or name in self.reports):
                raise RequestError("문서를 찾지 못했습니다.", 404)
            document = ROOT / name
            if document.resolve() != document or not document.is_file():
                raise RequestError("문서를 찾지 못했습니다.", 404)
            self.file_response(document, head)
        else:
            self.api_get(path, head)

    def api_get(self, path, head):
        raise RequestError("요청한 경로를 찾지 못했습니다.", 404)

    def post(self):
        raise RequestError("읽기 전용 미리보기입니다.", 403)

    def do_GET(self):
        self.handle_request(self.get)

    def do_HEAD(self):
        self.handle_request(lambda: self.get(True))

    def do_POST(self):
        self.handle_request(self.post)

    def handle_request(self, fn):
        try:
            fn()
        except RequestError as exc:
            self.json_response(exc.status, {"error": str(exc)})
        except (FileNotFoundError, IsADirectoryError):
            self.json_response(404, {"error": "파일을 찾지 못했습니다."})
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        if self.command != "GET" or (args and len(args) > 1 and str(args[1])[0] in "45"):
            super().log_message(format, *args)
