#!/usr/bin/env python3
"""HTTP service for the subtitle feature-review workstation.

Pure Python standard library.  Serves the static single-page workstation and
a small JSON API backed by ``analysis.py`` (which reuses the provided
``model.py`` weights and semantics).

Endpoints
---------
GET  /                      workstation page
GET  /static/<file>         static assets
GET  /api/health            liveness / capability info
GET  /api/built-in?n=720    built-in deterministic recording as JSON
GET  /api/sample.csv?n=720 same recording as six-column CSV (with header)
POST /api/analyze           score annotations + ranked derivatives
     Accepts JSON (preferred), multipart/form-data, urlencoded, or raw CSV.
"""

import json
import os
import re
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent))

import model as M  # noqa: E402
import analysis as A  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_BODY_BYTES = 128 * 1024 * 1024
DEFAULT_PORT = int(os.environ.get("PORT", "8000"))
DEFAULT_HOST = os.environ.get("HOST", "0.0.0.0")
BUILTIN_MAX_N = 20000

STATIC_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class ApiError(Exception):
    def __init__(self, message, status=400, details=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.details = details or {}


# ---------------------------------------------------------------------------
# Request body decoding
# ---------------------------------------------------------------------------

def _parse_multipart(body: bytes, content_type: str):
    """Minimal multipart/form-data parser -> {name: {"filename": str|None,
    "data": bytes}}."""
    m = re.search(r"boundary=([^;]+)", content_type)
    if not m:
        raise ApiError("multipart 请求缺少 boundary")
    boundary = m.group(1).strip().strip('"')
    delim = b"--" + boundary.encode("ascii")
    parts = {}
    # Split on boundary lines.
    segments = body.split(delim)
    for seg in segments:
        if not seg or seg in (b"--", b"--\r\n", b"\r\n"):
            continue
        if seg.startswith(b"\r\n"):
            seg = seg[2:]
        if seg.endswith(b"\r\n"):
            seg = seg[:-2]
        header_blob, _, content = seg.partition(b"\r\n\r\n")
        headers = header_blob.decode("utf-8", errors="replace")
        disp = ""
        for line in headers.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp = line
                break
        name_m = re.search(r'name="([^"]*)"', disp)
        if not name_m:
            continue
        name = name_m.group(1)
        file_m = re.search(r'filename="([^"]*)"', disp)
        filename = file_m.group(1) if file_m else None
        parts[name] = {"filename": filename, "data": content}
    return parts


def _body_to_request(parsed_qs, raw_body: bytes, content_type: str, query):
    """Normalize any supported request encoding into an analysis body dict."""
    ctype = (content_type or "").lower()

    if "application/json" in ctype:
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ApiError(f"JSON 请求体解析失败: {exc}")
        if not isinstance(body, dict):
            raise ApiError("JSON 请求体必须是对象")
        return body

    if "multipart/form-data" in ctype:
        parts = _parse_multipart(raw_body, content_type)
        body = {}
        for name, part in parts.items():
            data = part["data"]
            text = data.decode("utf-8", errors="replace")
            if part["filename"] is not None or name in ("csv", "features_csv"):
                # File upload: feature CSV text.
                body.setdefault("csv", text)
            elif name in ("features",):
                # Could be a JSON feature matrix or a CSV file.
                stripped = text.lstrip()
                if stripped.startswith("["):
                    try:
                        body["features"] = json.loads(text)
                    except json.JSONDecodeError:
                        body["csv"] = text
                else:
                    body["csv"] = text
            elif name in ("annotations",):
                try:
                    body["annotations"] = json.loads(text)
                except json.JSONDecodeError:
                    body.setdefault("annotations_text", text)
            elif name in ("cut_frames", "noncut_frames", "groups",
                          "threshold"):
                try:
                    body[name] = json.loads(text)
                except json.JSONDecodeError:
                    body[name] = text  # free-text frame list
            else:
                body[name] = text
        # Query-string overrides for frame lists (curl convenience).
        for key in ("cut_frames", "noncut_frames", "annotations"):
            if key in query and key not in body:
                val = query[key][0]
                try:
                    body[key] = json.loads(val)
                except json.JSONDecodeError:
                    body[key] = val
        return body

    if "application/x-www-form-urlencoded" in ctype:
        form = parse_qs(raw_body.decode("utf-8"), keep_blank_values=True)
        body = {}
        for key, vals in form.items():
            val = vals[0]
            if key in ("features", "annotations", "cut_frames",
                       "noncut_frames", "groups"):
                try:
                    body[key] = json.loads(val)
                except json.JSONDecodeError:
                    body[key] = val
            else:
                body[key] = val
        return body

    # Raw CSV / plain text body -> features; annotations from query string.
    body = {"csv": raw_body.decode("utf-8", errors="replace")}
    for key in ("cut_frames", "noncut_frames", "annotations", "threshold"):
        if key in query:
            val = query[key][0]
            try:
                body[key] = json.loads(val)
            except json.JSONDecodeError:
                body[key] = val
    return body


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    server_version = "FeatureReview/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[web] %s - %s\n" % (self.address_string(), fmt % args))

    # -- helpers -----------------------------------------------------------
    def _send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(self, data, content_type, status=200, download_name=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if download_name:
            self.send_header("Content-Disposition",
                              f'attachment; filename="{download_name}"')
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            raise ApiError(f"请求体超过 {MAX_BODY_BYTES} 字节上限", status=413)
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _serve_static(self, rel_path):
        # Prevent path traversal: resolve and stay inside STATIC_DIR.
        candidate = (STATIC_DIR / rel_path).resolve()
        try:
            candidate.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self._send_json({"ok": False, "error": "forbidden"}, status=403)
            return
        if candidate.is_dir() or not candidate.is_file():
            self._send_json({"ok": False, "error": "not found"}, status=404)
            return
        ctype = STATIC_CONTENT_TYPES.get(candidate.suffix.lower(),
                                         "application/octet-stream")
        self._send_bytes(candidate.read_bytes(), ctype)

    # -- routing -----------------------------------------------------------
    def do_GET(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                self._serve_static("index.html")
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
            elif path in ("/app.js", "/styles.css"):
                self._serve_static(path.lstrip("/"))
            elif path == "/api/health":
                self._send_json({
                    "ok": True,
                    "service": "subtitle-feature-review",
                    "model": "two-layer-temporal-conv",
                    "nfeat": M.NFEAT,
                    "columns": list(A.COLUMN_NAMES),
                    "layer1_kernel": M.K1,
                    "layer2_kernel": M.K2,
                    "downsample": M.DS,
                })
            elif path == "/api/built-in":
                n = self._query_int(query, "n", 720, lo=1, hi=BUILTIN_MAX_N)
                features = M.built_in_recording(n)
                self._send_json({"ok": True, "n": n,
                                 "columns": list(A.COLUMN_NAMES),
                                 "features": features})
            elif path == "/api/sample.csv":
                n = self._query_int(query, "n", 720, lo=1, hi=BUILTIN_MAX_N)
                csv_text = self._builtin_csv(n, header=True)
                self._send_bytes(csv_text.encode("utf-8"), "text/csv; charset=utf-8",
                                 download_name=f"recording_{n}_frames.csv")
            else:
                self._send_json({"ok": False, "error": f"未知路径 {path}"},
                                status=404)
        except ApiError as exc:
            self._send_json({"ok": False, "error": exc.message, **exc.details},
                            status=exc.status)
        except Exception as exc:  # pragma: no cover - defensive
            traceback.print_exc()
            self._send_json({"ok": False, "error": f"服务器内部错误: {exc}"},
                            status=500)

    def do_POST(self):
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            if path not in ("/api/analyze", "/api/submit", "/api/score"):
                self._send_json({"ok": False, "error": f"未知路径 {path}"},
                                status=404)
                return
            raw = self._read_body()
            body = _body_to_request(parse_qs(parsed.query), raw,
                                    self.headers.get("Content-Type", ""), query)
            try:
                result = A.analyze_body(body)
            except A.AnalysisError as exc:
                self._send_json({"ok": False, "error": exc.message,
                                 **exc.details}, status=exc.status)
                return
            self._send_json(result)
        except ApiError as exc:
            self._send_json({"ok": False, "error": exc.message, **exc.details},
                            status=exc.status)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"ok": False, "error": f"请求格式错误: {exc}"},
                            status=400)
        except Exception as exc:  # pragma: no cover - defensive
            traceback.print_exc()
            self._send_json({"ok": False, "error": f"服务器内部错误: {exc}"},
                            status=500)

    @staticmethod
    def _query_int(query, key, default, lo, hi):
        if key not in query:
            return default
        try:
            v = int(query[key][0])
        except (ValueError, TypeError):
            raise ApiError(f"查询参数 {key} 必须是整数")
        if not (lo <= v <= hi):
            raise ApiError(f"查询参数 {key} 必须在 {lo}..{hi} 之间")
        return v

    @staticmethod
    def _builtin_csv(n, header):
        lines = []
        if header:
            lines.append(",".join(A.COLUMN_NAMES))
        for i in range(n):
            lines.append(",".join(repr(v) for v in M.make_features(i)))
        return "\n".join(lines) + "\n"


def main():
    server = ThreadingHTTPServer((DEFAULT_HOST, DEFAULT_PORT), Handler)
    sys.stderr.write(
        f"[web] subtitle feature-review workstation listening on "
        f"http://{DEFAULT_HOST}:{DEFAULT_PORT}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        sys.stderr.write("\n[web] shutting down\n")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
