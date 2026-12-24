#!/usr/bin/env python3
"""
Zero-dependency local server for the Arabic -> English NMT GUI.

    python3 gui/server.py
    PORT=8080 python3 gui/server.py

Serves the static UI plus /api/status and /api/translate.
Real model inference is delegated lazily to gui/inference.py when checkpoints
and ML dependencies exist; otherwise the UI runs in its clearly labelled
offline demo mode.
"""
from __future__ import annotations

import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
GUI_DIR = ROOT / "gui"
sys.path.insert(0, str(GUI_DIR))

try:
    from inference import Registry, SPECS
except Exception as exc:  # pragma: no cover - registry reports details on /api/status
    print("[gui] inference bridge failed to import:", exc, file=sys.stderr)
    Registry = None
    SPECS = {}

REGISTRY = Registry() if Registry is not None else None

ALLOWED_PREFIXES = ("gui/", "docs/", "assets/", "codes/")
MAX_BODY = 64 * 1024


class Handler(BaseHTTPRequestHandler):
    server_version = "NMT-GUI/1.0"

    def log_message(self, fmt, *args):
        if os.environ.get("GUI_QUIET", "0") != "1":
            sys.stderr.write("[gui] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, content_type: str):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _static(self, rel: str):
        rel = rel.lstrip("/")
        if rel in ("", "index.html"):
            target = GUI_DIR / "index.html"
        elif rel.startswith(ALLOWED_PREFIXES) or rel == "README.md":
            target = ROOT / rel
        elif rel in ("styles.css", "app.js"):
            target = GUI_DIR / rel
        else:
            self._json(404, {"error": "Not found"})
            return
        try:
            resolved = target.resolve()
            resolved.relative_to(ROOT.resolve())
        except (ValueError, OSError):
            self._json(403, {"error": "Forbidden"})
            return
        if not resolved.is_file():
            self._json(404, {"error": "File not found: " + rel})
            return
        ctype = mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, resolved.read_bytes(), ctype)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            self._json(200, REGISTRY.status() if REGISTRY else
                       {"backend": "python", "models": {}, "error": "inference unavailable"})
            return
        if path == "/api/health":
            self._json(200, {"ok": True})
            return
        self._static(path)

    def do_HEAD(self):
        # Some preview/proxy health checks issue HEAD requests.
        path = urlparse(self.path).path
        if path in ("/api/status", "/api/health"):
            body = json.dumps({"ok": True}).encode("utf-8")
            self._send(200, b"", "application/json; charset=utf-8")
            return
        rel = path.lstrip("/") or "index.html"
        if not (rel.startswith(ALLOWED_PREFIXES) or
                rel in ("index.html", "README.md", "styles.css", "app.js")):
            self._send(404, b"", "text/plain; charset=utf-8")
            return
        if rel == "index.html":
            target = GUI_DIR / "index.html"
        elif rel in ("styles.css", "app.js"):
            target = GUI_DIR / rel
        else:
            target = ROOT / rel
        try:
            target.resolve().relative_to(ROOT.resolve())
        except (ValueError, OSError):
            self._send(403, b"", "text/plain; charset=utf-8")
            return
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        self._send(200 if target.is_file() else 404, b"", ctype)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/translate":
            self._json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._json(400, {"error": "Bad Content-Length"})
            return
        if length > MAX_BODY:
            self._json(413, {"error": "Body too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._json(400, {"error": "Invalid JSON"})
            return
        model_id = str(payload.get("model", "T0")).upper()
        text = str(payload.get("text", "")).strip()
        try:
            beam = max(1, min(8, int(payload.get("beam", 4))))
            max_len = max(8, min(128, int(payload.get("max_len", 64))))
        except (ValueError, TypeError):
            self._json(400, {"error": "Invalid beam/max_len"})
            return
        if model_id not in SPECS:
            self._json(400, {"error": "Unknown model: " + model_id})
            return
        if not text or len(text) > 2000:
            self._json(400, {"error": "Text must be 1..2000 characters"})
            return
        try:
            result = REGISTRY.translate(model_id, text, beam, max_len)
        except Exception as exc:  # noqa: BLE001
            result = {"mode": "demo", "model": model_id, "translation": None,
                      "reason": f"inference error: {exc}"}
        self._json(200, result)


def main():
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "0.0.0.0")
    srv = ThreadingHTTPServer((host, port), Handler)
    print(f"\n  Arabic → English NMT GUI  →  http://localhost:{port}")
    print(f"  Checkpoints dir: {REGISTRY.ckpt_dir if REGISTRY else 'unavailable'}")
    print(f"  Shared assets  : {REGISTRY.shared_dir if REGISTRY else 'unavailable'}")
    print("  Press Ctrl+C to stop.\n")
    if REGISTRY:
        for mid, st in REGISTRY.status()["models"].items():
            print(f"    {mid}: {st['mode']}" + (f" ({st['reason']})" if st['reason'] else ""))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n  Stopped.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
