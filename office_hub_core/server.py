# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Local HTTP server for camera frame ingestion, spatial memory status, and Q&A."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
import urllib.parse

from .demo_assets import MAX_FRAME_BYTES, validate_camera_id
from .engine import SpatialMemoryHub

MAX_JSON_BODY_BYTES = 64 * 1024
_DEFAULT_WEB_INDEX = Path(__file__).resolve().parent.parent / "web" / "index.html"


class _PayloadTooLargeError(ValueError):
    pass


class _LengthRequiredError(ValueError):
    pass


class OfficeHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _has_unsafe_path(raw_target: str) -> bool:
    if "\x00" in raw_target or "\\" in raw_target:
        return True
    decoded = urllib.parse.unquote(raw_target)
    if "\x00" in decoded or "\\" in decoded:
        return True
    parts = [p for p in decoded.split("?", 1)[0].split("/") if p]
    return any(p in (".", "..") for p in parts)


def _opt_str(obj: dict[str, Any], key: str, default: str = "") -> str:
    val = obj.get(key)
    if val is None:
        return default
    if not isinstance(val, str):
        raise ValueError(f"Field {key!r} must be a string")
    return val


def _opt_int(obj: dict[str, Any], key: str, default: int) -> int:
    val = obj.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError(f"Field {key!r} must be an integer")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s[0] in "+-" and s[1:].isdigit())):
            return int(s)
    raise ValueError(f"Field {key!r} must be an integer")


def create_office_http_server(
    hub: SpatialMemoryHub,
    *,
    host: str = "127.0.0.1",
    port: int = 8091,
    dashboard_path: str | Path | None = None,
) -> OfficeHTTPServer:
    html_file = Path(dashboard_path).expanduser().resolve() if dashboard_path else _DEFAULT_WEB_INDEX

    class OfficeRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            payload: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            if extra_headers:
                for k, v in extra_headers.items():
                    clean_v = str(v).replace("\r", " ").replace("\n", " ")
                    self.send_header(k, clean_v)
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def _read_bounded_body(self, max_bytes: int) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
            if te and te != "identity":
                raise ValueError("Chunked Transfer-Encoding is not supported; send Content-Length")
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise _LengthRequiredError("Missing Content-Length header")
            raw_len_s = raw_len.strip()
            if not raw_len_s.isdigit():
                raise ValueError("Invalid Content-Length header")
            length = int(raw_len_s)
            if length <= 0:
                raise ValueError("Request body must not be empty")
            if length > max_bytes:
                raise _PayloadTooLargeError(f"Payload exceeds {max_bytes} bytes")
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("Truncated request body")
            return data

        def _read_json_object(self) -> dict[str, Any]:
            raw = self._read_bounded_body(MAX_JSON_BODY_BYTES)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Malformed UTF-8 JSON body: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object")
            return parsed

        def do_GET(self) -> None:
            if _has_unsafe_path(self.path):
                self._send_json(400, {"ok": False, "error": "invalid_path"})
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                if html_file.is_file():
                    self._send_bytes(200, "text/html; charset=utf-8", html_file.read_bytes())
                else:
                    self._send_json(200, hub.runtime_summary())
                return

            if path == "/health":
                summary = hub.runtime_summary()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "mode": summary["mode"],
                        "backend": summary["backend"],
                        "device": summary["device"],
                        "camera_count": len(summary["cameras"]),
                        "active_memories": summary["active_memories"],
                    },
                )
                return

            if path == "/api/v1/status":
                self._send_json(200, hub.runtime_summary())
                return

            if path.startswith("/snapshot/"):
                tail = path[len("/snapshot/") :]
                for ext in (".jpg", ".jpeg", ".png"):
                    if tail.lower().endswith(ext):
                        tail = tail[: -len(ext)]
                        break
                try:
                    cid = validate_camera_id(tail)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                got = hub.frames.get_frame(cid)
                if got is None:
                    self._send_json(404, {"ok": False, "error": "camera_frame_not_found"})
                    return
                frame_bytes, meta = got
                self._send_bytes(
                    200,
                    meta["mime_type"] or "application/octet-stream",
                    frame_bytes,
                    extra_headers={
                        "X-Camera-Id": meta["camera_id"],
                        "X-Camera-Location": meta["location"],
                        "X-Frame-Sequence": str(meta["sequence"]),
                        "X-Frame-Stale": "1" if meta["stale"] else "0",
                    },
                )
                return

            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            if _has_unsafe_path(self.path):
                self._send_json(400, {"ok": False, "error": "invalid_path"})
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = dict(urllib.parse.parse_qsl(parsed.query, keep_blank_values=False))

            try:
                if path == "/api/v1/observe":
                    obj = self._read_json_object()
                    raw_cid = _opt_str(obj, "camera_id")
                    raw_ts = _opt_str(obj, "timestamp")
                    res = hub.observe_event(
                        _opt_str(obj, "text"),
                        camera_id=raw_cid if raw_cid else None,
                        location=_opt_str(obj, "location"),
                        topic=_opt_str(obj, "topic"),
                        source=_opt_str(obj, "source"),
                        trust_level=obj.get("trust_level"),
                        scope=obj.get("scope"),
                        observation_type=obj.get("observation_type"),
                        timestamp=raw_ts if raw_ts else None,
                    )
                    self._send_json(200, res)
                    return

                if path.startswith("/api/v1/frames/"):
                    raw_cid = path[len("/api/v1/frames/") :]
                    cid = validate_camera_id(raw_cid)
                    img_bytes = self._read_bounded_body(MAX_FRAME_BYTES)
                    location = (
                        query.get("location")
                        or self.headers.get("X-Camera-Location")
                        or ""
                    )
                    label = (
                        query.get("label")
                        or self.headers.get("X-Camera-Label")
                        or ""
                    )
                    caption = (
                        query.get("caption")
                        or self.headers.get("X-Observation-Text")
                        or ""
                    )
                    topic = (
                        query.get("topic")
                        or self.headers.get("X-Observation-Topic")
                        or ""
                    )
                    res = hub.ingest_camera_frame(
                        cid,
                        img_bytes,
                        location=location,
                        label=label,
                        topic=topic,
                        caption=caption,
                    )
                    self._send_json(200, res)
                    return

                if path == "/api/v1/ask":
                    obj = self._read_json_object()
                    raw_cid = _opt_str(obj, "camera_id")
                    res = hub.ask(
                        _opt_str(obj, "question"),
                        max_memories=_opt_int(obj, "max_memories", 4),
                        max_new_tokens=_opt_int(obj, "max_new_tokens", 96),
                        camera_id=raw_cid if raw_cid else None,
                    )
                    self._send_json(200, res)
                    return

                self._send_json(404, {"ok": False, "error": "not_found"})
            except _LengthRequiredError as exc:
                self._send_json(411, {"ok": False, "error": str(exc)})
            except _PayloadTooLargeError as exc:
                self._send_json(413, {"ok": False, "error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"ok": False, "error": str(exc)})

    return OfficeHTTPServer((host, int(port)), OfficeRequestHandler)
