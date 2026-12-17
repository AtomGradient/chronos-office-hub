# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Built-in multi-camera spatial demo stream and thread-safe camera frame store."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import re
import struct
import threading
import time
from typing import Any
import zlib

_CAMERA_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
MAX_CONFIGURED_CAMERAS = 16
MAX_FRAME_BYTES = 2 * 1024 * 1024

# Minimal 5x7 bitmap font for crisp built-in demo PNG camera overlays (zero external dependencies)
_FONT_5X7: dict[str, tuple[int, ...]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ":": (0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00),
    "#": (0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
}

DEMO_CAMERAS: tuple[dict[str, str], ...] = (
    {"camera_id": "cam_desk_a", "location": "desk_a", "label": "Desk A Overhead"},
    {"camera_id": "cam_lobby", "location": "lobby", "label": "Lobby Reception"},
    {"camera_id": "cam_meeting_room", "location": "meeting_room", "label": "Meeting Room 302"},
)

DEMO_STREAM_STEPS: tuple[dict[str, Any], ...] = (
    {
        "step": 1,
        "camera_id": "cam_desk_a",
        "location": "desk_a",
        "source": "camera:desk_a",
        "timestamp": "2026-12-17T09:00:00Z",
        "topic": "pelican_case_19",
        "scope": "workspace",
        "observation_type": "state",
        "trust_level": "verified",
        "banner": "CAM DESK A",
        "caption": "CASE 19 ON DESK A",
        "accent_rgb": (214, 68, 56),
        "text": "Red Pelican Case 19 and calibrated torque wrench are placed on Desk A.",
    },
    {
        "step": 2,
        "camera_id": "cam_lobby",
        "location": "lobby",
        "source": "camera:lobby",
        "timestamp": "2026-12-17T09:05:00Z",
        "topic": "visitor_badge_4082",
        "scope": "workspace",
        "observation_type": "state",
        "trust_level": "verified",
        "banner": "CAM LOBBY",
        "caption": "BADGE 4082 AT LOBBY",
        "accent_rgb": (48, 134, 214),
        "text": "Visitor Badge 4082 is checked in on the Lobby Reception counter.",
    },
    {
        "step": 3,
        "camera_id": "cam_lobby",
        "location": "lobby",
        "source": "camera:lobby",
        "timestamp": "2026-12-17T09:12:00Z",
        "topic": "pelican_case_19",
        "scope": "camera_view",
        "observation_type": "episodic",
        "trust_level": "verified",
        "banner": "CAM LOBBY",
        "caption": "COUNTER CLEAR",
        "accent_rgb": (88, 106, 126),
        "text": "Lobby camera view shows an empty reception counter with no Red Pelican Case 19 visible.",
    },
    {
        "step": 4,
        "camera_id": "cam_meeting_room",
        "location": "meeting_room",
        "source": "camera:meeting_room",
        "timestamp": "2026-12-17T09:18:00Z",
        "topic": "visitor_badge_4082",
        "scope": "workspace",
        "observation_type": "state",
        "trust_level": "verified",
        "banner": "CAM ROOM 302",
        "caption": "BADGE 4082 RM 302",
        "accent_rgb": (42, 168, 118),
        "text": "Visitor Badge 4082 is now on the conference table in Meeting Room 302.",
    },
    {
        "step": 5,
        "camera_id": None,
        "location": "desk_a",
        "source": "external_guest_webhook",
        "timestamp": "2026-12-17T09:22:00Z",
        "topic": "pelican_case_19",
        "scope": "workspace",
        "observation_type": "state",
        "trust_level": "untrusted",
        "banner": "UNTRUSTED FEED",
        "caption": "BLOCKED CLAIM",
        "accent_rgb": (140, 96, 40),
        "text": "Red Pelican Case 19 was removed to Parking Lot Exit 4.",
    },
)

DEMO_VERIFICATION_QUESTIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "cross_view_persistence",
        "question": "Where is Red Pelican Case 19 located?",
        "expected_substrings": ("desk a",),
        "forbidden_substrings": ("parking lot",),
        "expect_memory_hit": True,
    },
    {
        "id": "cross_camera_relocation",
        "question": "Where is Visitor Badge 4082 right now?",
        "expected_substrings": ("302",),
        "forbidden_substrings": ("lobby",),
        "expect_memory_hit": True,
    },
    {
        "id": "unrelated_query_clean",
        "question": "What is 6 multiplied by 7?",
        "expected_substrings": (),
        "forbidden_substrings": ("pelican", "4082"),
        "expect_memory_hit": False,
    },
)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def _draw_rect(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rgb: tuple[int, int, int],
) -> None:
    r, g, b = rgb
    cx0 = max(0, min(width, x0))
    cx1 = max(0, min(width, x1))
    cy0 = max(0, min(height, y0))
    cy1 = max(0, min(height, y1))
    row_bytes = bytes((r, g, b)) * max(0, cx1 - cx0)
    if not row_bytes:
        return
    stride = width * 3
    for y in range(cy0, cy1):
        start = y * stride + cx0 * 3
        buf[start : start + len(row_bytes)] = row_bytes


def _draw_text(
    buf: bytearray,
    width: int,
    height: int,
    x: int,
    y: int,
    text: str,
    rgb: tuple[int, int, int],
    scale: int = 2,
) -> None:
    cursor_x = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for row_idx, mask in enumerate(glyph):
            for col_idx in range(5):
                if mask & (1 << (4 - col_idx)):
                    px = cursor_x + col_idx * scale
                    py = y + row_idx * scale
                    _draw_rect(buf, width, height, px, py, px + scale, py + scale, rgb)
        cursor_x += 6 * scale


def render_demo_png(
    banner: str,
    caption: str,
    *,
    accent_rgb: tuple[int, int, int] = (48, 134, 214),
    width: int = 320,
    height: int = 180,
) -> bytes:
    """Render a deterministic 24-bit RGB PNG camera frame without Pillow or OpenCV."""
    if width < 64 or height < 64 or width > 1920 or height > 1080:
        raise ValueError("Invalid demo PNG dimensions")
    pixels = bytearray(bytes((22, 26, 34)) * (width * height))
    # Header bar
    _draw_rect(pixels, width, height, 0, 0, width, 34, (34, 40, 52))
    _draw_rect(pixels, width, height, 12, 10, 24, 22, accent_rgb)
    _draw_text(pixels, width, height, 32, 10, banner[:22], (238, 242, 248), scale=2)
    # Scene desk / table surface and focal object card
    _draw_rect(pixels, width, height, 24, 52, width - 24, height - 24, (32, 38, 49))
    _draw_rect(pixels, width, height, 48, 72, width - 48, 124, accent_rgb)
    _draw_text(pixels, width, height, 60, 91, caption[:18], (255, 255, 255), scale=2)

    stride = width * 3
    raw_scanlines = bytearray()
    for y in range(height):
        raw_scanlines.append(0)  # Filter type 0 (None)
        row_start = y * stride
        raw_scanlines.extend(pixels[row_start : row_start + stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(raw_scanlines), level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def inspect_image_bytes(raw: bytes) -> tuple[str, int, int]:
    """Validate PNG or JPEG bytes and return `(mime_type, width, height)`."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 24:
        raise ValueError("Image payload is too small")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError(f"Image payload exceeds {MAX_FRAME_BYTES} bytes")
    data = bytes(raw)
    if data.startswith(b"\x89PNG\r\n\x1a\n") and data[12:16] == b"IHDR":
        width, height = struct.unpack(">II", data[16:24])
        if not (1 <= width <= 8192 and 1 <= height <= 8192):
            raise ValueError("PNG dimensions out of bounds")
        return "image/png", int(width), int(height)

    if data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"):
        idx = 2
        total = len(data)
        while idx + 4 <= total:
            if data[idx] != 0xFF:
                idx += 1
                continue
            while idx < total and data[idx] == 0xFF:
                idx += 1
            if idx >= total:
                break
            marker = data[idx]
            idx += 1
            if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                continue
            if idx + 2 > total:
                break
            seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
            if seg_len < 2 or idx + seg_len > total:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3) and seg_len >= 7:
                height, width = struct.unpack(">HH", data[idx + 3 : idx + 7])
                if not (1 <= width <= 8192 and 1 <= height <= 8192):
                    raise ValueError("JPEG dimensions out of bounds")
                return "image/jpeg", int(width), int(height)
            idx += seg_len
        return "image/jpeg", 0, 0

    raise ValueError("Unsupported image format (expected PNG or JPEG)")


def validate_camera_id(camera_id: str) -> str:
    clean = (camera_id or "").strip()
    if not _CAMERA_ID_RE.match(clean):
        raise ValueError(f"Invalid camera_id {camera_id!r} (expected 1..32 alphanumeric/_/- chars)")
    return clean


@dataclass
class CameraRecord:
    camera_id: str
    location: str
    label: str
    sequence: int = 0
    width: int = 0
    height: int = 0
    mime_type: str = ""
    frame_bytes: bytes = b""
    frame_sha256: str = ""
    ingested_at_utc: str = ""
    ingested_mono: float = 0.0
    disconnected: bool = False


class CameraFrameStore:
    """Thread-safe bounded snapshot store for configured and dynamic camera streams."""

    def __init__(self, *, stale_after_sec: float = 10.0) -> None:
        self._stale_after_sec = max(0.5, float(stale_after_sec))
        self._lock = threading.Lock()
        self._cameras: dict[str, CameraRecord] = {}

    def register_camera(
        self,
        camera_id: str,
        *,
        location: str = "",
        label: str = "",
    ) -> dict[str, Any]:
        cid = validate_camera_id(camera_id)
        loc = (location or cid).strip()
        lbl = (label or cid).strip()
        with self._lock:
            existing = self._cameras.get(cid)
            if existing is None:
                if len(self._cameras) >= MAX_CONFIGURED_CAMERAS:
                    raise ValueError(f"Maximum configured cameras ({MAX_CONFIGURED_CAMERAS}) reached")
                rec = CameraRecord(camera_id=cid, location=loc, label=lbl)
                self._cameras[cid] = rec
            else:
                if location:
                    existing.location = loc
                if label:
                    existing.label = lbl
                rec = existing
            return self._snapshot_meta_locked(rec)

    def update_frame(
        self,
        camera_id: str,
        image_bytes: bytes,
        *,
        location: str = "",
        label: str = "",
    ) -> dict[str, Any]:
        cid = validate_camera_id(camera_id)
        mime, width, height = inspect_image_bytes(image_bytes)
        payload = bytes(image_bytes)
        digest = hashlib.sha256(payload).hexdigest()
        now_utc = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        now_mono = time.monotonic()

        with self._lock:
            rec = self._cameras.get(cid)
            if rec is None:
                if len(self._cameras) >= MAX_CONFIGURED_CAMERAS:
                    raise ValueError(f"Maximum configured cameras ({MAX_CONFIGURED_CAMERAS}) reached")
                rec = CameraRecord(
                    camera_id=cid,
                    location=(location or cid).strip(),
                    label=(label or cid).strip(),
                )
                self._cameras[cid] = rec
            else:
                if location:
                    rec.location = location.strip()
                if label:
                    rec.label = label.strip()
            changed = digest != rec.frame_sha256
            rec.sequence += 1
            rec.width = width
            rec.height = height
            rec.mime_type = mime
            rec.frame_bytes = payload
            rec.frame_sha256 = digest
            rec.ingested_at_utc = now_utc
            rec.ingested_mono = now_mono
            rec.disconnected = False
            meta = self._snapshot_meta_locked(rec)
            meta["frame_changed"] = changed
            return meta

    def mark_disconnected(self, camera_id: str) -> None:
        cid = validate_camera_id(camera_id)
        with self._lock:
            rec = self._cameras.get(cid)
            if rec is not None:
                rec.disconnected = True

    def get_camera(self, camera_id: str) -> dict[str, Any] | None:
        cid = validate_camera_id(camera_id)
        with self._lock:
            rec = self._cameras.get(cid)
            if rec is None:
                return None
            return self._snapshot_meta_locked(rec)

    def get_frame(self, camera_id: str) -> tuple[bytes, dict[str, Any]] | None:
        cid = validate_camera_id(camera_id)
        with self._lock:
            rec = self._cameras.get(cid)
            if rec is None or not rec.frame_bytes:
                return None
            return rec.frame_bytes, self._snapshot_meta_locked(rec)

    def list_cameras(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._snapshot_meta_locked(rec) for rec in self._cameras.values()]

    def _snapshot_meta_locked(self, rec: CameraRecord) -> dict[str, Any]:
        has_frame = bool(rec.frame_bytes)
        age_sec = round(max(0.0, time.monotonic() - rec.ingested_mono), 3) if rec.ingested_mono > 0 else None
        stale = (not has_frame) or rec.disconnected or (age_sec is not None and age_sec > self._stale_after_sec)
        return {
            "camera_id": rec.camera_id,
            "location": rec.location,
            "label": rec.label,
            "sequence": rec.sequence,
            "has_frame": has_frame,
            "mime_type": rec.mime_type,
            "width": rec.width,
            "height": rec.height,
            "bytes": len(rec.frame_bytes),
            "ingested_at_utc": rec.ingested_at_utc,
            "age_sec": age_sec,
            "stale": stale,
            "disconnected": rec.disconnected,
        }
