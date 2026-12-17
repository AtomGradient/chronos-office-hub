# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Unit, persistence, HTTP server, and documentation structure tests for Chronos Office Hub."""
from __future__ import annotations

import concurrent.futures
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest

import office_hub
from office_hub_core import (
    CameraFrameStore,
    SpatialMemoryHub,
    create_office_http_server,
    render_demo_png,
)
from office_hub_core.demo_assets import MAX_FRAME_BYTES, inspect_image_bytes, validate_camera_id
from office_hub_core.stream_worker import (
    extract_mjpeg_frames,
    parse_camera_cli_spec,
    validate_stream_source,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCameraFramesAndStreams(unittest.TestCase):
    def test_render_and_inspect_png(self) -> None:
        png = render_demo_png("CAM DESK A", "CASE 19", width=320, height=180)
        mime, width, height = inspect_image_bytes(png)
        self.assertEqual(mime, "image/png")
        self.assertEqual((width, height), (320, 180))

    def test_inspect_minimal_jpeg_and_reject_invalid(self) -> None:
        # Minimal valid JPEG SOI + SOF0 (64x48) + EOI
        sof0 = b"\xff\xc0\x00\x11\x08\x00\x30\x00\x40\x03\x01\x11\x00\x02\x11\x01\x03\x11\x01"
        jpg = b"\xff\xd8" + sof0 + (b"\x00" * 32) + b"\xff\xd9"
        mime, width, height = inspect_image_bytes(jpg)
        self.assertEqual(mime, "image/jpeg")
        self.assertEqual((width, height), (64, 48))

        with self.assertRaises(ValueError):
            inspect_image_bytes(b"not-an-image")
        with self.assertRaises(ValueError):
            inspect_image_bytes(b"\x89PNG\r\n\x1a\n" + (b"\x00" * (MAX_FRAME_BYTES + 10)))

    def test_camera_store_validation_and_sequence(self) -> None:
        for bad_id in ("", "../etc", "cam/1", "a" * 33, "cam space"):
            with self.assertRaises(ValueError):
                validate_camera_id(bad_id)

        store = CameraFrameStore(stale_after_sec=5.0)
        png1 = render_demo_png("LOBBY", "FRAME 1")
        png2 = render_demo_png("LOBBY", "FRAME 2")
        m1 = store.update_frame("cam_lobby", png1, location="lobby", label="Lobby")
        self.assertEqual(m1["sequence"], 1)
        self.assertTrue(m1["frame_changed"])
        m2 = store.update_frame("cam_lobby", png1)
        self.assertEqual(m2["sequence"], 2)
        self.assertFalse(m2["frame_changed"])
        m3 = store.update_frame("cam_lobby", png2)
        self.assertEqual(m3["sequence"], 3)
        self.assertTrue(m3["frame_changed"])

    def test_mjpeg_frame_extractor_and_cli_spec_guards(self) -> None:
        f1 = b"\xff\xd8" + (b"\x11" * 300) + b"\xff\xd9"
        f2 = b"\xff\xd8" + (b"\x22" * 320) + b"\xff\xd9"
        acc = bytearray(b"garbage_prefix" + f1 + b"mid" + f2[:100])
        out1 = extract_mjpeg_frames(acc)
        self.assertEqual(out1, [f1])
        acc.extend(f2[100:])
        out2 = extract_mjpeg_frames(acc)
        self.assertEqual(out2, [f2])

        with self.assertRaises(ValueError):
            validate_stream_source("-loglevel")
        with self.assertRaises(ValueError):
            validate_stream_source("rtsp://127.0.0.1:8554/lobby\nmalicious")

        spec = parse_camera_cli_spec(
            "cam_lobby=rtsp://127.0.0.1:8554/lobby",
            locations={"cam_lobby": "lobby"},
            labels={"cam_lobby": "Lobby Reception"},
            sample_fps=0.5,
        )
        self.assertEqual(spec.camera_id, "cam_lobby")
        self.assertEqual(spec.location, "lobby")


class TestSpatialMemoryAndHTTPServer(unittest.TestCase):
    def test_demo_stream_learn_only_persistence_and_checks(self) -> None:
        buf = io.StringIO()
        with tempfile.TemporaryDirectory(prefix="test_office_demo_") as tmp:
            orig_stdout = office_hub.sys.stdout
            try:
                office_hub.sys.stdout = buf
                rc = office_hub.main(
                    [
                        "--demo-stream",
                        "--learn-only",
                        "--state-dir",
                        str(Path(tmp) / "state"),
                        "--json",
                    ]
                )
            finally:
                office_hub.sys.stdout = orig_stdout
        self.assertEqual(rc, 0, msg=buf.getvalue())
        report = json.loads(buf.getvalue())
        self.assertTrue(report["ok"])
        self.assertGreater(report["persisted_generation_id"], 0)
        self.assertEqual(len(report["checks"]), 3)
        self.assertTrue(all(c["passed"] for c in report["checks"]))

    def test_encrypted_bundle_export_import_and_wrong_passphrase_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_office_bundle_") as tmp:
            root = Path(tmp)
            src_dir = root / "src_state"
            dst_dir = root / "dst_state"
            bad_dir = root / "bad_state"
            bundle_file = root / "office.chronos-bundle"

            with SpatialMemoryHub(state_dir=src_dir, learn_only=True) as src_hub:
                src_hub.observe_event(
                    " Prototype LIDAR unit is stored in Cabinet C4.",
                    location="lab_storage",
                    topic="prototype_lidar",
                )
                src_hub.export_bundle(bundle_file, passphrase="correct-office-passphrase")

            self.assertTrue(bundle_file.is_file())
            with self.assertRaises(Exception):
                SpatialMemoryHub.import_bundle(
                    bundle_file,
                    bad_dir,
                    passphrase="wrong-passphrase",
                )

            imp = SpatialMemoryHub.import_bundle(
                bundle_file,
                dst_dir,
                passphrase="correct-office-passphrase",
            )
            self.assertTrue(imp["ok"])
            with SpatialMemoryHub(state_dir=dst_dir, learn_only=True) as dst_hub:
                ans = dst_hub.ask("Where is the Prototype LIDAR unit stored?")
                self.assertGreaterEqual(ans["matched_memories"], 1)
                self.assertIn("cabinet c4", ans["answer"].lower())

    def test_http_server_endpoints_security_and_concurrency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_office_http_") as tmp:
            with SpatialMemoryHub(state_dir=Path(tmp) / "http_state", learn_only=True) as hub:
                srv = create_office_http_server(hub, host="127.0.0.1", port=0)
                port = srv.server_address[1]
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    # 1. Health & Web UI
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request("GET", "/health")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(health["ok"])
                    conn.close()

                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request("GET", "/")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertIn(b"Chronos Office Hub", resp.read())
                    conn.close()

                    # 2. Upload PNG camera frame + caption and read snapshot back
                    png = render_demo_png("CAM DESK A", "KEYCARD 77")
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/api/v1/frames/cam_desk_a?location=desk_a",
                        body=png,
                        headers={
                            "Content-Type": "image/png",
                            "Content-Length": str(len(png)),
                            "X-Observation-Text": "Master Keycard 77 is resting on Desk A.",
                            "X-Observation-Topic": "keycard_77",
                        },
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    up = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(up["ok"])
                    conn.close()

                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request("GET", "/snapshot/cam_desk_a.png")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.getheader("X-Camera-Location"), "desk_a")
                    self.assertEqual(resp.read(), png)
                    conn.close()

                    # 3. Path traversal, missing Content-Length, malformed JSON, oversized JSON
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request("GET", "/snapshot/..%2fsecret")
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 400)
                    resp.read()
                    conn.close()

                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.putrequest("POST", "/api/v1/ask")
                    conn.putheader("Content-Type", "application/json")
                    conn.endheaders()
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 411)
                    resp.read()
                    conn.close()

                    bad_json = b"{not-json"
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/api/v1/ask",
                        body=bad_json,
                        headers={
                            "Content-Type": "application/json",
                            "Content-Length": str(len(bad_json)),
                        },
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 400)
                    resp.read()
                    conn.close()

                    huge = b"{" + (b" " * (70 * 1024)) + b"}"
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/api/v1/ask",
                        body=huge,
                        headers={
                            "Content-Type": "application/json",
                            "Content-Length": str(len(huge)),
                        },
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 413)
                    resp.read()
                    conn.close()

                    # 4. Concurrent spatial queries
                    def _query_once(_idx: int) -> str:
                        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        payload = json.dumps({"question": "Where is Master Keycard 77?"}).encode("utf-8")
                        c.request(
                            "POST",
                            "/api/v1/ask",
                            body=payload,
                            headers={
                                "Content-Type": "application/json",
                                "Content-Length": str(len(payload)),
                            },
                        )
                        r = c.getresponse()
                        body = json.loads(r.read().decode("utf-8"))
                        c.close()
                        self.assertEqual(r.status, 200)
                        return str(body["answer"]).lower()

                    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                        answers = list(pool.map(_query_once, range(8)))
                    for ans_text in answers:
                        self.assertIn("desk a", ans_text)
                finally:
                    srv.shutdown()
                    srv.server_close()
                    th.join(timeout=3.0)


class TestPublicDocsContract(unittest.TestCase):
    def test_readme_length_bilingual_links_and_requirements(self) -> None:
        readme_en = REPO_ROOT / "README.md"
        readme_zh = REPO_ROOT / "README.zh-CN.md"
        guide_en = REPO_ROOT / "docs" / "CAMERA-STREAMING-GUIDE.md"
        guide_zh = REPO_ROOT / "docs" / "CAMERA-STREAMING-GUIDE.zh-CN.md"
        reqs = REPO_ROOT / "requirements.txt"

        for p in (readme_en, readme_zh, guide_en, guide_zh, reqs):
            self.assertTrue(p.is_file(), f"Missing required file: {p}")

        en_lines = readme_en.read_text(encoding="utf-8").splitlines()
        zh_lines = readme_zh.read_text(encoding="utf-8").splitlines()
        self.assertLessEqual(len(en_lines), 80, f"README.md exceeds 80 lines ({len(en_lines)})")
        self.assertLessEqual(len(zh_lines), 80, f"README.zh-CN.md exceeds 80 lines ({len(zh_lines)})")
        self.assertIn("English | [简体中文](README.zh-CN.md)", readme_en.read_text(encoding="utf-8"))
        self.assertIn("[English](README.md) | 简体中文", readme_zh.read_text(encoding="utf-8"))
        self.assertIn("English | [简体中文](CAMERA-STREAMING-GUIDE.zh-CN.md)", guide_en.read_text(encoding="utf-8"))
        self.assertIn("[English](CAMERA-STREAMING-GUIDE.md) | 简体中文", guide_zh.read_text(encoding="utf-8"))

        req_lines = {
            line.strip()
            for line in reqs.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        self.assertEqual(req_lines, {"chronos-learn==0.6.16", "chronos-infer==0.6.16"})


if __name__ == "__main__":
    unittest.main()
