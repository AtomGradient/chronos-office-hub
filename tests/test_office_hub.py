# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Unit, persistence, HTTP server, and documentation structure tests for Chronos Office Hub."""
from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import office_hub
from office_hub_core import (
    CameraFrameStore,
    DEMO_CAMERAS,
    DEMO_STREAM_STEPS,
    SpatialMemoryHub,
    create_office_http_server,
    render_demo_png,
)
from office_hub_core.demo_assets import MAX_FRAME_BYTES, inspect_image_bytes, validate_camera_id
from office_hub_core.model_cache import (
    HF_BASE_URL,
    MODELSCOPE_BASE_URL,
    prepare_model_cache,
    resolve_model_base_url,
    validate_model_base_url,
)
from chronos_learn import load_model_catalog
from office_hub_core.stream_worker import (
    CameraStreamSpec,
    CameraStreamSupervisor,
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

    def test_live_ffmpeg_mp4_stream_delivery_and_clean_stop(self) -> None:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return
        with tempfile.TemporaryDirectory(prefix="test_office_ffmpeg_") as tmp:
            mp4_path = Path(tmp) / "synthetic_walkthrough.mp4"
            subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=4:size=320x180:rate=10",
                    "-pix_fmt",
                    "yuv420p",
                    str(mp4_path),
                ],
                check=True,
            )
            with SpatialMemoryHub(state_dir=Path(tmp) / "state", learn_only=True) as hub:
                spec = CameraStreamSpec(
                    camera_id="cam_lobby",
                    source_url=str(mp4_path),
                    location="lobby",
                    label="Lobby Walkthrough",
                    sample_fps=1.0,
                )
                sup = CameraStreamSupervisor(hub, [spec])
                with sup:
                    deadline = time.monotonic() + 3.5
                    cam_meta = None
                    while time.monotonic() < deadline:
                        cams = hub.frames.list_cameras()
                        if cams and cams[0]["has_frame"]:
                            cam_meta = cams[0]
                            break
                        time.sleep(0.1)
                    self.assertIsNotNone(cam_meta, "Expected first live JPEG frame within 3.5s")
                    assert cam_meta is not None
                    self.assertGreaterEqual(cam_meta["sequence"], 1)
                    self.assertEqual(cam_meta["location"], "lobby")
                    self.assertFalse(cam_meta["disconnected"])
                self.assertEqual(len(sup._procs), 0)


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

    def test_multi_object_same_room_cross_camera_relocation_and_locus_normalization(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_office_spatial_") as tmp:
            with SpatialMemoryHub(state_dir=Path(tmp) / "state", learn_only=True) as hub:
                for cam in DEMO_CAMERAS:
                    hub.register_camera(cam["camera_id"], location=cam["location"], label=cam["label"])
                for step in DEMO_STREAM_STEPS:
                    cid = step["camera_id"]
                    png = (
                        render_demo_png(step["banner"], step["caption"], accent_rgb=tuple(step["accent_rgb"]))
                        if cid
                        else None
                    )
                    hub.observe_event(
                        step["text"],
                        camera_id=cid,
                        location=step["location"],
                        topic=step["topic"],
                        source=step["source"],
                        trust_level=step["trust_level"],
                        scope=step["scope"],
                        observation_type=step["observation_type"],
                        timestamp=step["timestamp"],
                        frame_bytes=png,
                    )
                # Registered camera locations must remain intact after demo steps
                cam_locs = {c["camera_id"]: c["location"] for c in hub.frames.list_cameras()}
                self.assertEqual(
                    cam_locs,
                    {
                        "cam_desk_a": "desk_a",
                        "cam_lobby": "lobby",
                        "cam_meeting_room": "meeting_room",
                    },
                )

                # Adding a second distinct object in desk_a must not overwrite pelican_case_19
                hub.observe_event(
                    "Digital Oscilloscope 88 is calibrated on Desk A.",
                    camera_id="cam_desk_a",
                    location="desk_a",
                    topic="oscilloscope_88",
                    scope="workspace",
                    trust_level="verified",
                )
                a_case = hub.ask("Where is Red Pelican Case 19 located?")
                a_scope = hub.ask("Where is Digital Oscilloscope 88?")
                self.assertIn("desk a", a_case["answer"].lower())
                self.assertIn("desk a", a_scope["answer"].lower())
                self.assertNotIn("Routed Capsule]", a_case["memory_context"])
                self.assertNotIn("locus:", a_case["memory_context"].lower())

                # Locations with leading digits, spaces, or non-ASCII text must normalize cleanly
                for tricky_loc in ("302", "Meeting Room 302", "前台大厅"):
                    rec = hub.observe_event(
                        f"Sensor ping at {tricky_loc}.",
                        location=tricky_loc,
                        scope="workspace",
                        trust_level="verified",
                    )
                    self.assertTrue(rec["ok"])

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

                    # Null optional fields succeed with defaults; invalid types/camera_id return 400 (never 500)
                    null_opts = json.dumps(
                        {"question": "Where is Master Keycard 77?", "max_memories": None, "max_new_tokens": None}
                    ).encode("utf-8")
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/api/v1/ask",
                        body=null_opts,
                        headers={"Content-Type": "application/json", "Content-Length": str(len(null_opts))},
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    resp.read()
                    conn.close()

                    for bad_path, bad_obj in (
                        ("/api/v1/ask", {"question": "Where?", "max_memories": True}),
                        ("/api/v1/ask", {"question": "Where?", "camera_id": "../bad"}),
                        ("/api/v1/observe", {"text": "Note", "camera_id": 123}),
                    ):
                        raw_bad = json.dumps(bad_obj).encode("utf-8")
                        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                        conn.request(
                            "POST",
                            bad_path,
                            body=raw_bad,
                            headers={"Content-Type": "application/json", "Content-Length": str(len(raw_bad))},
                        )
                        resp = conn.getresponse()
                        self.assertEqual(resp.status, 400, msg=f"Expected 400 for {bad_path} {bad_obj}")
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


class TestModelMirrorResolutionAndCache(unittest.TestCase):
    def test_mirror_and_base_url_resolution_edge_cases(self) -> None:
        # 1. Default Hugging Face
        self.assertEqual(resolve_model_base_url({}), (HF_BASE_URL, "huggingface", False))
        self.assertEqual(
            resolve_model_base_url({"CHRONOS_MODEL_MIRROR": "  HuggingFace  "}),
            (HF_BASE_URL, "huggingface", False),
        )

        # 2. ModelScope mirror (case-insensitive, trimmed)
        self.assertEqual(
            resolve_model_base_url({"CHRONOS_MODEL_MIRROR": "modelscope"}),
            (MODELSCOPE_BASE_URL, "modelscope", False),
        )
        self.assertEqual(
            resolve_model_base_url({"CHRONOS_MODEL_MIRROR": "  ModelScope "}),
            ("https://modelscope.cn/models/AtomGradIent", "modelscope", False),
        )

        # 3. Explicit CHRONOS_MODEL_BASE_URL takes precedence over CHRONOS_MODEL_MIRROR
        self.assertEqual(
            resolve_model_base_url(
                {
                    "CHRONOS_MODEL_MIRROR": "huggingface",
                    "CHRONOS_MODEL_BASE_URL": "https://modelscope.cn/models/AtomGradIent/",
                }
            ),
            ("https://modelscope.cn/models/AtomGradIent", "custom_base_url", True),
        )
        self.assertEqual(
            resolve_model_base_url(
                {
                    "CHRONOS_MODEL_MIRROR": "modelscope",
                    "CHRONOS_MODEL_BASE_URL": "http://127.0.0.1:18080/mirror/",
                }
            ),
            ("http://127.0.0.1:18080/mirror", "custom_base_url", True),
        )

        # 4. Whitespace-only CHRONOS_MODEL_BASE_URL falls through to CHRONOS_MODEL_MIRROR
        self.assertEqual(
            resolve_model_base_url(
                {
                    "CHRONOS_MODEL_BASE_URL": "   ",
                    "CHRONOS_MODEL_MIRROR": "modelscope",
                }
            ),
            (MODELSCOPE_BASE_URL, "modelscope", False),
        )

        # 5. Reject unsupported mirrors and unsafe base URLs
        for bad_mirror in ("unknown", "gitee", "modelscope.cn", "../bad"):
            with self.assertRaises(ValueError):
                resolve_model_base_url({"CHRONOS_MODEL_MIRROR": bad_mirror})

        for bad_url in (
            "",
            "   ",
            "ftp://modelscope.cn/models/AtomGradIent",
            "http://modelscope.cn/models/AtomGradIent",
            "https://" + ".".join(("192", "168", "1", "20")) + "/models",
            "https://" + ".".join(("10", "0", "0", "5")) + "/models",
            "https://172.16.0.1/models",
            "https://user:pass@modelscope.cn/models/AtomGradIent",
            "https://modelscope.cn/models/AtomGradIent?token=1",
            "https://modelscope.cn/models/AtomGradIent#frag",
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_url!r}"):
                validate_model_base_url(bad_url)

    def test_loopback_custom_base_url_download_and_sha256_verification(self) -> None:
        slug = "Custom-Test-Model-0.1B"
        cfg_bytes = b'{"architectures":["TestModel"]}\n'
        tok_bytes = b'{"version":"1.0"}\n'
        cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
        tok_sha = hashlib.sha256(tok_bytes).hexdigest()
        manifest_doc = {
            "schema": "chronos.v9.staged_model_manifest.v1",
            "model_id": f"AtomGradient/{slug}",
            "model_slug": slug,
            "files": [
                {"name": "config.json", "bytes": len(cfg_bytes), "sha256": cfg_sha},
                {"name": "tokenizer.json", "bytes": len(tok_bytes), "sha256": tok_sha},
            ],
        }
        mf_bytes = json.dumps(manifest_doc).encode("utf-8")

        catalog = load_model_catalog()
        shared_name = ""
        shared_sha = ""
        for val in catalog.values():
            if isinstance(val, dict) and isinstance(val.get("filename"), str) and isinstance(val.get("sha256"), str):
                shared_name = Path(val["filename"]).name
                shared_sha = val["sha256"].strip().lower()
                break

        routes: dict[str, bytes] = {
            f"/hub/{slug}/resolve/main/manifest.json": mf_bytes,
            f"/hub/{slug}/resolve/main/config.json": cfg_bytes,
            f"/hub/{slug}/resolve/main/tokenizer.json": tok_bytes,
            f"/flat/{slug}/manifest.json": mf_bytes,
            f"/flat/{slug}/config.json": cfg_bytes,
            f"/flat/{slug}/tokenizer.json": tok_bytes,
        }

        class _MirrorHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                payload = routes.get(self.path)
                if payload is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, fmt: str, *args: object) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MirrorHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory(prefix="test_office_mirror_") as tmp:
                for sub_mode in ("hub", "flat"):
                    cdir = Path(tmp) / sub_mode
                    cdir.mkdir(parents=True, exist_ok=True)
                    # Pre-populate companion if local cache has it so no external release pull is needed
                    if shared_name:
                        local_comp = Path.home() / ".cache" / "chronos" / "models" / shared_name
                        if local_comp.is_file():
                            shutil.copy2(local_comp, cdir / shared_name)
                    ref = prepare_model_cache(
                        f"AtomGradient/{slug}",
                        cache_dir=cdir,
                        use_default_local_caches=False,
                        quiet=True,
                        env={"CHRONOS_MODEL_BASE_URL": f"http://127.0.0.1:{port}/{sub_mode}"},
                    )
                    self.assertEqual(ref.verified_files["config.json"], cfg_sha)
                    self.assertEqual(ref.verified_files["tokenizer.json"], tok_sha)
                    if shared_sha and (cdir / shared_name).is_file():
                        self.assertEqual(hashlib.sha256((cdir / shared_name).read_bytes()).hexdigest(), shared_sha)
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
        for zh_doc in (readme_zh, guide_zh):
            zh_text = zh_doc.read_text(encoding="utf-8")
            self.assertIn("CHRONOS_MODEL_MIRROR=modelscope", zh_text)
            self.assertIn("https://modelscope.cn/organization/AtomGradIent", zh_text)
        web_index = REPO_ROOT / "web" / "index.html"
        for pub_doc in (readme_en, readme_zh, guide_en, guide_zh, web_index):
            doc_text = pub_doc.read_text(encoding="utf-8")
            for banned in (
                ".v9rk",
                ".v9ek",
                "Plane A1",
                "Plane A2",
                "V9HX",
                "V9CX",
                "0x100",
                "VSP1",
                "Split-Prefill",
                "ZERO_GATE",
                "LOCAL_FOV",
                "EXTERNAL_UNTRUSTED",
                "H/C",
                "capsuleFormat",
                "H/C ⊥ E_m",
                "M1–M4",
                "M1-M4",
                "M1–M6",
                "M1-M6",
                "03-office-hub-demo-stream-web.png",
            ):
                self.assertNotIn(banned, doc_text, f"Banned internal codename or outdated string {banned!r} in {pub_doc.name}")
            self.assertIsNone(
                re.search("/U" + r"sers/[A-Za-z0-9._-]+", doc_text),
                f"Host user path leaked in {pub_doc.name}",
            )
            p10 = r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            p192 = "192" + r"\.168\.\d{1,3}\.\d{1,3}"
            p172 = r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
            self.assertIsNone(
                re.search(rf"\b(?:{p10}|{p192}|{p172})\b", doc_text),
                f"Private RFC1918 IP leaked in {pub_doc.name}",
            )

        req_lines = {
            line.strip()
            for line in reqs.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        self.assertEqual(req_lines, {"chronos-learn==0.6.17", "chronos-infer==0.6.17"})

        expected_shots = (
            "assets/screenshots/01-spatial-brain-canvas-live.png",
            "assets/screenshots/02-tv-mode1-spatial-overview.png",
            "assets/screenshots/03-tv-mode2-neural-topology.png",
            "assets/screenshots/04-tv-mode3-advanced-observatory.png",
        )
        self.assertFalse((REPO_ROOT / "assets/screenshots/03-office-hub-demo-stream-web.png").exists())
        en_text = readme_en.read_text(encoding="utf-8")
        zh_text = readme_zh.read_text(encoding="utf-8")
        self.assertIn("Apple M-series chips", en_text)
        self.assertIn("Apple M 系列芯片", zh_text)
        for rel_shot in expected_shots:
            self.assertIn(rel_shot, en_text)
            self.assertIn(rel_shot, zh_text)
            shot_path = REPO_ROOT / rel_shot
            self.assertTrue(shot_path.is_file(), f"Missing screenshot asset: {shot_path}")
            raw_hdr = shot_path.read_bytes()[:24]
            self.assertEqual(raw_hdr[:8], b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature: {rel_shot}")
            width, height = struct.unpack(">II", raw_hdr[16:24])
            self.assertGreaterEqual(width, 600, f"Screenshot width < 600: {rel_shot} ({width}x{height})")
            self.assertGreaterEqual(height, 400, f"Screenshot height < 400: {rel_shot} ({width}x{height})")

    def test_vlm_open_delegates_to_cross_platform_vlmsession_and_openvino_static_ir(self) -> None:
        with tempfile.TemporaryDirectory(prefix="test_office_vlm_ov_") as tmp:
            ov_llm_dir = Path(tmp) / "Qwen3.5-Chronos-0.8B-OpenVINO-INT4"
            ov_vlm_dir = Path(tmp) / "Qwen3.5-Chronos-2B-VLM-OpenVINO-INT4"
            ov_llm_dir.mkdir()
            ov_vlm_dir.mkdir()
            (ov_llm_dir / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
            (ov_vlm_dir / "openvino_vision_embeddings_merger_model.xml").write_text("<net/>", encoding="utf-8")

            fake_llm_ref = mock.Mock(model_id="AtomGradient/Qwen3.5-Chronos-0.8B-OpenVINO-INT4", model_dir=ov_llm_dir)
            fake_vlm_ref = mock.Mock(model_id="AtomGradient/Qwen3.5-Chronos-2B-VLM-OpenVINO-INT4", model_dir=ov_vlm_dir)
            fake_vlm_sess = mock.Mock()
            fake_brain = mock.Mock()
            fake_brain.memory.info.return_value = {"current_generation_id": 1}
            fake_brain.memory.introspect.return_value = {"active_slot_count": 0, "cold_record_count": 0}
            fake_brain.infer.info.return_value = {
                "backend_name": "openvino",
                "device_name": "CPU",
                "gpu_backend_active": False,
            }

            with (
                mock.patch("office_hub_core.engine.prepare_model_cache", side_effect=[fake_llm_ref, fake_vlm_ref]),
                mock.patch("office_hub_core.engine.VLMSession.open", return_value=fake_vlm_sess) as mock_vlm_open,
                mock.patch("office_hub_core.engine.ChronosBrain.open", return_value=fake_brain) as mock_brain_open,
            ):
                with SpatialMemoryHub(
                    model_id="AtomGradient/Qwen3.5-Chronos-0.8B-OpenVINO-INT4",
                    vlm_model_id="AtomGradient/Qwen3.5-Chronos-2B-VLM-OpenVINO-INT4",
                ) as hub:
                    self.assertTrue(hub.has_vlm)
                    summary = hub.runtime_summary()
                    self.assertEqual(summary["mode"], "multimodal_vlm")
                    self.assertEqual(summary["backend"], "openvino")
                    self.assertEqual(summary["vlm_model_id"], "AtomGradient/Qwen3.5-Chronos-2B-VLM-OpenVINO-INT4")

                mock_vlm_open.assert_called_once_with(ov_vlm_dir)
                mock_brain_open.assert_called_once()
                _, kwargs = mock_brain_open.call_args
                self.assertEqual(kwargs["backend"], "openvino")
                self.assertFalse(kwargs["use_dual_hidden"])
                fake_brain.memory.set_latent_arbiter_callback.assert_called_once_with(None)
                fake_vlm_sess.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
