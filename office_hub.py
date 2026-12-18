#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Chronos Office Hub CLI — multi-camera spatial memory replay, local HTTP hub, and Q&A."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import tempfile
from typing import Any

from office_hub_core import (
    DEFAULT_MODEL_ID,
    DEMO_CAMERAS,
    DEMO_STREAM_STEPS,
    DEMO_VERIFICATION_QUESTIONS,
    SpatialMemoryHub,
    create_office_http_server,
    render_demo_png,
)
from office_hub_core.stream_worker import (
    CameraStreamSpec,
    CameraStreamSupervisor,
    parse_camera_cli_spec,
    validate_stream_source,
)
from office_hub_core.demo_assets import validate_camera_id


def _parse_kv_pairs(items: list[str], flag_name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"{flag_name} expects <camera_id>=<value>, got {raw!r}")
        k, v = raw.split("=", 1)
        cid = validate_camera_id(k)
        val = v.strip()
        if not val or "\x00" in val:
            raise ValueError(f"{flag_name} value for {cid!r} must not be empty")
        out[cid] = val
    return out


def _load_cameras_config(
    config_path: str | Path,
    *,
    default_fps: float,
) -> tuple[list[dict[str, str]], list[CameraStreamSpec]]:
    path = Path(config_path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("cameras", []) if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("cameras config must contain a 'cameras' list")
    registrations: list[dict[str, str]] = []
    streams: list[CameraStreamSpec] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        cid = validate_camera_id(str(item.get("id") or item.get("camera_id") or ""))
        loc = str(item.get("location") or cid).strip()
        lbl = str(item.get("label") or cid).strip()
        registrations.append({"camera_id": cid, "location": loc, "label": lbl})
        raw_url = str(item.get("stream_url") or item.get("rtsp_url") or "").strip()
        if raw_url and bool(item.get("enabled", True)):
            fps = float(item.get("sample_fps", default_fps))
            streams.append(
                CameraStreamSpec(
                    camera_id=cid,
                    source_url=validate_stream_source(raw_url),
                    location=loc,
                    label=lbl,
                    sample_fps=max(0.05, min(5.0, fps)),
                )
            )
    return registrations, streams


def run_demo_stream(
    *,
    state_dir: Path | None,
    model_id: str,
    vlm_model_id: str | None,
    cache_dir: Path | None,
    reuse_weights_from: list[Path],
    no_local_cache: bool,
    learn_only: bool,
    tier: str,
    emit_json: bool,
) -> int:
    temp_ctx = tempfile.TemporaryDirectory(prefix="chronos_office_demo_") if state_dir is None else None
    eff_state_dir = state_dir if state_dir is not None else Path(temp_ctx.name) / "state"

    try:
        if not emit_json:
            print("=== Chronos Office Hub: Built-in Multi-Camera Demo Stream ===")

        with SpatialMemoryHub(
            state_dir=eff_state_dir,
            model_id=model_id,
            vlm_model_id=vlm_model_id,
            cache_dir=cache_dir,
            reuse_weights_from=reuse_weights_from,
            use_default_local_caches=not no_local_cache,
            learn_only=learn_only,
            tier=tier,
            quiet=emit_json,
        ) as writer_hub:
            summary_init = writer_hub.runtime_summary()
            if not emit_json:
                engine_label = (
                    "On-Device Encrypted Memory"
                    if summary_init["mode"] == "memory_only"
                    else f"Continuous Memory Engine ({summary_init['mode']})"
                )
                print(
                    f"[runtime] engine={engine_label} backend={summary_init['backend']} "
                    f"device={summary_init['device']}"
                )

            for cam in DEMO_CAMERAS:
                writer_hub.register_camera(
                    cam["camera_id"],
                    location=cam["location"],
                    label=cam["label"],
                )

            ingested_steps: list[dict[str, Any]] = []
            for step in DEMO_STREAM_STEPS:
                cid = step["camera_id"]
                png_bytes = (
                    render_demo_png(
                        step["banner"],
                        step["caption"],
                        accent_rgb=tuple(step["accent_rgb"]),
                    )
                    if cid
                    else None
                )
                rec = writer_hub.observe_event(
                    step["text"],
                    camera_id=cid,
                    location=step["location"],
                    topic=step["topic"],
                    source=step["source"],
                    trust_level=step["trust_level"],
                    scope=step["scope"],
                    observation_type=step["observation_type"],
                    timestamp=step["timestamp"],
                    frame_bytes=png_bytes,
                )
                ingested_steps.append(rec)
                if not emit_json:
                    tag = f"camera={cid}" if cid else f"source={step['source']}"
                    print(
                        f"  [step {step['step']}] {step['timestamp']} ({tag}, Zone / Location={step['location']}): "
                        f"{step['text']}"
                    )

            cameras_after = writer_hub.frames.list_cameras()
            if len(cameras_after) != len(DEMO_CAMERAS) or not all(c["has_frame"] for c in cameras_after):
                raise RuntimeError("Demo camera frame buffer check failed")

        # Reopen from encrypted state_dir on disk to verify persistence across hub restarts
        qa_results: list[dict[str, Any]] = []
        failures: list[str] = []

        with SpatialMemoryHub(
            state_dir=eff_state_dir,
            model_id=model_id,
            vlm_model_id=vlm_model_id,
            cache_dir=cache_dir,
            reuse_weights_from=reuse_weights_from,
            use_default_local_caches=not no_local_cache,
            learn_only=learn_only,
            tier=tier,
            quiet=True,
        ) as reader_hub:
            reloaded = reader_hub.runtime_summary()
            if reloaded["generation_id"] <= 0:
                failures.append("Expected persisted Sync Version > 0 after restart")

            if not emit_json:
                print(
                    f"\n[reload] Reopened On-Device Encrypted Memory (Sync Version={reloaded['generation_id']}, "
                    f"Memory Entries={reloaded['active_memories']})"
                )

            for check in DEMO_VERIFICATION_QUESTIONS:
                ans = reader_hub.ask(check["question"])
                answer_low = ans["answer"].lower()
                matched = int(ans["matched_memories"])
                passed = True
                reasons: list[str] = []

                if check["expect_memory_hit"] and matched < 1:
                    passed = False
                    reasons.append(f"expected matched_memories >= 1, got {matched}")
                if not check["expect_memory_hit"] and matched != 0:
                    passed = False
                    reasons.append(f"expected matched_memories == 0, got {matched}")
                for sub in check["expected_substrings"]:
                    if sub.lower() not in answer_low:
                        passed = False
                        reasons.append(f"missing expected {sub!r} in answer {ans['answer']!r}")
                for bad in check["forbidden_substrings"]:
                    if bad.lower() in answer_low:
                        passed = False
                        reasons.append(f"unexpected {bad!r} in answer {ans['answer']!r}")

                entry = {
                    "id": check["id"],
                    "question": check["question"],
                    "answer": ans["answer"],
                    "matched_memories": matched,
                    "elapsed_ms": ans["elapsed_ms"],
                    "passed": passed,
                }
                if reasons:
                    entry["failure_reasons"] = reasons
                    failures.append(f"{check['id']}: {'; '.join(reasons)}")
                qa_results.append(entry)

                if not emit_json:
                    verdict = "PASS" if passed else "FAIL"
                    unit = "Memory Entry" if matched == 1 else "Memory Entries"
                    mem_note = (
                        f"Relevant Memory Context: {matched} {unit}"
                        if matched > 0
                        else "No personal memory used (Privacy Protected)"
                    )
                    ans_display = ans["answer"] or (
                        "No personal memory used (Privacy Protected)." if matched == 0 else ""
                    )
                    print(
                        f"  [{verdict}] Q: {check['question']}\n"
                        f"         A: {ans_display} ({mem_note}, {ans['elapsed_ms']} ms)"
                    )

        report = {
            "ok": len(failures) == 0,
            "mode": reloaded["mode"],
            "model_id": reloaded["model_id"],
            "backend": reloaded["backend"],
            "device": reloaded["device"],
            "gpu_active": reloaded["gpu_active"],
            "persisted_generation_id": reloaded["generation_id"],
            "cameras_simulated": len(DEMO_CAMERAS),
            "events_ingested": len(ingested_steps),
            "checks": qa_results,
            "failures": failures,
        }

        if emit_json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        else:
            if failures:
                print(f"\n[FAIL] Demo stream failed: {failures}", file=sys.stderr)
            else:
                print(
                    f"\n[PASS] Multi-camera spatial memory demo completed "
                    f"({len(qa_results)}/{len(qa_results)} checks passed)."
                )
        return 0 if not failures else 1
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chronos Office Hub — multi-camera spatial memory and local Q&A."
    )
    parser.add_argument(
        "--demo-stream",
        action="store_true",
        help="Replay built-in multi-camera observations and run spatial memory Q&A (no camera needed).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the local HTTP spatial memory hub and web console.",
    )
    parser.add_argument(
        "--seed-demo-cameras",
        action="store_true",
        help="Preload built-in demo camera snapshots and spatial memories when starting --serve.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for --serve (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8091, help="TCP port for --serve (default: 8091).")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_ID,
        help=f"Chronos language model ID or slug (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help=(
            "Optional Vision-Language Model ID for direct camera frame analysis "
            "(Qwen3.5 / Gemma-4 VLM on macOS Apple Metal, or OpenVINO VLM on Linux/Windows x86_64)."
        ),
    )
    parser.add_argument(
        "--learn-only",
        action="store_true",
        help="Run standalone On-Device Encrypted Memory without loading a language model.",
    )
    parser.add_argument(
        "--tier",
        default="Standard",
        choices=("Standard", "Pro", "Max"),
        help="Memory capacity preset (default: Standard).",
    )
    parser.add_argument(
        "--state-dir",
        default=None,
        help="Directory for On-Device Encrypted Memory storage.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Model download cache directory (default: ~/.cache/chronos/models).",
    )
    parser.add_argument(
        "--reuse-weights-from",
        action="append",
        default=[],
        help="Optional local cache directory to hard-link verified weight shards from.",
    )
    parser.add_argument(
        "--no-local-cache",
        action="store_true",
        help="Disable automatic weight shard hard-link lookup from ~/.cache.",
    )
    parser.add_argument(
        "--cameras-config",
        default=None,
        help="Path to JSON file defining camera IDs, locations, and optional RTSP URLs.",
    )
    parser.add_argument(
        "--camera",
        action="append",
        default=[],
        help="Live ffmpeg stream input as <camera_id>=<rtsp_url_or_video_path> (repeatable).",
    )
    parser.add_argument(
        "--camera-location",
        action="append",
        default=[],
        help="Bind a camera to a named location as <camera_id>=<location> (repeatable).",
    )
    parser.add_argument(
        "--camera-label",
        action="append",
        default=[],
        help="Human-readable camera label as <camera_id>=<label> (repeatable).",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=0.5,
        help="Frame sampling rate for live ffmpeg camera streams (default: 0.5 fps).",
    )
    parser.add_argument("--observe", default=None, help="Record a single spatial observation into --state-dir.")
    parser.add_argument("--location", default="", help="Location tag for --observe (e.g., lobby, desk_a).")
    parser.add_argument("--topic", default="", help="Topic key for --observe.")
    parser.add_argument("--ask", default=None, help="Ask a single spatial memory question against --state-dir.")
    parser.add_argument("--export-bundle", default=None, help="Export encrypted spatial memory bundle to path.")
    parser.add_argument("--import-bundle", default=None, help="Import encrypted spatial memory bundle from path.")
    parser.add_argument("--passphrase", default=None, help="Passphrase for --export-bundle or --import-bundle.")
    parser.add_argument("--peer-pubkey", default=None, help="Recipient device public key for --export-bundle.")
    parser.add_argument(
        "--print-device-pubkey",
        action="store_true",
        help="Print this device's X25519 public key for encrypted bundle transfer.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.print_device_pubkey:
        pk = SpatialMemoryHub.device_public_key()
        if args.json:
            print(json.dumps({"ok": True, "device_public_key": pk}))
        else:
            print(pk)
        return 0

    state_dir = Path(args.state_dir).expanduser().resolve() if args.state_dir else None
    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
    donors = [Path(p).expanduser().resolve() for p in args.reuse_weights_from]

    if args.import_bundle:
        if state_dir is None:
            parser.error("--import-bundle requires --state-dir")
        res = SpatialMemoryHub.import_bundle(
            args.import_bundle,
            state_dir,
            passphrase=args.passphrase,
        )
        print(json.dumps(res, indent=2) if args.json else f"Imported encrypted memory bundle into {res['state_dir']} (Sync Version={res['generation_id']})")
        return 0

    if args.demo_stream:
        return run_demo_stream(
            state_dir=state_dir,
            model_id=args.model,
            vlm_model_id=args.vlm_model,
            cache_dir=cache_dir,
            reuse_weights_from=donors,
            no_local_cache=args.no_local_cache,
            learn_only=args.learn_only,
            tier=args.tier,
            emit_json=args.json,
        )

    has_one_shot = any((args.observe, args.ask, args.export_bundle))
    if not args.serve and not has_one_shot:
        parser.print_help()
        return 2

    if not (1 <= int(args.port) <= 65535):
        parser.error("--port must be in 1..65535")

    eff_state_dir = state_dir or (Path.cwd() / "office_state").resolve()
    loc_map = _parse_kv_pairs(args.camera_location, "--camera-location")
    lbl_map = _parse_kv_pairs(args.camera_label, "--camera-label")

    cfg_regs: list[dict[str, str]] = []
    stream_specs: list[CameraStreamSpec] = []
    if args.cameras_config:
        cfg_regs, stream_specs = _load_cameras_config(
            args.cameras_config,
            default_fps=args.sample_fps,
        )
    for raw_cam in args.camera:
        stream_specs.append(
            parse_camera_cli_spec(
                raw_cam,
                locations=loc_map,
                labels=lbl_map,
                sample_fps=args.sample_fps,
            )
        )

    with SpatialMemoryHub(
        state_dir=eff_state_dir,
        model_id=args.model,
        vlm_model_id=args.vlm_model,
        cache_dir=cache_dir,
        reuse_weights_from=donors,
        use_default_local_caches=not args.no_local_cache,
        learn_only=args.learn_only,
        tier=args.tier,
        quiet=args.json,
    ) as hub:
        for reg in cfg_regs:
            hub.register_camera(reg["camera_id"], location=reg["location"], label=reg["label"])
        for cid, loc in loc_map.items():
            hub.register_camera(cid, location=loc, label=lbl_map.get(cid, cid))

        if args.observe:
            rec = hub.observe_event(
                args.observe,
                location=args.location,
                topic=args.topic,
            )
            print(json.dumps(rec, indent=2, ensure_ascii=False) if args.json else f"Recorded observation event_id={rec['event_id']} Sync Version={rec['generation_id']}")

        if args.ask:
            ans = hub.ask(args.ask)
            print(json.dumps(ans, indent=2, ensure_ascii=False) if args.json else ans["answer"])

        if args.export_bundle:
            out_path = hub.export_bundle(
                args.export_bundle,
                passphrase=args.passphrase,
                peer_pubkey=args.peer_pubkey,
            )
            print(json.dumps({"ok": True, "bundle_path": str(out_path)}, indent=2) if args.json else f"Exported encrypted bundle to {out_path}")

        if args.serve:
            if args.seed_demo_cameras:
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

            srv = create_office_http_server(hub, host=args.host, port=args.port)
            bound_host, bound_port = srv.server_address[:2]

            def _handle_sig(*_unused: Any) -> None:
                srv.shutdown()

            signal.signal(signal.SIGINT, _handle_sig)
            signal.signal(signal.SIGTERM, _handle_sig)

            with CameraStreamSupervisor(hub, stream_specs):
                print(
                    f"[serve] Chronos Office Hub listening on http://{bound_host}:{bound_port}/ "
                    f"(state_dir={eff_state_dir})"
                )
                sys.stdout.flush()
                try:
                    srv.serve_forever()
                finally:
                    srv.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
