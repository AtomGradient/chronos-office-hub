# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Thread-safe multi-camera spatial memory and local Q&A engine."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any

from chronos_infer import (
    ChronosBrain,
    VLMSession,
    vlm_ask_with_spatial_memory,
    vlm_observe_and_remember,
)
from chronos_learn import ChronosMemory

from .demo_assets import CameraFrameStore, validate_camera_id
from .model_cache import DEFAULT_MODEL_ID, prepare_model_cache

# Public C-ABI enum integers (`chronos_learn.h`)
SOURCE_USER_VERIFIED = 0
SOURCE_CAMERA_SENSOR = 1
SOURCE_UNTRUSTED_FEED = 2

OBSERVATION_STATE = 0
OBSERVATION_EPISODIC = 1

SCOPE_UNSPECIFIED = 0
SCOPE_CAMERA_VIEW = 1
SCOPE_WORKSPACE = 2


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


_CLEAN_LOCUS_SEG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,34}[A-Za-z0-9]$|^[A-Za-z0-9]$")


def _clean_model_answer(raw_text: str) -> str:
    text = raw_text or ""
    for open_tag, close_tag in (
        ("<think>", "</think>"),
        ("<|channel>thought", "<channel|>"),
        ("<tool_call>", "</tool_call>"),
    ):
        pattern = re.compile(
            re.escape(open_tag) + r".*?" + re.escape(close_tag),
            re.IGNORECASE | re.DOTALL,
        )
        text = pattern.sub("", text)
        idx = text.lower().find(open_tag.lower())
        if idx != -1:
            text = text[:idx]
    return text.strip()


def _clean_memory_capsule(raw_capsule: str) -> str:
    text = (raw_capsule or "").strip()
    if not text:
        return ""
    text = re.sub(r"^\[Chronos\s+V\d+\s+Routed\s+Capsule\]", "[Relevant Memory Context]", text)
    text = re.sub(r"\[scope:[A-Za-z0-9_|=.-]+\]\s*", "", text)
    text = re.sub(r"\bsubject=locus:", "zone=", text)
    text = text.replace("ZERO_GATE", "No personal memory used (Privacy Protected)")
    text = text.replace("LOCAL_FOV", "Current View")
    return text.strip()


def _validate_meta_field(raw: str, field_name: str, *, max_len: int = 256) -> str:
    clean = (raw or "").strip()
    if len(clean) > max_len:
        raise ValueError(f"{field_name} exceeds {max_len} characters")
    for ch in clean:
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError(f"{field_name} must not contain control characters")
    return clean


def _slugify_locus_segment(raw: str, fallback: str) -> str:
    clean = (raw or "").strip()
    if not clean:
        return fallback
    if _CLEAN_LOCUS_SEG_RE.match(clean):
        return clean
    ascii_part = re.sub(r"[^A-Za-z0-9]+", "_", clean).strip("_")[:22].lower()
    digest8 = hashlib.sha256(clean.encode("utf-8")).hexdigest()[:8]
    return f"{ascii_part}_{digest8}" if ascii_part else f"k_{digest8}"


def _build_spatial_locus(
    scope_int: int,
    *,
    location: str,
    explicit_topic: str,
) -> str | None:
    if scope_int == SCOPE_UNSPECIFIED:
        return None
    if scope_int == SCOPE_CAMERA_VIEW:
        loc_seg = _slugify_locus_segment(location, "camera")
        if explicit_topic:
            top_seg = _slugify_locus_segment(explicit_topic, "obs")
            return f"view/{loc_seg}/{top_seg}"
        return f"view/{loc_seg}"
    if explicit_topic:
        top_seg = _slugify_locus_segment(explicit_topic, "item")
        return f"item/{top_seg}"
    loc_seg = _slugify_locus_segment(location, "workspace")
    return f"room/{loc_seg}"


def _parse_trust_level(raw: str | int | None, *, has_camera: bool) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw in (SOURCE_USER_VERIFIED, SOURCE_CAMERA_SENSOR, SOURCE_UNTRUSTED_FEED):
            return raw
        raise ValueError(f"Invalid numeric trust_level: {raw}")
    key = str(raw or "").strip().lower()
    if not key or key in ("auto", "default"):
        return SOURCE_CAMERA_SENSOR if has_camera else SOURCE_USER_VERIFIED
    if key in ("verified", "owner", "user"):
        return SOURCE_USER_VERIFIED
    if key in ("camera", "sensor", "passive"):
        return SOURCE_CAMERA_SENSOR
    if key in ("untrusted", "guest", "external"):
        return SOURCE_UNTRUSTED_FEED
    raise ValueError(f"Unsupported trust_level {raw!r} (expected verified, camera, or untrusted)")


def _parse_scope(raw: str | int | None, *, has_camera: bool) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw in (SCOPE_UNSPECIFIED, SCOPE_CAMERA_VIEW, SCOPE_WORKSPACE):
            return raw
        raise ValueError(f"Invalid numeric scope: {raw}")
    key = str(raw or "").strip().lower()
    if not key or key == "auto":
        return SCOPE_CAMERA_VIEW if has_camera else SCOPE_WORKSPACE
    if key in ("camera_view", "camera", "view"):
        return SCOPE_CAMERA_VIEW
    if key in ("workspace", "office", "building", "global"):
        return SCOPE_WORKSPACE
    if key == "unspecified":
        return SCOPE_UNSPECIFIED
    raise ValueError(f"Unsupported scope {raw!r} (expected camera_view, workspace, or unspecified)")


def _parse_observation_type(raw: str | int | None, *, scope_int: int) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw in (OBSERVATION_STATE, OBSERVATION_EPISODIC):
            return raw
        raise ValueError(f"Invalid numeric observation_type: {raw}")
    key = str(raw or "").strip().lower()
    if not key or key == "auto":
        return OBSERVATION_EPISODIC if scope_int == SCOPE_CAMERA_VIEW else OBSERVATION_STATE
    if key in ("state", "current"):
        return OBSERVATION_STATE
    if key in ("episodic", "event"):
        return OBSERVATION_EPISODIC
    raise ValueError(f"Unsupported observation_type {raw!r} (expected state or episodic)")


class SpatialMemoryHub:
    """Multi-camera spatial memory hub backed by `chronos-learn` and `chronos-infer` 0.6.17."""

    def __init__(
        self,
        *,
        state_dir: str | Path | None = None,
        model_id: str | None = DEFAULT_MODEL_ID,
        vlm_model_id: str | None = None,
        cache_dir: str | Path | None = None,
        reuse_weights_from: list[str | Path] | None = None,
        use_default_local_caches: bool = True,
        learn_only: bool = False,
        tier: str = "Standard",
        stale_after_sec: float = 10.0,
        quiet: bool = False,
    ) -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._learn_only = bool(learn_only)
        self._state_dir = Path(state_dir).expanduser().resolve() if state_dir is not None else None
        if self._state_dir is not None:
            self._state_dir.mkdir(parents=True, exist_ok=True)

        self.frames = CameraFrameStore(stale_after_sec=stale_after_sec)
        self._recent_events: deque[dict[str, Any]] = deque(maxlen=64)
        self._last_qa: dict[str, Any] | None = None
        self._model_id: str | None = None
        self._vlm_model_id: str | None = None
        self._brain: ChronosBrain | None = None
        self._memory: ChronosMemory | None = None
        self._vlm: VLMSession | None = None

        if self._learn_only:
            self._memory = ChronosMemory(
                state_dir=self._state_dir,
                tier=tier,
            )
            self._recover_existing_generation()
            return

        effective_model = (model_id or DEFAULT_MODEL_ID).strip()
        ref = prepare_model_cache(
            effective_model,
            cache_dir=cache_dir,
            reuse_weights_from=reuse_weights_from,
            use_default_local_caches=use_default_local_caches,
            quiet=quiet,
        )
        self._model_id = ref.model_id

        vlm_sess: VLMSession | None = None
        if vlm_model_id:
            vlm_ref = prepare_model_cache(
                vlm_model_id.strip(),
                cache_dir=cache_dir,
                reuse_weights_from=reuse_weights_from,
                use_default_local_caches=use_default_local_caches,
                quiet=quiet,
            )
            vlm_sess = VLMSession.open(vlm_ref.model_dir)
            self._vlm_model_id = vlm_ref.model_id

        is_static_openvino = (ref.model_dir / "openvino_model.xml").is_file() or (
            ref.model_dir / "openvino_language_model.xml"
        ).is_file()
        try:
            brain = ChronosBrain.open(
                ref.model_dir,
                state_dir=self._state_dir,
                tier=tier,
                backend="openvino" if is_static_openvino else 0,
                vlm_session=vlm_sess,
                use_dual_hidden=not is_static_openvino,
            )
            if is_static_openvino and hasattr(brain.memory, "set_latent_arbiter_callback"):
                brain.memory.set_latent_arbiter_callback(None)
            brain.infer.configure_sampling(
                temperature=0.0,
                top_p=1.0,
                seed=42,
                disable_thinking=True,
            )
        except BaseException:
            if vlm_sess is not None:
                vlm_sess.close()
            raise

        self._brain = brain
        self._memory = brain.memory
        self._vlm = vlm_sess
        self._recover_existing_generation()

    def _recover_existing_generation(self) -> None:
        if self._state_dir is None or self._memory is None:
            return
        manifest_path = self._state_dir / "generation_manifest.json"
        if not manifest_path.is_file():
            return
        info = self._memory.info()
        if int(info.get("current_generation_id", 0)) == 0:
            self._memory.load(self._state_dir)

    @property
    def has_vlm(self) -> bool:
        return self._vlm is not None

    @property
    def learn_only(self) -> bool:
        return self._learn_only

    def runtime_summary(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            mem_info = self._memory.info() if self._memory is not None else {}
            snap = self._memory.introspect(include_cold=True, limit=1) if self._memory is not None else {}
            payload = snap.get("snapshot", snap) if isinstance(snap, dict) else {}
            backend = "memory_only"
            device = "CPU"
            gpu_active = False
            if self._brain is not None:
                inf = self._brain.infer.info()
                backend = str(inf.get("backend_name") or "cpu")
                device = str(inf.get("device_name") or "CPU")
                gpu_active = bool(inf.get("gpu_backend_active", False))
            return {
                "ok": True,
                "mode": "memory_only" if self._learn_only else ("multimodal_vlm" if self._vlm else "language_and_memory"),
                "model_id": self._model_id,
                "vlm_model_id": self._vlm_model_id,
                "backend": backend,
                "device": device,
                "gpu_active": gpu_active,
                "generation_id": int(mem_info.get("current_generation_id", 0)),
                "active_memories": int(
                    payload.get("active_slot_count", mem_info.get("active_slot_count", 0))
                ),
                "archived_records": int(
                    payload.get("cold_record_count", mem_info.get("cold_record_count", 0))
                ),
                "cameras": self.frames.list_cameras(),
                "recent_observations": list(self._recent_events),
                "last_qa": self._last_qa,
            }

    def register_camera(
        self,
        camera_id: str,
        *,
        location: str = "",
        label: str = "",
    ) -> dict[str, Any]:
        return self.frames.register_camera(camera_id, location=location, label=label)

    def observe_event(
        self,
        text: str,
        *,
        camera_id: str | None = None,
        location: str = "",
        topic: str = "",
        source: str = "",
        trust_level: str | int | None = None,
        scope: str | int | None = None,
        observation_type: str | int | None = None,
        timestamp: str | None = None,
        frame_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        clean_text = (text or "").strip()
        if not clean_text or "\x00" in clean_text or len(clean_text) > 8192:
            raise ValueError("Observation text must be 1..8192 UTF-8 chars without NUL")

        cid = validate_camera_id(camera_id) if camera_id else None
        clean_location = _validate_meta_field(location, "location", max_len=128)
        clean_topic = _validate_meta_field(topic, "topic", max_len=128)
        clean_source = _validate_meta_field(source, "source", max_len=128)
        clean_ts = _validate_meta_field(timestamp or "", "timestamp", max_len=64)

        frame_meta: dict[str, Any] | None = None
        if cid is not None and frame_bytes is not None:
            frame_meta = self.frames.update_frame(cid, frame_bytes, location=clean_location)
        existing_cam = self.frames.get_camera(cid) if (cid is not None and frame_meta is None) else frame_meta

        eff_location = (
            clean_location
            or (existing_cam["location"] if existing_cam else "")
            or (cid or "")
        ).strip()
        eff_source = (clean_source or (f"camera:{cid}" if cid else "office_operator")).strip()
        eff_topic = (clean_topic or eff_location or "workspace").strip()
        has_cam = cid is not None
        sk_int = _parse_trust_level(trust_level, has_camera=has_cam)
        scope_int = _parse_scope(scope, has_camera=has_cam)
        obs_int = _parse_observation_type(observation_type, scope_int=scope_int)
        obs_ts = clean_ts or _utc_now_iso()
        locus_key = _build_spatial_locus(
            scope_int,
            location=eff_location,
            explicit_topic=clean_topic,
        )

        with self._lock:
            self._ensure_open()
            t0 = time.perf_counter()
            target = self._brain if self._brain is not None else self._memory
            assert target is not None
            raw_receipt = target.remember(
                clean_text,
                topic=eff_topic,
                source=eff_source,
                source_kind=sk_int,
                observed_at_utc=obs_ts,
                observation_kind=obs_int,
                spatial_scope=scope_int,
                spatial_locus=locus_key,
            )
            saved_gen = 0
            if self._state_dir is not None and self._memory is not None:
                save_rec = self._memory.save(self._state_dir)
                saved_gen = int(save_rec.get("generation_id", 0))
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            event_summary = {
                "ok": True,
                "event_id": str(raw_receipt.get("origin_event_id") or ""),
                "camera_id": cid,
                "location": eff_location,
                "topic": eff_topic,
                "source": eff_source,
                "timestamp": obs_ts,
                "text": clean_text,
                "active_memories": int(raw_receipt.get("active_slot_count", 0)),
                "archived_records": int(raw_receipt.get("cold_record_count", 0)),
                "generation_id": saved_gen,
                "elapsed_ms": elapsed_ms,
            }
            if frame_meta is not None:
                event_summary["frame_sequence"] = frame_meta["sequence"]
            self._recent_events.appendleft(event_summary)
            return event_summary

    def ingest_camera_frame(
        self,
        camera_id: str,
        image_bytes: bytes,
        *,
        location: str = "",
        label: str = "",
        topic: str = "",
        caption: str = "",
        prompt: str = "List the notable objects and their position in this room concisely.",
        analyze_with_vlm: bool = True,
    ) -> dict[str, Any]:
        cid = validate_camera_id(camera_id)
        clean_location = _validate_meta_field(location, "location", max_len=128)
        clean_label = _validate_meta_field(label, "label", max_len=128)
        clean_topic = _validate_meta_field(topic, "topic", max_len=128)
        frame_meta = self.frames.update_frame(
            cid,
            image_bytes,
            location=clean_location,
            label=clean_label,
        )
        eff_location = frame_meta["location"]
        eff_topic = (clean_topic or eff_location or cid).strip()

        if caption.strip():
            obs = self.observe_event(
                caption.strip(),
                camera_id=cid,
                location=eff_location,
                topic=clean_topic,
                source=f"camera:{cid}",
                trust_level="camera",
                scope="workspace",
                observation_type="state",
            )
            return {"ok": True, "frame": frame_meta, "observation": obs}

        if analyze_with_vlm and self._vlm is not None and self._memory is not None:
            vlm_locus = (
                _build_spatial_locus(
                    SCOPE_CAMERA_VIEW,
                    location=eff_location,
                    explicit_topic=clean_topic,
                )
                or f"view/{_slugify_locus_segment(eff_location, 'camera')}"
            )
            suffix = ".png" if frame_meta["mime_type"] == "image/png" else ".jpg"
            with self._lock:
                self._ensure_open()
                t0 = time.perf_counter()
                fd, tmp_name = tempfile.mkstemp(prefix=f"frame_{cid}_", suffix=suffix)
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(image_bytes)
                    vlm_res = vlm_observe_and_remember(
                        self._memory,
                        self._vlm,
                        prompt=prompt,
                        topic=eff_topic,
                        spatial_locus=vlm_locus,
                        image_path=tmp_path,
                        source=f"camera:{cid}",
                        max_new_tokens=64,
                    )
                    saved_gen = 0
                    if self._state_dir is not None:
                        save_rec = self._memory.save(self._state_dir)
                        saved_gen = int(save_rec.get("generation_id", 0))
                finally:
                    tmp_path.unlink(missing_ok=True)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                obs_summary = {
                    "ok": True,
                    "event_id": str(vlm_res.ingest_receipt.get("origin_event_id") or ""),
                    "camera_id": cid,
                    "location": eff_location,
                    "topic": eff_topic,
                    "source": f"camera:{cid}",
                    "timestamp": frame_meta["ingested_at_utc"],
                    "text": vlm_res.vlm_output.text.strip(),
                    "active_memories": int(vlm_res.ingest_receipt.get("active_slot_count", 0)),
                    "archived_records": int(vlm_res.ingest_receipt.get("cold_record_count", 0)),
                    "generation_id": saved_gen,
                    "elapsed_ms": elapsed_ms,
                }
                self._recent_events.appendleft(obs_summary)
                return {"ok": True, "frame": frame_meta, "observation": obs_summary}

        return {"ok": True, "frame": frame_meta, "observation": None}

    def ask(
        self,
        question: str,
        *,
        max_memories: int = 4,
        max_new_tokens: int = 96,
        camera_id: str | None = None,
    ) -> dict[str, Any]:
        clean_q = (question or "").strip()
        if not clean_q or "\x00" in clean_q or len(clean_q) > 2048:
            raise ValueError("Question must be 1..2048 UTF-8 chars without NUL")
        cid = validate_camera_id(camera_id) if camera_id else None
        slots_cap = max(1, min(16, int(max_memories)))
        tok_cap = max(8, min(512, int(max_new_tokens)))

        with self._lock:
            self._ensure_open()
            t0 = time.perf_counter()

            if cid and self._vlm is not None and self._memory is not None:
                got = self.frames.get_frame(cid)
                if got is not None:
                    img_bytes, fmeta = got
                    suffix = ".png" if fmeta["mime_type"] == "image/png" else ".jpg"
                    fd, tmp_name = tempfile.mkstemp(prefix="qa_frame_", suffix=suffix)
                    tmp_path = Path(tmp_name)
                    try:
                        with os.fdopen(fd, "wb") as fh:
                            fh.write(img_bytes)
                        vres = vlm_ask_with_spatial_memory(
                            self._memory,
                            self._vlm,
                            question=clean_q,
                            image_path=tmp_path,
                            max_slots=slots_cap,
                            max_new_tokens=tok_cap,
                            llm_tap_session=self._brain.infer if self._brain is not None else None,
                        )
                    finally:
                        tmp_path.unlink(missing_ok=True)
                    result = {
                        "ok": True,
                        "question": clean_q,
                        "answer": _clean_model_answer(vres.vlm_output.text),
                        "matched_memories": int(vres.routed_slot_count),
                        "memory_context": _clean_memory_capsule(vres.capsule),
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }
                    self._last_qa = result
                    return result

            if self._brain is not None:
                reply = self._brain.ask(
                    clean_q,
                    max_slots=slots_cap,
                    max_new_tokens=tok_cap,
                )
                result = {
                    "ok": True,
                    "question": clean_q,
                    "answer": _clean_model_answer(reply.answer),
                    "matched_memories": int(reply.routed_slot_count),
                    "memory_context": _clean_memory_capsule(reply.capsule),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                self._last_qa = result
                return result

            assert self._memory is not None
            mem_ans = self._memory.ask(clean_q, max_slots=slots_cap)
            result = {
                "ok": True,
                "question": clean_q,
                "answer": _clean_memory_capsule(mem_ans.answer),
                "matched_memories": int(mem_ans.routed_slot_count),
                "memory_context": _clean_memory_capsule(mem_ans.capsule),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            self._last_qa = result
            return result

    def export_bundle(
        self,
        bundle_path: str | Path,
        *,
        passphrase: str | None = None,
        peer_pubkey: str | None = None,
    ) -> Path:
        with self._lock:
            self._ensure_open()
            assert self._memory is not None
            if self._state_dir is not None:
                self._memory.save(self._state_dir)
            return self._memory.export_bundle(
                bundle_path,
                passphrase=passphrase,
                peer_pubkey=peer_pubkey,
            )

    @staticmethod
    def import_bundle(
        bundle_path: str | Path,
        state_dir: str | Path,
        *,
        passphrase: str | None = None,
    ) -> dict[str, Any]:
        rec = ChronosMemory.import_bundle(
            bundle_path,
            state_dir,
            passphrase=passphrase,
        )
        return {
            "ok": True,
            "generation_id": int(rec.get("generation_id", 0)),
            "state_dir": str(Path(state_dir).expanduser().resolve()),
        }

    @staticmethod
    def device_public_key() -> str:
        return ChronosMemory.device_public_key()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SpatialMemoryHub is already closed")

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self._state_dir is not None and self._memory is not None and not self._memory.closed:
                    try:
                        self._memory.save(self._state_dir)
                    except Exception:
                        pass
            finally:
                if self._vlm is not None:
                    try:
                        self._vlm.close()
                    finally:
                        self._vlm = None
                if self._brain is not None:
                    try:
                        self._brain.close()
                    finally:
                        self._brain = None
                        self._memory = None
                elif self._memory is not None:
                    try:
                        self._memory.close()
                    finally:
                        self._memory = None

    def __enter__(self) -> SpatialMemoryHub:
        return self

    def __exit__(self, *unused: Any) -> None:
        self.close()
