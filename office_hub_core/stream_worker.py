# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Optional `ffmpeg` RTSP / local video / webcam MJPEG frame sampler."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

from .demo_assets import validate_camera_id
from .engine import SpatialMemoryHub

MAX_STREAM_ACCUMULATOR_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True)
class CameraStreamSpec:
    camera_id: str
    source_url: str
    location: str
    label: str
    sample_fps: float = 0.5


def validate_stream_source(source_url: str) -> str:
    clean = (source_url or "").strip()
    if not clean or len(clean) > 1024:
        raise ValueError("Stream source must be 1..1024 characters")
    if clean.startswith("-"):
        raise ValueError("Stream source must not start with '-'")
    for ch in clean:
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise ValueError("Stream source contains control characters")
    return clean


def parse_camera_cli_spec(
    raw_spec: str,
    *,
    locations: dict[str, str] | None = None,
    labels: dict[str, str] | None = None,
    sample_fps: float = 0.5,
) -> CameraStreamSpec:
    if "=" not in raw_spec:
        raise ValueError(f"Expected <camera_id>=<rtsp_or_file_path>, got {raw_spec!r}")
    raw_id, raw_src = raw_spec.split("=", 1)
    cid = validate_camera_id(raw_id)
    src = validate_stream_source(raw_src)
    loc = ((locations or {}).get(cid) or cid).strip()
    lbl = ((labels or {}).get(cid) or cid).strip()
    fps = max(0.05, min(5.0, float(sample_fps)))
    return CameraStreamSpec(
        camera_id=cid,
        source_url=src,
        location=loc,
        label=lbl,
        sample_fps=fps,
    )


def extract_mjpeg_frames(accumulator: bytearray) -> list[bytes]:
    """Drain complete JPEG (`FF D8 ... FF D9`) frames from a byte accumulator."""
    frames: list[bytes] = []
    while True:
        soi = accumulator.find(b"\xff\xd8")
        if soi < 0:
            if len(accumulator) > 2:
                del accumulator[:-2]
            break
        if soi > 0:
            del accumulator[:soi]
        eoi = accumulator.find(b"\xff\xd9", 2)
        if eoi < 0:
            if len(accumulator) > MAX_STREAM_ACCUMULATOR_BYTES:
                accumulator.clear()
            break
        end_idx = eoi + 2
        if end_idx >= 256:
            frames.append(bytes(accumulator[:end_idx]))
        del accumulator[:end_idx]
    return frames


class CameraStreamSupervisor:
    """Background `ffmpeg` frame grabber feeding `SpatialMemoryHub`."""

    def __init__(
        self,
        hub: SpatialMemoryHub,
        specs: list[CameraStreamSpec],
        *,
        patrol_interval_sec: float = 15.0,
    ) -> None:
        self._hub = hub
        self._specs = list(specs)
        self._patrol_interval_sec = max(2.0, float(patrol_interval_sec))
        self._stop_evt = threading.Event()
        self._threads: list[threading.Thread] = []
        self._procs_lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

        for sp in self._specs:
            self._hub.register_camera(sp.camera_id, location=sp.location, label=sp.label)

    def start(self) -> None:
        if not self._specs:
            return
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg is required for live --camera streams but was not found on PATH")
        for sp in self._specs:
            th = threading.Thread(
                target=self._run_single_stream,
                args=(ffmpeg_bin, sp),
                name=f"office-cam-{sp.camera_id}",
                daemon=True,
            )
            self._threads.append(th)
            th.start()

    def stop(self) -> None:
        self._stop_evt.set()
        with self._procs_lock:
            procs = list(self._procs.values())
            self._procs.clear()
        for proc in procs:
            self._terminate_proc(proc)
        for th in self._threads:
            th.join(timeout=3.0)
        self._threads.clear()

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def _build_ffmpeg_cmd(self, ffmpeg_bin: str, spec: CameraStreamSpec) -> list[str]:
        cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error"]
        src_low = spec.source_url.lower()
        if src_low.startswith(("rtsp://", "rtsps://")):
            cmd.extend(["-fflags", "nobuffer", "-flags", "low_delay", "-rtsp_transport", "tcp"])
        elif not src_low.startswith(("http://", "https://")) and Path(spec.source_url).expanduser().is_file():
            cmd.extend(["-re", "-stream_loop", "-1"])
        cmd.extend(
            [
                "-i",
                spec.source_url,
                "-an",
                "-vf",
                f"fps={spec.sample_fps:.3f}",
                "-q:v",
                "3",
                "-f",
                "mjpeg",
                "-flush_packets",
                "1",
                "-",
            ]
        )
        return cmd

    def _run_single_stream(self, ffmpeg_bin: str, spec: CameraStreamSpec) -> None:
        last_vlm_mono = 0.0
        while not self._stop_evt.is_set():
            cmd = self._build_ffmpeg_cmd(ffmpeg_bin, spec)
            proc: subprocess.Popen[bytes] | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                )
                with self._procs_lock:
                    self._procs[spec.camera_id] = proc
                acc = bytearray()
                assert proc.stdout is not None
                while not self._stop_evt.is_set():
                    chunk = proc.stdout.read(16384)
                    if not chunk:
                        break
                    acc.extend(chunk)
                    for jpg in extract_mjpeg_frames(acc):
                        now_m = time.monotonic()
                        should_vlm = self._hub.has_vlm and (
                            (now_m - last_vlm_mono) >= self._patrol_interval_sec
                        )
                        self._hub.ingest_camera_frame(
                            spec.camera_id,
                            jpg,
                            location=spec.location,
                            label=spec.label,
                            analyze_with_vlm=should_vlm,
                        )
                        if should_vlm:
                            last_vlm_mono = now_m
            except Exception:
                pass
            finally:
                self._hub.frames.mark_disconnected(spec.camera_id)
                with self._procs_lock:
                    self._procs.pop(spec.camera_id, None)
                if proc is not None:
                    self._terminate_proc(proc)
                    if proc.stdout is not None:
                        try:
                            proc.stdout.close()
                        except Exception:
                            pass
            if not self._stop_evt.is_set():
                self._stop_evt.wait(2.0)

    def __enter__(self) -> CameraStreamSupervisor:
        self.start()
        return self

    def __exit__(self, *unused: Any) -> None:
        self.stop()
