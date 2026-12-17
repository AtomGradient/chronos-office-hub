# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Anonymous Hugging Face / ModelScope model cache helper with verified local weight hard-linking."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from chronos_learn import PretrainedModelRef, from_pretrained, load_model_catalog
from chronos_learn import hub as _chronos_hub

DEFAULT_MODEL_ID = "AtomGradient/Qwen3.5-Chronos-0.8B-4bit"
HF_BASE_URL = "https://huggingface.co/AtomGradient"
MODELSCOPE_BASE_URL = "https://modelscope.cn/models/AtomGradIent"
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,126}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_HOST_RE = re.compile(r"^[A-Za-z0-9.-]+(?::[1-9][0-9]{0,4})?$")
_LOOPBACK_HOST_RE = re.compile(r"^(?:127\.0\.0\.1|localhost)(?::[1-9][0-9]{0,4})?$")
_PRIVATE_IPV4_RE = re.compile(
    r"^(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|169\.254\.\d{1,3}\.\d{1,3})$"
)


def validate_model_base_url(raw_url: str) -> str:
    trimmed = str(raw_url).strip().rstrip("/")
    if not trimmed or len(trimmed) > 512 or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in trimmed):
        raise ValueError("CHRONOS_MODEL_BASE_URL must be a non-empty URL <= 512 chars")
    parsed = urllib.parse.urlsplit(trimmed)
    if parsed.username or parsed.password or "@" in parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("CHRONOS_MODEL_BASE_URL must not contain credentials, query, or fragment")
    hostname = (parsed.hostname or "").lower()
    if not hostname or _PRIVATE_IPV4_RE.match(hostname):
        raise ValueError("CHRONOS_MODEL_BASE_URL host is invalid or a private LAN IP")
    if parsed.scheme == "https":
        if not _SAFE_HOST_RE.match(parsed.netloc):
            raise ValueError("CHRONOS_MODEL_BASE_URL has an invalid https host")
        return trimmed
    if parsed.scheme == "http":
        if not _LOOPBACK_HOST_RE.match(parsed.netloc):
            raise ValueError("http:// CHRONOS_MODEL_BASE_URL is only allowed for loopback (127.0.0.1 / localhost)")
        return trimmed
    raise ValueError("CHRONOS_MODEL_BASE_URL must use https:// or loopback http://")


def resolve_model_base_url(env: Mapping[str, str] | None = None) -> tuple[str, str, bool]:
    """Return `(base_url, source_label, is_custom_base_url)` from environment."""
    env_map = os.environ if env is None else env
    explicit_base = env_map.get("CHRONOS_MODEL_BASE_URL", "").strip()
    if explicit_base:
        return validate_model_base_url(explicit_base), "custom_base_url", True
    raw_mirror = env_map.get("CHRONOS_MODEL_MIRROR", "").strip()
    mirror = raw_mirror.lower() if raw_mirror else "huggingface"
    if mirror == "huggingface":
        return HF_BASE_URL, "huggingface", False
    if mirror == "modelscope":
        return MODELSCOPE_BASE_URL, "modelscope", False
    raise ValueError(
        f"Unsupported CHRONOS_MODEL_MIRROR={raw_mirror!r} (expected 'huggingface' or 'modelscope')"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _download_atomic(url: str, dst: Path, *, timeout: float = 180.0) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "chronos-office-hub/0.6.16"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _resolve_safe_relpath(dest_dir: Path, rel_name: str) -> Path:
    if not isinstance(rel_name, str) or not rel_name or "\x00" in rel_name:
        raise ValueError(f"Invalid manifest filename: {rel_name!r}")
    norm = rel_name.replace("\\", "/")
    rel_path = Path(norm)
    if norm.startswith("/") or rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"Unsafe relative path in manifest: {rel_name!r}")
    base = dest_dir.resolve()
    target = (base / rel_path).resolve(strict=False)
    if target != base and base not in target.parents:
        raise ValueError(f"Path escapes destination directory: {rel_name!r}")
    return dest_dir / rel_path


def _parse_manifest_entries(manifest: dict[str, Any]) -> list[tuple[str, str, int | None]]:
    files = manifest.get("files", [])
    items: list[tuple[str, str, int | None]] = []
    if isinstance(files, list):
        for entry in files:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name") or entry.get("path") or entry.get("filename")
            sha = str(entry.get("sha256") or "").strip().lower()
            raw_bytes = entry.get("bytes") if isinstance(entry.get("bytes"), int) else None
            if name and _HEX64_RE.match(sha):
                items.append((str(name), sha, raw_bytes))
    elif isinstance(files, dict):
        for name, meta in files.items():
            sha = str(meta.get("sha256") if isinstance(meta, dict) else meta).strip().lower()
            raw_bytes = (
                meta.get("bytes")
                if isinstance(meta, dict) and isinstance(meta.get("bytes"), int)
                else None
            )
            if name and _HEX64_RE.match(sha):
                items.append((str(name), sha, raw_bytes))
    return items


def _find_matching_local_weight_shard(
    donor_roots: list[Path],
    slug: str,
    rel_name: str,
    expected_sha256: str,
    expected_bytes: int | None,
    dst_dev: int,
) -> Path | None:
    filename = Path(rel_name).name
    slug_aliases = [slug]
    alt_slug = slug.replace("-Chronos-", "-")
    if alt_slug != slug:
        slug_aliases.append(alt_slug)

    fast_candidates: list[Path] = []
    for root in donor_roots:
        if not root.exists():
            continue
        for alias in slug_aliases:
            fast_candidates.append(root / alias / rel_name)
            fast_candidates.append(root / alias / filename)
            fast_candidates.append(root / f"models--AtomGradient--{alias}" / "blobs" / expected_sha256)
        fast_candidates.append(root / "blobs" / expected_sha256)
        fast_candidates.extend(sorted(root.glob(f"models--*/blobs/{expected_sha256}")))

    checked: set[Path] = set()

    def _verify(cand: Path) -> Path | None:
        try:
            real = cand.resolve(strict=True)
        except OSError:
            return None
        if real in checked or not real.is_file():
            return None
        checked.add(real)
        try:
            st = real.stat()
        except OSError:
            return None
        if st.st_dev != dst_dev:
            return None
        if expected_bytes is not None and expected_bytes > 0 and st.st_size != expected_bytes:
            return None
        if sha256_file(real) == expected_sha256:
            return real
        return None

    for cand in fast_candidates:
        hit = _verify(cand)
        if hit is not None:
            return hit

    for root in donor_roots:
        if not root.exists():
            continue
        if root.name == "hub" and ((root / "blobs").is_dir() or any(root.glob("models--*"))):
            continue
        for cand in root.rglob(filename):
            hit = _verify(cand)
            if hit is not None:
                return hit
    return None


def _ensure_shared_release_companion(
    cache_root: Path,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    env_map = os.environ if env is None else env
    catalog = load_model_catalog()
    shared_meta: dict[str, Any] | None = None
    for val in catalog.values():
        if isinstance(val, dict) and isinstance(val.get("filename"), str) and isinstance(val.get("sha256"), str):
            if _HEX64_RE.match(val["sha256"].strip().lower()):
                shared_meta = val
                break
    if shared_meta is None:
        return False
    filename = Path(shared_meta["filename"]).name
    expected_sha = shared_meta["sha256"].strip().lower()
    target = cache_root / filename
    if target.is_file() and not target.is_symlink() and sha256_file(target) == expected_sha:
        return False
    explicit_rel = env_map.get("CHRONOS_RELEASE_BASE_URL", "").strip()
    release_base = (
        validate_model_base_url(explicit_rel)
        if explicit_rel
        else str(getattr(_chronos_hub, "DEFAULT_RELEASE_BASE_URL", "")).rstrip("/")
    )
    if not release_base:
        return False
    url = f"{release_base}/{filename}"
    _download_atomic(url, target)
    actual_sha = sha256_file(target)
    if actual_sha != expected_sha:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for companion asset: expected {expected_sha}, got {actual_sha}")
    return True


def prepare_model_cache(
    model_id_or_slug: str = DEFAULT_MODEL_ID,
    *,
    cache_dir: str | Path | None = None,
    reuse_weights_from: list[str | Path] | None = None,
    use_default_local_caches: bool = True,
    quiet: bool = False,
    env: Mapping[str, str] | None = None,
) -> PretrainedModelRef:
    """Ensure `model_id_or_slug` is cached and SHA-256 verified under `cache_dir`."""
    env_map = os.environ if env is None else env
    base_url, mirror_source, is_custom_base = resolve_model_base_url(env_map)

    raw = model_id_or_slug.strip()
    slug = raw.split("/")[-1] if "/" in raw else raw
    if not _SLUG_RE.match(slug):
        raise ValueError(f"Invalid model identifier: {model_id_or_slug!r}")

    cache_root = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else (Path.home() / ".cache" / "chronos" / "models").resolve()
    )
    dest_dir = cache_root / slug
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst_dev = dest_dir.stat().st_dev

    donors: list[Path] = []
    if reuse_weights_from:
        for extra in reuse_weights_from:
            resolved = Path(extra).expanduser().resolve()
            if resolved != cache_root and resolved not in donors:
                donors.append(resolved)
    if use_default_local_caches:
        for std_dir in (
            Path.home() / ".cache" / "chronos" / "models",
            Path.home() / ".cache" / "huggingface" / "hub",
            Path.home() / ".cache" / "modelscope" / "hub",
        ):
            resolved = std_dir.expanduser().resolve()
            if resolved != cache_root and resolved not in donors:
                donors.append(resolved)

    file_url_template = f"{base_url}/{slug}/resolve/main/{{filename}}"
    mf_dst = dest_dir / "manifest.json"
    mf_url = file_url_template.format(filename="manifest.json")
    need_manifest = not (mf_dst.is_file() and not mf_dst.is_symlink())
    if need_manifest:
        if not quiet:
            print(f"[cache] Preparing model AtomGradient/{slug} (source={mirror_source})")
        try:
            _download_atomic(mf_url, mf_dst, timeout=60.0)
        except urllib.error.HTTPError as err:
            err_code = err.code
            err.close()
            if is_custom_base and err_code == 404:
                file_url_template = f"{base_url}/{slug}/{{filename}}"
                mf_url = file_url_template.format(filename="manifest.json")
                _download_atomic(mf_url, mf_dst, timeout=60.0)
            else:
                raise

    manifest = json.loads(mf_dst.read_text(encoding="utf-8"))
    entries = _parse_manifest_entries(manifest)
    if not entries:
        raise RuntimeError(f"No verifiable files listed in {mf_url}")

    linked_count = 0
    downloaded_count = 0

    for rel_name, expected_sha, expected_bytes in entries:
        target = _resolve_safe_relpath(dest_dir, rel_name)
        if target.is_file() and not target.is_symlink() and sha256_file(target) == expected_sha:
            continue

        is_weight_shard = rel_name.endswith((".safetensors", ".bin"))
        donor = (
            _find_matching_local_weight_shard(
                donors, slug, rel_name, expected_sha, expected_bytes, dst_dev
            )
            if is_weight_shard
            else None
        )
        if donor is not None and donor != target.resolve(strict=False):
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() or target.is_symlink():
                target.unlink()
            os.link(donor, target)
            if sha256_file(target) != expected_sha:
                target.unlink(missing_ok=True)
                raise RuntimeError(f"Linked shard failed SHA-256 check: {rel_name}")
            linked_count += 1
        else:
            file_url = file_url_template.format(filename=rel_name)
            try:
                _download_atomic(file_url, target, timeout=240.0)
            except urllib.error.HTTPError as err:
                err_code = err.code
                err.close()
                if is_custom_base and err_code == 404 and "/resolve/main/" in file_url_template:
                    file_url_template = f"{base_url}/{slug}/{{filename}}"
                    file_url = file_url_template.format(filename=rel_name)
                    _download_atomic(file_url, target, timeout=240.0)
                else:
                    raise
            actual_sha = sha256_file(target)
            if actual_sha != expected_sha:
                target.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 mismatch on downloaded asset: expected {expected_sha}, got {actual_sha}"
                )
            downloaded_count += 1

    if _ensure_shared_release_companion(cache_root, env=env_map):
        downloaded_count += 1

    if not quiet and (linked_count > 0 or downloaded_count > 0):
        print(
            f"[cache] Verified AtomGradient/{slug} "
            f"(source={mirror_source}, linked_local_shards={linked_count}, downloaded_files={downloaded_count})"
        )

    child_env: dict[str, str] = {"CHRONOS_CACHE_DIR": str(cache_root)}
    for fwd_key in ("CHRONOS_MODEL_BASE_URL", "CHRONOS_MODEL_MIRROR", "CHRONOS_RELEASE_BASE_URL"):
        val = env_map.get(fwd_key, "").strip()
        if val:
            child_env[fwd_key] = val

    return from_pretrained(
        slug,
        cache_dir=cache_root,
        staging_dir=None,
        allow_network=True,
        env=child_env,
    )
