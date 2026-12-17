#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Fetch and verify Chronos models from Hugging Face or ModelScope with local shard hard-linking."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from office_hub_core.model_cache import DEFAULT_MODEL_ID, prepare_model_cache  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download and SHA-256 verify Chronos models from Hugging Face (default), "
            "ModelScope (CHRONOS_MODEL_MIRROR=modelscope), or CHRONOS_MODEL_BASE_URL."
        )
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help=f"Model ID or slug (repeatable; defaults to {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(Path.home() / ".cache" / "chronos" / "models"),
        help="Destination model cache directory.",
    )
    parser.add_argument(
        "--reuse-weights-from",
        action="append",
        default=[],
        help="Optional local directory to hard-link verified weight shards from.",
    )
    parser.add_argument(
        "--no-local-cache",
        action="store_true",
        help="Disable automatic weight shard lookup in ~/.cache.",
    )
    args = parser.parse_args()

    models = args.model or [DEFAULT_MODEL_ID]
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    donors = [Path(p).expanduser().resolve() for p in args.reuse_weights_from]

    for model_id in models:
        ref = prepare_model_cache(
            model_id,
            cache_dir=cache_dir,
            reuse_weights_from=donors,
            use_default_local_caches=not args.no_local_cache,
        )
        print(f"[ready] {ref.model_id} -> {ref.model_dir} ({len(ref.verified_files)} files verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
