# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 AtomGradient. All rights reserved.
"""Chronos Office Hub — multi-camera spatial memory and local Q&A sample."""

from .demo_assets import (
    CameraFrameStore,
    DEMO_CAMERAS,
    DEMO_STREAM_STEPS,
    DEMO_VERIFICATION_QUESTIONS,
    render_demo_png,
)
from .engine import SpatialMemoryHub
from .model_cache import DEFAULT_MODEL_ID, prepare_model_cache
from .server import create_office_http_server

__all__ = [
    "CameraFrameStore",
    "DEMO_CAMERAS",
    "DEMO_STREAM_STEPS",
    "DEMO_VERIFICATION_QUESTIONS",
    "DEFAULT_MODEL_ID",
    "SpatialMemoryHub",
    "create_office_http_server",
    "prepare_model_cache",
    "render_demo_png",
]
