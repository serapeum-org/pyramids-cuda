"""Shared pytest configuration for pyramids-cuda.

Auto-applies the GPU skip to `@pytest.mark.gpu` / `@pytest.mark.parity` tests when no CUDA device is
present, and keeps `live` network tests opt-in. Mirrors pyramids-lazy's collection hook, trimmed to
this repo's two concerns.
"""

from __future__ import annotations

import re

import pytest

from tests._marks import GPU_MARKERS


def pytest_collection_modifyitems(config, items):
    """Auto-apply the GPU skip for any `@pytest.mark.gpu` / `@pytest.mark.parity` tag.

    A test tagged `gpu` (or `parity`, which needs a device for the CPU-vs-GPU comparison) picks up
    the `requires_gpu` skip during collection, so it runs where a device exists and skips cleanly
    where none does. Hand-applied skips are preserved — this only adds.

    `live` tests hit real external services; they stay opt-in, run only when `live` is named as a
    whole token in the `-m` expression (a word-boundary match, so `deliverable` cannot disable the
    guard).
    """
    for item in items:
        for marker_name, skip_marker in GPU_MARKERS.items():
            if marker_name in item.keywords:
                item.add_marker(skip_marker)

    markexpr = config.option.markexpr or ""
    if not re.search(r"\blive\b", markexpr):
        skip_live = pytest.mark.skip(reason="live network test; run it with `-m live`")
        for item in items:
            if "live" in item.keywords:
                item.add_marker(skip_live)
