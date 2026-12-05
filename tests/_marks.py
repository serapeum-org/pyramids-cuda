"""Optional-dependency probes and the GPU skip condition — one source of truth.

The `gpu` marker tags a test that needs a real CUDA device. It is skipped (not failed) when no device
is present — the case on CI and on any machine without an NVIDIA card — and selected/deselected with
`-m gpu` / `-m "not gpu"`. This is a RUNTIME capability skip (is there a device?), deliberately not an
env-var gate (the project's convention is markers only), and not a missing-dependency silent skip:
when CuPy and a device are present, the test runs.
"""

from __future__ import annotations

import pytest

from pyramids_cuda import _device

HAS_GPU = _device.is_available()

# Skip a GPU-marked test when no CUDA device is usable. Applied by the collection hook in
# `tests/conftest.py` to every `@pytest.mark.gpu` / `@pytest.mark.parity` test.
requires_gpu = pytest.mark.skipif(
    not HAS_GPU,
    reason="no usable CUDA device (needs an NVIDIA GPU and a platform with a CuPy wheel)",
)

# Marker-name → skip-decorator mapping consumed by the collection hook.
GPU_MARKERS: dict[str, pytest.MarkDecorator] = {
    "gpu": requires_gpu,
    "parity": requires_gpu,
}
