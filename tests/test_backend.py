"""The backend singleton and the entry-point contract.

CPU-only: these assert the handshake and the graceful no-GPU behaviour, so they run on CI. The GPU
kernels get their own `@pytest.mark.gpu` tests as each lands.
"""

from __future__ import annotations

import importlib.metadata

import pytest

import pyramids_cuda
from pyramids_cuda import _device
from pyramids_cuda.backend import API_VERSION, CudaGpuBackend, backend


def test_backend_is_the_singleton():
    """`get_gpu_backend()` returns the module-level singleton, a `CudaGpuBackend`."""
    assert pyramids_cuda.get_gpu_backend() is backend
    assert isinstance(backend, CudaGpuBackend)


def test_api_version_is_a_positive_int():
    """The handshake value is a plain positive int (not a bool), as core's resolver will require."""
    assert isinstance(backend.api_version, int)
    assert not isinstance(backend.api_version, bool)
    assert backend.api_version == API_VERSION >= 1


def test_is_available_returns_bool_without_a_gpu():
    """`is_available()` never raises and is a bool, so core can gate on it on a GPU-less machine."""
    assert isinstance(backend.is_available(), bool)


def test_device_info_shape():
    """`device_info()` is JSON-friendly and consistent: no device => not available, zero count."""
    info = backend.device_info()
    assert set(info) == {"available", "device_count", "device_name"}
    assert isinstance(info["available"], bool)
    assert isinstance(info["device_count"], int) and info["device_count"] >= 0
    if not info["available"]:
        assert info["device_count"] == 0
        assert info["device_name"] is None


def test_entry_point_registered_under_gpu_backend_group():
    """The installed distribution advertises `cuda` on the `pyramids.gpu_backend` group.

    This is the socket core's `require_gpu_backend` will resolve. Loading the entry point must hand
    back the same singleton.
    """
    eps = importlib.metadata.entry_points(group="pyramids.gpu_backend")
    names = {ep.name for ep in eps}
    assert "cuda" in names, f"pyramids.gpu_backend group has {names!r}"
    loaded = next(ep for ep in eps if ep.name == "cuda").load()
    assert loaded is backend


@pytest.mark.gpu
def test_is_available_true_on_a_real_device():
    """On a machine with a CUDA device, the gate is actually on (skipped where none exists)."""
    assert backend.is_available() is True
    assert backend.device_info()["device_count"] >= 1


def test_public_names_all_resolve():
    """Every name `__all__` advertises is actually importable from the package."""
    missing = [
        name for name in pyramids_cuda.__all__ if not hasattr(pyramids_cuda, name)
    ]
    assert not missing, (
        f"__all__ advertises names the package does not define: {missing}"
    )


def test_is_gpu_available_is_the_device_probe():
    """The public alias is the device probe itself, not a copy that can drift from it."""
    assert pyramids_cuda.is_gpu_available is _device.is_available
    assert isinstance(pyramids_cuda.is_gpu_available(), bool)


def test_version_is_resolved_from_installed_metadata():
    """`__version__` comes from the distribution, so it is never the "unknown" fallback here."""
    assert isinstance(pyramids_cuda.__version__, str)
    assert pyramids_cuda.__version__
    assert pyramids_cuda.__version__ != "unknown"
