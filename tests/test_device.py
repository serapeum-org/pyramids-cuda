"""Device probing degrades gracefully without a GPU."""

from __future__ import annotations

import builtins
import sys
import types

from pyramids_cuda import _device


def test_is_available_is_a_bool():
    """Never raises; always a bool."""
    assert isinstance(_device.is_available(), bool)


def test_device_count_non_negative():
    """Never raises; never negative."""
    assert _device.device_count() >= 0


def test_device_name_type():
    """A str on a device, None when unreadable/absent — never an exception."""
    name = _device.device_name()
    assert name is None or isinstance(name, str)


def test_count_and_availability_agree():
    """`is_available()` is true exactly when at least one device is counted."""
    assert _device.is_available() == (_device.device_count() > 0)


def test_no_cupy_reports_no_device(monkeypatch):
    """With CuPy reported absent, every probe takes the graceful no-GPU path."""
    monkeypatch.setattr(_device, "_cupy_installed", lambda: False)
    assert _device.is_available() is False
    assert _device.device_count() == 0
    assert _device.device_name() is None


def _block_cupy_import(monkeypatch):
    """Make `import cupy` raise while leaving every other import alone."""
    real_import = builtins.__import__

    def _no_cupy(name, *args, **kwargs):
        if name == "cupy" or name.startswith("cupy."):
            raise ImportError("blocked for the test")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(builtins, "__import__", _no_cupy)


def test_probes_degrade_when_the_cupy_import_fails(monkeypatch):
    """With CuPy reported installed but unimportable, every probe takes its except arm.

    This is the path a CuPy-installed, GPU-less runner takes: `_cupy_installed()` is True, so the
    short-circuit above the `try` does not fire, and the body raises instead of returning.
    """
    monkeypatch.setattr(_device, "_cupy_installed", lambda: True)
    _block_cupy_import(monkeypatch)
    assert _device.is_available() is False
    assert _device.device_count() == 0
    assert _device.device_name() is None


def test_probes_degrade_when_the_runtime_raises(monkeypatch):
    """A driver/runtime error is reported as "no device", not raised.

    Mirrors cudaErrorNoDevice, which CuPy raises from `getDeviceCount()` on a machine with the
    runtime installed and no usable card, rather than returning 0.
    """

    class _Boom(Exception):
        pass

    def _raise(*args, **kwargs):
        raise _Boom("cudaErrorNoDevice: no CUDA-capable device is detected")

    fake_runtime = types.SimpleNamespace(
        getDeviceCount=_raise, getDeviceProperties=_raise
    )
    fake_cupy = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=fake_runtime))
    monkeypatch.setattr(_device, "_cupy_installed", lambda: True)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    assert _device.is_available() is False
    assert _device.device_count() == 0
    assert _device.device_name() is None


def test_cupy_installed_is_false_when_find_spec_raises(monkeypatch):
    """A ModuleNotFoundError out of `find_spec` means "absent", not an error.

    find_spec raises rather than returning None when a parent package is itself missing.
    """
    monkeypatch.setattr(
        _device.importlib.util,
        "find_spec",
        lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)),
    )
    assert _device._cupy_installed() is False
