"""Device probing degrades gracefully without a GPU."""

from __future__ import annotations

import builtins
import sys
import types

import pytest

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

    Covers a CuPy install that is present to `find_spec` but broken on import. A GPU-less CI runner
    with a working CuPy fails later instead, inside the runtime call — see the test below.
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
    """Any error out of `find_spec` means "absent", not an error to propagate.

    `find_spec("cupy")` returns None for an absent top-level name rather than raising, so this arm is
    reached only when the lookup itself fails — see the ValueError case below for the reachable one.
    """
    monkeypatch.setattr(
        _device.importlib.util,
        "find_spec",
        lambda name: (_ for _ in ()).throw(ModuleNotFoundError(name)),
    )
    assert _device._cupy_installed() is False


def test_probes_never_raise_when_sys_modules_holds_a_spec_less_cupy(monkeypatch):
    """A spec-less `sys.modules["cupy"]` must not break the probes' never-raises contract.

    `find_spec` raises `ValueError: cupy.__spec__ is not set` for such an entry, and
    `_cupy_installed()` is called OUTSIDE the try blocks in all three probes, so a narrow catch there
    propagates out of functions documented never to raise.
    """
    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(cuda=None))
    assert _device._cupy_installed() is False
    assert _device.is_available() is False
    assert _device.device_count() == 0
    assert _device.device_name() is None


@pytest.mark.gpu
def test_device_name_is_none_past_the_last_device():
    """An out-of-range ordinal reads as None, which is `device_name`'s documented contract.

    Needs a real device: without one every ordinal returns None and the test cannot tell the
    in-range answer from the out-of-range one.
    """
    count = _device.device_count()
    assert isinstance(_device.device_name(count - 1), str)
    assert _device.device_name(count) is None
    assert _device.device_name(-1) is None
