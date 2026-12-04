"""Device probing degrades gracefully without a GPU."""

from __future__ import annotations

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
