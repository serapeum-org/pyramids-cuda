"""CUDA device probing — is a usable NVIDIA GPU present, and what is it?

These functions degrade gracefully: with CuPy absent, or present but with no CUDA device (or a
driver/runtime error), they report "no GPU" rather than raising. That is what lets the package import
and its CPU-only tests run on CI, which has no GPU, while the same functions light up on a developer
box with a card. They are the backend's ``is_available`` gate and the benchmark/parity harness's
device report.
"""

from __future__ import annotations

import importlib.util


def _cupy_installed() -> bool:
    """Return whether ``cupy`` is importable, without importing it.

    Catches everything on purpose. This runs OUTSIDE the ``try`` blocks in the three probes below, so
    anything escaping here escapes functions documented never to raise. ``find_spec`` returns None for
    an absent top-level name, but it raises ``ValueError`` when ``sys.modules`` holds a ``cupy`` entry
    with no ``__spec__`` — which a partially initialised or stubbed import leaves behind.
    """
    try:
        return importlib.util.find_spec("cupy") is not None
    except Exception:  # noqa: BLE001 - a failed lookup means "not usable", never a raise
        return False


def is_available() -> bool:
    """Return whether a usable CUDA device is present.

    True only when CuPy is installed AND the CUDA runtime reports at least one device. Any failure
    (CuPy absent, no driver, no device, a runtime error) is reported as False, never raised, so a
    caller can gate on this on a machine with no GPU.

    Returns:
        True iff at least one CUDA device is usable through CuPy.

    Examples:
        - The answer is always a plain bool, on a GPU box or a CI runner without one:
            ```python
            >>> from pyramids_cuda._device import is_available
            >>> isinstance(is_available(), bool)
            True

            ```
    """
    if not _cupy_installed():
        return False
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # noqa: BLE001 - any driver/runtime error means "no usable device"
        return False


def device_count() -> int:
    """Return the number of usable CUDA devices (0 when none, or CuPy/driver is absent).

    Returns:
        The CUDA device count, or 0 on any failure.

    Examples:
        - Never negative, and 0 where there is no GPU:
            ```python
            >>> from pyramids_cuda._device import device_count
            >>> device_count() >= 0
            True

            ```
    """
    if not _cupy_installed():
        return 0
    try:
        import cupy

        return int(cupy.cuda.runtime.getDeviceCount())
    except Exception:  # noqa: BLE001 - any driver/runtime error means "no usable device"
        return 0


def device_name(index: int = 0) -> str | None:
    """Return the name of CUDA device ``index``, or None when it cannot be read.

    Args:
        index: The device ordinal.

    Returns:
        The device name (e.g. ``"NVIDIA GeForce RTX 3060 Ti"``), or None when CuPy/the driver is
        absent or the index is out of range.
    """
    if not _cupy_installed():
        return None
    try:
        import cupy

        props = cupy.cuda.runtime.getDeviceProperties(index)
        name = props["name"]
        return name.decode() if isinstance(name, bytes) else str(name)
    except Exception:  # noqa: BLE001 - any driver/runtime error means "unreadable"
        return None
