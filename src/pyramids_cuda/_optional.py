"""Branded guard for CuPy, this backend's GPU runtime.

CuPy is a main dependency (``cupy-cuda12x``), so ``pip install pyramids-cuda`` normally brings a
working GPU path with it. Its requirement carries a PEP 508 marker, though, because the wheels do not
exist everywhere: none for macOS, none for win-arm64, and none past cp314. There the package still
installs and imports — CuPy is simply absent. No kernel calls this guard yet; it is the seam the GPU
kernels will import through, so that when they land a missing CuPy surfaces as a branded hint naming the
wheel rather than a raw ``ImportError``. It also covers an environment where CuPy was removed, or a
CUDA 11 wheel swap that went wrong.
"""

from __future__ import annotations

from types import ModuleType


class CudaExtraNotInstalled(ModuleNotFoundError):
    """CuPy, this backend's GPU runtime, is not installed.

    Subclasses :class:`ModuleNotFoundError`, not just :class:`ImportError`, deliberately. Tooling
    treats the two differently: :func:`pytest.importorskip` skips on ``ModuleNotFoundError`` and
    **re-raises** every other ``ImportError`` so a real breakage is never swallowed, and plenty of
    library code guards optional imports with ``except ModuleNotFoundError``. Raising a plain
    ``ImportError`` here would therefore turn "this extra is not installed" into a hard error for
    every such caller. Being a ``ModuleNotFoundError`` keeps those callers working while the message
    stays branded.
    """


_CUDA_INSTALL = (
    "Install the CuPy wheel matching your NVIDIA driver:\n"
    "  - CUDA 12.x / 13.x: pip install 'cupy-cuda12x>=13'\n"
    "  - CUDA 11.x:        pip install 'cupy-cuda11x>=13'\n"
    "No CuPy wheel exists for macOS, win-arm64 or Python 3.15+, where the GPU path is unavailable."
)


def cuda_hint(lead: str) -> str:
    """Compose the hint naming the CuPy wheel to install.

    Args:
        lead: The sentence naming the operation that needed CuPy, ending in a period.

    Returns:
        The lead followed by the install block.

    Examples:
        - The lead is kept verbatim and both CuPy wheels are named as the remedy:
            ```python
            >>> from pyramids_cuda._optional import cuda_hint
            >>> hint = cuda_hint("The GPU focal filter requires 'cupy'.")
            >>> hint.startswith("The GPU focal filter requires 'cupy'.")
            True
            >>> "cupy-cuda12x" in hint and "cupy-cuda11x" in hint
            True

            ```
    """
    return f"{lead} {_CUDA_INSTALL}"


def import_cupy() -> ModuleType:
    """Import and return ``cupy``, or raise a branded :class:`CudaExtraNotInstalled`.

    Returns:
        The imported ``cupy`` module.

    Raises:
        CudaExtraNotInstalled: When ``cupy`` is not installed, naming the wheel to install. A
            ``ModuleNotFoundError`` subclass, so optional-import guards and
            :func:`pytest.importorskip` keep treating it as "absent" rather than "broken".
    """
    try:
        import cupy as module
    except ImportError as exc:
        raise CudaExtraNotInstalled(
            cuda_hint(
                "The GPU compute path requires 'cupy', which is not installed here."
            )
        ) from exc
    return module


def import_cupyx_ndimage() -> ModuleType:
    """Import and return ``cupyx.scipy.ndimage``, or raise a branded :class:`CudaExtraNotInstalled`.

    The GPU image-filter module (``uniform_filter`` and friends) the focal kernels run on. Imported
    lazily through this seam for the same reason as :func:`import_cupy`: it lives in the CuPy wheel,
    which does not exist on every platform, so importing it at module top would break ``import
    pyramids_cuda.backend`` on a GPU-less machine — exactly where the package must keep importing.

    Returns:
        The imported ``cupyx.scipy.ndimage`` module.

    Raises:
        CudaExtraNotInstalled: When CuPy is not installed, naming the wheel to install. A
            ``ModuleNotFoundError`` subclass, so optional-import guards keep treating it as "absent".
    """
    try:
        from cupyx.scipy import ndimage as module
    except ImportError as exc:
        raise CudaExtraNotInstalled(
            cuda_hint(
                "The GPU focal filter requires 'cupy', which is not installed here."
            )
        ) from exc
    return module


def import_cupyx_special() -> ModuleType:
    """Import and return ``cupyx.scipy.special``, or raise a branded :class:`CudaExtraNotInstalled`.

    The GPU special-functions module (``erfc`` and friends) the Mann-Kendall kernel uses for its
    normal-tail p-value. Imported lazily through this seam for the same reason as
    :func:`import_cupy`: it lives in the CuPy wheel, which does not exist on every platform, so a
    module-top import would break ``import pyramids_cuda.backend`` on a GPU-less machine.

    Returns:
        The imported ``cupyx.scipy.special`` module.

    Raises:
        CudaExtraNotInstalled: When CuPy is not installed, naming the wheel to install. A
            ``ModuleNotFoundError`` subclass, so optional-import guards keep treating it as "absent".
    """
    try:
        from cupyx.scipy import special as module
    except ImportError as exc:
        raise CudaExtraNotInstalled(
            cuda_hint(
                "The GPU cube reductions require 'cupy', which is not installed here."
            )
        ) from exc
    return module
