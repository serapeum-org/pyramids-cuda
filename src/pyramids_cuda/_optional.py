"""Branded guard for this backend's optional CUDA dependency (CuPy).

The GPU kernels need CuPy, which is NOT a hard dependency: its wheels are CUDA-version- and
platform-specific (NVIDIA-only), so a hard requirement would make ``pip install pyramids-cuda`` fail
on every machine without a matching CUDA runtime. CuPy therefore ships in this distribution's
``[cuda12]`` / ``[cuda11]`` extras and is imported through the guard below, so a bare install imports
cleanly and a GPU call raises a branded "install the extra" hint rather than a raw ``ImportError``.
"""

from __future__ import annotations

from types import ModuleType


class CudaExtraNotInstalled(ModuleNotFoundError):
    """CuPy (one of this backend's ``[cuda*]`` extras) is not installed.

    Subclasses :class:`ModuleNotFoundError`, not just :class:`ImportError`, deliberately. Tooling
    treats the two differently: :func:`pytest.importorskip` skips on ``ModuleNotFoundError`` and
    **re-raises** every other ``ImportError`` so a real breakage is never swallowed, and plenty of
    library code guards optional imports with ``except ModuleNotFoundError``. Raising a plain
    ``ImportError`` here would therefore turn "this extra is not installed" into a hard error for
    every such caller. Being a ``ModuleNotFoundError`` keeps those callers working while the message
    stays branded.
    """


_CUDA_INSTALL = (
    "Install the CUDA runtime for the GPU backend with the extra matching your NVIDIA driver:\n"
    "  - CUDA 12.x / 13.x: pip install 'pyramids-cuda[cuda12]'\n"
    "  - CUDA 11.x:        pip install 'pyramids-cuda[cuda11]'"
)


def cuda_hint(lead: str) -> str:
    """Compose the install hint for this distribution's ``[cuda*]`` extras.

    Args:
        lead: The sentence naming the operation that needed CuPy, ending in a period.

    Returns:
        The lead followed by the two-line install block.

    Examples:
        - The lead is kept verbatim and both extras are named as the remedy:
            ```python
            >>> from pyramids_cuda._optional import cuda_hint
            >>> hint = cuda_hint("The GPU focal filter requires 'cupy'.")
            >>> hint.startswith("The GPU focal filter requires 'cupy'.")
            True
            >>> "pyramids-cuda[cuda12]" in hint
            True

            ```
    """
    return f"{lead} {_CUDA_INSTALL}"


def import_cupy() -> ModuleType:
    """Import and return ``cupy``, or raise a branded :class:`CudaExtraNotInstalled`.

    Returns:
        The imported ``cupy`` module.

    Raises:
        CudaExtraNotInstalled: When ``cupy`` is not installed, naming the ``[cuda12]`` / ``[cuda11]``
            extras. A ``ModuleNotFoundError`` subclass, so optional-import guards and
            :func:`pytest.importorskip` keep treating it as "absent" rather than "broken".
    """
    try:
        import cupy as module
    except ImportError as exc:
        raise CudaExtraNotInstalled(
            cuda_hint("The GPU compute path requires the optional 'cupy' dependency.")
        ) from exc
    return module
