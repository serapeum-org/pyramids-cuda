"""pyramids-cuda: the CUDA / GPU compute backend for pyramids.

This package implements the GPU-backend contract that ``pyramids-core`` will publish and registers it
under the ``pyramids.gpu_backend`` entry-point group (Option B — a seam separate from the lazy/dask
``pyramids.compute_backend`` group). Installing ``pyramids-cuda`` alongside ``pyramids-core``, with a
``[cuda12]`` / ``[cuda11]`` extra for the CuPy runtime, lets core offload its compute-bound kernels
(large-raster focal/terrain, the ``sens_slope`` / ``mann_kendall`` / ``harmonic`` cube reductions) to
an NVIDIA GPU — without CuPy or any CUDA dependency entering a bare ``pyramids-core`` install.

Discovery works two ways, both resolving to the same singleton :data:`backend`:

* the ``pyramids.gpu_backend`` entry point (``pyramids_cuda.backend:backend``), the path core
  prefers; and
* :func:`get_gpu_backend`, the first-party fallback core calls by name when no entry point is
  registered (e.g. an editable checkout on ``PYTHONPATH`` with no installed metadata).

See ``pyramids-core/planning/cuda/feasibility.md`` for the applicability analysis, the Option-B seam
design, and the benchmark-first sequencing this repo follows.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _get_version

from pyramids_cuda._device import is_available as is_gpu_available
from pyramids_cuda.backend import CudaGpuBackend, backend

__all__ = [
    "CudaGpuBackend",
    "backend",
    "get_gpu_backend",
    "is_gpu_available",
]


try:
    __version__ = _get_version("pyramids-cuda")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"


def get_gpu_backend() -> CudaGpuBackend:
    """Return the singleton GPU backend (core's first-party fallback entry point).

    core's future ``require_gpu_backend`` will call this by name when no backend is registered on the
    ``pyramids.gpu_backend`` entry-point group, so the plugin is usable from a bare checkout on
    ``PYTHONPATH`` as well as from an installed distribution.

    Returns:
        The singleton :class:`~pyramids_cuda.backend.CudaGpuBackend`.
    """
    return backend
