"""The pyramids GPU backend: the CUDA-accelerated operations core will delegate to.

``pyramids-cuda`` registers the module-level :data:`backend` singleton under the
``pyramids.gpu_backend`` entry-point group. ``pyramids-core`` will discover it through a
``pyramids.base._gpu_backend.require_gpu_backend`` resolver (Option B — a NEW seam, parallel to the
``pyramids.compute_backend`` lazy seam, which a GPU-only backend cannot satisfy because its
``runtime_checkable`` protocol demands the full lazy surface). See
``pyramids-core/planning/cuda/feasibility.md`` §3.2.

**Status — scaffold.** The core seam does not exist yet, and no kernel ships here yet: the sequencing
(recorded in the planning doc) is (1) a local benchmark proving a kernel beats NumPy end-to-end
including the host↔device copy, then (2) core grows the ``pyramids.gpu_backend`` socket, then (3) the
greenlit kernels land here behind it. So this backend currently exposes only what is real without a
GPU or the core seam: the ``api_version`` handshake and the device-availability gate. The kernel
methods (``focal_gpu``, ``cube_reduce_gpu`` for the compute-bound ``sens_slope`` / ``mann_kendall`` /
``harmonic`` reductions) are added, one at a time, as each clears the benchmark — never as raising
stubs.
"""

from __future__ import annotations

from pyramids_cuda import _device

#: The GPU-backend contract version this backend implements. Must stay ``>=`` core's future
#: ``GPU_BACKEND_API_VERSION`` once the ``pyramids.gpu_backend`` seam ships; a breaking change to the
#: contract bumps it, an additive duck-typed kernel method does not (the same policy as core's
#: ``pyramids.compute_backend`` seam).
API_VERSION = 1


class CudaGpuBackend:
    """Concrete ``pyramids.gpu_backend`` backend for the CuPy/CUDA compute layer.

    A single object (not a class discovered per-source) exposing an :attr:`api_version` plus, as they
    are implemented, one method per GPU-offloadable kernel. core resolves it through the
    ``pyramids.gpu_backend`` entry point and routes a kernel to it only when :meth:`is_available`
    is true and the array clears the measured crossover size; otherwise core keeps its NumPy path.
    """

    api_version: int = API_VERSION

    def is_available(self) -> bool:
        """Return whether a usable CUDA device is present (never raises).

        core gates every potential GPU offload on this: with no device — the case on CI, and on any
        machine without an NVIDIA card — it stays False and core runs its NumPy kernel.

        Returns:
            True iff CuPy is installed and the CUDA runtime reports at least one device.
        """
        return _device.is_available()

    def device_info(self) -> dict[str, object]:
        """Return a small, JSON-friendly description of the CUDA device situation.

        Used by the benchmark/parity harness and for diagnostics; safe to call with no GPU, where it
        reports ``available=False`` and a zero count.

        Returns:
            A mapping with ``available`` (bool), ``device_count`` (int) and ``device_name``
            (str or None).
        """
        return {
            "available": _device.is_available(),
            "device_count": _device.device_count(),
            "device_name": _device.device_name(),
        }


#: The singleton core resolves through the entry point. A single object, per the contract.
backend = CudaGpuBackend()
