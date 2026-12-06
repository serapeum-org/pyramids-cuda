"""The pyramids GPU backend: the CUDA-accelerated operations core will delegate to.

``pyramids-cuda`` registers the module-level :data:`backend` singleton under the
``pyramids.gpu_backend`` entry-point group. ``pyramids-core`` will discover it through a
``pyramids.base._gpu_backend.require_gpu_backend`` resolver (Option B — a NEW seam, parallel to the
``pyramids.compute_backend`` lazy seam, which a GPU-only backend cannot satisfy because its
``runtime_checkable`` protocol demands the full lazy surface). See
``pyramids-core/planning/cuda/feasibility.md`` §3.2.

**Status.** The ``pyramids.gpu_backend`` seam now exists in ``pyramids-core`` (the
``require_gpu_backend`` / ``require_gpu_method`` resolver), and the first kernel ships here:
:meth:`CudaGpuBackend.focal_gpu` accelerates the ``box_mean`` focal filter, which cleared the
end-to-end benchmark (the host↔device copy included) at the 256-pixel crossover core encodes. Beyond
``focal_gpu`` the backend still exposes only the ``api_version`` handshake and the
device-availability gate; the remaining kernels (``cube_reduce_gpu`` for the compute-bound
``sens_slope`` / ``mann_kendall`` / ``harmonic`` reductions) land one at a time as each clears its own
benchmark and CPU-vs-GPU parity suite — never as raising stubs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyramids_cuda import _device, _optional

if TYPE_CHECKING:
    import numpy as np

#: GPU focal kernels wired through the ``pyramids.gpu_backend`` seam, mapped to the window builder
#: core names when it offloads. Only ``box_mean`` is live; core's ``_GPU_FOCAL_CROSSOVER`` likewise
#: wires only ``box_mean`` today. An ``op`` outside this set is a programming error on core's side.
_FOCAL_OPS = frozenset({"box_mean"})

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

    def focal_gpu(self, block: np.ndarray, op: str, *, radius: int) -> np.ndarray:
        """Run a focal window kernel on the GPU and return a host array.

        core offloads a focal kernel here as ``focal_gpu(block, op, radius=radius)`` once the raster
        clears the measured crossover, wrapping the result in ``numpy.asarray(...)``. The only wired
        ``op`` is ``"box_mean"`` (core's ``_GPU_FOCAL_CROSSOVER`` wires only that); ``slope`` needs a
        richer parameter contract and is deferred. An unsupported ``op`` raises **before** CuPy is
        touched, so core's guarded wrapper logs and falls back to its NumPy kernel rather than taking
        a wrong answer — the package therefore also imports cleanly where no CuPy wheel exists.

        The box mean is a **normalized convolution**, reproducing core's CPU kernel exactly: finite
        cells are averaged over a ``(2*radius+1)``-side ``mode="reflect"`` window, each window is
        rescaled by its valid fraction so zero-filled no-data cells do not drag the mean toward zero,
        and a cell whose whole window is no-data comes back NaN — a gap stays a gap. The result is
        copied back to the host because ``numpy.asarray`` refuses an implicit CuPy-to-NumPy
        conversion, so core needs a real ``numpy.ndarray``.

        Args:
            block: The (already NaN-blanked) input block, float32 or float64.
            op: The focal kernel identity; only ``"box_mean"`` is supported.
            radius: Half-window in pixels; the window side is ``2*radius+1``.

        Returns:
            The float64 valid-only window mean as a host ``numpy.ndarray``, NaN where the whole
            window was no-data.

        Raises:
            ValueError: When ``op`` is not a wired focal kernel (naming the offending op).
            CudaExtraNotInstalled: When CuPy is not installed on this platform.

        Examples:
            - An unsupported op is rejected up front, before any CuPy import, so core can fall back:
                ```python
                >>> import numpy as np
                >>> from pyramids_cuda.backend import backend
                >>> try:
                ...     backend.focal_gpu(np.zeros((3, 3)), "slope", radius=1)
                ... except ValueError as exc:
                ...     print(exc)
                pyramids-cuda has no GPU focal kernel for op 'slope'; the only wired kernel is box_mean.

                ```
        """
        if op not in _FOCAL_OPS:
            wired = ", ".join(sorted(_FOCAL_OPS))
            raise ValueError(
                f"pyramids-cuda has no GPU focal kernel for op {op!r}; "
                f"the only wired kernel is {wired}."
            )
        return self._box_mean_gpu(
            block, radius
        )  # pragma: no cover - GPU path, see _box_mean_gpu

    def _box_mean_gpu(
        self, block: np.ndarray, radius: int
    ) -> np.ndarray:  # pragma: no cover
        """Compute the box-mean normalized convolution on the GPU, returning a host array.

        Split out of :meth:`focal_gpu` so the GPU-only body carries a single ``# pragma: no cover``:
        every statement here needs a live CUDA device (``cupy.asarray`` and
        ``cupyx.scipy.ndimage.uniform_filter`` have nothing to run on without one), so the block is
        unreachable on the GPU-less CI floor and is exercised only by the ``@pytest.mark.parity``
        suite on a real device. Keeping it in its own method means the pragma hides exactly the
        unrunnable lines and nothing else, rather than scattering the marker down the kernel.

        Args:
            block: The (already NaN-blanked) input block, float32 or float64.
            radius: Half-window in pixels; the window side is ``2*radius+1``.

        Returns:
            The float64 valid-only window mean as a host ``numpy.ndarray``, NaN where the whole
            window was no-data.
        """
        cupy = _optional.import_cupy()
        ndimage = _optional.import_cupyx_ndimage()
        size = 2 * radius + 1
        source = cupy.asarray(block)
        valid = cupy.isfinite(source)
        weight = ndimage.uniform_filter(
            valid.astype(cupy.float64), size=size, mode="reflect"
        )
        filled = cupy.where(valid, source, 0)
        total = ndimage.uniform_filter(filled, size=size, mode="reflect")
        mean = cupy.where(weight > 0, total / weight, cupy.nan)
        return cupy.asnumpy(mean)


#: The singleton core resolves through the entry point. A single object, per the contract.
backend = CudaGpuBackend()
