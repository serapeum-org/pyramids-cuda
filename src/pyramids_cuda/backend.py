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

from typing import TYPE_CHECKING, Any

from pyramids_cuda import _device, _optional

if TYPE_CHECKING:
    import numpy as np

#: GPU focal kernels wired through the ``pyramids.gpu_backend`` seam, matching the ops core's
#: ``_GPU_FOCAL_CROSSOVER`` dispatches (``box_mean`` and ``slope``). An ``op`` outside this set is a
#: programming error on core's side and is rejected before any CuPy import.
_FOCAL_OPS = frozenset({"box_mean", "slope"})

#: GPU datacube reductions wired through the ``pyramids.gpu_backend`` seam, matching the ops core's
#: ``_cube_reduce_gpu`` dispatches. An ``op`` outside this set is a programming error on core's side
#: and is rejected before any CuPy import.
_CUBE_OPS = frozenset({"mann_kendall", "sens_slope", "harmonic"})

#: VRAM budget (bytes) for the Theil-Sen pair array: pixels are processed in chunks so only the
#: current chunk's ``(P, chunk)`` pairwise-slope block is materialised, keeping the O(T^2) footprint
#: off the device all at once (the full array thrashes an 8 GB card at large grids). Measured safe on
#: an RTX 3060 Ti (``benchmarks/bench_cube.py``).
_CUBE_PAIR_BUDGET_BYTES = 1_000_000_000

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

    def focal_gpu(self, block: np.ndarray, op: str, **kwargs: Any) -> np.ndarray:
        """Run a focal window kernel on the GPU and return a host array.

        core offloads a focal kernel here as ``focal_gpu(block, op, **gpu_kwargs)`` once the raster
        clears the measured crossover, wrapping the result in ``numpy.asarray(...)``. Each op names
        its own kernel parameters: ``box_mean`` takes ``radius``; ``slope`` takes ``cell_size`` and
        ``units``. These are the ops core's ``_GPU_FOCAL_CROSSOVER`` dispatches. An unsupported ``op``
        raises **before** CuPy is touched, so core's guarded wrapper logs and falls back to its NumPy
        kernel rather than taking a wrong answer — the package therefore also imports cleanly where no
        CuPy wheel exists.

        Both kernels reproduce core's CPU result exactly and copy back to the host (``numpy.asarray``
        refuses an implicit CuPy-to-NumPy conversion, so core needs a real ``numpy.ndarray``):

        * ``box_mean`` — a **normalized convolution** over a ``(2*radius+1)``-side ``mode="reflect"``
          window, rescaled by each window's valid fraction so zero-filled no-data does not drag the
          mean down; a cell whose whole window is no-data comes back NaN (a gap stays a gap).
        * ``slope`` — ``arctan(hypot(gradient(block, cell_size)))`` in degrees or radians; a NaN in
          the block propagates one cell through the centred-difference gradient, exactly as core's
          ``numpy.gradient`` kernel does.

        Args:
            block: The (already NaN-blanked) input block, float32 or float64.
            op: The focal kernel identity; one of ``"box_mean"`` or ``"slope"``.
            **kwargs: The op's kernel parameters — ``radius`` for ``box_mean``; ``cell_size`` and
                ``units`` (``"degrees"`` or ``"radians"``) for ``slope``.

        Returns:
            The float64 kernel result as a host ``numpy.ndarray``, NaN where the kernel was undefined.

        Raises:
            ValueError: When ``op`` is not a wired focal kernel (naming the offending op).
            CudaExtraNotInstalled: When CuPy is not installed on this platform.

        Examples:
            - An unsupported op is rejected up front, before any CuPy import, so core can fall back:
                ```python
                >>> import numpy as np
                >>> from pyramids_cuda.backend import backend
                >>> try:
                ...     backend.focal_gpu(np.zeros((3, 3)), "aspect")
                ... except ValueError as exc:
                ...     print(exc)
                pyramids-cuda has no GPU focal kernel for op 'aspect'; wired kernels are box_mean, slope.

                ```
        """
        if op not in _FOCAL_OPS:
            wired = ", ".join(sorted(_FOCAL_OPS))
            raise ValueError(
                f"pyramids-cuda has no GPU focal kernel for op {op!r}; "
                f"wired kernels are {wired}."
            )
        if op == "box_mean":  # pragma: no cover - GPU path, see _box_mean_gpu
            result = self._box_mean_gpu(block, kwargs["radius"])
        else:  # pragma: no cover - GPU path, see _slope_gpu
            result = self._slope_gpu(block, kwargs["cell_size"], kwargs["units"])
        return result  # pragma: no cover - GPU path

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

    def _slope_gpu(
        self, block: np.ndarray, cell_size: float, units: str
    ) -> np.ndarray:  # pragma: no cover
        """Compute the terrain slope on the GPU, returning a host float64 array.

        Split out of :meth:`focal_gpu` behind a single ``# pragma: no cover``: every statement needs
        a live CUDA device (``cupy.gradient`` and friends have nothing to run on without one), so the
        block is unreachable on the GPU-less CI floor and is exercised only by the
        ``@pytest.mark.parity`` suite on a real device.

        Reproduces core's CPU slope (``_focal.py::slope`` → ``_terrain.slope_from_gradient``): the
        centred-difference gradient at `cell_size` spacing, then ``arctan(hypot(dz_dx, dz_dy))``, in
        degrees (``units="degrees"``) or radians otherwise. ``hypot`` is sign-blind, so the gradient
        order does not matter. core validated `units` before dispatch, so anything other than
        ``"degrees"`` is treated as radians here rather than re-raising.

        Args:
            block: The (already NaN-blanked) input block, float32 or float64.
            cell_size: The raster cell size used as the gradient spacing.
            units: ``"degrees"`` or ``"radians"``.

        Returns:
            The per-cell slope magnitude as a host float64 ``numpy.ndarray``, NaN where the gradient
            touched a no-data cell.
        """
        cupy = _optional.import_cupy()
        source = cupy.asarray(block)
        dz_dy, dz_dx = cupy.gradient(source, cell_size)
        radians = cupy.arctan(cupy.hypot(dz_dx, dz_dy))
        result = cupy.degrees(radians) if units == "degrees" else radians
        return cupy.asnumpy(result.astype(cupy.float64))

    def cube_reduce_gpu(self, block: np.ndarray, op: str, **kwargs: Any) -> np.ndarray:
        """Run a datacube along-time reduction on the GPU and return a host array.

        core offloads a reduction here as ``cube_reduce_gpu(block, op, **kwargs)`` once the raster's
        finite-pixel count clears the measured crossover, wrapping the result in ``numpy.asarray``.
        ``block`` is the all-finite ``(k, m)`` column subset (``k`` time steps by ``m`` pixels); gappy
        columns are kept on core's CPU path, so the kernels never see NaN. Each op names its own
        parameters and reproduces core's CPU result exactly:

        * ``mann_kendall`` (``alpha``) → ``(4, m)`` ``(tau, p, S, direction)``.
        * ``sens_slope`` (``coord``) → ``(m,)`` the per-pixel Theil-Sen slope.
        * ``harmonic`` (``coord``, ``n_harmonics``, ``period``) → ``(2K+1, m)``
          ``(amp_1, phase_1, …, amp_K, phase_K, resid_sigma)``.

        An unsupported ``op`` raises **before** CuPy is imported, so core's guarded wrapper logs and
        falls back to its NumPy reduction and the package still imports where no CuPy wheel exists.
        Every result is copied to the host (``numpy.asarray`` refuses an implicit CuPy conversion).

        Args:
            block: The all-finite ``(k, m)`` input block, float32 or float64.
            op: The reduction identity; one of ``"mann_kendall"``, ``"sens_slope"``, ``"harmonic"``.
            **kwargs: The op's parameters — ``alpha``; ``coord``; or ``coord``/``n_harmonics``/
                ``period``.

        Returns:
            The float64 reduction as a host ``numpy.ndarray`` (shape per the op, above).

        Raises:
            ValueError: When ``op`` is not a wired cube reduction (naming the offending op).
            CudaExtraNotInstalled: When CuPy is not installed on this platform.

        Examples:
            - An unsupported op is rejected up front, before any CuPy import, so core can fall back:
                ```python
                >>> import numpy as np
                >>> from pyramids_cuda.backend import backend
                >>> try:
                ...     backend.cube_reduce_gpu(np.zeros((5, 4)), "anomaly")
                ... except ValueError as exc:
                ...     print(exc)
                pyramids-cuda has no cube reduction for op 'anomaly'; wired ops are harmonic, mann_kendall, sens_slope.

                ```
        """
        if op not in _CUBE_OPS:
            wired = ", ".join(sorted(_CUBE_OPS))
            raise ValueError(
                f"pyramids-cuda has no cube reduction for op {op!r}; wired ops are {wired}."
            )
        if op == "mann_kendall":  # pragma: no cover - GPU path, see _mann_kendall_gpu
            result = self._mann_kendall_gpu(block, kwargs["alpha"])
        elif op == "sens_slope":  # pragma: no cover - GPU path, see _sens_slope_gpu
            result = self._sens_slope_gpu(block, kwargs["coord"])
        else:  # pragma: no cover - GPU path, see _harmonic_gpu
            result = self._harmonic_gpu(
                block, kwargs["coord"], kwargs["n_harmonics"], kwargs["period"]
            )
        return result  # pragma: no cover - GPU path

    def _mann_kendall_gpu(
        self, block: np.ndarray, alpha: float
    ) -> np.ndarray:  # pragma: no cover
        """Mann-Kendall ``(tau, p, S, direction)`` on the GPU, returning a host ``(4, m)`` array.

        GPU-only (behind ``# pragma: no cover``): reproduces core's ``_mann_kendall_stats`` fast path
        — ``S = Σ_{i<j} sign(x_j − x_i)``, tie-corrected variance, continuity-corrected ``Z``,
        ``p = erfc(|Z| / √2)`` (identical to core's ``2·norm.sf(|Z|)``), ``tau``, and ``direction``
        (``sign(S)`` where ``p < alpha`` else 0).

        Args:
            block: The all-finite ``(k, m)`` block.
            alpha: Two-sided significance level deciding ``direction``.

        Returns:
            The host float64 ``(4, m)`` stack ``(tau, p, S, direction)``.
        """
        cupy = _optional.import_cupy()
        special = _optional.import_cupyx_special()
        x = cupy.asarray(block, dtype=cupy.float64)
        k, m = x.shape
        s = cupy.zeros(m, dtype=cupy.float64)
        for i in range(k - 1):
            s += cupy.sum(cupy.sign(x[i + 1 :] - x[i]), axis=0)
        xs = cupy.sort(x, axis=0)
        run = cupy.ones((k, m), dtype=cupy.float64)
        for r in range(1, k):
            run[r] = cupy.where(xs[r] == xs[r - 1], run[r - 1] + 1.0, 1.0)
        for r in range(k - 2, -1, -1):
            run[r] = cupy.where(xs[r] == xs[r + 1], run[r + 1], run[r])
        tie_term = cupy.sum((run - 1.0) * (2.0 * run + 5.0), axis=0)
        var = (k * (k - 1) * (2 * k + 5) - tie_term) / 18.0
        z_num = cupy.where(s > 0, s - 1.0, cupy.where(s < 0, s + 1.0, 0.0))
        z = cupy.where(var > 0, z_num / cupy.sqrt(cupy.where(var > 0, var, 1.0)), 0.0)
        p = special.erfc(cupy.abs(z) / cupy.sqrt(cupy.asarray(2.0, dtype=cupy.float64)))
        tau = s / (0.5 * k * (k - 1))
        direction = cupy.where((p < alpha) & (s != 0), cupy.sign(s), 0.0)
        return cupy.asnumpy(cupy.stack([tau, p, s, direction]))

    def _sens_slope_gpu(
        self, block: np.ndarray, coord: np.ndarray
    ) -> np.ndarray:  # pragma: no cover
        """Theil-Sen slope on the GPU, returning a host ``(m,)`` array.

        GPU-only (behind ``# pragma: no cover``): the median of the ``(y_j − y_i)/(x_j − x_i)``
        pairwise slopes over ``i < j`` per pixel, matching core's ``theil_sen_axis`` (a pair with
        equal coordinates is dropped). Pixels are processed in chunks sized to
        :data:`_CUBE_PAIR_BUDGET_BYTES` so only the current chunk's ``(P, chunk)`` pair array is ever
        on the device — the full ``P × m`` array would not fit a large grid.

        Args:
            block: The all-finite ``(k, m)`` block.
            coord: The length-``k`` numeric time coordinate (core passes it in days).

        Returns:
            The host float64 ``(m,)`` per-pixel slope, in value-units per unit of ``coord``.
        """
        cupy = _optional.import_cupy()
        flat = cupy.asarray(block, dtype=cupy.float64)
        x = cupy.asarray(coord, dtype=cupy.float64)
        t, m = flat.shape
        lower, upper = cupy.triu_indices(t, k=1)
        pairs = int(lower.shape[0])
        if pairs == 0:
            # Fewer than two steps: no i<j pair, so every pixel's slope is NaN — matching core's
            # theil_sen_axis. Returned here so the chunk-size division below never hits pairs == 0.
            return cupy.asnumpy(cupy.full(m, cupy.nan, dtype=cupy.float64))
        dx = (x[upper] - x[lower])[:, None]
        chunk = max(1, _CUBE_PAIR_BUDGET_BYTES // (pairs * 8 * 4))
        out = cupy.empty(m, dtype=cupy.float64)
        for start in range(0, m, chunk):
            stop = min(start + chunk, m)
            columns = flat[:, start:stop]
            dy = columns[upper] - columns[lower]
            pair_slopes = cupy.where(dx != 0, dy / dx, cupy.nan)
            out[start:stop] = cupy.nanmedian(pair_slopes, axis=0)
        return cupy.asnumpy(out)

    def _harmonic_gpu(
        self, block: np.ndarray, coord: np.ndarray, n_harmonics: int, period: float
    ) -> np.ndarray:  # pragma: no cover
        """Harmonic fit on the GPU, returning a host ``(2K+1, m)`` array.

        GPU-only (behind ``# pragma: no cover``): one shared ``(k, 2K+2)`` design matrix (mean,
        linear, then cos/sin per harmonic) and one batched ``cupy.linalg.lstsq`` across all pixels,
        mapped to ``(amp_k = hypot(a_k, b_k), phase_k = atan2(b_k, a_k))`` plus the RMS residual —
        matching core's ``harmonic_axis`` + ``_harmonic_bands``.

        Args:
            block: The all-finite ``(k, m)`` block.
            coord: The length-``k`` numeric time coordinate (core passes it in days).
            n_harmonics: The number ``K`` of harmonics to fit.
            period: The fundamental period in the units of ``coord``.

        Returns:
            The host float64 ``(2K+1, m)`` stack ``(amp_1, phase_1, …, amp_K, phase_K, resid_sigma)``.
        """
        cupy = _optional.import_cupy()
        y = cupy.asarray(block, dtype=cupy.float64)
        x = cupy.asarray(coord, dtype=cupy.float64)
        columns = [cupy.ones_like(x), x]
        for harmonic in range(1, n_harmonics + 1):
            angle = 2.0 * cupy.pi * harmonic * x / period
            columns.extend((cupy.cos(angle), cupy.sin(angle)))
        design = cupy.stack(columns, axis=1)
        coef, *_ = cupy.linalg.lstsq(design, y, rcond=None)
        resid = y - design @ coef
        sigma = cupy.sqrt(cupy.mean(resid**2, axis=0))
        rows = []
        for harmonic in range(1, n_harmonics + 1):
            a_k, b_k = coef[2 * harmonic], coef[2 * harmonic + 1]
            rows.append(cupy.hypot(a_k, b_k))
            rows.append(cupy.arctan2(b_k, a_k))
        rows.append(sigma)
        return cupy.asnumpy(cupy.stack(rows, axis=0))


#: The singleton core resolves through the entry point. A single object, per the contract.
backend = CudaGpuBackend()
