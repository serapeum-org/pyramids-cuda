"""The ``focal_gpu`` box-mean kernel and its CPU parity.

Two tiers, matching the repo's GPU-less-CI floor:

* **Contract tests** (no marker) run on CI with no device. They assert ``focal_gpu`` is present and
  callable and that an unknown ``op`` raises *before* CuPy is touched, so core's guarded dispatch
  wrapper always has a clean fallback and the package still imports where no CuPy wheel exists.
* **Parity tests** (``@pytest.mark.parity``) reproduce core's CPU box-mean exactly — normalized
  convolution over a ``mode="reflect"`` window, "a gap stays a gap" — and assert the GPU result
  matches within a dtype-appropriate float tolerance. They need a real device and skip without one.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from pyramids_cuda.backend import backend


def _cpu_box_mean(block: np.ndarray, radius: int) -> np.ndarray:
    """Replicate pyramids-core ``_focal.py::focal_mean`` inner kernel for the parity oracle.

    This is the CPU box-mean ``focal_gpu`` must reproduce: a normalized convolution that averages
    only the finite neighbours in each ``(2*radius+1)``-side reflected window, leaving NaN where no
    neighbour is valid.

    Args:
        block: The (already NaN-blanked) input block, float32 or float64.
        radius: Half-window in pixels; the window side is ``2*radius+1``.

    Returns:
        The float64 valid-only window mean, NaN where the whole window was invalid.
    """
    size = 2 * radius + 1
    valid = np.isfinite(block)
    weight = ndimage.uniform_filter(valid.astype(np.float64), size=size, mode="reflect")
    filled = np.where(valid, block, 0.0)
    total = ndimage.uniform_filter(filled, size=size, mode="reflect")
    with np.errstate(invalid="ignore", divide="ignore"):
        quotient = total / weight
    return np.where(weight > 0, quotient, np.nan)


class TestFocalGpuContract:
    """CPU-floor contract — holds with no GPU, so it runs on CI."""

    def test_focal_gpu_is_present_and_callable(self):
        """``focal_gpu`` exists on the backend so core's resolver can find it.

        Test scenario:
            The method core offloads to must be a real attribute, not missing (which would make
            core silently keep its NumPy path forever).
        """
        method = getattr(backend, "focal_gpu", None)
        assert callable(method), "backend.focal_gpu must be a callable kernel"

    def test_unknown_op_raises_before_touching_cupy(self):
        """An unsupported ``op`` raises ``ValueError`` without importing CuPy.

        Test scenario:
            core only dispatches ``box_mean`` today; any other op is a programming error. Raising
            lets core's guarded wrapper log and fall back to the CPU rather than get a wrong answer,
            and raising *before* the CuPy import keeps this test runnable on the GPU-less CI floor.
        """
        with pytest.raises(ValueError, match="box_mean") as exc:
            backend.focal_gpu(np.zeros((4, 4), dtype=np.float64), "slope", radius=1)
        assert "slope" in str(exc.value), (
            f"message should name the bad op, got: {exc.value}"
        )

    def test_kernel_presence_does_not_change_the_handshake(self):
        """Adding the kernel leaves the ``api_version`` + ``is_available`` contract intact.

        Test scenario:
            A duck-typed kernel method is additive: the version handshake stays an int and the
            device gate stays a bool that never raises on a GPU-less machine.
        """
        assert isinstance(backend.api_version, int) and not isinstance(
            backend.api_version, bool
        )
        assert isinstance(backend.is_available(), bool)


@pytest.mark.parity
class TestFocalGpuBoxMeanParity:
    """CPU-vs-GPU numerical parity for ``op="box_mean"`` (needs a device; skipped without one)."""

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("radius", [1, 2, 3])
    def test_matches_cpu_on_dense_data(self, dtype, radius):
        """The GPU box mean matches the CPU reference on gap-free data across radii and dtypes.

        Args:
            dtype: The raster element type (float64 tight, float32 looser tolerance).
            radius: Half-window in pixels.

        Test scenario:
            A seeded random raster larger than the 256 crossover is averaged both ways; the GPU
            output must match ``_cpu_box_mean`` within a dtype-appropriate float tolerance.
        """
        rng = np.random.default_rng(1337)
        block = rng.standard_normal((300, 320)).astype(dtype)
        expected = _cpu_box_mean(block, radius)
        actual = backend.focal_gpu(block, "box_mean", radius=radius)
        rtol, atol = (1e-9, 1e-12) if dtype is np.float64 else (1e-4, 1e-5)
        assert np.allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True), (
            f"GPU box_mean diverged from CPU (dtype={np.dtype(dtype).name}, radius={radius}), "
            f"max abs diff {np.nanmax(np.abs(actual - expected))}"
        )

    def test_a_gap_stays_a_gap(self):
        """NaN voids are not smoothed over: a fully-invalid window stays NaN, partial ones average.

        Test scenario:
            A block with a NaN void must reproduce core's normalized convolution — cells whose whole
            window is NaN come back NaN, and a partly-valid window averages only its finite neighbours
            (not the zero-filled holes).
        """
        block = np.ones((280, 280), dtype=np.float64)
        block[100:140, 100:140] = np.nan
        expected = _cpu_box_mean(block, radius=2)
        actual = backend.focal_gpu(block, "box_mean", radius=2)
        assert np.array_equal(np.isnan(actual), np.isnan(expected)), (
            "NaN footprint must match CPU"
        )
        assert np.allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True), (
            "partial-window means must average only the valid neighbours, as core does"
        )

    def test_returns_a_host_numpy_array(self):
        """The result is a host NumPy array, so core's ``np.asarray(...)`` accepts it.

        Test scenario:
            ``np.asarray`` raises on a CuPy array, so the kernel must copy back to the host. The
            return must be an ``np.ndarray`` that ``np.asarray`` passes through unchanged.
        """
        block = np.ones((260, 260), dtype=np.float64)
        result = backend.focal_gpu(block, "box_mean", radius=1)
        assert isinstance(result, np.ndarray), (
            f"must return a host ndarray, got {type(result)!r}"
        )
        assert np.asarray(result) is result, "np.asarray must accept it without a copy"
