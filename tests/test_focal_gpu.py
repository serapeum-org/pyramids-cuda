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


def _cpu_slope(block: np.ndarray, cell_size: float, units: str) -> np.ndarray:
    """Replicate pyramids-core ``_focal.py::slope`` for the parity oracle.

    Core computes the gradient with ``numpy.gradient(arr, cell_size)`` then the slope magnitude
    ``arctan(hypot(dz_dx, dz_dy))`` (``base/_terrain.slope_from_gradient``), in degrees or radians,
    as float64. ``hypot`` is sign-blind, so the ``dz_dx``/``dz_dy`` order does not matter.

    Args:
        block: The (already NaN-blanked) input block, float32 or float64.
        cell_size: The raster cell size (gradient spacing).
        units: ``"degrees"`` or ``"radians"``.

    Returns:
        The per-cell slope magnitude as float64, NaN where the gradient touched a no-data cell.
    """
    dz_dy, dz_dx = np.gradient(block, cell_size)
    radians = np.arctan(np.hypot(dz_dx, dz_dy))
    result = np.degrees(radians) if units == "degrees" else radians
    return np.asarray(result, dtype=np.float64)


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
            core dispatches only ``box_mean`` and ``slope``; any other op is a programming error.
            Raising lets core's guarded wrapper log and fall back to the CPU rather than get a wrong
            answer, and raising *before* the CuPy import keeps this test runnable on the GPU-less CI
            floor. ``aspect`` is an unwired op (core has no crossover/dispatch for it).
        """
        with pytest.raises(ValueError, match="aspect") as exc:
            backend.focal_gpu(np.zeros((4, 4), dtype=np.float64), "aspect")
        assert "aspect" in str(exc.value), (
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


@pytest.mark.parity
class TestFocalGpuSlopeParity:
    """CPU-vs-GPU numerical parity for ``op="slope"`` (needs a device; skipped without one)."""

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("units", ["degrees", "radians"])
    @pytest.mark.parametrize("cell_size", [1.0, 2.5, 30.0])
    def test_matches_cpu_across_units_dtypes_and_cell_size(
        self, dtype, units, cell_size
    ):
        """The GPU slope matches the CPU reference across units, dtypes and cell sizes.

        Args:
            dtype: The raster element type (float64 tight, float32 looser tolerance).
            units: ``"degrees"`` or ``"radians"``.
            cell_size: The gradient spacing.

        Test scenario:
            A seeded random DEM larger than the 512 crossover is sloped both ways; the GPU output
            must match ``_cpu_slope`` within a dtype-appropriate float tolerance.
        """
        rng = np.random.default_rng(1337)
        block = (rng.standard_normal((520, 544)) * 100.0).astype(dtype)
        expected = _cpu_slope(block, cell_size, units)
        actual = backend.focal_gpu(block, "slope", cell_size=cell_size, units=units)
        rtol, atol = (1e-9, 1e-12) if dtype is np.float64 else (1e-4, 1e-4)
        assert np.allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True), (
            f"GPU slope diverged from CPU (dtype={np.dtype(dtype).name}, units={units}, "
            f"cell_size={cell_size}), max abs diff {np.nanmax(np.abs(actual - expected))}"
        )

    def test_a_gap_propagates_one_cell(self):
        """A NaN void spreads one cell through the centred-difference gradient, matching core.

        Test scenario:
            The gradient straddling a no-data cell is undefined, so the slope is NaN at the void and
            its immediate neighbours — the GPU NaN footprint and values must match ``_cpu_slope``.
        """
        block = (np.random.default_rng(0).standard_normal((520, 520)) * 50.0).astype(
            np.float64
        )
        block[200:210, 200:210] = np.nan
        expected = _cpu_slope(block, 2.0, "degrees")
        actual = backend.focal_gpu(block, "slope", cell_size=2.0, units="degrees")
        assert np.array_equal(np.isnan(actual), np.isnan(expected)), (
            "NaN footprint must match CPU"
        )
        assert np.allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True), (
            "slope values must match core's arctan(hypot(gradient)) cell for cell"
        )

    def test_returns_a_host_float64_array(self):
        """The slope result is a host float64 NumPy array, so core's ``np.asarray`` accepts it.

        Test scenario:
            Like box_mean, the slope kernel must copy back to the host; core relies on a real
            ``np.ndarray`` (``np.asarray`` raises on a CuPy array), and core's slope is float64.
        """
        block = np.ones((520, 520), dtype=np.float32)
        result = backend.focal_gpu(block, "slope", cell_size=1.0, units="degrees")
        assert isinstance(result, np.ndarray), (
            f"must return a host ndarray, got {type(result)!r}"
        )
        assert result.dtype == np.float64, (
            f"core's slope is float64, got {result.dtype}"
        )
