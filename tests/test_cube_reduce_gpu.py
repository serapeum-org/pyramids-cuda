"""The ``cube_reduce_gpu`` kernels (mann_kendall, sens_slope, harmonic) and their CPU parity.

Two tiers, matching the repo's GPU-less-CI floor:

* **Contract tests** (no marker) run on CI with no device: ``cube_reduce_gpu`` is present and callable
  and an unknown ``op`` raises *before* CuPy is touched, so core's guarded dispatch always has a clean
  fallback and the package still imports where no CuPy wheel exists.
* **Parity tests** (``@pytest.mark.parity``) assert the GPU result matches core's CPU reduction
  (`pyramids.base._timeseries`) on a seeded all-finite cube, within a dtype-appropriate tolerance.
  They need a real device and skip without one.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
from pyramids.base._timeseries import (
    harmonic_axis,
    mann_kendall_axis,
    theil_sen_axis,
)

from pyramids_cuda.backend import backend

pytestmark = pytest.mark.core


def _cube(steps, side, dtype=np.float64, seed=0):
    """A seeded all-finite (steps, side, side) stack — the shape core reduces along axis 0."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((steps, side, side)) * 50.0).astype(dtype)


class TestCubeReduceGpuContract:
    """CPU-floor contract — holds with no GPU, so it runs on CI."""

    def test_cube_reduce_gpu_is_present_and_callable(self):
        """``cube_reduce_gpu`` exists on the backend so core's resolver can find it."""
        method = getattr(backend, "cube_reduce_gpu", None)
        assert callable(method), "backend.cube_reduce_gpu must be a callable kernel"

    def test_unknown_op_raises_before_touching_cupy(self):
        """An unsupported ``op`` raises ``ValueError`` without importing CuPy.

        Test scenario:
            core dispatches only mann_kendall / sens_slope / harmonic; any other op is a programming
            error. Raising before the CuPy import keeps this runnable on the GPU-less CI floor.
        """
        with pytest.raises(ValueError, match="anomaly") as exc:
            backend.cube_reduce_gpu(np.zeros((5, 4), dtype=np.float64), "anomaly")
        assert "anomaly" in str(exc.value), (
            f"message should name the bad op, got: {exc.value}"
        )


@pytest.mark.parity
class TestCubeReduceGpuParity:
    """CPU-vs-GPU numerical parity (needs a device; skipped without one)."""

    def test_mann_kendall_matches_cpu(self):
        """GPU mann_kendall matches core's `mann_kendall_axis` (tau, p, S, direction)."""
        cube = _cube(8, 96, seed=1)
        expected = mann_kendall_axis(cube, axis=0, alpha=0.05).reshape(4, -1)
        block = cube.reshape(cube.shape[0], -1)
        actual = backend.cube_reduce_gpu(block, "mann_kendall", alpha=0.05)
        assert actual.shape == expected.shape, (
            f"shape {actual.shape} != {expected.shape}"
        )
        assert np.allclose(actual, expected, rtol=1e-7, atol=1e-9, equal_nan=True), (
            f"mann_kendall diverged, max abs diff {np.nanmax(np.abs(actual - expected))}"
        )

    def test_mann_kendall_matches_cpu_with_ties(self):
        """GPU mann_kendall matches core on heavily-tied data, exercising the tie-correction branch.

        Test scenario:
            Low-cardinality integer values create many exact ties, so the two ``run`` sweeps + the
            tie-corrected variance (and the ``var>0`` guard) actually fire — the branch the
            continuous-data test leaves on its trivial arm. GPU sort/compare on ties must agree with
            core's ``_mann_kendall_stats`` tie handling.
        """
        rng = np.random.default_rng(11)
        cube = rng.integers(0, 3, size=(8, 96, 96)).astype(np.float64)  # many ties
        expected = mann_kendall_axis(cube, axis=0, alpha=0.05).reshape(4, -1)
        block = cube.reshape(cube.shape[0], -1)
        actual = backend.cube_reduce_gpu(block, "mann_kendall", alpha=0.05)
        assert np.allclose(actual, expected, rtol=1e-7, atol=1e-9, equal_nan=True), (
            f"mann_kendall tie-correction diverged, max abs diff "
            f"{np.nanmax(np.abs(actual - expected))}"
        )

    def test_sens_slope_single_step_is_all_nan(self):
        """A 1-step block yields all-NaN (no pair to slope), matching core — and never divides by zero.

        Test scenario:
            core's dispatch gates on pixel count, not on the time length, so a (1, m) block can reach
            the kernel. With fewer than two steps there is no ``i < j`` pair; the kernel must return
            all-NaN like ``theil_sen_axis`` rather than raise on the zero-pair chunk arithmetic.
        """
        cube = _cube(1, 24, seed=9)
        coord = np.arange(1, dtype=float)
        expected = theil_sen_axis(cube, coord, axis=0).reshape(-1)
        block = cube.reshape(cube.shape[0], -1)
        actual = backend.cube_reduce_gpu(block, "sens_slope", coord=coord)
        assert actual.shape == expected.shape, (
            f"shape {actual.shape} != {expected.shape}"
        )
        assert np.isnan(actual).all() and np.isnan(expected).all(), (
            "a 1-step slope must be all-NaN"
        )

    def test_sens_slope_matches_cpu(self):
        """GPU sens_slope matches core's `theil_sen_axis` per-pixel slope."""
        cube = _cube(10, 96, seed=2)
        coord = np.arange(10, dtype=float)
        expected = theil_sen_axis(cube, coord, axis=0).reshape(-1)
        block = cube.reshape(cube.shape[0], -1)
        actual = backend.cube_reduce_gpu(block, "sens_slope", coord=coord)
        assert actual.shape == expected.shape, (
            f"shape {actual.shape} != {expected.shape}"
        )
        assert np.allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True), (
            f"sens_slope diverged, max abs diff {np.nanmax(np.abs(actual - expected))}"
        )

    def test_harmonic_matches_cpu(self):
        """GPU harmonic matches core's `harmonic_axis` (amp_k, phase_k, resid_sigma)."""
        cube = _cube(24, 96, seed=3)
        coord = np.arange(24, dtype=float)
        expected = harmonic_axis(
            cube, coord, axis=0, n_harmonics=2, period=12.0
        ).reshape(5, -1)
        block = cube.reshape(cube.shape[0], -1)
        actual = backend.cube_reduce_gpu(
            block, "harmonic", coord=coord, n_harmonics=2, period=12.0
        )
        assert actual.shape == expected.shape, (
            f"shape {actual.shape} != {expected.shape}"
        )
        assert np.allclose(actual, expected, rtol=1e-6, atol=1e-6, equal_nan=True), (
            f"harmonic diverged, max abs diff {np.nanmax(np.abs(actual - expected))}"
        )

    def test_sens_slope_pixel_chunking_matches_cpu(self, monkeypatch):
        """Forcing a tiny pair-budget exercises the pixel-chunk loop; the result is unchanged.

        Test scenario:
            A small budget splits the pixels into several chunks, so the chunk-boundary handling and
            recombination must still equal the single-pass CPU median.
        """
        # `pyramids_cuda.backend` the attribute is the singleton (shadows the submodule), so target
        # the real module via sys.modules to patch its budget global.
        module = sys.modules["pyramids_cuda.backend"]
        monkeypatch.setattr(module, "_CUBE_PAIR_BUDGET_BYTES", 4096)
        cube = _cube(9, 80, seed=4)
        coord = np.arange(9, dtype=float)
        expected = theil_sen_axis(cube, coord, axis=0).reshape(-1)
        block = cube.reshape(cube.shape[0], -1)
        actual = backend.cube_reduce_gpu(block, "sens_slope", coord=coord)
        assert np.allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True), (
            "chunked Theil-Sen must match the CPU median across chunk boundaries"
        )
