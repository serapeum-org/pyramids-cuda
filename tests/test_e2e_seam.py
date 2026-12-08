"""End-to-end seam integration: a published ``pyramids-core`` composing with the installed plugin.

Every other suite here exercises the plugin in isolation -- the GPU kernels against a CPU oracle
(:mod:`test_focal_gpu` / :mod:`test_cube_reduce_gpu`) or the backend handshake against a *fake*
core resolver (:mod:`test_backend`). None puts the *real, released* ``pyramids-core`` in the loop.
These do: they drive core's public API with the plugin installed and assert the two release-gated
facts tracker row T9 turns on --

* a published core (``>= 0.87.0``, the first release carrying the ``pyramids.gpu_backend`` seam)
  discovers this plugin and resolves both op tags (``focal_gpu`` and ``cube_reduce_gpu``), and
* with no usable device the seam degrades to the CPU and still returns the right answer.

CI has no GPU, so these run on the CPU floor (no ``gpu`` marker). The no-device path is forced
deterministically through the device probe: the dev box *does* have a device, so the fallback tests
monkeypatch :func:`pyramids_cuda._device.is_available` to ``False`` rather than depend on the host.
The real on-device offload *through core's public API* is the single ``gpu``-marked test here -- the
kernel numerics themselves stay covered by the parity suites, which call the backend directly.
"""

from __future__ import annotations

import importlib.metadata

import numpy as np
import pytest
from packaging.requirements import Requirement
from pyramids.base import _gpu_backend
from pyramids.dataset import Dataset, DatasetCollection, GeoReference

import pyramids_cuda  # noqa: F401 - ensures the distribution is importable before the metadata read
from pyramids_cuda import _device
from pyramids_cuda.backend import backend

#: The first published core carrying the ``pyramids.gpu_backend`` seam; the floor must admit it.
SEAM_RELEASE = "0.87.0"
#: The published core immediately before the seam; the floor must exclude it (it lacks the resolver).
LAST_SEAMLESS = "0.86.0"
#: Side length clearing the ``box_mean`` focal crossover (256) so core consults the resolver.
FOCAL_SIDE = 260
#: Side length whose finite-pixel count clears the cube crossover (128 * 128).
CUBE_SIDE = 130


@pytest.fixture(autouse=True)
def _fresh_backend_cache():
    """Re-discover the backend per test so the live device-probe patch is the only availability signal.

    Core caches *which* backend is registered, not whether it is available, so clearing the cache
    keeps a prior test's forced-available/forced-unavailable probe from leaking into the next.
    """
    _gpu_backend.clear_gpu_backend_cache()
    yield
    _gpu_backend.clear_gpu_backend_cache()


def _square_dataset(side: int, value: float) -> Dataset:
    """A ``side`` x ``side`` single-band float raster filled with ``value``, on a trivial WGS84 grid."""
    arr = np.full((side, side), value, dtype=np.float32)
    geo_ref = GeoReference(top_left_corner=(0.0, float(side)), cell_size=1.0, epsg=4326)
    return Dataset.from_array(arr, geo_ref=geo_ref)


def _core_requirement() -> Requirement:
    """The plugin's own declared requirement on ``pyramids-core``, parsed from installed metadata."""
    reqs = importlib.metadata.requires("pyramids-cuda") or []
    for raw in reqs:
        req = Requirement(raw)
        if req.name == "pyramids-core":
            return req
    raise AssertionError(
        f"pyramids-cuda declares no pyramids-core requirement; saw {reqs!r}"
    )


def test_core_floor_requires_the_seam_release():
    """The declared ``pyramids-core`` floor admits the seam release and excludes the last seamless one.

    A user resolving the plugin against core ``0.86.0`` would get a silently dead seam -- that core
    has no entry-point resolver, so the kernels are never reached. The floor must forbid it.
    """
    spec = _core_requirement().specifier
    assert spec.contains(SEAM_RELEASE), (
        f"floor must admit {SEAM_RELEASE}; specifier is {str(spec)!r}"
    )
    assert not spec.contains(LAST_SEAMLESS), (
        f"floor must exclude {LAST_SEAMLESS} (no gpu_backend seam); specifier is {str(spec)!r}"
    )


def test_published_core_resolves_the_plugin_and_both_op_tags(monkeypatch):
    """With a device present, published core resolves THIS plugin and binds both GPU op methods.

    This is the handshake the release unlocked: core's ``require_gpu_backend`` accepts the real
    plugin object (``api_version`` compatible) and ``require_gpu_method`` hands back the plugin's own
    bound ``focal_gpu`` / ``cube_reduce_gpu``.
    """
    monkeypatch.setattr(_device, "is_available", lambda: True)

    resolved = _gpu_backend.require_gpu_backend()
    assert resolved is backend

    focal = _gpu_backend.require_gpu_method("focal_gpu", "focal box_mean")
    cube = _gpu_backend.require_gpu_method("cube_reduce_gpu", "cube mann_kendall")
    assert (
        focal is not None
        and focal.__self__ is backend
        and focal.__name__ == "focal_gpu"
    )
    assert (
        cube is not None
        and cube.__self__ is backend
        and cube.__name__ == "cube_reduce_gpu"
    )


def test_seam_declines_cleanly_without_a_device(monkeypatch):
    """With no usable device, the resolver returns ``None`` for the backend and for both op tags.

    This is the documented "plugin installed but no device -> run on the CPU" path, and it is exactly
    the state of every GPU-less CI runner with the plugin present.
    """
    monkeypatch.setattr(_device, "is_available", lambda: False)

    assert _gpu_backend.require_gpu_backend() is None
    assert _gpu_backend.require_gpu_method("focal_gpu", "focal box_mean") is None
    assert (
        _gpu_backend.require_gpu_method("cube_reduce_gpu", "cube mann_kendall") is None
    )


def test_focal_mean_composes_through_core_public_api(monkeypatch):
    """``Dataset.analysis.focal_mean`` over the crossover returns the right CPU answer with no device.

    The raster clears the ``box_mean`` crossover, so core reaches the resolver, gets ``None`` (device
    forced off), and runs the NumPy kernel -- a constant raster's box mean is that constant.
    """
    monkeypatch.setattr(_device, "is_available", lambda: False)

    ds = _square_dataset(FOCAL_SIDE, 7.0)
    out = np.asarray(ds.analysis.focal_mean(radius=1))

    assert out.shape == (FOCAL_SIDE, FOCAL_SIDE)
    assert np.allclose(out, 7.0)


def test_cube_reduction_composes_through_core_public_api(monkeypatch):
    """``DatasetCollection.mann_kendall`` over the crossover returns a finite CPU result with no device.

    The cube clears the reduction crossover, so core consults the resolver, gets ``None``, and reduces
    with NumPy. A flat-in-time stack is a well-defined no-trend result (finite everywhere, direction 0),
    which is enough to prove the public call site composes on the CPU path.
    """
    monkeypatch.setattr(_device, "is_available", lambda: False)

    template = _square_dataset(CUBE_SIDE, 5.0)
    cube = DatasetCollection.from_dataset(template, 4)
    times = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]

    result = cube.mann_kendall(times)

    assert isinstance(result, Dataset)
    assert result.band_count == 4
    stats = np.asarray(result.io.read_array())
    assert np.isfinite(stats).all()
    tau, _p, direction, _sens = stats
    assert np.allclose(tau, 0.0)
    assert np.allclose(direction, 0.0)


@pytest.mark.gpu
def test_focal_mean_offloads_to_the_plugin_on_a_real_device(monkeypatch):
    """On a real device, ``focal_mean`` through core's public API invokes the plugin kernel and matches CPU.

    This is the only test that drives the *whole* stack on hardware -- public core API -> the
    ``pyramids.gpu_backend`` seam -> the plugin's ``focal_gpu`` -> the GPU -- and proves it agrees with
    the CPU kernel. The parity suites verify the kernel math directly; this verifies core actually
    routes to it. Skipped on a GPU-less host.
    """
    ds = _square_dataset(FOCAL_SIDE, 7.0)

    monkeypatch.setattr(_device, "is_available", lambda: False)
    cpu = np.asarray(ds.analysis.focal_mean(radius=1))

    seen_ops: list[str] = []
    original = backend.focal_gpu

    def spy(block, op, **kwargs):
        seen_ops.append(op)
        return original(block, op, **kwargs)

    monkeypatch.setattr(_device, "is_available", lambda: True)
    monkeypatch.setattr(backend, "focal_gpu", spy)
    gpu = np.asarray(ds.analysis.focal_mean(radius=1))

    assert "box_mean" in seen_ops, (
        "core never routed focal_mean to the plugin kernel on a real device"
    )
    assert np.allclose(gpu, cpu, rtol=1e-6, atol=1e-6)
