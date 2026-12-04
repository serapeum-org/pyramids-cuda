# pyramids-cuda

[![Tests](https://github.com/serapeum-org/pyramids-cuda/actions/workflows/tests.yml/badge.svg)](https://github.com/serapeum-org/pyramids-cuda/actions/workflows/tests.yml)
[![Lint](https://github.com/serapeum-org/pyramids-cuda/actions/workflows/lint.yml/badge.svg)](https://github.com/serapeum-org/pyramids-cuda/actions/workflows/lint.yml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE.md)

The **CUDA / GPU compute backend for [pyramids](https://github.com/serapeum-org/pyramids-core)** — an
optional, installable plugin that lets pyramids-core offload its compute-bound kernels to an NVIDIA
GPU, with the CPU path as the always-available floor.

It is a plugin in the same sense as
[`pyramids-lazy`](https://github.com/serapeum-org/pyramids-lazy) (the dask/zarr backend): a separate
distribution that registers itself through an entry-point seam in core and is discovered at runtime.
`pyramids-cuda` registers under the **`pyramids.gpu_backend`** group — a seam distinct from the
lazy/dask `pyramids.compute_backend` group, because a GPU-only backend cannot satisfy the lazy
backend's protocol. (This is "Option B" in the applicability study; see
`planning/cuda/feasibility.md` in pyramids-core.)

## Status

**Scaffold / alpha.** The repository tooling, CI, docs and the backend seam are in place. The GPU
kernels themselves are **not** shipped yet — by design. The sequencing is:

1. **Benchmark first.** Prove on real hardware that a candidate kernel (starting with large-raster
   focal/terrain, then the compute-bound `sens_slope` / `mann_kendall` / `harmonic` cube reductions)
   beats the NumPy path end-to-end, *including* the host↔device copy, and record the crossover size.
2. **Core grows the socket.** `pyramids-core` adds the `pyramids.gpu_backend` entry-point group and a
   `require_gpu_backend()` resolver (a small, CUDA-free change — the plugin's socket).
3. **Kernels land here**, one at a time, each behind its benchmark and a CPU-vs-GPU parity suite.

So today the package installs, imports cleanly with or without CuPy, registers its backend, and
reports whether a usable CUDA device is present. No raising stubs.

## Install

```bash
# the plugin + the CUDA runtime matching your NVIDIA driver
pip install 'pyramids-cuda[cuda12]'   # CUDA 12.x / 13.x drivers
pip install 'pyramids-cuda[cuda11]'   # CUDA 11.x drivers
```

CuPy is an optional extra, never a hard dependency: a bare `pip install pyramids-cuda` imports fine on
a machine with no GPU and simply reports no device.

## Why a GPU is worth it here (and where it isn't)

pyramids-core is ~95% GDAL/OGR orchestration in compiled C/C++ that a GPU cannot touch. The genuine
GPU candidates are the pure-NumPy compute-bound kernels: large-raster **focal/terrain** filters and
the **O(T²) `sens_slope`**, **`mann_kendall`** and **`harmonic`** per-pixel datacube reductions.
Bandwidth-bound operations (map algebra, `anomaly`, simple reductions) rarely win once the
host↔device transfer is counted. The full analysis lives in pyramids-core's
`planning/cuda/feasibility.md`.

## License

GPL-3.0 — see [LICENSE.md](LICENSE.md).
