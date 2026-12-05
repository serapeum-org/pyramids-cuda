# Testing & benchmarks

## Test layout

- CPU tests (the default) assert the backend handshake, the entry-point registration, the branded
  CuPy guard, and the graceful no-GPU device probing. They run everywhere, including CI.
- `@pytest.mark.gpu` tests need a real CUDA device. They are **skipped** (not failed) when no device
  is present, and selected with `-m gpu`.
- `@pytest.mark.parity` tests compare a GPU kernel against its CPU reference; they carry the `gpu`
  requirement too.

All of it runs from the one `dev` environment, which is GPU-capable on Linux and Windows:

```bash
pixi run -e dev main            # CPU floor: -m "not gpu", with coverage (what CI runs)
pixi run -e dev test-all        # everything, incl. gpu-marked tests (needs a device)
pixi run -e dev pytest -m gpu   # only the GPU tests
```

`dev` carries the CuPy runtime, so there is no separate GPU environment and no extra install step: CuPy
is a main dependency, and the editable self-install brings it in wherever its PEP 508 marker allows. On
macOS, where CuPy publishes no
wheel at all, `dev` resolves without it and the `gpu`-marked tests skip — the same thing that happens
on CI. On a CUDA 11 box, swap the runtime in place:

```bash
pixi run -e dev python -m pip install --force-reinstall 'cupy-cuda11x>=13'
```

Capability is selected by **markers, never environment variables**: whether a GPU test runs is
decided by `-m` and by whether a device is actually present (a runtime skip), not by reading an env
var.

## Why CI stays CPU-only for now

GitHub-hosted runners have no GPU, so the `main` task deselects `gpu`. The GPU tests run locally on a
machine with an NVIDIA card. Once a GPU runner is available (a self-hosted box or a paid GPU larger
runner), a dedicated job will run `-m gpu` there; the CPU matrix stays the floor.

Because CuPy is a main dependency, the `py311`–`py314` matrix environments do install it on Linux and
Windows — a ~99 MB wheel per cell, which CI caches. The runners still have no device, so `main` keeps
deselecting `gpu`; what those cells do buy is coverage of the CuPy-*present* branches (the import guard
and the device probes), which a CPU-only matrix never exercised. `py315` and every macOS cell resolve
without CuPy, since no wheel exists past cp314 or for Darwin — which is also why `dev` is pinned to
3.14 rather than floating to the newest interpreter.

## Benchmarks

The benchmark-first rule (see the [GPU kernels](../reference/kernels.md) page): before a kernel is
added, a benchmark must show it beats the NumPy path end-to-end — including the host↔device copy — at
a realistic raster/cube size, with the crossover size recorded. Benchmarks are run on a GPU machine
and are not a CI gate.
