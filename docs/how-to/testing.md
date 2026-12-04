# Testing & benchmarks

## Test layout

- CPU tests (the default) assert the backend handshake, the entry-point registration, the branded
  CuPy guard, and the graceful no-GPU device probing. They run everywhere, including CI.
- `@pytest.mark.gpu` tests need a real CUDA device. They are **skipped** (not failed) when no device
  is present, and selected with `-m gpu`.
- `@pytest.mark.parity` tests compare a GPU kernel against its CPU reference; they carry the `gpu`
  requirement too.

```bash
pixi run -e dev main            # CPU floor: -m "not gpu", with coverage (what CI runs)
pixi run -e gpu test-all        # everything, incl. gpu-marked tests (needs a device)
pixi run -e gpu pytest -m gpu   # only the GPU tests
```

Capability is selected by **markers, never environment variables**: whether a GPU test runs is
decided by `-m` and by whether a device is actually present (a runtime skip), not by reading an env
var.

## Why CI stays CPU-only for now

GitHub-hosted runners have no GPU, so the `main` task deselects `gpu`. The GPU tests run locally on a
machine with an NVIDIA card. Once a GPU runner is available (a self-hosted box or a paid GPU larger
runner), a dedicated job will run `-m gpu` there; the CPU matrix stays the floor.

## Benchmarks

The benchmark-first rule (see the [GPU kernels](../reference/kernels.md) page): before a kernel is
added, a benchmark must show it beats the NumPy path end-to-end — including the host↔device copy — at
a realistic raster/cube size, with the crossover size recorded. Benchmarks are run on a GPU machine
and are not a CI gate.
