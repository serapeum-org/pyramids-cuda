# Installation

```bash
pip install pyramids-cuda
```

CuPy (`cupy-cuda12x`) is a **main dependency**, so that single command gives you a working GPU path —
there is no extra to opt into. The CuPy wheels bundle the CUDA runtime, so no separate CUDA Toolkit or
`nvcc` install is needed, and `cuda12x` serves CUDA 12.x and 13.x drivers, which is every current one.
`nvidia-smi` prints the maximum CUDA version your driver supports.

## CUDA 11 drivers

A dependency can only be replaced, not selected — a `cuda11` extra would leave `cupy-cuda12x` installed
alongside it, putting two conflicting CUDA runtimes in one environment. So the 11.x line is a swap:

```bash
pip install pyramids-cuda
pip install --force-reinstall 'cupy-cuda11x>=13'
```

## Platforms without a CuPy wheel

CuPy publishes no macOS wheel at all, none for win-arm64, and none past cp314. A PEP 508 marker on the
CuPy requirement tracks exactly that, so on those platforms `pip install pyramids-cuda` still succeeds:
the package imports and reports no device. No GPU kernel ships yet, so there is no call there to fail;
the guard that will raise a hint naming the wheel is already in place for when kernels land. This keeps
`pyramids-cuda` installable as a transitive dependency of something else on a Mac.

## Development environment (pixi)

```bash
pixi install -e dev          # dev environment (GPU-capable on Linux/Windows)
pixi run -e dev main         # the CPU test suite with coverage (GPU tests deselected)
pixi run -e dev test-all     # the whole suite, incl. the gpu-marked tests
pixi run -e dev lint         # ruff check + format
pixi run -e dev typecheck    # mypy
```

`dev` is the only environment you need: because CuPy is a main dependency, the editable self-install
brings it in wherever a wheel exists, so on a machine with an NVIDIA card the `gpu`-marked tests and
the benchmarks run with no extra step.

Two consequences worth knowing:

- **macOS and `py315` get no GPU**, per the marker above, so the `gpu`-marked tests skip there —
  exactly as they do on CI. The lock stays solvable on all four platforms for the same reason.
- **`dev` is pinned to Python 3.14**, not floating to the newest. CuPy's wheels stop at cp314, so a
  floating `dev` would land on 3.15 and lose the GPU half silently. The `py315` matrix environment
  still covers 3.15 as a CPU target.

On a CUDA 11 driver, swap the runtime in the env:

```bash
pixi run -e dev python -m pip install --force-reinstall 'cupy-cuda11x>=13'
```

The `py311`–`py315` matrix environments stay CPU-only — that is the CI floor. CI has no GPU, so `main`
runs with `-m "not gpu"`; the GPU-marked tests run locally and will run in CI only once a GPU runner is
wired up.
