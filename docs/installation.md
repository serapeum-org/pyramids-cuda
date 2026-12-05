# Installation

```bash
# the plugin + the CUDA runtime matching your NVIDIA driver
pip install 'pyramids-cuda[cuda12]'   # CUDA 12.x / 13.x drivers (the common case)
pip install 'pyramids-cuda[cuda11]'   # CUDA 11.x drivers
```

The `[cuda12]` / `[cuda11]` extras pull the pre-built CuPy wheels, which bundle the CUDA runtime — no
separate CUDA Toolkit or `nvcc` install is needed. Pick the one matching your driver; `nvidia-smi`
prints the maximum CUDA version it supports.

CuPy is an **optional extra, never a hard dependency**: a bare `pip install pyramids-cuda` imports
cleanly on a machine with no GPU and reports no device, so the package can sit in an environment that
does not always have CUDA.

## Development environment (pixi)

```bash
pixi install -e dev          # dev environment (GPU-capable on Linux/Windows)
pixi run -e dev main         # the CPU test suite with coverage (GPU tests deselected)
pixi run -e dev test-all     # the whole suite, incl. the gpu-marked tests
pixi run -e dev lint         # ruff check + format
pixi run -e dev typecheck    # mypy
```

`dev` is the only environment you need: on `win-64` and `linux-64` it already includes the CuPy
runtime, so on a machine with an NVIDIA card the `gpu`-marked tests and the benchmarks run with no
extra install step. This is a GPU backend, so its development environment is GPU-capable by default.

Two consequences worth knowing:

- **macOS gets no GPU.** CuPy publishes no macOS wheel at all, so `dev` resolves without it there and
  the `gpu`-marked tests skip — exactly as they do on CI. The lock stays solvable on all four
  platforms because the PEP 508 marker on the extra excludes the platforms that have no wheel.
- **`dev` is pinned to Python 3.14**, not floating to the newest. CuPy's wheels stop at cp314, so a
  floating `dev` would land on 3.15 and lose the GPU half silently. The `py315` matrix environment
  still covers 3.15 as a CPU target.

On a CUDA 11 driver, swap the runtime in the env:

```bash
pixi run -e dev python -m pip install 'cupy-cuda11x>=13'
```

The `py311`–`py315` matrix environments stay CPU-only — that is the CI floor. CI has no GPU, so `main`
runs with `-m "not gpu"`; the GPU-marked tests run locally and will run in CI only once a GPU runner is
wired up.
