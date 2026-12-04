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
pixi install -e dev          # CPU dev environment
pixi run -e dev main         # the CPU test suite with coverage (GPU tests deselected)
pixi run -e dev lint         # ruff check + format
pixi run -e dev typecheck    # mypy
```

The pixi environments are **CPU-only** — that is the CI floor, and keeping CuPy out of them keeps the
cross-platform lock solvable (CuPy has no osx-arm64 or cp315 wheels). On a machine with an NVIDIA
device, add the CuPy runtime from the extra on top of the dev env and the `gpu`-marked tests light up:

```bash
pixi run -e dev python -m pip install 'cupy-cuda12x>=13'   # or cupy-cuda11x, matching your driver
pixi run -e dev test-all                                   # now runs the gpu-marked tests too
```

CI has no GPU, so `main` runs with `-m "not gpu"` — the CPU floor. The GPU-marked tests run locally on
a machine with a device, and will run in CI only once a GPU runner is wired up.
