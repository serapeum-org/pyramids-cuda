# Benchmarks

GPU-vs-CPU benchmarks for the pyramids GPU candidates. These are **not** a CI gate — they need an
NVIDIA GPU, which CI does not have. They are the evidence that decides whether a kernel is worth
shipping (the benchmark-first rule; see `../docs/reference/kernels.md`).

## Running

Install the GPU runtime (matching your NVIDIA driver) and SciPy into any Python 3.11–3.13 environment,
then run the script directly:

```bash
pip install 'cupy-cuda12x>=13' scipy      # or cupy-cuda11x for CUDA 11.x
python benchmarks/bench_focal.py          # writes benchmarks/results-<gpu>.md
```

With the pixi envs, use a CuPy-capable interpreter (CuPy ships no cp315 wheel, so not the `dev` env
which floats to the newest Python):

```bash
pixi run -e py312 python -m pip install 'cupy-cuda12x>=13' scipy
pixi run -e py312 python benchmarks/bench_focal.py
```

## `bench_focal.py`

Benchmarks the clearest GPU candidate — focal stencils (`box mean` via `uniform_filter`, and
`slope` via a gradient) — CPU (SciPy/NumPy) vs GPU (CuPy / `cupyx.scipy.ndimage`). For each raster
size it reports the honest end-to-end GPU cost (**host→device + compute + device→host**), the
device-only compute cost (the fused-pipeline ceiling), and the crossover size where the GPU starts to
win. A committed `results-*.md` snapshot records a measured run.

## Measured result (NVIDIA GeForce RTX 3060 Ti)

See [`results-nvidia-geforce-rtx-3060-ti.md`](results-nvidia-geforce-rtx-3060-ti.md). Summary: the GPU
wins end-to-end (transfers included) from ~256²–512² upward — up to **~15× for box mean** and **~10×
for slope** at 8192² — so focal/terrain is a **green** GPU candidate. The device-only numbers (hundreds
of × for box mean) show most of the end-to-end cost is the host↔device copy, confirming a fused,
device-resident pipeline is the design to aim for rather than per-call offload.
