# Benchmarks

GPU-vs-CPU benchmarks for the pyramids GPU candidates. These are **not** a CI gate — they need an
NVIDIA GPU, which CI does not have. They are the evidence that decides whether a kernel is worth
shipping (the benchmark-first rule; see `../docs/reference/kernels.md`).

## Running

The `dev` environment already has everything the harness needs — CuPy (on `win-64` / `linux-64`) and
SciPy — so on a machine with an NVIDIA card it is a one-liner:

```bash
pixi run -e dev python benchmarks/bench_focal.py   # writes benchmarks/results-<gpu>.md
```

Outside pixi, install the GPU runtime matching your NVIDIA driver plus SciPy into any Python 3.11–3.14
environment (CuPy's wheels stop at cp314) and run the script directly:

```bash
pip install 'cupy-cuda12x>=13' scipy      # or cupy-cuda11x for CUDA 11.x
python benchmarks/bench_focal.py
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
