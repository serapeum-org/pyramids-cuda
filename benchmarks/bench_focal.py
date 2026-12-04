"""CPU-vs-GPU benchmark for the clearest pyramids GPU candidate: focal stencils.

This is the gating measurement for the whole CUDA effort (step 1 in
``pyramids-core/planning/cuda/feasibility.md``): does a GPU actually beat the CPU for pyramids'
focal/terrain kernels **once the host↔device copy is counted**, and at what raster size does it start
to win (the crossover)? If even the best candidate does not clear this, there is no case to ship GPU
kernels.

It benchmarks two operations that stand in for pyramids-core's ``dataset/ops/_focal.py``:

* **box mean** — ``scipy.ndimage.uniform_filter`` (CPU) vs ``cupyx.scipy.ndimage.uniform_filter``
  (GPU). This is the box filter at the heart of focal mean/std.
* **slope** — a ``gradient``-based terrain slope in degrees, the np.gradient kernel ``_focal`` uses.

For each raster size it reports three numbers, all medians over several repeats:

* **cpu** — the SciPy/NumPy call.
* **gpu_e2e** — the honest end-to-end GPU cost: host→device copy + compute + device→host copy, with
  the device synchronised before the clock stops. This is what a per-call GPU offload actually costs.
* **gpu_dev** — compute only, measured with CUDA events, for an array already resident on the device.
  This is the ceiling a *fused* device-resident pipeline (read once → several ops → write once) could
  approach; the gap between it and gpu_e2e is the transfer tax.

The crossover is the smallest size where ``gpu_e2e < cpu``. Run it on a machine with an NVIDIA GPU and
CuPy installed:

    pip install 'cupy-cuda12x>=13' scipy      # matching your CUDA driver
    python benchmarks/bench_focal.py          # writes benchmarks/results-<gpu>.md

Nothing here is a CI gate — it needs a GPU, which CI does not have.
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from dataclasses import dataclass

import numpy as np

try:
    import cupy as cp
    import cupyx.scipy.ndimage as cndi
    import scipy.ndimage as ndi

    _HAVE_GPU = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # noqa: BLE001 - any import/driver failure means "cannot benchmark here"
    cp = None
    _HAVE_GPU = False

WINDOW = 5  # focal window (5x5 box), representative of a typical focal mean/std
DTYPE = np.float32  # rasters are overwhelmingly float32
SIZES = (256, 512, 1024, 2048, 4096, 8192)
REPEATS = 7
WARMUP = 2


def _median_ms(times_s: list[float]) -> float:
    """Median of a list of second-durations, in milliseconds."""
    return statistics.median(times_s) * 1000.0


def cpu_box_mean(a: np.ndarray) -> np.ndarray:
    """CPU focal box mean (``scipy.ndimage.uniform_filter``)."""
    return ndi.uniform_filter(a, size=WINDOW, mode="nearest")


def cpu_slope(a: np.ndarray) -> np.ndarray:
    """CPU terrain slope in degrees from a gradient (the ``np.gradient`` focal kernel)."""
    dy, dx = np.gradient(a)
    return np.degrees(np.arctan(np.hypot(dx, dy)))


def gpu_box_mean(a):  # noqa: ANN001 - cupy array in/out
    """GPU focal box mean (``cupyx.scipy.ndimage.uniform_filter``)."""
    return cndi.uniform_filter(a, size=WINDOW, mode="nearest")


def gpu_slope(a):  # noqa: ANN001 - cupy array in/out
    """GPU terrain slope in degrees (CuPy gradient)."""
    dy, dx = cp.gradient(a)
    return cp.degrees(cp.arctan(cp.hypot(dx, dy)))


@dataclass
class Row:
    """One (operation, size) benchmark result, all times in milliseconds."""

    op: str
    size: int
    cpu_ms: float
    gpu_e2e_ms: float
    gpu_dev_ms: float

    @property
    def speedup_e2e(self) -> float:
        """CPU / GPU-end-to-end — > 1 means the GPU wins once transfers are counted."""
        return self.cpu_ms / self.gpu_e2e_ms

    @property
    def speedup_dev(self) -> float:
        """CPU / GPU-device-only — the fused device-resident ceiling."""
        return self.cpu_ms / self.gpu_dev_ms


def _time_cpu(fn, a: np.ndarray) -> float:
    """Median wall-clock seconds of ``fn(a)`` on the CPU over REPEATS runs (after WARMUP)."""
    for _ in range(WARMUP):
        fn(a)
    samples = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn(a)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def _time_gpu_e2e(fn, a_host: np.ndarray) -> float:
    """Median seconds of host→device + compute + device→host, device synced each run."""
    for _ in range(WARMUP):
        cp.asnumpy(fn(cp.asarray(a_host)))
    cp.cuda.Device().synchronize()
    samples = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        d = cp.asarray(a_host)  # H2D
        r = fn(d)  # compute
        out = cp.asnumpy(r)  # D2H (synchronises)
        cp.cuda.Device().synchronize()
        samples.append(time.perf_counter() - t0)
        del out
    return statistics.median(samples)


def _time_gpu_dev(fn, a_host: np.ndarray) -> float:
    """Median seconds of compute only, array already on-device, timed with CUDA events."""
    d = cp.asarray(a_host)
    for _ in range(WARMUP):
        fn(d)
    cp.cuda.Device().synchronize()
    samples = []
    start = cp.cuda.Event()
    end = cp.cuda.Event()
    for _ in range(REPEATS):
        start.record()
        fn(d)
        end.record()
        end.synchronize()
        samples.append(cp.cuda.get_elapsed_time(start, end) / 1000.0)  # ms -> s
    return statistics.median(samples)


def run() -> list[Row]:
    """Run every (operation, size) and return the result rows."""
    ops = {"box_mean": (cpu_box_mean, gpu_box_mean), "slope": (cpu_slope, gpu_slope)}
    rng = np.random.default_rng(1337)
    rows: list[Row] = []
    for op, (cpu_fn, gpu_fn) in ops.items():
        for n in SIZES:
            a = rng.random((n, n), dtype=np.float64).astype(DTYPE)
            cpu_ms = _time_cpu(cpu_fn, a) * 1000.0
            gpu_e2e_ms = _time_gpu_e2e(gpu_fn, a) * 1000.0
            gpu_dev_ms = _time_gpu_dev(gpu_fn, a) * 1000.0
            rows.append(Row(op, n, cpu_ms, gpu_e2e_ms, gpu_dev_ms))
            print(
                f"  {op:9s} {n:5d}^2  cpu={cpu_ms:9.2f}ms  "
                f"gpu_e2e={gpu_e2e_ms:9.2f}ms  gpu_dev={gpu_dev_ms:8.2f}ms  "
                f"e2e x{gpu_e2e_ms and cpu_ms / gpu_e2e_ms:5.2f}  "
                f"dev x{gpu_dev_ms and cpu_ms / gpu_dev_ms:6.2f}",
                flush=True,
            )
    return rows


def crossover(rows: list[Row], op: str) -> int | None:
    """Smallest size where the GPU wins end-to-end for ``op`` (None if it never does)."""
    wins = [r.size for r in rows if r.op == op and r.speedup_e2e > 1.0]
    return min(wins) if wins else None


def device_label() -> str:
    """A short device name for the results filename and header."""
    if not _HAVE_GPU:
        return "no-gpu"
    p = cp.cuda.runtime.getDeviceProperties(0)
    name = p["name"]
    return (name.decode() if isinstance(name, bytes) else str(name)).replace(" ", "-")


def to_markdown(rows: list[Row]) -> str:
    """Render the results, the crossover per op, and the run's environment, as markdown."""
    dev = device_label()
    lines = [
        f"# Focal CPU-vs-GPU benchmark — {dev}",
        "",
        f"- CuPy {cp.__version__}, {platform.system()} {platform.machine()}, "
        f"Python {sys.version.split()[0]}",
        f"- dtype `{np.dtype(DTYPE).name}`, window {WINDOW}x{WINDOW}, "
        f"{REPEATS} repeats (median), {WARMUP} warmup",
        "- `gpu_e2e` includes H2D + compute + D2H (the honest per-call cost); "
        "`gpu_dev` is compute-only (the fused device-resident ceiling).",
        "",
        "| op | size | cpu (ms) | gpu_e2e (ms) | gpu_dev (ms) | e2e speedup | dev speedup |",
        "|----|------|----------|--------------|--------------|-------------|-------------|",
    ]
    for r in rows:
        lines.append(
            f"| {r.op} | {r.size}² | {r.cpu_ms:.2f} | {r.gpu_e2e_ms:.2f} | "
            f"{r.gpu_dev_ms:.2f} | {r.speedup_e2e:.2f}× | {r.speedup_dev:.2f}× |"
        )
    lines.append("")
    lines.append("## Crossover (smallest size where gpu_e2e beats cpu)")
    lines.append("")
    for op in sorted({r.op for r in rows}):
        x = crossover(rows, op)
        verdict = (
            f"{x}² and larger"
            if x is not None
            else "**never** (CPU wins at every tested size)"
        )
        lines.append(f"- **{op}**: {verdict}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    """Run the benchmark, print the table, and write the markdown results file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=None,
        help="results markdown path (default benchmarks/results-<gpu>.md)",
    )
    args = parser.parse_args()
    if not _HAVE_GPU:
        print(
            "No CUDA device / CuPy available — cannot benchmark. "
            "Install 'cupy-cuda12x' and run on an NVIDIA GPU."
        )
        return 1
    print(
        f"Benchmarking focal stencils on {device_label()} (dtype float32, window {WINDOW})\n"
    )
    rows = run()
    md = to_markdown(rows)
    out = args.out or f"benchmarks/results-{device_label().lower()}.md"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print("\n" + md)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
