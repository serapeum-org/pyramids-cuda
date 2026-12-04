# GPU kernels

No GPU kernel ships yet. This page records which pyramids-core operations are genuine GPU candidates
and the process by which each one becomes a shipped kernel here. The full applicability analysis lives
in pyramids-core's `planning/cuda/feasibility.md`.

## Candidates (existing, compute-bound operations)

| Operation | GPU verdict | Why |
|---|---|---|
| Focal + terrain (box filter, slope, aspect, hillshade) | **Yes, at large raster sizes** | Compute-bound stencils; `cupyx.scipy.ndimage` is a near drop-in. The clearest win. |
| `sens_slope` cube reduction | **Yes** | O(T²) pairwise slopes per pixel — genuinely compute-bound. |
| `mann_kendall` cube reduction | **Yes** | Runs Theil–Sen (O(T²)) per pixel internally. |
| `harmonic` decomposition | **Yes, at many harmonics / long series** | Batched least-squares design-matrix solve per pixel. |
| `mean` / `std` / `trend` / `anomaly` reductions, map algebra | **Marginal** | Bandwidth-bound; win only inside a fused, device-resident chain. |

## How a kernel lands

Each kernel is added one at a time, and only after:

1. **A benchmark** proves it beats the NumPy path end-to-end on real hardware — *including* the
   host↔device copy — at a realistic size, with the crossover size recorded.
2. **A CPU-vs-GPU parity suite** shows it reproduces the CPU kernel's no-data / NaN / sentinel / dtype
   semantics (`@pytest.mark.parity`).

Kernels are never shipped as raising stubs: a method appears on the backend only when it is real and
has cleared both gates.

## Device probing

The availability gate core consults before any offload:

::: pyramids_cuda._device
