# pyramids-cuda

The **CUDA / GPU compute backend for pyramids** — an optional, installable plugin that lets
[pyramids-core](https://github.com/serapeum-org/pyramids-core) offload its compute-bound kernels to an
NVIDIA GPU, with the CPU path always available as the floor.

`pyramids-cuda` is a plugin in the same sense as `pyramids-lazy`: a separate distribution discovered
at runtime through an entry-point seam in core. It registers under the **`pyramids.gpu_backend`**
group — distinct from the lazy/dask `pyramids.compute_backend` group, because a GPU-only backend
cannot satisfy the lazy backend's protocol.

## Status — scaffold

The tooling, CI, docs and the backend seam are in place; the GPU kernels are not shipped yet, by
design. The project follows a **benchmark-first** sequence: prove a kernel beats NumPy end-to-end
(including the host↔device copy) on real hardware, then let core grow the `pyramids.gpu_backend`
socket, then land the kernel here behind a CPU-vs-GPU parity suite. See the
[backend contract](reference/backend.md) and [GPU kernels](reference/kernels.md) pages.

## Next steps

- [Installation](installation.md)
- [Backend contract](reference/backend.md)
- [GPU kernels](reference/kernels.md)
- [Testing & benchmarks](how-to/testing.md)
