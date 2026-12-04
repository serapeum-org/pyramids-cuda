# Reference

`pyramids-cuda` exposes a single public surface: the backend singleton core resolves through the
`pyramids.gpu_backend` entry point.

- [Backend contract](backend.md) — the `CudaGpuBackend` object, its `api_version` handshake, and the
  device-availability gate.
- [GPU kernels](kernels.md) — the planned GPU-offloadable kernels and the benchmark-first process by
  which each one lands.

::: pyramids_cuda
