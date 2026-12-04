# Backend contract

`pyramids-cuda` registers one singleton, `pyramids_cuda.backend.backend`, under the
`pyramids.gpu_backend` entry-point group. `pyramids-core` will resolve it through a
`require_gpu_backend()` resolver (Option B — a seam separate from the lazy/dask
`pyramids.compute_backend` group) and route a kernel to it only when the device is available and the
array clears the measured crossover size.

::: pyramids_cuda.backend
