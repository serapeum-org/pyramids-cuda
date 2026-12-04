# Change-log

All notable changes are recorded here. This file is generated and updated by
[commitizen](https://commitizen-tools.github.io/commitizen/) on each release (`cz bump`); do not edit
it by hand.

## Unreleased

- Scaffold the repository: packaging, CI (tests, lint, pip-audit, MkDocs, release), pre-commit hooks,
  the MkDocs site, and the `pyramids.gpu_backend` plugin seam (the `CudaGpuBackend` singleton,
  branded CuPy guard, and CUDA device probing). No GPU kernels yet — see the GPU kernels reference
  page for the benchmark-first sequence.
