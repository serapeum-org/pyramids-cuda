# Focal CPU-vs-GPU benchmark — NVIDIA-GeForce-RTX-3060-Ti

- CuPy 14.2.0, Windows AMD64, Python 3.12.16
- dtype `float32`, window 5x5, 7 repeats (median), 2 warmup
- `gpu_e2e` includes H2D + compute + D2H (the honest per-call cost); `gpu_dev` is compute-only (the fused device-resident ceiling).

| op | size | cpu (ms) | gpu_e2e (ms) | gpu_dev (ms) | e2e speedup | dev speedup |
|----|------|----------|--------------|--------------|-------------|-------------|
| box_mean | 256² | 0.39 | 0.37 | 0.18 | 1.07× | 2.18× |
| box_mean | 512² | 2.22 | 0.70 | 0.17 | 3.18× | 12.70× |
| box_mean | 1024² | 9.47 | 1.81 | 0.18 | 5.22× | 52.29× |
| box_mean | 2048² | 72.18 | 6.71 | 0.30 | 10.76× | 242.21× |
| box_mean | 4096² | 330.90 | 25.03 | 0.81 | 13.22× | 407.50× |
| box_mean | 8192² | 1685.52 | 114.95 | 2.95 | 14.66× | 570.54× |
| slope | 256² | 0.64 | 1.34 | 0.78 | 0.48× | 0.83× |
| slope | 512² | 4.76 | 1.50 | 0.76 | 3.16× | 6.28× |
| slope | 1024² | 17.04 | 2.18 | 0.75 | 7.83× | 22.68× |
| slope | 2048² | 69.24 | 16.78 | 3.91 | 4.13× | 17.70× |
| slope | 4096² | 275.81 | 29.22 | 3.24 | 9.44× | 85.02× |
| slope | 8192² | 1107.95 | 110.04 | 12.66 | 10.07× | 87.54× |

## Crossover (smallest size where gpu_e2e beats cpu)

- **box_mean**: 256² and larger
- **slope**: 512² and larger
