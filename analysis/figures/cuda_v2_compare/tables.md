# CUDA kernels: v1, v2, v2 tuned (with Marlin for reference)

Group size 128. GPU: NVIDIA A100 80GB PCIe (CARC).  v2 = first version (job 15191045, commit e5ae232); v2 tuned = (job 15254708, commit 7c938a0, the code in `impls/cuda_kernel_v2`). v1 and Marlin from job 15254708.  Speedups are vs cuBLAS FP16 measured in the same job; all cases passed correctness.

## Geometric-mean speedup over the four layers

| kernel | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 | M=256 |
|---|---|---|---|---|---|---|---|---|---|
| CUDA v1 (CUDA cores) | 1.83x | 1.05x | 0.62x | 0.34x | 0.19x | 0.10x | 0.05x | 0.03x | 0.02x |
| CUDA v2 (job 15191045) | 1.77x | 1.79x | 1.76x | 1.68x | 1.39x | 0.85x | 0.25x | 0.15x | 0.11x |
| CUDA v2 tuned (job 15254708) | 1.41x | 1.39x | 1.31x | 1.54x | 1.30x | 0.61x | 0.53x | 0.37x | 0.37x |
| Marlin (reference) | 2.35x | 2.39x | 2.40x | 2.41x | 2.21x | 1.78x | 1.14x | 0.97x | 0.87x |

## attn_qkv: speedup vs cuBLAS FP16

| kernel | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 | M=256 |
|---|---|---|---|---|---|---|---|---|---|
| CUDA v1 (CUDA cores) | 1.71x | 1.14x | 0.72x | 0.38x | 0.22x | 0.09x | 0.05x | 0.03x | 0.02x |
| CUDA v2 (job 15191045) | 1.71x | 1.79x | 1.79x | 1.79x | 1.54x | 0.88x | 0.24x | 0.15x | 0.11x |
| CUDA v2 tuned (job 15254708) | 1.64x | 1.61x | 1.56x | 1.79x | 1.50x | 0.50x | 0.51x | 0.37x | 0.35x |
| Marlin (reference) | 2.28x | 2.33x | 2.39x | 2.36x | 2.15x | 1.44x | 0.90x | 0.88x | 0.81x |

## attn_out: speedup vs cuBLAS FP16

| kernel | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 | M=256 |
|---|---|---|---|---|---|---|---|---|---|
| CUDA v1 (CUDA cores) | 1.53x | 0.87x | 0.55x | 0.31x | 0.19x | 0.10x | 0.06x | 0.03x | 0.03x |
| CUDA v2 (job 15191045) | 1.50x | 1.44x | 1.37x | 1.18x | 1.04x | 0.69x | 0.27x | 0.16x | 0.14x |
| CUDA v2 tuned (job 15254708) | 1.24x | 1.18x | 1.04x | 1.18x | 1.00x | 0.43x | 0.45x | 0.30x | 0.37x |
| Marlin (reference) | 1.53x | 1.53x | 1.53x | 1.53x | 1.37x | 1.29x | 0.82x | 0.79x | 0.91x |

## mlp_up: speedup vs cuBLAS FP16

| kernel | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 | M=256 |
|---|---|---|---|---|---|---|---|---|---|
| CUDA v1 (CUDA cores) | 2.20x | 1.24x | 0.66x | 0.39x | 0.19x | 0.10x | 0.05x | 0.03x | 0.02x |
| CUDA v2 (job 15191045) | 2.03x | 2.04x | 2.05x | 2.46x | 1.75x | 1.10x | 0.27x | 0.14x | 0.10x |
| CUDA v2 tuned (job 15254708) | 1.53x | 1.54x | 1.51x | 1.78x | 1.42x | 1.22x | 0.76x | 0.55x | 0.46x |
| Marlin (reference) | 3.10x | 3.14x | 3.14x | 3.37x | 3.08x | 2.81x | 1.85x | 1.14x | 0.87x |

## mlp_down: speedup vs cuBLAS FP16

| kernel | M=1 | M=2 | M=4 | M=8 | M=16 | M=32 | M=64 | M=128 | M=256 |
|---|---|---|---|---|---|---|---|---|---|
| CUDA v1 (CUDA cores) | 1.95x | 1.00x | 0.56x | 0.29x | 0.18x | 0.09x | 0.05x | 0.03x | 0.02x |
| CUDA v2 (job 15191045) | 1.89x | 1.93x | 1.89x | 1.52x | 1.34x | 0.80x | 0.24x | 0.15x | 0.10x |
| CUDA v2 tuned (job 15254708) | 1.26x | 1.25x | 1.20x | 1.50x | 1.34x | 0.53x | 0.44x | 0.32x | 0.30x |
| Marlin (reference) | 2.83x | 2.90x | 2.90x | 2.77x | 2.62x | 1.91x | 1.24x | 1.13x | 0.90x |

## Batch 1: latency (µs)

| layer | cuBLAS FP16 | CUDA v1 (CUDA cores) | CUDA v2 (job 15191045) | CUDA v2 tuned (job 15254708) | Marlin (reference) |
|---|---|---|---|---|---|
| attn_qkv | 42.0 | 24.6 | 24.6 | 25.6 | 18.4 |
| attn_out | 26.6 | 17.4 | 18.4 | 21.5 | 17.4 |
| mlp_up | 155.6 | 70.7 | 77.8 | 101.4 | 50.2 |
| mlp_down | 84.0 | 43.0 | 45.1 | 67.6 | 29.7 |

cuBLAS column: job 15254708. v2's own cuBLAS (job 15191045) is within ~1% of it.
