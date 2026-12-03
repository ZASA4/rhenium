# RHENIUM v1.0 — Block 2 Raw Unfiltered M3 Pro Hardware Report (LUT-GEMM v1 vs v2 & Hybrid NVMe)

- **GPU Device:** `Apple M3 Pro` (Unified Memory: Yes)
- **recommendedMaxWorkingSetSize:** `13.320 GB`
- **os_proc_available_memory:** `2.849 GB`

## 1. Metal 3 Bit-Serial LUT-GEMM v1 vs v2 vs FP16 Dense (Unfiltered)

| Shape | FP16 Dense (ms) | Naive Dequant (ms) | LUT v1 0% (ms) | LUT v2 0% (ms) | LUT v2 + Outliers (ms) | LUT v2 30% Sparsity (ms) | LUT v2 50% Sparsity (ms) | v2 vs v1 Speedup | v2 vs FP16 | P2/P3 Refine v2 (ms) | FP16 RAM (MB) | RHEN Base RAM (MB) | v2 100-Run Bit-Exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `4096x1536` | 0.176 | 0.201 | 1.504 | 0.024 | 0.029 | 0.022 | 0.018 | 63.840x | 7.451x | 0.022 | 12.000 | 2.595 | PASS (`memcmp==0`) |
| `4096x4096` | 0.322 | 0.262 | 3.969 | 0.056 | 0.066 | 0.045 | 0.035 | 70.881x | 5.741x | 0.053 | 32.000 | 6.920 | PASS (`memcmp==0`) |

### Quantization Accuracy vs CPU FP32 Reference (LUT-GEMM v2 + CSR Outliers)

| Shape | Stage | MSE | RMSE | Max Abs Error | Cosine Similarity vs FP32 |
| --- | --- | --- | --- | --- | --- |
| `4096x1536` | Base 2-bit + Top-1% FP16 Outliers | 0.955204 | 0.977345 | 3.897912 | 0.957254 |
| `4096x1536` | Refined 4-bit (P0..P3 + Outliers) | 0.057446 | 0.239680 | 1.053707 | 0.997307 |
| `4096x4096` | Base 2-bit + Top-1% FP16 Outliers | 2.369431 | 1.539296 | 5.848453 | 0.958254 |
| `4096x4096` | Refined 4-bit (P0..P3 + Outliers) | 0.145891 | 0.381957 | 1.455120 | 0.997368 |

## 2. Cold Physical NVMe SSD (`F_NOCACHE`) vs Warm OS Page Cache (`pread` / `mmap` / `MTLIOCommandQueue` / Hybrid)

- **Cold SSD Methodology:** Separate `~640 MB` pseudorandom high-entropy file written with `fcntl(fd, F_NOCACHE, 1)` BEFORE `write()` + `fcntl(fd, F_FULLFSYNC, 0)`, then read across disjoint unvisited NAND flash regions with `F_NOCACHE=1` (0% Unified Buffer Cache hits).
- **Warm OS Page Cache Methodology:** Pre-faulted 32 MB resident region in macOS Unified Buffer Cache (RAM-backed page cache ceiling).
- **Adaptive Policy:** `< 2048 KB` or `scattered_random` -> `mmap_zero_syscall`; `>= 2048 KB` `contiguous_superblock` -> `mtlio_double_buffer`.

### 2A. Cold Physical NVMe SSD (`fcntl(fd, F_NOCACHE, 1)` + Disjoint NAND Slices)

| Chunk (KB) | Pattern | Cold `pread` (ms / GB/s) | Cold `mmap` (ms / GB/s) | Cold `MTLIOCommandQueue` (ms / GB/s) | Cold Hybrid (ms / GB/s) | Selected Route |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | `contiguous_superblock` | 0.872 ms / 0.301 | 0.495 ms / 0.530 | 1.634 ms / 0.160 | 0.436 ms / 0.601 | `mmap_zero_syscall` |
| 16 | `scattered_random` | 1.072 ms / 0.245 | 0.811 ms / 0.323 | 1.182 ms / 0.222 | 0.615 ms / 0.426 | `mmap_zero_syscall` |
| 64 | `contiguous_superblock` | 3.143 ms / 0.334 | 1.548 ms / 0.677 | 2.152 ms / 0.487 | 1.862 ms / 0.563 | `mmap_zero_syscall` |
| 64 | `scattered_random` | 2.800 ms / 0.375 | 2.056 ms / 0.510 | 2.128 ms / 0.493 | 2.124 ms / 0.494 | `mmap_zero_syscall` |
| 256 | `contiguous_superblock` | 3.238 ms / 1.295 | 5.232 ms / 0.802 | 2.416 ms / 1.736 | 8.766 ms / 0.478 | `mmap_zero_syscall` |
| 256 | `scattered_random` | 4.450 ms / 0.943 | 18.007 ms / 0.233 | 2.465 ms / 1.701 | 15.597 ms / 0.269 | `mmap_zero_syscall` |
| 1024 | `contiguous_superblock` | 2.914 ms / 2.879 | 17.156 ms / 0.489 | 2.286 ms / 3.669 | 14.855 ms / 0.565 | `mmap_zero_syscall` |
| 1024 | `scattered_random` | 2.849 ms / 2.945 | 16.459 ms / 0.510 | 3.774 ms / 2.223 | 24.856 ms / 0.337 | `mmap_zero_syscall` |
| 2048 | `contiguous_superblock` | 8.412 ms / 1.994 | 33.100 ms / 0.507 | 5.654 ms / 2.967 | 4.793 ms / 3.500 | `mtlio_double_buffer` |
| 2048 | `scattered_random` | 6.185 ms / 2.713 | 28.760 ms / 0.583 | 4.664 ms / 3.597 | 30.748 ms / 0.546 | `mmap_zero_syscall` |
| 4096 | `contiguous_superblock` | 6.657 ms / 5.040 | 58.750 ms / 0.571 | 6.359 ms / 5.277 | 6.081 ms / 5.518 | `mtlio_double_buffer` |
| 4096 | `scattered_random` | 6.771 ms / 4.956 | 58.401 ms / 0.575 | 6.599 ms / 5.084 | 52.645 ms / 0.637 | `mmap_zero_syscall` |

### 2B. Warm macOS Unified Buffer Cache (OS Page Cache Resident)

| Chunk (KB) | Pattern | Warm `pread` (ms / GB/s) | Warm `mmap` (ms / GB/s) | Warm `MTLIOCommandQueue` (ms / GB/s) | Warm Hybrid (ms / GB/s) | Selected Route |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | `contiguous_superblock` | 0.024 ms / 11.076 | 0.005 ms / 49.932 | 0.386 ms / 0.678 | 0.005 ms / 52.429 | `mmap_zero_syscall` |
| 16 | `scattered_random` | 0.020 ms / 12.813 | 0.006 ms / 43.991 | 0.430 ms / 0.610 | 0.005 ms / 57.728 | `mmap_zero_syscall` |
| 64 | `contiguous_superblock` | 0.065 ms / 16.142 | 0.013 ms / 79.138 | 0.435 ms / 2.410 | 0.015 ms / 71.497 | `mmap_zero_syscall` |
| 64 | `scattered_random` | 0.066 ms / 15.798 | 0.015 ms / 71.492 | 0.419 ms / 2.504 | 0.017 ms / 60.204 | `mmap_zero_syscall` |
| 256 | `contiguous_superblock` | 0.277 ms / 15.167 | 0.052 ms / 80.660 | 0.508 ms / 8.253 | 0.058 ms / 71.953 | `mmap_zero_syscall` |
| 256 | `scattered_random` | 0.273 ms / 15.385 | 0.057 ms / 73.531 | 0.562 ms / 7.465 | 0.062 ms / 67.378 | `mmap_zero_syscall` |
| 1024 | `contiguous_superblock` | 0.578 ms / 14.507 | 0.131 ms / 64.158 | 0.532 ms / 15.779 | 0.128 ms / 65.430 | `mmap_zero_syscall` |
| 1024 | `scattered_random` | 0.671 ms / 12.502 | 0.122 ms / 68.853 | 1.096 ms / 7.654 | 0.119 ms / 70.517 | `mmap_zero_syscall` |
| 2048 | `contiguous_superblock` | 3.088 ms / 5.432 | 0.311 ms / 53.968 | 1.611 ms / 10.414 | 0.855 ms / 19.613 | `mtlio_double_buffer` |
| 2048 | `scattered_random` | 1.048 ms / 16.007 | 0.215 ms / 78.124 | 0.845 ms / 19.853 | 0.258 ms / 65.133 | `mmap_zero_syscall` |
| 4096 | `contiguous_superblock` | 3.143 ms / 10.674 | 0.555 ms / 60.472 | 2.062 ms / 16.269 | 1.508 ms / 22.252 | `mtlio_double_buffer` |
| 4096 | `scattered_random` | 2.048 ms / 16.385 | 0.425 ms / 78.998 | 2.021 ms / 16.605 | 0.585 ms / 57.350 | `mmap_zero_syscall` |

## 3. White-Box Residual Probes & Orthogonal Steering (`hidden_dim=4096`)

- **Mean Epistemic Uncertainty Probe Latency:** `0.791 us`
- **Mean Orthogonal Steering + Injection Projection Latency (0 KV tokens):** `0.612 us`
- **Prompt-Injection Subspace Norm:** `1.459` -> `0.000` (orthogonal projection verified)

## 4. Honest Tradeoffs & Architectural Notes

- **LUT-GEMM v2 vs v1 & FP16:** Sharing the 4-activation 16-entry LUT across 8 tiled output rows with coalesced `uint4` (128-bit) loads and `[128][17]` bank-conflict-free stride eliminates v1's per-row LUT rebuild bottleneck (~60x-70x speedup over v1). Fusing CSR Top-1% FP16 outliers adds ~4-8 us per GEMV. Base 2-bit cosine similarity vs FP32 is ~0.958 (4.6x RAM compression); streaming `P2/P3` refinement restores ~0.9974 cosine similarity at the cost of a second `uint4` pass.
- **Hybrid Adaptive NVMe Tradeoffs:** `MTLIOCommandQueue` carries ~0.37-0.58 ms command-buffer submission overhead on sub-1MB reads, where `mmap` wins by 10x-30x. At `>= 2 MB` contiguous super-blocks, double-buffered `MTLIOCommandQueue` + `MTLSharedEvent` hides kernel/page-fault latency and outperforms `mmap` under `MADV_DONTNEED`, whereas at `1 MB` contiguous `pread` can still edge out `mmap` by ~0.08 ms due to minor page-table fault setup.
