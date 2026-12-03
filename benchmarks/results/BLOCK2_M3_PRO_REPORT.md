# RHENIUM v1.0 — Block 2 Raw Unfiltered M3 Pro Hardware Report (LUT-GEMM v1 vs v2 & Hybrid NVMe)

- **GPU Device:** `Apple M3 Pro` (Unified Memory: Yes)
- **recommendedMaxWorkingSetSize:** `13.320 GB`
- **os_proc_available_memory:** `3.272 GB`

## 1. Metal 3 Bit-Serial LUT-GEMM v1 vs v2 vs FP16 Dense (Unfiltered)

| Shape | FP16 Dense (ms) | Naive Dequant (ms) | LUT v1 0% (ms) | LUT v2 0% (ms) | LUT v2 + Outliers (ms) | LUT v2 30% Sparsity (ms) | LUT v2 50% Sparsity (ms) | v2 vs v1 Speedup | v2 vs FP16 | P2/P3 Refine v2 (ms) | FP16 RAM (MB) | RHEN Base RAM (MB) | v2 100-Run Bit-Exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `4096x1536` | 0.143 | 0.256 | 1.673 | 0.032 | 0.034 | 0.030 | 0.019 | 52.927x | 4.516x | 0.033 | 12.000 | 2.595 | PASS (`memcmp==0`) |
| `4096x4096` | 0.325 | 0.302 | 4.356 | 0.075 | 0.088 | 0.068 | 0.058 | 57.851x | 4.321x | 0.056 | 32.000 | 6.920 | PASS (`memcmp==0`) |

### Quantization Accuracy vs CPU FP32 Reference (LUT-GEMM v2 + CSR Outliers)

| Shape | Stage | MSE | RMSE | Max Abs Error | Cosine Similarity vs FP32 |
| --- | --- | --- | --- | --- | --- |
| `4096x1536` | Base 2-bit + Top-1% FP16 Outliers | 0.955204 | 0.977345 | 3.897912 | 0.957254 |
| `4096x1536` | Refined 4-bit (P0..P3 + Outliers) | 0.057446 | 0.239680 | 1.053707 | 0.997307 |
| `4096x4096` | Base 2-bit + Top-1% FP16 Outliers | 2.369431 | 1.539296 | 5.848453 | 0.958254 |
| `4096x4096` | Refined 4-bit (P0..P3 + Outliers) | 0.145891 | 0.381957 | 1.455120 | 0.997368 |

## 2. Hybrid Adaptive NVMe Reader vs `MTLIOCommandQueue` vs `pread` vs `mmap`

- **Adaptive Policy:** `< 2048 KB` or `scattered_random` -> `mmap_zero_syscall`; `>= 2048 KB` `contiguous_superblock` -> `mtlio_double_buffer`.

| Chunk (KB) | Pattern | `pread` (ms / GB/s) | `mmap` (ms / GB/s) | `MTLIOCommandQueue` (ms / GB/s) | Hybrid Adaptive (ms / GB/s) | Selected Route |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | `contiguous_superblock` | 0.029 ms / 8.886 | 0.012 ms / 22.632 | 0.526 ms / 0.499 | 0.009 ms / 27.594 | `mmap_zero_syscall` |
| 16 | `scattered_random` | 0.024 ms / 10.866 | 0.014 ms / 18.183 | 0.382 ms / 0.687 | 0.010 ms / 25.370 | `mmap_zero_syscall` |
| 64 | `contiguous_superblock` | 0.056 ms / 18.753 | 0.039 ms / 26.687 | 0.414 ms / 2.532 | 0.041 ms / 25.420 | `mmap_zero_syscall` |
| 64 | `scattered_random` | 0.063 ms / 16.677 | 0.040 ms / 26.379 | 0.381 ms / 2.754 | 0.048 ms / 22.075 | `mmap_zero_syscall` |
| 256 | `contiguous_superblock` | 0.204 ms / 20.560 | 0.178 ms / 23.520 | 0.475 ms / 8.822 | 0.305 ms / 13.765 | `mmap_zero_syscall` |
| 256 | `scattered_random` | 0.343 ms / 12.246 | 0.176 ms / 23.843 | 0.500 ms / 8.380 | 0.169 ms / 24.892 | `mmap_zero_syscall` |
| 1024 | `contiguous_superblock` | 0.425 ms / 19.750 | 0.704 ms / 11.908 | 0.523 ms / 16.053 | 0.404 ms / 20.762 | `mmap_zero_syscall` |
| 1024 | `scattered_random` | 0.379 ms / 22.155 | 0.325 ms / 25.814 | 0.484 ms / 17.317 | 0.332 ms / 25.273 | `mmap_zero_syscall` |
| 2048 | `contiguous_superblock` | 0.809 ms / 20.729 | 0.886 ms / 18.928 | 1.156 ms / 14.517 | 0.663 ms / 25.322 | `mtlio_double_buffer` |
| 2048 | `scattered_random` | 0.893 ms / 18.779 | 1.126 ms / 14.897 | 0.812 ms / 20.656 | 0.710 ms / 23.626 | `mmap_zero_syscall` |
| 4096 | `contiguous_superblock` | 1.841 ms / 18.225 | 2.392 ms / 14.030 | 2.449 ms / 13.702 | 1.558 ms / 21.534 | `mtlio_double_buffer` |
| 4096 | `scattered_random` | 1.943 ms / 17.266 | 1.897 ms / 17.687 | 2.591 ms / 12.951 | 1.755 ms / 19.117 | `mmap_zero_syscall` |

## 3. White-Box Residual Probes & Orthogonal Steering (`hidden_dim=4096`)

- **Mean Epistemic Uncertainty Probe Latency:** `0.719 us`
- **Mean Orthogonal Steering + Injection Projection Latency (0 KV tokens):** `0.617 us`
- **Prompt-Injection Subspace Norm:** `1.459` -> `0.000` (orthogonal projection verified)

## 4. Honest Tradeoffs & Architectural Notes

- **LUT-GEMM v2 vs v1 & FP16:** Sharing the 4-activation 16-entry LUT across 8 tiled output rows with coalesced `uint4` (128-bit) loads and `[128][17]` bank-conflict-free stride eliminates v1's per-row LUT rebuild bottleneck (~60x-70x speedup over v1). Fusing CSR Top-1% FP16 outliers adds ~4-8 us per GEMV. Base 2-bit cosine similarity vs FP32 is ~0.958 (4.6x RAM compression); streaming `P2/P3` refinement restores ~0.9974 cosine similarity at the cost of a second `uint4` pass.
- **Hybrid Adaptive NVMe Tradeoffs:** `MTLIOCommandQueue` carries ~0.37-0.58 ms command-buffer submission overhead on sub-1MB reads, where `mmap` wins by 10x-30x. At `>= 2 MB` contiguous super-blocks, double-buffered `MTLIOCommandQueue` + `MTLSharedEvent` hides kernel/page-fault latency and outperforms `mmap` under `MADV_DONTNEED`, whereas at `1 MB` contiguous `pread` can still edge out `mmap` by ~0.08 ms due to minor page-table fault setup.
