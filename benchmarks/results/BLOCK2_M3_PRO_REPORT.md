# RHENIUM v1.0 — Block 2 Raw Unfiltered M3 Pro Hardware Report

- **GPU Device:** `Apple M3 Pro` (Unified Memory: Yes)
- **recommendedMaxWorkingSetSize:** `13.320 GB`
- **os_proc_available_memory:** `4.621 GB`

## 1. Metal 3 Bit-Serial LUT-GEMM vs FP16 & Naive Dequant (Unfiltered)

| Shape | FP16 Dense (ms) | Naive Dequant (ms) | LUT 0% Sparsity (ms) | LUT 30% Sparsity (ms) | LUT 50% Sparsity (ms) | LUT Deterministic (ms) | Det. Tax (%) | P2/P3 Refine (ms) | FP16 RAM (MB) | RHEN Base RAM (MB) | 100-Run Bit-Exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `4096x1536` | 0.232 | 0.251 | 1.572 | 1.376 | 1.250 | 1.400 | -10.926% | 0.075 | 12.000 | 2.595 | PASS (`memcmp==0`) |
| `4096x4096` | 0.303 | 0.315 | 4.279 | 3.739 | 3.443 | 3.745 | -12.483% | 0.132 | 32.000 | 6.920 | PASS (`memcmp==0`) |

### Quantization Accuracy vs CPU FP32 Reference

| Shape | Stage | MSE | RMSE | Max Abs Error | Cosine Similarity vs FP32 |
| --- | --- | --- | --- | --- | --- |
| `4096x1536` | Base 2-bit + Top-1% FP16 Outliers | 0.955204 | 0.977345 | 3.897913 | 0.957254 |
| `4096x1536` | Refined 4-bit (P0..P3 + Outliers) | 0.057446 | 0.239680 | 1.053707 | 0.997307 |
| `4096x4096` | Base 2-bit + Top-1% FP16 Outliers | 2.369431 | 1.539295 | 5.848453 | 0.958254 |
| `4096x4096` | Refined 4-bit (P0..P3 + Outliers) | 0.145891 | 0.381957 | 1.455120 | 0.997368 |

## 2. Async Double-Buffered `MTLIOCommandQueue` vs `pread` vs `mmap` (NVMe)

| Chunk (KB) | Pattern | `pread` (ms / GB/s) | `mmap` (ms / GB/s) | `MTLIOCommandQueue` (ms / GB/s) | Honest Verdict |
| --- | --- | --- | --- | --- | --- |
| 16 | `contiguous_superblock` | 0.029 ms / 8.886 | 0.010 ms / 25.267 | 1.027 ms / 0.255 | MTLIO SLOWER than both pread & mmap |
| 16 | `scattered_random` | 0.027 ms / 9.861 | 0.015 ms / 17.427 | 0.566 ms / 0.463 | MTLIO SLOWER than both pread & mmap |
| 64 | `contiguous_superblock` | 0.064 ms / 16.363 | 0.050 ms / 20.850 | 0.553 ms / 1.896 | MTLIO SLOWER than both pread & mmap |
| 64 | `scattered_random` | 0.066 ms / 15.928 | 0.048 ms / 21.676 | 0.396 ms / 2.649 | MTLIO SLOWER than both pread & mmap |
| 256 | `contiguous_superblock` | 0.214 ms / 19.558 | 0.201 ms / 20.915 | 0.537 ms / 7.812 | MTLIO SLOWER than both pread & mmap |
| 256 | `scattered_random` | 0.225 ms / 18.662 | 0.217 ms / 19.310 | 0.693 ms / 6.049 | MTLIO SLOWER than both pread & mmap |
| 1024 | `contiguous_superblock` | 0.631 ms / 13.293 | 0.686 ms / 12.225 | 3.413 ms / 2.458 | MTLIO SLOWER than both pread & mmap |
| 1024 | `scattered_random` | 0.496 ms / 16.898 | 0.401 ms / 20.911 | 0.477 ms / 17.597 | MTLIO SLOWER than mmap |
| 4096 | `contiguous_superblock` | 3.535 ms / 9.492 | 2.731 ms / 12.286 | 2.196 ms / 15.280 | MTLIO faster |
| 4096 | `scattered_random` | 2.780 ms / 12.070 | 2.297 ms / 14.609 | 2.477 ms / 13.545 | MTLIO SLOWER than mmap |

## 3. White-Box Residual Probes & Orthogonal Steering (`hidden_dim=4096`)

- **Mean Epistemic Uncertainty Probe Latency:** `0.892 us`
- **Mean Orthogonal Steering + Injection Projection Latency (0 KV tokens):** `0.658 us`
- **Prompt-Injection Subspace Norm:** `1.459` -> `0.000` (orthogonal projection verified)
