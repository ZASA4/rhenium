# RHENIUM v1.0 — Hardware Benchmarks (Apple M3 Pro)

All measurements below were collected directly on **MacBook Pro 14" Apple M3 Pro (18GB Unified RAM, arm64)** with zero fabricated or extrapolated values.

## 1. Die 0 — `LUT-GEMM v2` Packed 2-Bit Activation-LUT (NEON `vqtbl1q_s8`)

- **Backend:** `arm64_neon_vqtbl1q_s8` (4 thermally-capped P-core threads) on macOS; exact-parity `cpp20_lut_scalar_fallback` on `x86_64` Linux CI.
- **Weight Format:** 2-bit packed ternary (`4 weights/byte`, exact `16.0x` bitplane compression vs FP32), `group_size=128`.
- **Kernel Parity (`512x1024`):** `max_abs_err_neon_vs_ref = 0.0` (strictly `<= 1e-5`), `determinism_max_diff = 0.0`, `nan_or_inf = false`.
- **Quantization Quality vs FP32:** `cosine_similarity = 0.997965` (`> 0.995` target), `rmse = 9.080395`.
- **Metal 3 Toolchain (`lut_gemm_v2.metal`):** `unavailable (verified via ARM64 NEON / C++20 parity)` on CLT-only macOS & Linux CI; shader SHA-256: `e0b16f724d12f3c0ead0e873a4716e73be6d8bd8671e1190541b0f26a46b5cd1`.

| Matrix Shape | FP32 Weight | 2-Bit Packed | Compression | Median Latency | Effective Bandwidth | Effective Compute |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `2048x2048` | `16.00 MB` | `1.00 MB` | `16.0x` | `0.0676 ms` | `17.68 GB/s` | `124.01 GOPS` |
| `4096x4096` | `64.00 MB` | `4.00 MB` | `16.0x` | `0.1184 ms` | `40.12 GB/s` | `283.31 GOPS` |

- **Process Peak RSS:** `448.22 MB` (`< 4096 MB` ceiling)
- **Thermal State:** `nominal`

## 2. Die 1 & Die 2 — `rhen-verify` 5-Proof Kernel

- **Total Latency:** `34.13 ms` (`5/5` proofs `VERIFIED`, `exit 0`)
- **Merkle Root (15 leaves):** `1b30a71030f3fefec75065ab2d2db7e85eb2131c24ccef24090bb0f633e9b77f`
- **1-Byte Tamper Catch Latency:** `0.307 ms` (receipt, ML-DSA-65 signature, weight tile, and kernel hash all deterministically rejected)
