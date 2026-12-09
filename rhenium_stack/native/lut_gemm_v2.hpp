#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Returns the active LUT-GEMM v2 compute backend string:
 * "arm64_neon_vqtbl1q_s8" on Apple Silicon / ARM64 NEON,
 * "cpp20_lut_scalar_fallback" on x86_64 / non-NEON targets.
 */
const char* rhen_lut_backend_name(void);

/**
 * Packs ternary weights {-1, 0, +1} (int8_t[rows * cols]) into 2-bit
 * 16-row interleaved tiles (4 weights/byte = 16.0x compression vs FP32),
 * plus per-group float32 scale factors (rows * (cols / group_size)).
 *
 * Precondition: rows % 16 == 0, cols % group_size == 0, group_size % 4 == 0.
 * Returns 0 on success, non-zero on invalid dimensions.
 */
int rhen_lut_pack_ternary(
    const int8_t* ternary_weights,
    const float* group_scales,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    uint8_t* out_packed,
    float* out_scales
);

/**
 * Executes multi-threaded (thermally capped <=4 threads) 2-bit Activation-LUT
 * GEMV using ARM64 NEON `vqtbl1q_s8` 16-byte table lookup (or exact-parity
 * C++20 LUT fallback on non-NEON architectures).
 */
int rhen_lut_gemv_neon(
    const uint8_t* packed_weights,
    const float* group_scales,
    const float* x,
    float* y,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    int32_t num_threads
);

/**
 * Portable single-threaded C++20 scalar LUT reference kernel used for
 * mathematical 0-drift parity verification against the NEON kernel.
 */
int rhen_lut_gemv_ref(
    const uint8_t* packed_weights,
    const float* group_scales,
    const float* x,
    float* y,
    int32_t rows,
    int32_t cols,
    int32_t group_size
);

#ifdef __cplusplus
}
#endif
