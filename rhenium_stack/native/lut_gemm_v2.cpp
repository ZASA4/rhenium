#include "lut_gemm_v2.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define RHEN_HAS_NEON 1
#else
#define RHEN_HAS_NEON 0
#endif

namespace {

inline uint8_t encode_trit(int8_t w) noexcept {
    if (w > 0) return 1u;
    if (w < 0) return 2u;
    return 0u;
}

inline int8_t decode_trit(uint8_t code) noexcept {
    if (code == 1u) return 1;
    if (code == 2u) return -1;
    return 0;
}

inline bool valid_dims(int32_t rows, int32_t cols, int32_t group_size) noexcept {
    return rows > 0 && cols > 0 && group_size >= 4 &&
           (rows % 16 == 0) && (cols % group_size == 0) && (group_size % 4 == 0);
}

/**
 * Quantizes activations x[0..cols-1] per group to int8_t in [-63, +63] and
 * precomputes 16-byte signed LUTs for every adjacent activation pair (a0, a1).
 * Bounding each activation to [-63, +63] guarantees any ternary pair sum
 * c0*a0 + c1*a1 stays strictly in [-126, +126] (zero int8_t overflow).
 */
void build_activation_luts(
    const float* x,
    int32_t cols,
    int32_t group_size,
    std::vector<int8_t>& out_luts,
    std::vector<float>& out_x_scales
) {
    const int32_t num_groups = cols / group_size;
    const int32_t pairs_per_group = group_size / 2;
    out_luts.resize(static_cast<size_t>(num_groups) * pairs_per_group * 16);
    out_x_scales.resize(static_cast<size_t>(num_groups));

    for (int32_t g = 0; g < num_groups; ++g) {
        const float* xg = x + static_cast<size_t>(g) * group_size;
        float max_abs = 0.0f;
        for (int32_t i = 0; i < group_size; ++i) {
            const float a = std::fabs(xg[i]);
            if (a > max_abs) max_abs = a;
        }
        const float sx = (max_abs > 1e-12f) ? (max_abs / 63.0f) : 0.0f;
        out_x_scales[static_cast<size_t>(g)] = sx;
        const float inv_sx = (sx > 0.0f) ? (1.0f / sx) : 0.0f;

        for (int32_t p = 0; p < pairs_per_group; ++p) {
            const int32_t q0 = (inv_sx > 0.0f) ? static_cast<int32_t>(std::lround(xg[2 * p] * inv_sx)) : 0;
            const int32_t q1 = (inv_sx > 0.0f) ? static_cast<int32_t>(std::lround(xg[2 * p + 1] * inv_sx)) : 0;
            const int32_t a0 = std::clamp(q0, -63, 63);
            const int32_t a1 = std::clamp(q1, -63, 63);
            int8_t* lut = out_luts.data() + (static_cast<size_t>(g) * pairs_per_group + p) * 16;
            for (uint8_t nib = 0; nib < 16; ++nib) {
                const int32_t c0 = decode_trit(nib & 0x03u);
                const int32_t c1 = decode_trit((nib >> 2) & 0x03u);
                lut[nib] = static_cast<int8_t>(c0 * a0 + c1 * a1);
            }
        }
    }
}

void compute_tile_scalar(
    const uint8_t* packed_weights,
    const float* group_scales,
    const int8_t* luts,
    const float* x_scales,
    float* y,
    int32_t tile_start,
    int32_t tile_end,
    int32_t cols,
    int32_t group_size
) {
    const int32_t bytes_per_row = cols / 4;
    const int32_t bytes_per_group = group_size / 4;
    const int32_t num_groups = cols / group_size;
    const int32_t pairs_per_group = group_size / 2;

    for (int32_t t = tile_start; t < tile_end; ++t) {
        const int32_t row_base = t * 16;
        const uint8_t* tile_ptr = packed_weights + static_cast<size_t>(t) * bytes_per_row * 16;
        float acc_f[16] = {0.0f};

        for (int32_t g = 0; g < num_groups; ++g) {
            int32_t acc_i[16] = {0};
            const int8_t* g_lut = luts + static_cast<size_t>(g) * pairs_per_group * 16;
            const uint8_t* g_ptr = tile_ptr + static_cast<size_t>(g) * bytes_per_group * 16;

            for (int32_t b = 0; b < bytes_per_group; ++b) {
                const int8_t* lut0 = g_lut + (static_cast<size_t>(2 * b) * 16);
                const int8_t* lut1 = g_lut + (static_cast<size_t>(2 * b + 1) * 16);
                const uint8_t* b_ptr = g_ptr + static_cast<size_t>(b) * 16;
                for (int32_t r = 0; r < 16; ++r) {
                    const uint8_t byte_val = b_ptr[r];
                    acc_i[r] += static_cast<int32_t>(lut0[byte_val & 0x0Fu]) +
                                static_cast<int32_t>(lut1[(byte_val >> 4) & 0x0Fu]);
                }
            }
            const float sx = x_scales[g];
            for (int32_t r = 0; r < 16; ++r) {
                const float ws = group_scales[static_cast<size_t>(row_base + r) * num_groups + g];
                acc_f[r] += static_cast<float>(acc_i[r]) * (ws * sx);
            }
        }
        for (int32_t r = 0; r < 16; ++r) {
            y[row_base + r] = acc_f[r];
        }
    }
}

#if RHEN_HAS_NEON
void compute_tile_neon(
    const uint8_t* packed_weights,
    const float* group_scales,
    const int8_t* luts,
    const float* x_scales,
    float* y,
    int32_t tile_start,
    int32_t tile_end,
    int32_t cols,
    int32_t group_size
) {
    const int32_t bytes_per_row = cols / 4;
    const int32_t bytes_per_group = group_size / 4;
    const int32_t num_groups = cols / group_size;
    const int32_t pairs_per_group = group_size / 2;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);

    for (int32_t t = tile_start; t < tile_end; ++t) {
        const int32_t row_base = t * 16;
        const uint8_t* tile_ptr = packed_weights + static_cast<size_t>(t) * bytes_per_row * 16;
        float acc_f[16] = {0.0f};

        for (int32_t g = 0; g < num_groups; ++g) {
            int32x4_t acc0 = vdupq_n_s32(0);
            int32x4_t acc1 = vdupq_n_s32(0);
            int32x4_t acc2 = vdupq_n_s32(0);
            int32x4_t acc3 = vdupq_n_s32(0);

            const int8_t* g_lut = luts + static_cast<size_t>(g) * pairs_per_group * 16;
            const uint8_t* g_ptr = tile_ptr + static_cast<size_t>(g) * bytes_per_group * 16;

            for (int32_t b = 0; b < bytes_per_group; ++b) {
                const int8x16_t lut0 = vld1q_s8(g_lut + static_cast<size_t>(2 * b) * 16);
                const int8x16_t lut1 = vld1q_s8(g_lut + static_cast<size_t>(2 * b + 1) * 16);
                const uint8x16_t w_bytes = vld1q_u8(g_ptr + static_cast<size_t>(b) * 16);

                const uint8x16_t idx0 = vandq_u8(w_bytes, mask_lo);
                const uint8x16_t idx1 = vshrq_n_u8(w_bytes, 4);

                const int8x16_t v0 = vqtbl1q_s8(lut0, idx0);
                const int8x16_t v1 = vqtbl1q_s8(lut1, idx1);

                const int16x8_t sum_lo = vaddl_s8(vget_low_s8(v0), vget_low_s8(v1));
                const int16x8_t sum_hi = vaddl_high_s8(v0, v1);

                acc0 = vaddw_s16(acc0, vget_low_s16(sum_lo));
                acc1 = vaddw_high_s16(acc1, sum_lo);
                acc2 = vaddw_s16(acc2, vget_low_s16(sum_hi));
                acc3 = vaddw_high_s16(acc3, sum_hi);
            }

            int32_t acc_i[16];
            vst1q_s32(acc_i + 0, acc0);
            vst1q_s32(acc_i + 4, acc1);
            vst1q_s32(acc_i + 8, acc2);
            vst1q_s32(acc_i + 12, acc3);

            const float sx = x_scales[g];
            for (int32_t r = 0; r < 16; ++r) {
                const float ws = group_scales[static_cast<size_t>(row_base + r) * num_groups + g];
                acc_f[r] += static_cast<float>(acc_i[r]) * (ws * sx);
            }
        }
        for (int32_t r = 0; r < 16; ++r) {
            y[row_base + r] = acc_f[r];
        }
    }
}
#endif

}  // namespace

extern "C" {

const char* rhen_lut_backend_name(void) {
#if RHEN_HAS_NEON
    return "arm64_neon_vqtbl1q_s8";
#else
    return "cpp20_lut_scalar_fallback";
#endif
}

int rhen_lut_pack_ternary(
    const int8_t* ternary_weights,
    const float* group_scales,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    uint8_t* out_packed,
    float* out_scales
) {
    if (!ternary_weights || !group_scales || !out_packed || !out_scales ||
        !valid_dims(rows, cols, group_size)) {
        return -1;
    }
    const int32_t tiles = rows / 16;
    const int32_t bytes_per_row = cols / 4;
    const int32_t num_groups = cols / group_size;

    for (int32_t t = 0; t < tiles; ++t) {
        const int32_t row_base = t * 16;
        uint8_t* tile_ptr = out_packed + static_cast<size_t>(t) * bytes_per_row * 16;
        for (int32_t b = 0; b < bytes_per_row; ++b) {
            const int32_t c0 = 4 * b;
            for (int32_t r = 0; r < 16; ++r) {
                const int8_t* wr = ternary_weights + static_cast<size_t>(row_base + r) * cols + c0;
                const uint8_t packed =
                    static_cast<uint8_t>(encode_trit(wr[0])) |
                    static_cast<uint8_t>(encode_trit(wr[1]) << 2) |
                    static_cast<uint8_t>(encode_trit(wr[2]) << 4) |
                    static_cast<uint8_t>(encode_trit(wr[3]) << 6);
                tile_ptr[static_cast<size_t>(b) * 16 + r] = packed;
            }
        }
    }
    const size_t total_scales = static_cast<size_t>(rows) * num_groups;
    std::copy(group_scales, group_scales + total_scales, out_scales);
    return 0;
}

int rhen_lut_gemv_neon(
    const uint8_t* packed_weights,
    const float* group_scales,
    const float* x,
    float* y,
    int32_t rows,
    int32_t cols,
    int32_t group_size,
    int32_t num_threads
) {
    if (!packed_weights || !group_scales || !x || !y || !valid_dims(rows, cols, group_size)) {
        return -1;
    }
    std::vector<int8_t> luts;
    std::vector<float> x_scales;
    build_activation_luts(x, cols, group_size, luts, x_scales);

    const int32_t tiles = rows / 16;
    const int32_t capped = std::clamp(num_threads <= 0 ? 4 : num_threads, 1, 4);
    const int32_t workers = std::min(capped, tiles);

    auto run_range = [&](int32_t t0, int32_t t1) {
#if RHEN_HAS_NEON
        compute_tile_neon(packed_weights, group_scales, luts.data(), x_scales.data(),
                          y, t0, t1, cols, group_size);
#else
        compute_tile_scalar(packed_weights, group_scales, luts.data(), x_scales.data(),
                            y, t0, t1, cols, group_size);
#endif
    };

    if (workers <= 1) {
        run_range(0, tiles);
        return 0;
    }
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers));
    const int32_t chunk = (tiles + workers - 1) / workers;
    for (int32_t w = 0; w < workers; ++w) {
        const int32_t t0 = w * chunk;
        const int32_t t1 = std::min(tiles, t0 + chunk);
        if (t0 < t1) {
            pool.emplace_back(run_range, t0, t1);
        }
    }
    for (auto& th : pool) th.join();
    return 0;
}

int rhen_lut_gemv_ref(
    const uint8_t* packed_weights,
    const float* group_scales,
    const float* x,
    float* y,
    int32_t rows,
    int32_t cols,
    int32_t group_size
) {
    if (!packed_weights || !group_scales || !x || !y || !valid_dims(rows, cols, group_size)) {
        return -1;
    }
    std::vector<int8_t> luts;
    std::vector<float> x_scales;
    build_activation_luts(x, cols, group_size, luts, x_scales);
    compute_tile_scalar(packed_weights, group_scales, luts.data(), x_scales.data(),
                        y, 0, rows / 16, cols, group_size);
    return 0;
}

}  // extern "C"
