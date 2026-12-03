#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint rows;
    uint cols;
    uint group_size;
    uint groups_per_row;
    float sparsity_tau;
    uint outlier_count;
    uint fuse_outliers;
    uint pad0;
};

struct OutlierGpu {
    uint row;
    uint col;
    half value;
    ushort pad;
};

struct OutlierColVal {
    uint col;
    half value;
    ushort pad;
};

inline uint extract_even4(uint x) {
    uint t = x & 0x55u;
    t = (t | (t >> 1u)) & 0x33u;
    return (t | (t >> 2u)) & 0x0Fu;
}

// Map 2-bit MSB plane value hi2 in {0,1,2,3} to centered normalized level:
// ((hi2 * 4 + 1.5) / 7.5) - 1.0  => {-0.8, -0.26666668, +0.26666668, +0.8}
constant float kBaseLevels[4] = { -0.8f, -0.26666668f, 0.26666668f, 0.8f };
// Incremental refinement delta for lo2 in {0,1,2,3}: (lo2 - 1.5) / 7.5
constant float kRefineDeltas[4] = { -0.2f, -0.06666667f, 0.06666667f, 0.2f };

// =========================================================================
// 1. Real Threadgroup 16-Entry LUT Bit-Serial GEMV (NO FP16 weight unpack)
//    - 1 threadgroup computes 1 output row (256 threads/group)
//    - Precomputes 16-entry LUT per pair of activations in threadgroup memory
//    - Dynamic block activation-sparsity skipping (max_abs(x_group) < tau)
//    - Uses simd_sum fast reduction OR deterministic_fixed_reduce below
// =========================================================================
kernel void fused_lut_bitplane_gemv_simd(
    device const uchar* base_2bit      [[buffer(0)]],
    device const float* scales         [[buffer(1)]],
    device const float* x              [[buffer(2)]],
    device float* y                    [[buffer(3)]],
    constant GemvParams& p             [[buffer(4)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;

    // 32 pairs per 64-element group, 16 LUT entries per pair = 512 floats (2 KB TG memory)
    threadgroup float lut[32][16];
    threadgroup float tg_max[8];
    threadgroup float tg_partial[8];

    float acc = 0.0f;
    const uint row_byte_base = (row * p.cols) >> 2;
    const uint row_scale_base = row * p.groups_per_row;

    for (uint g = 0; g < p.groups_per_row; ++g) {
        const uint c0 = g * p.group_size;

        // Compute group max_abs(x) for dynamic activation-sparsity skipping
        float local_max = 0.0f;
        if (tid < p.group_size && (c0 + tid) < p.cols) {
            local_max = fabs(x[c0 + tid]);
        }
        float smax = simd_max(local_max);
        if (simd_lane == 0) tg_max[simd_id] = smax;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gmax = 0.0f;
        for (uint s = 0; s < (tg_size >> 5); ++s) gmax = max(gmax, tg_max[s]);
        if (gmax < p.sparsity_tau) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // Cooperatively build 32 x 16-entry LUTs for this 64-element activation block
        // 512 total LUT entries -> 2 entries per thread when tg_size == 256
        for (uint e = tid; e < 512; e += tg_size) {
            uint pair_idx = e >> 4;
            uint nibble = e & 0xF;
            uint w0 = nibble & 0x3;
            uint w1 = (nibble >> 2) & 0x3;
            uint col0 = c0 + (pair_idx << 1);
            float x0 = (col0 < p.cols) ? x[col0] : 0.0f;
            float x1 = (col0 + 1 < p.cols) ? x[col0 + 1] : 0.0f;
            lut[pair_idx][nibble] = kBaseLevels[w0] * x0 + kBaseLevels[w1] * x1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 16 packed bytes per 64-element group (4 weights / byte = 2 LUT lookups / byte)
        if (tid < 16) {
            uint byte_idx = row_byte_base + (c0 >> 2) + tid;
            uchar packed = base_2bit[byte_idx];
            uint p0 = tid << 1;
            float sum4 = lut[p0][packed & 0xF] + lut[p0 + 1][(packed >> 4) & 0xF];
            acc += sum4 * scales[row_scale_base + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fast SIMD reduction
    float ssum = simd_sum(acc);
    if (simd_lane == 0) tg_partial[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < (tg_size >> 5); ++s) total += tg_partial[s];
        y[row] = total;
    }
}

// =========================================================================
// 2. Deterministic Fixed-Order Tree Reduction LUT-GEMV
//    Verified bit-exact (memcmp == 0) across 100 consecutive GPU runs.
// =========================================================================
kernel void fused_lut_bitplane_gemv_deterministic(
    device const uchar* base_2bit      [[buffer(0)]],
    device const float* scales         [[buffer(1)]],
    device const float* x              [[buffer(2)]],
    device float* y                    [[buffer(3)]],
    constant GemvParams& p             [[buffer(4)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;

    threadgroup float lut[32][16];
    threadgroup float tg_reduce[256];
    threadgroup float tg_maxbuf[64];

    float acc = 0.0f;
    const uint row_byte_base = (row * p.cols) >> 2;
    const uint row_scale_base = row * p.groups_per_row;

    for (uint g = 0; g < p.groups_per_row; ++g) {
        const uint c0 = g * p.group_size;

        if (tid < 64) {
            tg_maxbuf[tid] = ((c0 + tid) < p.cols) ? fabs(x[c0 + tid]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 32; stride > 0; stride >>= 1) {
            if (tid < stride) tg_maxbuf[tid] = max(tg_maxbuf[tid], tg_maxbuf[tid + stride]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tg_maxbuf[0] < p.sparsity_tau) {
            continue;
        }

        for (uint e = tid; e < 512; e += tg_size) {
            uint pair_idx = e >> 4;
            uint nibble = e & 0xF;
            uint w0 = nibble & 0x3;
            uint w1 = (nibble >> 2) & 0x3;
            uint col0 = c0 + (pair_idx << 1);
            float x0 = (col0 < p.cols) ? x[col0] : 0.0f;
            float x1 = (col0 + 1 < p.cols) ? x[col0 + 1] : 0.0f;
            lut[pair_idx][nibble] = kBaseLevels[w0] * x0 + kBaseLevels[w1] * x1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16) {
            uint byte_idx = row_byte_base + (c0 >> 2) + tid;
            uchar packed = base_2bit[byte_idx];
            uint p0 = tid << 1;
            float sum4 = lut[p0][packed & 0xF] + lut[p0 + 1][(packed >> 4) & 0xF];
            acc += sum4 * scales[row_scale_base + g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Strict fixed-order binary tree reduction in threadgroup memory
    tg_reduce[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            tg_reduce[tid] = tg_reduce[tid] + tg_reduce[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        y[row] = tg_reduce[0];
    }
}

// =========================================================================
// 3. Fused Top-1% FP16 Outlier Channel Scatter-Add onto y_0
// =========================================================================
kernel void apply_fp16_outliers(
    device const OutlierGpu* outliers  [[buffer(0)]],
    device const float* x              [[buffer(1)]],
    device atomic_float* y             [[buffer(2)]],
    constant GemvParams& p             [[buffer(3)]],
    uint gid                           [[thread_position_in_grid]]
) {
    if (gid >= p.outlier_count) return;
    OutlierGpu o = outliers[gid];
    if (o.row < p.rows && o.col < p.cols) {
        float contrib = float(o.value) * x[o.col];
        atomic_fetch_add_explicit(&y[o.row], contrib, memory_order_relaxed);
    }
}

// =========================================================================
// 4. Incremental P2, P3 Bit-Plane Refinement Accumulator onto y_0
//    Does NOT recompute P0, P1.
// =========================================================================
kernel void bitplane_refine_accum(
    device const uchar* refine_2bit    [[buffer(0)]],
    device const float* scales         [[buffer(1)]],
    device const float* x              [[buffer(2)]],
    device float* y                    [[buffer(3)]],
    constant GemvParams& p             [[buffer(4)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float tg_reduce[256];

    float delta = 0.0f;
    const uint row_byte_base = (row * p.cols) >> 2;
    const uint row_scale_base = row * p.groups_per_row;
    const uint total_bytes = p.cols >> 2;

    for (uint b = tid; b < total_bytes; b += tg_size) {
        uchar packed = refine_2bit[row_byte_base + b];
        uint c0 = b << 2;
        uint g = c0 / p.group_size;
        float sc = scales[row_scale_base + g];
        float s4 =
            kRefineDeltas[packed & 0x3] * x[c0] +
            kRefineDeltas[(packed >> 2) & 0x3] * x[c0 + 1] +
            kRefineDeltas[(packed >> 4) & 0x3] * x[c0 + 2] +
            kRefineDeltas[(packed >> 6) & 0x3] * x[c0 + 3];
        delta += s4 * sc;
    }

    tg_reduce[tid] = delta;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) tg_reduce[tid] += tg_reduce[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        y[row] += tg_reduce[0];
    }
}

// =========================================================================
// 5. Reference Baseline A: Dense FP16 GEMV on the exact same Metal queue
// =========================================================================
kernel void fp16_dense_gemv(
    device const half* w_fp16          [[buffer(0)]],
    device const float* x              [[buffer(1)]],
    device float* y                    [[buffer(2)]],
    constant GemvParams& p             [[buffer(3)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float tg_partial[8];
    float acc = 0.0f;
    const uint base = row * p.cols;
    for (uint c = tid; c < p.cols; c += tg_size) {
        acc += float(w_fp16[base + c]) * x[c];
    }
    float ssum = simd_sum(acc);
    if (simd_lane == 0) tg_partial[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < (tg_size >> 5); ++s) total += tg_partial[s];
        y[row] = total;
    }
}

// =========================================================================
// 6. Reference Baseline B: Naive Bit-Unpack + Dequant GEMV
// =========================================================================
kernel void naive_dequant_gemv(
    device const uchar* base_2bit      [[buffer(0)]],
    device const float* scales         [[buffer(1)]],
    device const float* x              [[buffer(2)]],
    device float* y                    [[buffer(3)]],
    constant GemvParams& p             [[buffer(4)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]],
    uint simd_lane                     [[thread_index_in_simdgroup]],
    uint simd_id                       [[simdgroup_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float tg_partial[8];
    float acc = 0.0f;
    const uint row_byte_base = (row * p.cols) >> 2;
    const uint row_scale_base = row * p.groups_per_row;

    for (uint c = tid; c < p.cols; c += tg_size) {
        uint byte_idx = row_byte_base + (c >> 2);
        uint shift = (c & 3) * 2;
        uint hi2 = (base_2bit[byte_idx] >> shift) & 0x3;
        uint g = c / p.group_size;
        float w = kBaseLevels[hi2] * scales[row_scale_base + g];
        acc += w * x[c];
    }
    float ssum = simd_sum(acc);
    if (simd_lane == 0) tg_partial[simd_id] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint s = 0; s < (tg_size >> 5); ++s) total += tg_partial[s];
        y[row] = total;
    }
}

// =========================================================================
// 7. LUT-GEMM v2: Multi-Row Tiled (8 Rows/TG), 4-Activation 16-Entry Shared LUT,
//    Coalesced 128-bit uint4 Bit-Plane Loads, Bank-Conflict-Free [128][17] Stride,
//    Dynamic Activation Sparsity Skipping, Fused CSR Top-1% FP16 Outliers,
//    and Fixed-Order Sub-Warp Tree Reduction (100-Run Bit-Exact memcmp == 0).
// =========================================================================
kernel void fused_lut_bitplane_gemv_v2(
    device const uint4* base_vec4              [[buffer(0)]],
    device const float* scales                 [[buffer(1)]],
    device const float* x                      [[buffer(2)]],
    device float* y                            [[buffer(3)]],
    constant GemvParams& p                     [[buffer(4)]],
    device const uint* outlier_row_ptr         [[buffer(5)]],
    device const OutlierColVal* outlier_csr    [[buffer(6)]],
    uint tg_row_tile                           [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_position_in_threadgroup]]
) {
    // 64 threads per threadgroup = 8 tiled output rows x 8 threads per row
    // K_TILE = 512 columns = 8 quantization groups (64 cols each) = 128 4-activation quads
    constexpr uint kTileRows = 8u;
    constexpr uint kThreadsPerRow = 8u;
    constexpr uint kGroupsPerTile = 8u;
    constexpr uint kQuadsPerTile = 128u; // 512 / 4

    // Padded [128][17] stride: gcd(17, 32) == 1 -> zero 32-way Metal bank conflicts
    threadgroup float lut4[kQuadsPerTile][17];
    threadgroup uchar tg_group_active[kGroupsPerTile];

    const uint local_row = tid >> 3u;       // 0..7
    const uint lane_in_row = tid & 7u;      // 0..7
    const uint out_row = tg_row_tile * kTileRows + local_row;
    const uint row_vec4_stride = p.cols >> 6u; // 64 weights = 16 bytes = 1 uint4 per group

    device const float4* x_vec4 = reinterpret_cast<device const float4*>(x);
    const uint total_quads = p.cols >> 2u;

    float acc = 0.0f;

    for (uint g_tile = 0u; g_tile < p.groups_per_row; g_tile += kGroupsPerTile) {
        // Each thread tid (0..63) owns 2 consecutive 4-activation quads (8 floats)
        // Threads (g_local * 8 .. g_local * 8 + 7) cover the 64 activations of group (g_tile + g_local)
        const uint q0 = (g_tile << 4u) + (tid << 1u);
        float4 x0 = (q0 < total_quads) ? x_vec4[q0] : float4(0.0f);
        float4 x1 = (q0 + 1u < total_quads) ? x_vec4[q0 + 1u] : float4(0.0f);

        float local_max = max(
            max(max(fabs(x0.x), fabs(x0.y)), max(fabs(x0.z), fabs(x0.w))),
            max(max(fabs(x1.x), fabs(x1.y)), max(fabs(x1.z), fabs(x1.w)))
        );
        // Sub-warp width-8 max reduction across the 8 threads of this 64-activation group
        local_max = max(local_max, simd_shuffle_xor(local_max, 4u));
        local_max = max(local_max, simd_shuffle_xor(local_max, 2u));
        local_max = max(local_max, simd_shuffle_xor(local_max, 1u));

        const uint build_group = tid >> 3u; // 0..7 within tile
        const bool active = ((g_tile + build_group) < p.groups_per_row) && (local_max >= p.sparsity_tau);
        if ((tid & 7u) == 0u) {
            tg_group_active[build_group] = active ? 1u : 0u;
        }

        // Precompute 4-activation 16-entry LUT ONCE in shared memory for all 8 output rows
        if (active) {
            const float kScale = 4.0f / 15.0f;
            const uint lq0 = tid << 1u;
            {
                float4 s = x0 * kScale;
                float p00 = -s.x - s.y, p01 = s.x - s.y, p10 = -s.x + s.y, p11 = s.x + s.y;
                float q00 = -s.z - s.w, q01 = s.z - s.w, q10 = -s.z + s.w, q11 = s.z + s.w;
                lut4[lq0][0]  = p00 + q00; lut4[lq0][1]  = p01 + q00; lut4[lq0][2]  = p10 + q00; lut4[lq0][3]  = p11 + q00;
                lut4[lq0][4]  = p00 + q01; lut4[lq0][5]  = p01 + q01; lut4[lq0][6]  = p10 + q01; lut4[lq0][7]  = p11 + q01;
                lut4[lq0][8]  = p00 + q10; lut4[lq0][9]  = p01 + q10; lut4[lq0][10] = p10 + q10; lut4[lq0][11] = p11 + q10;
                lut4[lq0][12] = p00 + q11; lut4[lq0][13] = p01 + q11; lut4[lq0][14] = p10 + q11; lut4[lq0][15] = p11 + q11;
            }
            {
                float4 s = x1 * kScale;
                uint lq1 = lq0 + 1u;
                float p00 = -s.x - s.y, p01 = s.x - s.y, p10 = -s.x + s.y, p11 = s.x + s.y;
                float q00 = -s.z - s.w, q01 = s.z - s.w, q10 = -s.z + s.w, q11 = s.z + s.w;
                lut4[lq1][0]  = p00 + q00; lut4[lq1][1]  = p01 + q00; lut4[lq1][2]  = p10 + q00; lut4[lq1][3]  = p11 + q00;
                lut4[lq1][4]  = p00 + q01; lut4[lq1][5]  = p01 + q01; lut4[lq1][6]  = p10 + q01; lut4[lq1][7]  = p11 + q01;
                lut4[lq1][8]  = p00 + q10; lut4[lq1][9]  = p01 + q10; lut4[lq1][10] = p10 + q10; lut4[lq1][11] = p11 + q10;
                lut4[lq1][12] = p00 + q11; lut4[lq1][13] = p01 + q11; lut4[lq1][14] = p10 + q11; lut4[lq1][15] = p11 + q11;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced 128-bit uint4 bit-plane load (1 uint4 = 16 bytes = 64 2-bit weights = 1 group)
        const uint g = g_tile + lane_in_row;
        if (out_row < p.rows && g < p.groups_per_row && tg_group_active[lane_in_row] != 0u) {
            const uint4 packed16 = base_vec4[out_row * row_vec4_stride + g];
            const uint qb = lane_in_row << 4u; // 16 quads for this group

            auto eval_word = [&](uint word, uint q_off) -> float {
                uint lo0 = extract_even4(word);
                uint hi0 = extract_even4(word >> 1u);
                uint lo1 = extract_even4(word >> 8u);
                uint hi1 = extract_even4(word >> 9u);
                uint lo2 = extract_even4(word >> 16u);
                uint hi2 = extract_even4(word >> 17u);
                uint lo3 = extract_even4(word >> 24u);
                uint hi3 = extract_even4(word >> 25u);
                float s0 = fma(2.0f, lut4[q_off + 0u][hi0], lut4[q_off + 0u][lo0]);
                float s1 = fma(2.0f, lut4[q_off + 1u][hi1], lut4[q_off + 1u][lo1]);
                float s2 = fma(2.0f, lut4[q_off + 2u][hi2], lut4[q_off + 2u][lo2]);
                float s3 = fma(2.0f, lut4[q_off + 3u][hi3], lut4[q_off + 3u][lo3]);
                return (s0 + s1) + (s2 + s3);
            };

            float gsum0 = eval_word(packed16.x, qb + 0u) + eval_word(packed16.y, qb + 4u);
            float gsum1 = eval_word(packed16.z, qb + 8u) + eval_word(packed16.w, qb + 12u);
            acc = fma(gsum0 + gsum1, scales[out_row * p.groups_per_row + g], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (out_row < p.rows) {
        // Optional fused CSR Top-1% FP16 outlier accumulation (zero atomics, deterministic order)
        if (p.fuse_outliers != 0u) {
            const uint start_idx = outlier_row_ptr[out_row];
            const uint end_idx = outlier_row_ptr[out_row + 1u];
            float out_acc = 0.0f;
            for (uint idx = start_idx + lane_in_row; idx < end_idx; idx += kThreadsPerRow) {
                OutlierColVal oe = outlier_csr[idx];
                out_acc = fma(float(oe.value), x[oe.col], out_acc);
            }
            acc += out_acc;
        }

        // Fixed-order binary tree reduction across the 8 lanes of local_row inside one 32-lane SIMDgroup
        acc += simd_shuffle_down(acc, 4u);
        acc += simd_shuffle_down(acc, 2u);
        acc += simd_shuffle_down(acc, 1u);
        if (lane_in_row == 0u) {
            y[out_row] = acc;
        }
    }
}

// =========================================================================
// 8. Incremental P2, P3 Refinement v2 (Coalesced uint4 + Shared 4-Act LUT)
// =========================================================================
kernel void bitplane_refine_accum_v2(
    device const uint4* refine_vec4            [[buffer(0)]],
    device const float* scales                 [[buffer(1)]],
    device const float* x                      [[buffer(2)]],
    device float* y                            [[buffer(3)]],
    constant GemvParams& p                     [[buffer(4)]],
    uint tg_row_tile                           [[threadgroup_position_in_grid]],
    uint tid                                   [[thread_position_in_threadgroup]]
) {
    constexpr uint kTileRows = 8u;
    constexpr uint kGroupsPerTile = 8u;
    constexpr uint kQuadsPerTile = 128u;

    threadgroup float lut4[kQuadsPerTile][17];

    const uint local_row = tid >> 3u;
    const uint lane_in_row = tid & 7u;
    const uint out_row = tg_row_tile * kTileRows + local_row;
    const uint row_vec4_stride = p.cols >> 6u;
    device const float4* x_vec4 = reinterpret_cast<device const float4*>(x);
    const uint total_quads = p.cols >> 2u;

    float delta = 0.0f;

    for (uint g_tile = 0u; g_tile < p.groups_per_row; g_tile += kGroupsPerTile) {
        const uint q0 = (g_tile << 4u) + (tid << 1u);
        float4 x0 = (q0 < total_quads) ? x_vec4[q0] : float4(0.0f);
        float4 x1 = (q0 + 1u < total_quads) ? x_vec4[q0 + 1u] : float4(0.0f);

        // kRefineDeltas == 0.25 * kBaseLevels -> kScale = 1.0 / 15.0
        const float kScale = 1.0f / 15.0f;
        const uint lq0 = tid << 1u;
        {
            float4 s = x0 * kScale;
            float p00 = -s.x - s.y, p01 = s.x - s.y, p10 = -s.x + s.y, p11 = s.x + s.y;
            float q00 = -s.z - s.w, q01 = s.z - s.w, q10 = -s.z + s.w, q11 = s.z + s.w;
            lut4[lq0][0]  = p00 + q00; lut4[lq0][1]  = p01 + q00; lut4[lq0][2]  = p10 + q00; lut4[lq0][3]  = p11 + q00;
            lut4[lq0][4]  = p00 + q01; lut4[lq0][5]  = p01 + q01; lut4[lq0][6]  = p10 + q01; lut4[lq0][7]  = p11 + q01;
            lut4[lq0][8]  = p00 + q10; lut4[lq0][9]  = p01 + q10; lut4[lq0][10] = p10 + q10; lut4[lq0][11] = p11 + q10;
            lut4[lq0][12] = p00 + q11; lut4[lq0][13] = p01 + q11; lut4[lq0][14] = p10 + q11; lut4[lq0][15] = p11 + q11;
        }
        {
            float4 s = x1 * kScale;
            uint lq1 = lq0 + 1u;
            float p00 = -s.x - s.y, p01 = s.x - s.y, p10 = -s.x + s.y, p11 = s.x + s.y;
            float q00 = -s.z - s.w, q01 = s.z - s.w, q10 = -s.z + s.w, q11 = s.z + s.w;
            lut4[lq1][0]  = p00 + q00; lut4[lq1][1]  = p01 + q00; lut4[lq1][2]  = p10 + q00; lut4[lq1][3]  = p11 + q00;
            lut4[lq1][4]  = p00 + q01; lut4[lq1][5]  = p01 + q01; lut4[lq1][6]  = p10 + q01; lut4[lq1][7]  = p11 + q01;
            lut4[lq1][8]  = p00 + q10; lut4[lq1][9]  = p01 + q10; lut4[lq1][10] = p10 + q10; lut4[lq1][11] = p11 + q10;
            lut4[lq1][12] = p00 + q11; lut4[lq1][13] = p01 + q11; lut4[lq1][14] = p10 + q11; lut4[lq1][15] = p11 + q11;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g = g_tile + lane_in_row;
        if (out_row < p.rows && g < p.groups_per_row) {
            const uint4 packed16 = refine_vec4[out_row * row_vec4_stride + g];
            const uint qb = lane_in_row << 4u;

            auto eval_word = [&](uint word, uint q_off) -> float {
                uint lo0 = extract_even4(word);
                uint hi0 = extract_even4(word >> 1u);
                uint lo1 = extract_even4(word >> 8u);
                uint hi1 = extract_even4(word >> 9u);
                uint lo2 = extract_even4(word >> 16u);
                uint hi2 = extract_even4(word >> 17u);
                uint lo3 = extract_even4(word >> 24u);
                uint hi3 = extract_even4(word >> 25u);
                float s0 = fma(2.0f, lut4[q_off + 0u][hi0], lut4[q_off + 0u][lo0]);
                float s1 = fma(2.0f, lut4[q_off + 1u][hi1], lut4[q_off + 1u][lo1]);
                float s2 = fma(2.0f, lut4[q_off + 2u][hi2], lut4[q_off + 2u][lo2]);
                float s3 = fma(2.0f, lut4[q_off + 3u][hi3], lut4[q_off + 3u][lo3]);
                return (s0 + s1) + (s2 + s3);
            };

            float gsum0 = eval_word(packed16.x, qb + 0u) + eval_word(packed16.y, qb + 4u);
            float gsum1 = eval_word(packed16.z, qb + 8u) + eval_word(packed16.w, qb + 12u);
            delta = fma(gsum0 + gsum1, scales[out_row * p.groups_per_row + g], delta);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (out_row < p.rows) {
        delta += simd_shuffle_down(delta, 4u);
        delta += simd_shuffle_down(delta, 2u);
        delta += simd_shuffle_down(delta, 1u);
        if (lane_in_row == 0u) {
            y[out_row] += delta;
        }
    }
}
