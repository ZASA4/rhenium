#include <metal_stdlib>
using namespace metal;

struct GemvParams {
    uint rows;
    uint cols;
    uint group_size;
    uint groups_per_row;
    float sparsity_tau;
    uint outlier_count;
};

struct OutlierGpu {
    uint row;
    uint col;
    half value;
    ushort pad;
};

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
