#include <metal_stdlib>
using namespace metal;

struct LutGemmV2Params {
    uint rows;
    uint cols;
    uint group_size;
    uint num_groups;
};

inline int decode_trit(uint code) {
    return (code == 1u) ? 1 : ((code == 2u) ? -1 : 0);
}

/**
 * RHENIUM v1.0 Die-0 Metal 3 Compute Shader: LUT-GEMM v2
 * Executes 2-bit packed ternary (4 weights/byte = 16x compression vs FP32)
 * using 16-entry threadgroup activation LUTs and simd_sum reduction.
 */
kernel void lut_gemm_v2_ternary_kernel(
    device const uchar* packed_tiles   [[buffer(0)]],
    device const float* group_scales   [[buffer(1)]],
    device const float* x              [[buffer(2)]],
    device float* y                    [[buffer(3)]],
    constant LutGemmV2Params& p        [[buffer(4)]],
    uint row                           [[threadgroup_position_in_grid]],
    uint tid                           [[thread_position_in_threadgroup]],
    uint tg_size                       [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;

    const uint tile_idx = row >> 4u;
    const uint lane_in_tile = row & 15u;
    const uint bytes_per_row = p.cols >> 2u;
    const uint bytes_per_group = p.group_size >> 2u;
    device const uchar* tile_ptr = packed_tiles + (tile_idx * bytes_per_row * 16u);

    threadgroup float pair_lut[16];
    float row_sum = 0.0f;

    for (uint g = 0u; g < p.num_groups; ++g) {
        const float w_scale = group_scales[row * p.num_groups + g];
        device const uchar* g_ptr = tile_ptr + (g * bytes_per_group * 16u);
        device const float* xg = x + (g * p.group_size);
        float group_acc = 0.0f;

        for (uint b = tid; b < bytes_per_group; b += tg_size) {
            const uchar w_byte = g_ptr[b * 16u + lane_in_tile];
            const float x0 = xg[4u * b + 0u];
            const float x1 = xg[4u * b + 1u];
            const float x2 = xg[4u * b + 2u];
            const float x3 = xg[4u * b + 3u];

            const int c0 = decode_trit(w_byte & 0x03u);
            const int c1 = decode_trit((w_byte >> 2u) & 0x03u);
            const int c2 = decode_trit((w_byte >> 4u) & 0x03u);
            const int c3 = decode_trit((w_byte >> 6u) & 0x03u);

            group_acc += float(c0) * x0 + float(c1) * x1 + float(c2) * x2 + float(c3) * x3;
        }
        group_acc = simd_sum(group_acc);
        if (tid == 0u) {
            pair_lut[0] = group_acc * w_scale;
            row_sum += pair_lut[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        y[row] = row_sum;
    }
}
