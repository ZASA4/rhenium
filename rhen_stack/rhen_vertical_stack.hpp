#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "rhen/rhen_c_api.h"

namespace rhen::stack {

struct LowRankDeltaView {
    std::string pack_id;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t rank = 0;
    float alpha = 1.0f;
    const float* b_matrix = nullptr; // [rows x rank] row-major
    const float* a_matrix = nullptr; // [rank x cols] row-major
};

struct StackRouteDecision {
    uint32_t active_pack_mask = 0; // bit 0: reasoning, bit 1: code, bit 2: arabic, bit 3: math
    bool stream_p2_p3_refinement = false;
    uint64_t estimated_resident_bytes = 0;
    bool fits_m3_pro_18gb = true;
};

// TSV-style prompt + white-box uncertainty dynamic router
StackRouteDecision route_vertical_stack(
    const std::string& prompt,
    float whitebox_uncertainty,
    uint64_t base_resident_bytes,
    uint64_t per_pack_bytes = 25ULL * 1024ULL * 1024ULL
);

// Compose W_effective = W_base + sum_{k in active_stack} alpha_k * (B_k @ A_k)
// without mutating W_base, and optionally compute y = W_effective @ x.
rhen_status_t compose_effective_weights(
    const float* w_base,
    uint32_t rows,
    uint32_t cols,
    const std::vector<LowRankDeltaView>& active_packs,
    std::vector<float>& out_w_effective
);

rhen_status_t vertical_stack_gemv(
    const float* w_base,
    uint32_t rows,
    uint32_t cols,
    const std::vector<LowRankDeltaView>& active_packs,
    const float* x_vec,
    std::vector<float>& out_y
);

} // namespace rhen::stack

extern "C" {

// Verify a .rhen base trunk container via C++20 rhen_core Merkle check (0 = RHEN_STATUS_OK)
int rhen_stack_verify_trunk_file(const char* rhen_path, uint64_t* out_file_bytes, char* out_merkle_hex65);

// TSV dynamic stack router C-ABI hook (returns bitmask of Packs 0..3 to mount for prompt + uncertainty)
uint32_t rhen_stack_route_mask(const char* prompt_utf8, float whitebox_uncertainty, uint32_t* out_stream_refine);

// Compute y = (W_base + alpha * (B @ A)) @ x in C++20 without mutating W_base
int rhen_stack_apply_lowrank_gemv_f32(
    const float* w_base,
    uint32_t rows,
    uint32_t cols,
    uint32_t rank,
    float alpha,
    const float* b_mat,
    const float* a_mat,
    const float* x_vec,
    float* out_y
);

} // extern "C"
