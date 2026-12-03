#include "rhen_vertical_stack.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

#include "bitplane_format/rhen_bitplane.hpp"

namespace rhen::stack {

namespace {

constexpr uint64_t kM3ProWorkingSetCeilingBytes = 14302209638ULL; // ~13.32 GB Metal recommendedMaxWorkingSetSize on 18GB M3 Pro

bool contains_ci(const std::string& hay, const char* needle) {
    const size_t nlen = std::strlen(needle);
    if (nlen == 0 || hay.size() < nlen) return false;
    for (size_t i = 0; i + nlen <= hay.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < nlen; ++j) {
            if (std::tolower(static_cast<unsigned char>(hay[i + j])) !=
                std::tolower(static_cast<unsigned char>(needle[j]))) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

bool contains_arabic_utf8(const std::string& s) {
    // Arabic UTF-8 lead bytes 0xD8..0xDB followed by 0x80..0xBF (U+0600..U+06FF)
    for (size_t i = 0; i + 1 < s.size(); ++i) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
        if ((b0 >= 0xD8U && b0 <= 0xDBU) && (b1 >= 0x80U && b1 <= 0xBFU)) {
            return true;
        }
    }
    return false;
}

} // namespace

StackRouteDecision route_vertical_stack(
    const std::string& prompt,
    float whitebox_uncertainty,
    uint64_t base_resident_bytes,
    uint64_t per_pack_bytes
) {
    StackRouteDecision d{};
    // Pack-01 (bit 0): Core Reasoning — baseline reasoning die
    d.active_pack_mask |= (1U << 0);

    // Pack-02 (bit 1): Systems & Code
    if (contains_ci(prompt, "code") || contains_ci(prompt, "c++") || contains_ci(prompt, "python") ||
        contains_ci(prompt, "swift") || contains_ci(prompt, "metal") || contains_ci(prompt, "def ") ||
        contains_ci(prompt, "fn ") || contains_ci(prompt, "kernel") || contains_ci(prompt, "bug")) {
        d.active_pack_mask |= (1U << 1);
    }

    // Pack-03 (bit 2): Arabic / Bilingual Precision
    if (contains_arabic_utf8(prompt) || contains_ci(prompt, "arabic") || contains_ci(prompt, "bilingual")) {
        d.active_pack_mask |= (1U << 2);
    }

    // Pack-04 (bit 3): Formal Math & Proofs
    if (contains_ci(prompt, "prove") || contains_ci(prompt, "proof") || contains_ci(prompt, "theorem") ||
        contains_ci(prompt, "unsat") || contains_ci(prompt, "integral") || contains_ci(prompt, "matrix") ||
        contains_ci(prompt, "equation") || whitebox_uncertainty >= 0.62f) {
        d.active_pack_mask |= (1U << 3);
    }

    d.stream_p2_p3_refinement = (whitebox_uncertainty >= 0.45f);

    uint32_t count = 0;
    for (uint32_t b = 0; b < 4; ++b) {
        if ((d.active_pack_mask >> b) & 1U) ++count;
    }
    d.estimated_resident_bytes = base_resident_bytes + static_cast<uint64_t>(count) * per_pack_bytes;
    d.fits_m3_pro_18gb = (d.estimated_resident_bytes <= kM3ProWorkingSetCeilingBytes);
    return d;
}

rhen_status_t compose_effective_weights(
    const float* w_base,
    uint32_t rows,
    uint32_t cols,
    const std::vector<LowRankDeltaView>& active_packs,
    std::vector<float>& out_w_effective
) {
    if (!w_base || rows == 0 || cols == 0) return RHEN_STATUS_INVALID_ARGUMENT;
    const size_t total = static_cast<size_t>(rows) * cols;
    out_w_effective.assign(w_base, w_base + total);

    for (const auto& p : active_packs) {
        if (!p.b_matrix || !p.a_matrix || p.rows != rows || p.cols != cols || p.rank == 0) {
            return RHEN_STATUS_INVALID_ARGUMENT;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            float* dst_row = out_w_effective.data() + static_cast<size_t>(r) * cols;
            const float* b_row = p.b_matrix + static_cast<size_t>(r) * p.rank;
            for (uint32_t k = 0; k < p.rank; ++k) {
                const float scaled_b = p.alpha * b_row[k];
                const float* a_row = p.a_matrix + static_cast<size_t>(k) * cols;
                for (uint32_t c = 0; c < cols; ++c) {
                    dst_row[c] += scaled_b * a_row[c];
                }
            }
        }
    }
    return RHEN_STATUS_OK;
}

rhen_status_t vertical_stack_gemv(
    const float* w_base,
    uint32_t rows,
    uint32_t cols,
    const std::vector<LowRankDeltaView>& active_packs,
    const float* x_vec,
    std::vector<float>& out_y
) {
    if (!w_base || !x_vec || rows == 0 || cols == 0) return RHEN_STATUS_INVALID_ARGUMENT;
    out_y.assign(rows, 0.0f);

    // 1. Immutable Die 0 trunk projection: y = W_base @ x
    for (uint32_t r = 0; r < rows; ++r) {
        const float* w_row = w_base + static_cast<size_t>(r) * cols;
        float acc = 0.0f;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += w_row[c] * x_vec[c];
        }
        out_y[r] = acc;
    }

    // 2. Factored O((rows + cols) * rank) vertical TSV delta accumulation: y += alpha_k * B_k @ (A_k @ x)
    std::vector<float> latent;
    for (const auto& p : active_packs) {
        if (!p.b_matrix || !p.a_matrix || p.rows != rows || p.cols != cols || p.rank == 0) {
            return RHEN_STATUS_INVALID_ARGUMENT;
        }
        latent.assign(p.rank, 0.0f);
        for (uint32_t k = 0; k < p.rank; ++k) {
            const float* a_row = p.a_matrix + static_cast<size_t>(k) * cols;
            float z = 0.0f;
            for (uint32_t c = 0; c < cols; ++c) {
                z += a_row[c] * x_vec[c];
            }
            latent[k] = z;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            const float* b_row = p.b_matrix + static_cast<size_t>(r) * p.rank;
            float delta = 0.0f;
            for (uint32_t k = 0; k < p.rank; ++k) {
                delta += b_row[k] * latent[k];
            }
            out_y[r] += p.alpha * delta;
        }
    }
    return RHEN_STATUS_OK;
}

} // namespace rhen::stack

extern "C" {

int rhen_stack_verify_trunk_file(const char* rhen_path, uint64_t* out_file_bytes, char* out_merkle_hex65) {
    if (!rhen_path) return static_cast<int>(RHEN_STATUS_INVALID_ARGUMENT);
    rhen::RhenContainerSummary sum{};
    const rhen_status_t st = rhen::verify_rhen_container(rhen_path, &sum);
    if (st == RHEN_STATUS_OK) {
        if (out_file_bytes) *out_file_bytes = sum.total_file_bytes;
        if (out_merkle_hex65) {
            for (size_t i = 0; i < 32; ++i) {
                std::snprintf(out_merkle_hex65 + i * 2, 3, "%02x", sum.header.merkle_root[i]);
            }
            out_merkle_hex65[64] = '\0';
        }
    }
    return static_cast<int>(st);
}

uint32_t rhen_stack_route_mask(const char* prompt_utf8, float whitebox_uncertainty, uint32_t* out_stream_refine) {
    const std::string p = prompt_utf8 ? prompt_utf8 : "";
    const auto dec = rhen::stack::route_vertical_stack(p, whitebox_uncertainty, 7600ULL * 1024ULL * 1024ULL);
    if (out_stream_refine) *out_stream_refine = dec.stream_p2_p3_refinement ? 1U : 0U;
    return dec.active_pack_mask;
}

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
) {
    if (!w_base || !b_mat || !a_mat || !x_vec || !out_y) {
        return static_cast<int>(RHEN_STATUS_INVALID_ARGUMENT);
    }
    rhen::stack::LowRankDeltaView view{"c_abi_pack", rows, cols, rank, alpha, b_mat, a_mat};
    std::vector<float> y;
    const rhen_status_t st = rhen::stack::vertical_stack_gemv(w_base, rows, cols, {view}, x_vec, y);
    if (st == RHEN_STATUS_OK) {
        std::memcpy(out_y, y.data(), static_cast<size_t>(rows) * sizeof(float));
    }
    return static_cast<int>(st);
}

} // extern "C"
