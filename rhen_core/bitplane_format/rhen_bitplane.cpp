#include "rhen_bitplane.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

namespace rhen {

namespace {

uint64_t align_up_16k(uint64_t v) {
    return (v + (kPageSize - 1ULL)) & ~(uint64_t(kPageSize) - 1ULL);
}

void sha256_bytes(const uint8_t* data, size_t len, uint8_t out[32]) {
    CC_SHA256(data, static_cast<CC_LONG>(len), out);
}

void compute_merkle_root(const std::vector<uint8_t>& file_bytes_without_root, uint8_t out_root[32], uint32_t* out_chunks) {
    const size_t total = file_bytes_without_root.size();
    const size_t chunks = (total + kPageSize - 1) / kPageSize;
    if (out_chunks) *out_chunks = static_cast<uint32_t>(chunks);

    std::vector<std::array<uint8_t, 32>> level(std::max<size_t>(1, chunks));
    for (size_t i = 0; i < chunks; ++i) {
        const size_t off = i * kPageSize;
        const size_t len = std::min<size_t>(kPageSize, total - off);
        sha256_bytes(file_bytes_without_root.data() + off, len, level[i].data());
    }
    while (level.size() > 1) {
        std::vector<std::array<uint8_t, 32>> next;
        next.reserve((level.size() + 1) / 2);
        for (size_t i = 0; i < level.size(); i += 2) {
            uint8_t pair[64];
            std::memcpy(pair, level[i].data(), 32);
            std::memcpy(pair + 32, level[(i + 1 < level.size()) ? (i + 1) : i].data(), 32);
            std::array<uint8_t, 32> h{};
            sha256_bytes(pair, 64, h.data());
            next.push_back(h);
        }
        level = std::move(next);
    }
    std::memcpy(out_root, level[0].data(), 32);
}

} // namespace

uint16_t float_to_fp16_bits(float v) {
    __fp16 h = static_cast<__fp16>(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float fp16_bits_to_float(uint16_t bits) {
    __fp16 h = 0;
    std::memcpy(&h, &bits, sizeof(bits));
    return static_cast<float>(h);
}

QuantizedMatrix quantize_fp32_bitplanes(
    const float* weights,
    uint32_t rows,
    uint32_t cols,
    float outlier_fraction
) {
    QuantizedMatrix q;
    q.rows = rows;
    q.cols = cols;
    q.group_size = kGroupSize;

    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t packed_bytes = (total + 3) / 4;
    q.base_2bit.assign(packed_bytes, 0);
    q.refine_2bit.assign(packed_bytes, 0);

    const uint32_t groups_per_row = (cols + kGroupSize - 1) / kGroupSize;
    q.scales.assign(static_cast<size_t>(rows) * groups_per_row, 1.0f);

    // 1. Identify Top-1% outlier magnitudes globally
    std::vector<float> abs_vals(total);
    for (size_t i = 0; i < total; ++i) abs_vals[i] = std::fabs(weights[i]);
    const size_t k_outliers = std::max<size_t>(1, static_cast<size_t>(total * outlier_fraction));
    float threshold = 1e9f;
    if (k_outliers < total) {
        auto nth = abs_vals.begin() + static_cast<std::ptrdiff_t>(total - k_outliers);
        std::nth_element(abs_vals.begin(), nth, abs_vals.end());
        threshold = *nth;
    }

    q.outliers.reserve(k_outliers);
    std::vector<uint8_t> is_outlier(total, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(r) * cols + c;
            if (std::fabs(weights[idx]) >= threshold && q.outliers.size() < k_outliers) {
                is_outlier[idx] = 1;
                q.outliers.push_back(OutlierEntry{r, c, float_to_fp16_bits(weights[idx]), 0});
            }
        }
    }

    // 2. Per-group 4-bit symmetric quantization split into MSB-first P0,P1 (2-bit) and P2,P3 (2-bit)
    // Levels: 0..15 mapped uniformly onto [-scale, +scale] -> centered at 7.5
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t g = 0; g < groups_per_row; ++g) {
            const uint32_t c_start = g * kGroupSize;
            const uint32_t c_end = std::min(cols, c_start + kGroupSize);
            float max_abs = 1e-6f;
            for (uint32_t c = c_start; c < c_end; ++c) {
                const size_t idx = static_cast<size_t>(r) * cols + c;
                if (!is_outlier[idx]) {
                    max_abs = std::max(max_abs, std::fabs(weights[idx]));
                }
            }
            q.scales[static_cast<size_t>(r) * groups_per_row + g] = max_abs;

            for (uint32_t c = c_start; c < c_end; ++c) {
                const size_t idx = static_cast<size_t>(r) * cols + c;
                float val = is_outlier[idx] ? 0.0f : weights[idx];
                float norm = std::clamp(val / max_abs, -1.0f, 1.0f);
                // Map [-1, 1] -> [0, 15]
                int q4 = static_cast<int>(std::lround((norm + 1.0f) * 7.5f));
                q4 = std::clamp(q4, 0, 15);
                const uint8_t hi2 = static_cast<uint8_t>((q4 >> 2) & 0x3); // P0, P1
                const uint8_t lo2 = static_cast<uint8_t>(q4 & 0x3);        // P2, P3
                const size_t byte_idx = idx >> 2;
                const uint32_t shift = static_cast<uint32_t>((idx & 3) * 2);
                q.base_2bit[byte_idx] |= static_cast<uint8_t>(hi2 << shift);
                q.refine_2bit[byte_idx] |= static_cast<uint8_t>(lo2 << shift);
            }
        }
    }

    return q;
}

std::vector<float> dequantize_bitplanes_cpu(const QuantizedMatrix& q, bool include_refine, bool include_outliers) {
    const size_t total = static_cast<size_t>(q.rows) * q.cols;
    std::vector<float> out(total, 0.0f);
    const uint32_t groups_per_row = (q.cols + q.group_size - 1) / q.group_size;

    for (uint32_t r = 0; r < q.rows; ++r) {
        for (uint32_t c = 0; c < q.cols; ++c) {
            const size_t idx = static_cast<size_t>(r) * q.cols + c;
            const uint32_t g = c / q.group_size;
            const float scale = q.scales[static_cast<size_t>(r) * groups_per_row + g];
            const size_t byte_idx = idx >> 2;
            const uint32_t shift = static_cast<uint32_t>((idx & 3) * 2);
            const uint8_t hi2 = (q.base_2bit[byte_idx] >> shift) & 0x3;
            const uint8_t lo2 = include_refine ? ((q.refine_2bit[byte_idx] >> shift) & 0x3) : 2;
            // Base-only centers each 2-bit bin at +1.5 (mean of 0,1,2,3); refine adds exact lo2
            const float q4 = include_refine
                ? static_cast<float>((hi2 << 2) | lo2)
                : (static_cast<float>(hi2 << 2) + 1.5f);
            out[idx] = ((q4 / 7.5f) - 1.0f) * scale;
        }
    }

    if (include_outliers) {
        for (const auto& o : q.outliers) {
            if (o.row < q.rows && o.col < q.cols) {
                out[static_cast<size_t>(o.row) * q.cols + o.col] = fp16_bits_to_float(o.fp16_bits);
            }
        }
    }
    return out;
}

rhen_status_t write_rhen_container(
    const std::string& path,
    const std::vector<QuantizedMatrix>& experts,
    const std::vector<float>& probe_weights,
    const std::vector<float>& steering_vector,
    RhenContainerSummary* out_summary
) {
    if (experts.empty()) return RHEN_STATUS_INVALID_ARGUMENT;

    std::vector<uint8_t> buf(kPageSize, 0); // Page 0 reserved for header + SuperBlock directory + embedded probes
    std::vector<SuperBlockMeta> metas;
    metas.reserve(experts.size());

    // Pack Co-Activation Super-Blocks contiguously on exact 16KB boundaries
    for (uint32_t i = 0; i < experts.size(); ++i) {
        const auto& ex = experts[i];
        SuperBlockMeta m{};
        m.expert_id = i;
        m.rows = ex.rows;
        m.cols = ex.cols;

        // Base planes page-aligned offset
        buf.resize(align_up_16k(buf.size()), 0);
        m.base_planes_offset = buf.size();
        const size_t base_start = buf.size();

        auto append_raw = [&](const void* src, size_t n) {
            const size_t cur = buf.size();
            buf.resize(cur + n);
            if (n > 0) std::memcpy(buf.data() + cur, src, n);
        };

        uint32_t outlier_count = static_cast<uint32_t>(ex.outliers.size());
        uint32_t scales_count = static_cast<uint32_t>(ex.scales.size());
        append_raw(&outlier_count, sizeof(outlier_count));
        append_raw(&scales_count, sizeof(scales_count));
        append_raw(ex.scales.data(), ex.scales.size() * sizeof(float));
        append_raw(ex.base_2bit.data(), ex.base_2bit.size());
        append_raw(ex.outliers.data(), ex.outliers.size() * sizeof(OutlierEntry));
        m.base_planes_bytes = buf.size() - base_start;

        // Refine planes (P2, P3) page-aligned offset
        buf.resize(align_up_16k(buf.size()), 0);
        m.refine_planes_offset = buf.size();
        append_raw(ex.refine_2bit.data(), ex.refine_2bit.size());
        m.refine_planes_bytes = ex.refine_2bit.size();

        metas.push_back(m);
    }

    // Pad final page to 16KB boundary
    buf.resize(align_up_16k(buf.size()), 0);

    // Populate Page 0 header + directory + embedded probe/steering tensors
    rhen_bitplane_header_t hdr{};
    hdr.magic = kRhenMagic;
    hdr.version_major = RHEN_VERSION_MAJOR;
    hdr.version_minor = RHEN_VERSION_MINOR;
    hdr.page_alignment_bytes = kPageSize;
    hdr.superblock_channels = experts[0].cols;
    hdr.resident_planes_mask = 0x03;    // P0, P1
    hdr.nvme_stream_planes_mask = 0x0C; // P2, P3
    hdr.fp16_outlier_top_permille = 10; // 1.0%
    hdr.total_superblocks = metas.size();

    size_t cursor = sizeof(rhen_bitplane_header_t);
    auto write_p0 = [&](const void* src, size_t n) {
        if (cursor + n <= kPageSize) {
            std::memcpy(buf.data() + cursor, src, n);
            cursor += n;
        }
    };
    write_p0(metas.data(), metas.size() * sizeof(SuperBlockMeta));
    uint32_t probe_len = static_cast<uint32_t>(probe_weights.size());
    uint32_t steer_len = static_cast<uint32_t>(steering_vector.size());
    write_p0(&probe_len, sizeof(probe_len));
    write_p0(&steer_len, sizeof(steer_len));
    write_p0(probe_weights.data(), std::min<size_t>(probe_weights.size() * sizeof(float), 4096));
    write_p0(steering_vector.data(), std::min<size_t>(steering_vector.size() * sizeof(float), 4096));

    // Write header with zeroed merkle_root first, compute per-16KB Merkle root, then stamp root
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    uint32_t chunks = 0;
    compute_merkle_root(buf, hdr.merkle_root, &chunks);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return RHEN_STATUS_INVALID_ARGUMENT;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ofs.good()) return RHEN_STATUS_INVALID_ARGUMENT;

    if (out_summary) {
        out_summary->header = hdr;
        out_summary->superblocks = std::move(metas);
        out_summary->total_file_bytes = buf.size();
        out_summary->merkle_chunk_count = chunks;
    }
    return RHEN_STATUS_OK;
}

rhen_status_t verify_rhen_container(const std::string& path, RhenContainerSummary* out_summary) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return RHEN_STATUS_INVALID_ARGUMENT;
    const auto sz = static_cast<size_t>(ifs.tellg());
    if (sz < kPageSize || !rhen_is_page_aligned_16k(sz)) {
        return RHEN_STATUS_ALIGNMENT_VIOLATION;
    }
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));

    rhen_bitplane_header_t hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.magic != kRhenMagic || hdr.page_alignment_bytes != kPageSize) {
        return RHEN_STATUS_ALIGNMENT_VIOLATION;
    }

    uint8_t expected_root[32];
    std::memcpy(expected_root, hdr.merkle_root, 32);

    // Zero merkle_root field before recomputing Merkle tree
    std::memset(buf.data() + offsetof(rhen_bitplane_header_t, merkle_root), 0, 32);
    uint8_t actual_root[32];
    uint32_t chunks = 0;
    compute_merkle_root(buf, actual_root, &chunks);

    if (std::memcmp(expected_root, actual_root, 32) != 0) {
        return RHEN_STATUS_MERKLE_MISMATCH;
    }

    std::vector<SuperBlockMeta> metas(static_cast<size_t>(hdr.total_superblocks));
    if (!metas.empty()) {
        std::memcpy(metas.data(), buf.data() + sizeof(rhen_bitplane_header_t), metas.size() * sizeof(SuperBlockMeta));
        for (const auto& m : metas) {
            if (!rhen_is_page_aligned_16k(m.base_planes_offset) || !rhen_is_page_aligned_16k(m.refine_planes_offset)) {
                return RHEN_STATUS_ALIGNMENT_VIOLATION;
            }
        }
    }

    if (out_summary) {
        out_summary->header = hdr;
        out_summary->superblocks = std::move(metas);
        out_summary->total_file_bytes = sz;
        out_summary->merkle_chunk_count = chunks;
    }
    return RHEN_STATUS_OK;
}

} // namespace rhen
