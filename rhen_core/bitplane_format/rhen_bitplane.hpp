#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "rhen/rhen_c_api.h"

namespace rhen {

constexpr uint32_t kRhenMagic = 0x5248454EU; // 'RHEN'
constexpr uint32_t kPageSize = RHEN_PAGE_ALIGNMENT_BYTES; // 16384 bytes
constexpr uint32_t kGroupSize = 64U;

struct OutlierEntry {
    uint32_t row;
    uint32_t col;
    uint16_t fp16_bits;
    uint16_t reserved;
};

struct SuperBlockMeta {
    uint32_t expert_id;
    uint32_t rows;
    uint32_t cols;
    uint64_t base_planes_offset;     // 16KB aligned (P0, P1 + scales + outliers)
    uint64_t base_planes_bytes;
    uint64_t refine_planes_offset;   // 16KB aligned (P2, P3)
    uint64_t refine_planes_bytes;
};

struct QuantizedMatrix {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t group_size = kGroupSize;
    // Packed 4 weights per byte (2 bits each) for base (P0,P1) and refinement (P2,P3)
    std::vector<uint8_t> base_2bit;
    std::vector<uint8_t> refine_2bit;
    // Per-group quantization scale (FP32)
    std::vector<float> scales;
    // Top-1% FP16 outlier table
    std::vector<OutlierEntry> outliers;
};

struct RhenContainerSummary {
    rhen_bitplane_header_t header{};
    std::vector<SuperBlockMeta> superblocks;
    uint64_t total_file_bytes = 0;
    uint32_t merkle_chunk_count = 0;
};

// Quantize FP32 row-major matrix [rows x cols] into MSB-first 2-bit base (P0,P1) + 2-bit refine (P2,P3) + Top-1% FP16 outliers
QuantizedMatrix quantize_fp32_bitplanes(
    const float* weights,
    uint32_t rows,
    uint32_t cols,
    float outlier_fraction = 0.01f
);

// CPU reference dequantization for accuracy verification
std::vector<float> dequantize_bitplanes_cpu(const QuantizedMatrix& q, bool include_refine, bool include_outliers);

// Write 16KB-aligned .rhen container with Co-Activation Super-Blocks, embedded probe/steering tensors, and per-16KB SHA-256 Merkle tree
rhen_status_t write_rhen_container(
    const std::string& path,
    const std::vector<QuantizedMatrix>& experts,
    const std::vector<float>& probe_weights,
    const std::vector<float>& steering_vector,
    RhenContainerSummary* out_summary = nullptr
);

// Verify alignment and per-16KB-chunk SHA-256 Merkle root (rejects any 1-bit flip)
rhen_status_t verify_rhen_container(const std::string& path, RhenContainerSummary* out_summary = nullptr);

// IEEE-754 float32 <-> float16 bit helpers
uint16_t float_to_fp16_bits(float v);
float fp16_bits_to_float(uint16_t h);

} // namespace rhen
