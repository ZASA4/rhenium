#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../bitplane_format/rhen_bitplane.hpp"

namespace rhen {

struct AccuracyMetrics {
    double mse = 0.0;
    double rmse = 0.0;
    double max_abs_err = 0.0;
    double cosine_similarity = 0.0;
};

struct KernelBenchRow {
    uint32_t rows = 0;
    uint32_t cols = 0;
    double fp16_dense_ms = 0.0;
    double naive_dequant_ms = 0.0;
    // v1 baseline timings (per-row 2-activation LUT rebuild)
    double lut_simd_0pct_ms = 0.0;
    double lut_simd_30pct_ms = 0.0;
    double lut_simd_50pct_ms = 0.0;
    double lut_deterministic_ms = 0.0;
    double refine_p2_p3_ms = 0.0;
    double determinism_tax_pct = 0.0;
    // v2 optimized timings (8-row tile, 1-time 4-activation 16-entry shared LUT, uint4 loads, CSR outlier fusion)
    double lut_v2_0pct_ms = 0.0;
    double lut_v2_fused_outliers_ms = 0.0;
    double lut_v2_30pct_ms = 0.0;
    double lut_v2_50pct_ms = 0.0;
    double refine_v2_p2_p3_ms = 0.0;
    double v2_speedup_vs_v1 = 0.0;
    double v2_speedup_vs_fp16 = 0.0;
    double fp16_gbps = 0.0;
    double lut_effective_gbps = 0.0;
    double lut_v2_effective_gbps = 0.0;
    uint64_t fp16_ram_bytes = 0;
    uint64_t rhen_base_ram_bytes = 0;
    AccuracyMetrics acc_base_2bit{};
    AccuracyMetrics acc_refined_4bit{};
    bool determinism_100_runs_bit_exact = false;
    bool v2_determinism_100_runs_bit_exact = false;
};

struct MetalDeviceInfo {
    std::string device_name;
    uint64_t recommended_max_working_set_bytes = 0;
    uint64_t os_proc_available_memory_bytes = 0;
    bool unified_memory = false;
};

class MetalLutEngine {
public:
    explicit MetalLutEngine(const std::string& metal_source_path);
    ~MetalLutEngine();

    bool is_ready() const;
    std::string last_error() const;
    MetalDeviceInfo device_info() const;

    // Execute fused_lut_bitplane_gemv_v2 (+ optional bitplane_refine_accum_v2) on GPU and return bit-exact output + SHA-256
    bool execute_lut_v2_gemv(
        const QuantizedMatrix& q,
        const std::vector<float>& x,
        std::vector<float>& y_out,
        bool include_refine = false,
        float sparsity_tau = 0.0f
    );

    // Run full honest benchmark & accuracy verification on a matrix shape (e.g. 4096x1536, 4096x4096)
    KernelBenchRow benchmark_shape(uint32_t rows, uint32_t cols, uint32_t warmup = 5, uint32_t iters = 30);

    // Run 100 consecutive GPU dispatches of deterministic v1 and v2 kernels and verify memcmp == 0
    bool verify_100_run_bit_exact(uint32_t rows, uint32_t cols);
    bool verify_v2_100_run_bit_exact(uint32_t rows, uint32_t cols);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace rhen
