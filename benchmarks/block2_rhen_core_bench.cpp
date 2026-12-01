#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

#include "async_refiner/nvme_io_streamer.hpp"
#include "bitplane_format/rhen_bitplane.hpp"
#include "metal_lut_kernels/metal_lut_engine.hpp"
#include "whitebox_probes/whitebox_probes.hpp"

int main() {
    namespace fs = std::filesystem;
    const std::string root = RHEN_SOURCE_DIR;
    const std::string metal_src = root + "/rhen_core/metal_lut_kernels/rhen_lut_kernels.metal";
    const std::string out_dir = root + "/benchmarks/results";
    fs::create_directories(out_dir);

    rhen::MetalLutEngine gpu(metal_src);
    if (!gpu.is_ready()) {
        std::cerr << "ERROR: MetalLutEngine failed: " << gpu.last_error() << "\n";
        return 1;
    }
    auto dev = gpu.device_info();

    std::cout << "Running RHENIUM v1.0 Block 2 Hardware Benchmark on " << dev.device_name << "...\n";

    // 1. Real MoE expert matrix shapes: 4096x1536 and 4096x4096
    std::vector<rhen::KernelBenchRow> gemv_rows;
    gemv_rows.push_back(gpu.benchmark_shape(4096, 1536, 5, 25));
    gemv_rows.push_back(gpu.benchmark_shape(4096, 4096, 5, 25));

    // 2. Real NVMe MTLIOCommandQueue vs pread vs mmap across 16KB..4MB on a 32MB .rhen file
    const std::string bench_file = "/tmp/rhenium_nvme_bench_32mb.rhen";
    const uint64_t bench_bytes = 32ULL * 1024ULL * 1024ULL;
    {
        std::vector<uint8_t> chunk(1024 * 1024, 0x5A);
        std::ofstream ofs(bench_file, std::ios::binary | std::ios::trunc);
        for (int i = 0; i < 32; ++i) {
            chunk[0] = static_cast<uint8_t>(i);
            ofs.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
        }
    }
    rhen::AsyncNvmeStreamer nvme;
    auto io_rows = nvme.benchmark_io(bench_file, bench_bytes);
    fs::remove(bench_file);

    // 3. White-box residual probe & orthogonal steering latency on hidden_dim=4096
    rhen::WhiteBoxProbeEngine probes(4096);
    auto probe_res = probes.benchmark(5000);

    // Write raw JSON
    const std::string json_path = out_dir + "/block2_m3_pro.json";
    {
        std::ofstream jf(json_path, std::ios::trunc);
        jf << std::fixed << std::setprecision(5);
        jf << "{\n";
        jf << "  \"version\": \"RHENIUM v1.0\",\n";
        jf << "  \"device\": {\n";
        jf << "    \"name\": \"" << dev.device_name << "\",\n";
        jf << "    \"unified_memory\": " << (dev.unified_memory ? "true" : "false") << ",\n";
        jf << "    \"recommended_max_working_set_gb\": " << (static_cast<double>(dev.recommended_max_working_set_bytes) / 1073741824.0) << ",\n";
        jf << "    \"os_proc_available_memory_gb\": " << (static_cast<double>(dev.os_proc_available_memory_bytes) / 1073741824.0) << "\n";
        jf << "  },\n";
        jf << "  \"gemv_benchmarks\": [\n";
        for (size_t i = 0; i < gemv_rows.size(); ++i) {
            const auto& r = gemv_rows[i];
            jf << "    {\n";
            jf << "      \"shape\": \"" << r.rows << "x" << r.cols << "\",\n";
            jf << "      \"fp16_dense_ms\": " << r.fp16_dense_ms << ",\n";
            jf << "      \"naive_dequant_ms\": " << r.naive_dequant_ms << ",\n";
            jf << "      \"lut_simd_0pct_ms\": " << r.lut_simd_0pct_ms << ",\n";
            jf << "      \"lut_simd_30pct_ms\": " << r.lut_simd_30pct_ms << ",\n";
            jf << "      \"lut_simd_50pct_ms\": " << r.lut_simd_50pct_ms << ",\n";
            jf << "      \"lut_deterministic_ms\": " << r.lut_deterministic_ms << ",\n";
            jf << "      \"refine_p2_p3_ms\": " << r.refine_p2_p3_ms << ",\n";
            jf << "      \"determinism_tax_pct\": " << r.determinism_tax_pct << ",\n";
            jf << "      \"fp16_gbps\": " << r.fp16_gbps << ",\n";
            jf << "      \"lut_effective_gbps\": " << r.lut_effective_gbps << ",\n";
            jf << "      \"fp16_ram_mb\": " << (static_cast<double>(r.fp16_ram_bytes) / 1048576.0) << ",\n";
            jf << "      \"rhen_base_ram_mb\": " << (static_cast<double>(r.rhen_base_ram_bytes) / 1048576.0) << ",\n";
            jf << "      \"determinism_100_runs_bit_exact\": " << (r.determinism_100_runs_bit_exact ? "true" : "false") << ",\n";
            jf << "      \"acc_base_2bit\": {\"mse\": " << r.acc_base_2bit.mse << ", \"rmse\": " << r.acc_base_2bit.rmse
               << ", \"max_abs_err\": " << r.acc_base_2bit.max_abs_err << ", \"cosine_vs_fp32\": " << r.acc_base_2bit.cosine_similarity << "},\n";
            jf << "      \"acc_refined_4bit\": {\"mse\": " << r.acc_refined_4bit.mse << ", \"rmse\": " << r.acc_refined_4bit.rmse
               << ", \"max_abs_err\": " << r.acc_refined_4bit.max_abs_err << ", \"cosine_vs_fp32\": " << r.acc_refined_4bit.cosine_similarity << "}\n";
            jf << "    }" << (i + 1 < gemv_rows.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"nvme_io_benchmarks\": [\n";
        for (size_t i = 0; i < io_rows.size(); ++i) {
            const auto& r = io_rows[i];
            jf << "    {\"chunk_kb\": " << (r.chunk_bytes / 1024) << ", \"pattern\": \"" << r.pattern
               << "\", \"pread_ms\": " << r.pread_ms << ", \"pread_gbps\": " << r.pread_gbps
               << ", \"mmap_ms\": " << r.mmap_ms << ", \"mmap_gbps\": " << r.mmap_gbps
               << ", \"mtlio_ms\": " << r.mtlio_ms << ", \"mtlio_gbps\": " << r.mtlio_gbps
               << ", \"mtlio_slower_than_pread\": " << (r.mtlio_slower_than_pread ? "true" : "false")
               << ", \"mtlio_slower_than_mmap\": " << (r.mtlio_slower_than_mmap ? "true" : "false")
               << "}" << (i + 1 < io_rows.size() ? "," : "") << "\n";
        }
        jf << "  ],\n";
        jf << "  \"whitebox_probes\": {\n";
        jf << "    \"hidden_dim\": " << probe_res.hidden_dim << ",\n";
        jf << "    \"mean_probe_us\": " << probe_res.mean_probe_us << ",\n";
        jf << "    \"mean_steer_us\": " << probe_res.mean_steer_us << ",\n";
        jf << "    \"injection_norm_before\": " << probe_res.sample_injection_norm_before << ",\n";
        jf << "    \"injection_norm_after\": " << probe_res.sample_injection_norm_after << "\n";
        jf << "  }\n";
        jf << "}\n";
    }

    // Write raw unfiltered Markdown report
    const std::string md_path = out_dir + "/BLOCK2_M3_PRO_REPORT.md";
    {
        std::ofstream mf(md_path, std::ios::trunc);
        mf << std::fixed << std::setprecision(3);
        mf << "# RHENIUM v1.0 — Block 2 Raw Unfiltered M3 Pro Hardware Report\n\n";
        mf << "- **GPU Device:** `" << dev.device_name << "` (Unified Memory: " << (dev.unified_memory ? "Yes" : "No") << ")\n";
        mf << "- **recommendedMaxWorkingSetSize:** `" << (static_cast<double>(dev.recommended_max_working_set_bytes) / 1073741824.0) << " GB`\n";
        mf << "- **os_proc_available_memory:** `" << (static_cast<double>(dev.os_proc_available_memory_bytes) / 1073741824.0) << " GB`\n\n";

        mf << "## 1. Metal 3 Bit-Serial LUT-GEMM vs FP16 & Naive Dequant (Unfiltered)\n\n";
        mf << "| Shape | FP16 Dense (ms) | Naive Dequant (ms) | LUT 0% Sparsity (ms) | LUT 30% Sparsity (ms) | LUT 50% Sparsity (ms) | LUT Deterministic (ms) | Det. Tax (%) | P2/P3 Refine (ms) | FP16 RAM (MB) | RHEN Base RAM (MB) | 100-Run Bit-Exact |\n";
        mf << "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n";
        for (const auto& r : gemv_rows) {
            mf << "| `" << r.rows << "x" << r.cols << "` | "
               << r.fp16_dense_ms << " | " << r.naive_dequant_ms << " | "
               << r.lut_simd_0pct_ms << " | " << r.lut_simd_30pct_ms << " | " << r.lut_simd_50pct_ms << " | "
               << r.lut_deterministic_ms << " | " << r.determinism_tax_pct << "% | "
               << r.refine_p2_p3_ms << " | "
               << (static_cast<double>(r.fp16_ram_bytes) / 1048576.0) << " | "
               << (static_cast<double>(r.rhen_base_ram_bytes) / 1048576.0) << " | "
               << (r.determinism_100_runs_bit_exact ? "PASS (`memcmp==0`)" : "FAIL") << " |\n";
        }

        mf << "\n### Quantization Accuracy vs CPU FP32 Reference\n\n";
        mf << "| Shape | Stage | MSE | RMSE | Max Abs Error | Cosine Similarity vs FP32 |\n";
        mf << "| --- | --- | --- | --- | --- | --- |\n";
        mf << std::setprecision(6);
        for (const auto& r : gemv_rows) {
            mf << "| `" << r.rows << "x" << r.cols << "` | Base 2-bit + Top-1% FP16 Outliers | "
               << r.acc_base_2bit.mse << " | " << r.acc_base_2bit.rmse << " | "
               << r.acc_base_2bit.max_abs_err << " | " << r.acc_base_2bit.cosine_similarity << " |\n";
            mf << "| `" << r.rows << "x" << r.cols << "` | Refined 4-bit (P0..P3 + Outliers) | "
               << r.acc_refined_4bit.mse << " | " << r.acc_refined_4bit.rmse << " | "
               << r.acc_refined_4bit.max_abs_err << " | " << r.acc_refined_4bit.cosine_similarity << " |\n";
        }

        mf << "\n## 2. Async Double-Buffered `MTLIOCommandQueue` vs `pread` vs `mmap` (NVMe)\n\n";
        mf << std::setprecision(3);
        mf << "| Chunk (KB) | Pattern | `pread` (ms / GB/s) | `mmap` (ms / GB/s) | `MTLIOCommandQueue` (ms / GB/s) | Honest Verdict |\n";
        mf << "| --- | --- | --- | --- | --- | --- |\n";
        for (const auto& r : io_rows) {
            std::string verdict = "MTLIO faster";
            if (r.mtlio_slower_than_pread && r.mtlio_slower_than_mmap) verdict = "MTLIO SLOWER than both pread & mmap";
            else if (r.mtlio_slower_than_pread) verdict = "MTLIO SLOWER than pread";
            else if (r.mtlio_slower_than_mmap) verdict = "MTLIO SLOWER than mmap";
            mf << "| " << (r.chunk_bytes / 1024) << " | `" << r.pattern << "` | "
               << r.pread_ms << " ms / " << r.pread_gbps << " | "
               << r.mmap_ms << " ms / " << r.mmap_gbps << " | "
               << r.mtlio_ms << " ms / " << r.mtlio_gbps << " | "
               << verdict << " |\n";
        }

        mf << "\n## 3. White-Box Residual Probes & Orthogonal Steering (`hidden_dim=" << probe_res.hidden_dim << "`)\n\n";
        mf << "- **Mean Epistemic Uncertainty Probe Latency:** `" << probe_res.mean_probe_us << " us`\n";
        mf << "- **Mean Orthogonal Steering + Injection Projection Latency (0 KV tokens):** `" << probe_res.mean_steer_us << " us`\n";
        mf << "- **Prompt-Injection Subspace Norm:** `" << probe_res.sample_injection_norm_before
           << "` -> `" << probe_res.sample_injection_norm_after << "` (orthogonal projection verified)\n";
    }

    std::cout << "Wrote raw hardware reports:\n  - " << json_path << "\n  - " << md_path << "\n";
    return 0;
}
