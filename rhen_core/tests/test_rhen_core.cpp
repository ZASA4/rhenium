#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <vector>

#include "async_refiner/nvme_io_streamer.hpp"
#include "bitplane_format/rhen_bitplane.hpp"
#include "metal_lut_kernels/metal_lut_engine.hpp"
#include "whitebox_probes/whitebox_probes.hpp"

int main() {
    std::cout << "=== RHENIUM v1.0 Block 2 Hardware & Unit Test Suite (v1 + v2 + Hybrid NVMe) ===\n";

    // 1. 16KB-aligned .rhen container round-trip + 1-bit Merkle tamper rejection
    {
        std::mt19937 rng(1234);
        std::normal_distribution<float> dist(0.0f, 0.3f);
        std::vector<float> w(256 * 256);
        for (auto& v : w) v = dist(rng);
        auto q = rhen::quantize_fp32_bitplanes(w.data(), 256, 256, 0.01f);

        rhen::WhiteBoxProbeEngine probes(256);
        const std::string path = "/tmp/rhenium_block2_test.rhen";
        rhen::RhenContainerSummary sum{};
        assert(rhen::write_rhen_container(path, {q}, probes.probe_weights(), probes.steering_vector(), &sum) == RHEN_STATUS_OK);
        assert(rhen_is_page_aligned_16k(sum.total_file_bytes));
        assert(rhen::verify_rhen_container(path) == RHEN_STATUS_OK);

        // Flip 1 single bit in payload and verify Merkle tree rejects with RHEN_STATUS_MERKLE_MISMATCH
        {
            std::fstream fs(path, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(rhen::kPageSize + 64);
            char b = 0;
            fs.get(b);
            b ^= 0x01;
            fs.seekp(rhen::kPageSize + 64);
            fs.put(b);
            fs.flush();
        }
        assert(rhen::verify_rhen_container(path) == RHEN_STATUS_MERKLE_MISMATCH);
        std::cout << "[PASS] 1. .rhen 16KB alignment + 1-bit Merkle tamper rejection\n";
    }

    // 2. Metal 3 LUT-GEMM v1 & v2 numerical fidelity + P2/P3 refinement + 100-run bit-exact determinism
    {
        const std::string metal_src = std::string(RHEN_SOURCE_DIR) + "/rhen_core/metal_lut_kernels/rhen_lut_kernels.metal";
        rhen::MetalLutEngine engine(metal_src);
        if (!engine.is_ready()) {
            std::cerr << "Metal engine init error: " << engine.last_error() << "\n";
            return 1;
        }
        auto row = engine.benchmark_shape(512, 512, 2, 5);
        assert(row.acc_base_2bit.cosine_similarity > 0.94);
        assert(row.acc_refined_4bit.cosine_similarity > 0.99);
        assert(row.acc_refined_4bit.cosine_similarity > row.acc_base_2bit.cosine_similarity);
        assert(row.acc_refined_4bit.rmse < row.acc_base_2bit.rmse);
        assert(row.determinism_100_runs_bit_exact);
        assert(row.v2_determinism_100_runs_bit_exact);
        std::cout << "[PASS] 2. Metal 3 LUT-GEMM v2 fidelity (Cosine 2b=" << row.acc_base_2bit.cosine_similarity
                  << " -> 4b=" << row.acc_refined_4bit.cosine_similarity
                  << ", v1=" << row.lut_simd_0pct_ms << "ms -> v2=" << row.lut_v2_0pct_ms << "ms)"
                  << " + 100-run bit-exact memcmp==0\n";
    }

    // 3. Live MTLIOCommandQueue double-buffered + Hybrid Adaptive NVMe Reader (<2MB mmap, >=2MB contiguous MTLIO)
    {
        const std::string nvme_test = "/tmp/rhenium_nvme_hybrid_test.bin";
        const size_t file_sz = 3 * 1024 * 1024; // 3 MB
        std::vector<uint8_t> payload(file_sz);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFF);
        {
            std::ofstream ofs(nvme_test, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }

        rhen::AsyncNvmeStreamer streamer;
        assert(streamer.is_ready());
        assert(streamer.verify_double_buffered_read(nvme_test, 16384, 32768));

        // Sub-2MB read -> must route to mmap_zero_syscall and match byte-for-byte
        std::vector<uint8_t> sub2mb;
        std::string route_small;
        assert(streamer.read_hybrid_adaptive(nvme_test, 16384, 256 * 1024, true, sub2mb, &route_small));
        assert(route_small == "mmap_zero_syscall");
        assert(std::memcmp(sub2mb.data(), payload.data() + 16384, 256 * 1024) == 0);

        // >= 2MB contiguous superblock -> must route to mtlio_double_buffer and match byte-for-byte
        std::vector<uint8_t> super2mb;
        std::string route_large;
        assert(streamer.read_hybrid_adaptive(nvme_test, 16384, 2 * 1024 * 1024, true, super2mb, &route_large));
        assert(route_large == "mtlio_double_buffer");
        assert(std::memcmp(super2mb.data(), payload.data() + 16384, 2 * 1024 * 1024) == 0);

        // >= 2MB scattered -> must route to mmap_zero_syscall
        std::string route_scattered;
        assert(streamer.read_hybrid_adaptive(nvme_test, 16384, 2 * 1024 * 1024, false, super2mb, &route_scattered));
        assert(route_scattered == "mmap_zero_syscall");

        std::remove(nvme_test.c_str());
        std::cout << "[PASS] 3. Hybrid Adaptive NVMe Reader (<2MB mmap, >=2MB contiguous MTLIO double-buffer) byte-exact\n";
    }

    // 4. White-Box Residual Probes & Orthogonal Steering projection invariant
    {
        rhen::WhiteBoxProbeEngine probes(4096, 0.55f);
        auto res = probes.benchmark(500);
        assert(res.sample_injection_norm_after < 1e-4f);
        assert(res.mean_probe_us > 0.0 && res.mean_probe_us < 1000.0);
        std::cout << "[PASS] 4. White-Box Residual Probe (" << res.mean_probe_us
                  << " us) & Orthogonal Steering (inj_norm " << res.sample_injection_norm_before
                  << " -> " << res.sample_injection_norm_after << ")\n";
    }

    std::cout << "ALL 4 BLOCK 2 HARDWARE & UNIT TESTS PASSED.\n";
    return 0;
}
