#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rhen {

constexpr uint64_t kHybridMtlioThresholdBytes = 2ULL * 1024ULL * 1024ULL; // 2 MB threshold

struct NvmeBenchRow {
    uint64_t chunk_bytes = 0;
    std::string pattern; // "contiguous_superblock" or "scattered_random"
    double pread_ms = 0.0;
    double pread_gbps = 0.0;
    double mmap_ms = 0.0;
    double mmap_gbps = 0.0;
    double mtlio_ms = 0.0;
    double mtlio_gbps = 0.0;
    double hybrid_ms = 0.0;
    double hybrid_gbps = 0.0;
    std::string hybrid_route; // "mmap_zero_syscall" (<2MB or scattered) | "mtlio_double_buffer" (>=2MB contiguous)
    bool mtlio_slower_than_pread = false;
    bool mtlio_slower_than_mmap = false;
};

class AsyncNvmeStreamer {
public:
    AsyncNvmeStreamer();
    ~AsyncNvmeStreamer();

    bool is_ready() const;
    std::string last_error() const;

    static const char* select_hybrid_route(uint64_t length, bool is_contiguous_superblock) {
        return (is_contiguous_superblock && length >= kHybridMtlioThresholdBytes)
                   ? "mtlio_double_buffer"
                   : "mmap_zero_syscall";
    }

    // Hybrid Adaptive NVMe Reader:
    //   - < 2 MB (or scattered_random): routes to zero-syscall mmap
    //   - >= 2 MB contiguous Co-Activation Super-Block: routes to double-buffered MTLIOCommandQueue + MTLSharedEvent
    bool read_hybrid_adaptive(
        const std::string& file_path,
        uint64_t offset,
        uint64_t length,
        bool is_contiguous_superblock,
        std::vector<uint8_t>& out_bytes,
        std::string* out_route = nullptr
    );

    // Double-buffered (Buffer A / Buffer B) async MTLIOCommandQueue + MTLSharedEvent read into Metal buffer
    // Verifies byte-exact equality against reference pread bytes
    bool verify_double_buffered_read(const std::string& file_path, uint64_t offset, uint64_t length);

    // Honest benchmark across 16KB, 64KB, 256KB, 1MB, 2MB, 4MB (contiguous vs scattered)
    std::vector<NvmeBenchRow> benchmark_io(const std::string& file_path, uint64_t total_file_bytes);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace rhen
