#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rhen {

struct NvmeBenchRow {
    uint64_t chunk_bytes = 0;
    std::string pattern; // "contiguous_superblock" or "scattered_random"
    double pread_ms = 0.0;
    double pread_gbps = 0.0;
    double mmap_ms = 0.0;
    double mmap_gbps = 0.0;
    double mtlio_ms = 0.0;
    double mtlio_gbps = 0.0;
    bool mtlio_slower_than_pread = false;
    bool mtlio_slower_than_mmap = false;
};

class AsyncNvmeStreamer {
public:
    AsyncNvmeStreamer();
    ~AsyncNvmeStreamer();

    bool is_ready() const;
    std::string last_error() const;

    // Double-buffered (Buffer A / Buffer B) async MTLIOCommandQueue + MTLSharedEvent read into Metal buffer
    // Verifies byte-exact equality against reference pread bytes
    bool verify_double_buffered_read(const std::string& file_path, uint64_t offset, uint64_t length);

    // Honest benchmark across 16KB, 64KB, 256KB, 1MB, 4MB (contiguous vs scattered)
    std::vector<NvmeBenchRow> benchmark_io(const std::string& file_path, uint64_t total_file_bytes);

private:
    struct Impl;
    Impl* impl_;
};

} // namespace rhen
