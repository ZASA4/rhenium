#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "rhen/rhen_c_api.h"

namespace rhen {

constexpr size_t kKvPageBytes = RHEN_PAGE_ALIGNMENT_BYTES; // 16,384 bytes (16 KB)

struct KvTreeStats {
    size_t active_branches = 0;
    size_t active_physical_pages = 0;
    size_t peak_physical_pages = 0;
    size_t total_allocated_pages = 0;
    size_t total_freed_pages = 0;
    size_t cow_fault_copies = 0;
    uint64_t active_physical_bytes = 0;
    uint64_t naive_unshared_bytes = 0;
    double ram_savings_pct = 0.0;
};

struct KvBranchBenchmarkResult {
    uint32_t branch_count = 0;
    uint64_t shared_prefix_bytes = 0;
    uint64_t divergent_bytes_per_branch = 0;
    uint64_t cow_physical_bytes = 0;
    uint64_t naive_full_copy_bytes = 0;
    double ram_savings_pct = 0.0;
    double fork_latency_us = 0.0;
    bool leak_free_after_prune = false;
};

// Reference-counted 16KB Copy-on-Write Paged KV-Tree (Die 2)
class CoWKvTree {
public:
    CoWKvTree() = default;
    ~CoWKvTree();

    CoWKvTree(const CoWKvTree&) = delete;
    CoWKvTree& operator=(const CoWKvTree&) = delete;

    // Create root branch initialized with optional shared prompt/context prefix bytes
    uint32_t create_root(const uint8_t* prefix_data = nullptr, size_t prefix_len = 0);

    // O(1) zero-copy snapshot fork: shares all prefix pages via refcount++ (0 byte copies)
    uint32_t fork_branch(uint32_t parent_branch_id);

    // Append KV bytes to a branch; triggers Copy-on-Write ONLY on the mutated tail page if refcount > 1
    rhen_status_t append_bytes(uint32_t branch_id, const uint8_t* data, size_t len);

    // Mutate bytes in-place at offset; triggers Copy-on-Write ONLY on touched 16KB page(s) with refcount > 1
    rhen_status_t write_at(uint32_t branch_id, size_t byte_offset, const uint8_t* data, size_t len);

    // Read full logical KV byte stream of a branch
    std::vector<uint8_t> read_branch(uint32_t branch_id) const;

    // Roll back branch to an earlier logical byte length, freeing any unshared tail pages immediately
    rhen_status_t rollback_branch(uint32_t branch_id, size_t target_byte_len);

    // Prune and release a branch completely (e.g. on CEGIS counterexample); frees pages reaching refcount == 0
    rhen_status_t prune_branch(uint32_t branch_id);

    bool has_branch(uint32_t branch_id) const;
    size_t branch_byte_length(uint32_t branch_id) const;
    uint32_t page_refcount(uint32_t branch_id, size_t page_index) const;

    KvTreeStats stats() const;

    // Live 8-branch parallel reasoning benchmark (shared prefix + divergent branch tokens + leak check)
    static KvBranchBenchmarkResult benchmark_parallel_branches(
        uint32_t num_branches = 8,
        size_t prefix_pages = 64,    // 64 * 16KB = 1 MB per layer (scaled across model layers)
        size_t divergent_pages = 4   // 4 * 16KB = 64 KB divergent reasoning suffix per branch
    );

private:
    struct PhysicalPage {
        alignas(64) std::array<uint8_t, kKvPageBytes> bytes{};
        uint32_t ref_count = 1;
        uint64_t page_id = 0;
    };

    struct BranchEntry {
        uint32_t id = 0;
        uint32_t parent_id = 0;
        std::vector<PhysicalPage*> pages;
        size_t logical_bytes = 0;
    };

    PhysicalPage* alloc_page(const uint8_t* init_src = nullptr, size_t copy_len = 0);
    void release_page(PhysicalPage* p);
    PhysicalPage* ensure_writable_page(BranchEntry& br, size_t page_idx);

    uint32_t next_branch_id_ = 1;
    uint64_t next_page_id_ = 1;
    size_t active_pages_ = 0;
    size_t peak_pages_ = 0;
    size_t total_allocated_ = 0;
    size_t total_freed_ = 0;
    size_t cow_copies_ = 0;
    std::unordered_map<uint32_t, BranchEntry> branches_;
};

} // namespace rhen
