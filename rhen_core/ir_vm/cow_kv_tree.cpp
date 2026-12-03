#include "cow_kv_tree.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace rhen {

CoWKvTree::~CoWKvTree() {
    std::vector<uint32_t> ids;
    ids.reserve(branches_.size());
    for (const auto& kv : branches_) ids.push_back(kv.first);
    for (uint32_t id : ids) {
        prune_branch(id);
    }
}

CoWKvTree::PhysicalPage* CoWKvTree::alloc_page(const uint8_t* init_src, size_t copy_len) {
    auto* p = new PhysicalPage();
    p->ref_count = 1;
    p->page_id = next_page_id_++;
    if (init_src && copy_len > 0) {
        std::memcpy(p->bytes.data(), init_src, std::min(copy_len, kKvPageBytes));
    }
    ++active_pages_;
    ++total_allocated_;
    if (active_pages_ > peak_pages_) peak_pages_ = active_pages_;
    return p;
}

void CoWKvTree::release_page(PhysicalPage* p) {
    if (!p) return;
    if (p->ref_count > 1) {
        --p->ref_count;
    } else {
        delete p;
        --active_pages_;
        ++total_freed_;
    }
}

CoWKvTree::PhysicalPage* CoWKvTree::ensure_writable_page(BranchEntry& br, size_t page_idx) {
    PhysicalPage* cur = br.pages[page_idx];
    if (cur->ref_count == 1) {
        return cur;
    }
    // Copy-on-Write fault: clone shared 16KB page into private page and decrement old refcount
    PhysicalPage* priv = alloc_page(cur->bytes.data(), kKvPageBytes);
    --cur->ref_count;
    br.pages[page_idx] = priv;
    ++cow_copies_;
    return priv;
}

uint32_t CoWKvTree::create_root(const uint8_t* prefix_data, size_t prefix_len) {
    const uint32_t id = next_branch_id_++;
    BranchEntry br{};
    br.id = id;
    br.parent_id = 0;
    branches_.emplace(id, std::move(br));
    if (prefix_data && prefix_len > 0) {
        append_bytes(id, prefix_data, prefix_len);
    }
    return id;
}

uint32_t CoWKvTree::fork_branch(uint32_t parent_branch_id) {
    auto it = branches_.find(parent_branch_id);
    if (it == branches_.end()) return 0;

    const uint32_t child_id = next_branch_id_++;
    BranchEntry child{};
    child.id = child_id;
    child.parent_id = parent_branch_id;
    child.logical_bytes = it->second.logical_bytes;
    child.pages = it->second.pages;
    for (PhysicalPage* p : child.pages) {
        ++p->ref_count;
    }
    branches_.emplace(child_id, std::move(child));
    return child_id;
}

rhen_status_t CoWKvTree::append_bytes(uint32_t branch_id, const uint8_t* data, size_t len) {
    auto it = branches_.find(branch_id);
    if (it == branches_.end() || (!data && len > 0)) return RHEN_STATUS_INVALID_ARGUMENT;
    if (len == 0) return RHEN_STATUS_OK;

    BranchEntry& br = it->second;
    size_t remaining = len;
    size_t src_off = 0;

    // Fill partial tail page first (triggers CoW if tail page is shared with parent/siblings)
    const size_t tail_used = br.logical_bytes % kKvPageBytes;
    if (tail_used != 0 && !br.pages.empty()) {
        const size_t space = kKvPageBytes - tail_used;
        const size_t take = std::min(space, remaining);
        PhysicalPage* writable = ensure_writable_page(br, br.pages.size() - 1);
        std::memcpy(writable->bytes.data() + tail_used, data + src_off, take);
        br.logical_bytes += take;
        src_off += take;
        remaining -= take;
    }

    while (remaining > 0) {
        const size_t take = std::min(kKvPageBytes, remaining);
        PhysicalPage* page = alloc_page(data + src_off, take);
        br.pages.push_back(page);
        br.logical_bytes += take;
        src_off += take;
        remaining -= take;
    }
    return RHEN_STATUS_OK;
}

rhen_status_t CoWKvTree::write_at(uint32_t branch_id, size_t byte_offset, const uint8_t* data, size_t len) {
    auto it = branches_.find(branch_id);
    if (it == branches_.end() || !data) return RHEN_STATUS_INVALID_ARGUMENT;
    BranchEntry& br = it->second;
    if (byte_offset + len > br.logical_bytes) return RHEN_STATUS_INVALID_ARGUMENT;

    size_t cur = byte_offset;
    size_t rem = len;
    size_t src_off = 0;
    while (rem > 0) {
        const size_t p_idx = cur / kKvPageBytes;
        const size_t p_off = cur % kKvPageBytes;
        const size_t take = std::min(kKvPageBytes - p_off, rem);
        PhysicalPage* writable = ensure_writable_page(br, p_idx);
        std::memcpy(writable->bytes.data() + p_off, data + src_off, take);
        cur += take;
        src_off += take;
        rem -= take;
    }
    return RHEN_STATUS_OK;
}

std::vector<uint8_t> CoWKvTree::read_branch(uint32_t branch_id) const {
    auto it = branches_.find(branch_id);
    if (it == branches_.end()) return {};
    const BranchEntry& br = it->second;
    std::vector<uint8_t> out(br.logical_bytes, 0);
    size_t copied = 0;
    for (size_t i = 0; i < br.pages.size() && copied < br.logical_bytes; ++i) {
        const size_t take = std::min(kKvPageBytes, br.logical_bytes - copied);
        std::memcpy(out.data() + copied, br.pages[i]->bytes.data(), take);
        copied += take;
    }
    return out;
}

rhen_status_t CoWKvTree::rollback_branch(uint32_t branch_id, size_t target_byte_len) {
    auto it = branches_.find(branch_id);
    if (it == branches_.end()) return RHEN_STATUS_INVALID_ARGUMENT;
    BranchEntry& br = it->second;
    if (target_byte_len > br.logical_bytes) return RHEN_STATUS_INVALID_ARGUMENT;

    const size_t needed_pages = (target_byte_len + kKvPageBytes - 1) / kKvPageBytes;
    while (br.pages.size() > needed_pages) {
        release_page(br.pages.back());
        br.pages.pop_back();
    }
    br.logical_bytes = target_byte_len;
    return RHEN_STATUS_OK;
}

rhen_status_t CoWKvTree::prune_branch(uint32_t branch_id) {
    auto it = branches_.find(branch_id);
    if (it == branches_.end()) return RHEN_STATUS_INVALID_ARGUMENT;
    for (PhysicalPage* p : it->second.pages) {
        release_page(p);
    }
    branches_.erase(it);
    return RHEN_STATUS_OK;
}

bool CoWKvTree::has_branch(uint32_t branch_id) const {
    return branches_.find(branch_id) != branches_.end();
}

size_t CoWKvTree::branch_byte_length(uint32_t branch_id) const {
    auto it = branches_.find(branch_id);
    return (it == branches_.end()) ? 0 : it->second.logical_bytes;
}

uint32_t CoWKvTree::page_refcount(uint32_t branch_id, size_t page_index) const {
    auto it = branches_.find(branch_id);
    if (it == branches_.end() || page_index >= it->second.pages.size()) return 0;
    return it->second.pages[page_index]->ref_count;
}

KvTreeStats CoWKvTree::stats() const {
    KvTreeStats s{};
    s.active_branches = branches_.size();
    s.active_physical_pages = active_pages_;
    s.peak_physical_pages = peak_pages_;
    s.total_allocated_pages = total_allocated_;
    s.total_freed_pages = total_freed_;
    s.cow_fault_copies = cow_copies_;
    s.active_physical_bytes = static_cast<uint64_t>(active_pages_) * kKvPageBytes;

    uint64_t unshared_pages = 0;
    for (const auto& kv : branches_) {
        unshared_pages += kv.second.pages.size();
    }
    s.naive_unshared_bytes = unshared_pages * kKvPageBytes;
    if (s.naive_unshared_bytes > 0 && s.naive_unshared_bytes >= s.active_physical_bytes) {
        s.ram_savings_pct = (1.0 - static_cast<double>(s.active_physical_bytes) / static_cast<double>(s.naive_unshared_bytes)) * 100.0;
    }
    return s;
}

KvBranchBenchmarkResult CoWKvTree::benchmark_parallel_branches(
    uint32_t num_branches,
    size_t prefix_pages,
    size_t divergent_pages
) {
    KvBranchBenchmarkResult res{};
    res.branch_count = num_branches;
    res.shared_prefix_bytes = static_cast<uint64_t>(prefix_pages) * kKvPageBytes;
    res.divergent_bytes_per_branch = static_cast<uint64_t>(divergent_pages) * kKvPageBytes;

    CoWKvTree tree;
    std::vector<uint8_t> prefix(res.shared_prefix_bytes, 0x42);
    uint32_t root = tree.create_root(prefix.data(), prefix.size());

    std::vector<uint32_t> branches;
    branches.push_back(root);

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t b = 1; b < num_branches; ++b) {
        branches.push_back(tree.fork_branch(root));
    }
    auto t1 = std::chrono::steady_clock::now();
    res.fork_latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / std::max(1U, num_branches - 1);

    std::vector<uint8_t> suffix(res.divergent_bytes_per_branch, 0);
    for (uint32_t b = 0; b < num_branches; ++b) {
        std::fill(suffix.begin(), suffix.end(), static_cast<uint8_t>(0x10 + b));
        tree.append_bytes(branches[b], suffix.data(), suffix.size());
    }

    auto st = tree.stats();
    res.cow_physical_bytes = st.active_physical_bytes;
    res.naive_full_copy_bytes = st.naive_unshared_bytes;
    res.ram_savings_pct = st.ram_savings_pct;

    for (uint32_t id : branches) {
        tree.prune_branch(id);
    }
    auto after = tree.stats();
    res.leak_free_after_prune = (after.active_physical_pages == 0) && (after.total_allocated_pages == after.total_freed_pages);
    return res;
}

} // namespace rhen
