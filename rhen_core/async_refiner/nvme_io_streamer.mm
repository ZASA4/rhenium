#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "nvme_io_streamer.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rhen {

struct AsyncNvmeStreamer::Impl {
    id<MTLDevice> device = nil;
    id<MTLIOCommandQueue> io_queue = nil;
    id<MTLSharedEvent> shared_event = nil;
    uint64_t signal_val = 1;
    std::string error;
};

AsyncNvmeStreamer::AsyncNvmeStreamer() : impl_(new Impl()) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            impl_->error = "No Metal device available";
            return;
        }
        MTLIOCommandQueueDescriptor* desc = [[MTLIOCommandQueueDescriptor alloc] init];
        desc.type = MTLIOCommandQueueTypeConcurrent;
        desc.priority = MTLIOPriorityHigh;
        NSError* err = nil;
        impl_->io_queue = [impl_->device newIOCommandQueueWithDescriptor:desc error:&err];
        if (!impl_->io_queue) {
            impl_->error = err ? [[err localizedDescription] UTF8String] : "MTLIOCommandQueue unavailable";
            return;
        }
        impl_->shared_event = [impl_->device newSharedEvent];
    }
}

AsyncNvmeStreamer::~AsyncNvmeStreamer() {
    delete impl_;
}

bool AsyncNvmeStreamer::is_ready() const {
    return impl_->io_queue != nil && impl_->shared_event != nil;
}

std::string AsyncNvmeStreamer::last_error() const { return impl_->error; }

bool AsyncNvmeStreamer::read_hybrid_adaptive(
    const std::string& file_path,
    uint64_t offset,
    uint64_t length,
    bool is_contiguous_superblock,
    std::vector<uint8_t>& out_bytes,
    std::string* out_route
) {
    if (length == 0) return false;
    const char* route = select_hybrid_route(length, is_contiguous_superblock);
    if (out_route) *out_route = route;

    if (std::strcmp(route, "mtlio_double_buffer") == 0 && is_ready()) {
        @autoreleasepool {
            NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file_path.c_str()]];
            NSError* err = nil;
            id<MTLIOFileHandle> fh = [impl_->device newIOFileHandleWithURL:url error:&err];
            if (!fh) {
                impl_->error = err ? [[err localizedDescription] UTF8String] : "newIOFileHandleWithURL failed";
                return false;
            }
            const uint64_t half_a = (length / 2ULL) & ~uint64_t(4095ULL);
            const uint64_t part_a = (half_a > 0 && half_a < length) ? half_a : length;
            const uint64_t part_b = length - part_a;

            id<MTLBuffer> bufA = [impl_->device newBufferWithLength:part_a options:MTLResourceStorageModeShared];
            id<MTLIOCommandBuffer> cbA = [impl_->io_queue commandBuffer];
            [cbA loadBuffer:bufA offset:0 size:part_a sourceHandle:fh sourceHandleOffset:offset];
            [cbA signalEvent:impl_->shared_event value:impl_->signal_val++];
            [cbA commit];

            id<MTLBuffer> bufB = nil;
            id<MTLIOCommandBuffer> cbB = nil;
            if (part_b > 0) {
                bufB = [impl_->device newBufferWithLength:part_b options:MTLResourceStorageModeShared];
                cbB = [impl_->io_queue commandBuffer];
                [cbB loadBuffer:bufB offset:0 size:part_b sourceHandle:fh sourceHandleOffset:(offset + part_a)];
                [cbB signalEvent:impl_->shared_event value:impl_->signal_val++];
                [cbB commit];
            }

            [cbA waitUntilCompleted];
            if (cbB) [cbB waitUntilCompleted];
            if ([cbA status] != MTLIOStatusComplete || (cbB && [cbB status] != MTLIOStatusComplete)) {
                impl_->error = "MTLIOCommandBuffer failed in hybrid read";
                return false;
            }

            out_bytes.resize(length);
            std::memcpy(out_bytes.data(), [bufA contents], part_a);
            if (part_b > 0 && bufB) {
                std::memcpy(out_bytes.data() + part_a, [bufB contents], part_b);
            }
            return true;
        }
    }

    // Sub-2MB or scattered path: zero-syscall mmap
    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || offset + length > static_cast<uint64_t>(st.st_size)) {
        ::close(fd);
        return false;
    }
    const uint64_t page_sz = static_cast<uint64_t>(::getpagesize());
    const uint64_t aligned_off = (offset / page_sz) * page_sz;
    const uint64_t delta = offset - aligned_off;
    const size_t map_len = static_cast<size_t>(length + delta);

    void* mapped = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, static_cast<off_t>(aligned_off));
    ::close(fd);
    if (mapped == MAP_FAILED) return false;

    out_bytes.resize(length);
    std::memcpy(out_bytes.data(), static_cast<const uint8_t*>(mapped) + delta, length);
    ::munmap(mapped, map_len);
    return true;
}

bool AsyncNvmeStreamer::verify_double_buffered_read(const std::string& file_path, uint64_t offset, uint64_t length) {
    if (!is_ready() || length == 0) return false;
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file_path.c_str()]];
        NSError* err = nil;
        id<MTLIOFileHandle> fh = [impl_->device newIOFileHandleWithURL:url error:&err];
        if (!fh) {
            impl_->error = err ? [[err localizedDescription] UTF8String] : "newIOFileHandleWithURL failed";
            return false;
        }

        id<MTLBuffer> bufA = [impl_->device newBufferWithLength:length options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufB = [impl_->device newBufferWithLength:length options:MTLResourceStorageModeShared];

        id<MTLIOCommandBuffer> cbA = [impl_->io_queue commandBuffer];
        [cbA loadBuffer:bufA offset:0 size:length sourceHandle:fh sourceHandleOffset:offset];
        [cbA signalEvent:impl_->shared_event value:impl_->signal_val++];
        [cbA commit];

        id<MTLIOCommandBuffer> cbB = [impl_->io_queue commandBuffer];
        [cbB loadBuffer:bufB offset:0 size:length sourceHandle:fh sourceHandleOffset:offset];
        [cbB signalEvent:impl_->shared_event value:impl_->signal_val++];
        [cbB commit];

        [cbA waitUntilCompleted];
        [cbB waitUntilCompleted];

        if ([cbA status] != MTLIOStatusComplete || [cbB status] != MTLIOStatusComplete) {
            impl_->error = "MTLIOCommandBuffer did not complete cleanly";
            return false;
        }

        int fd = ::open(file_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        std::vector<uint8_t> ref(length);
        ssize_t n = ::pread(fd, ref.data(), length, static_cast<off_t>(offset));
        ::close(fd);
        if (n != static_cast<ssize_t>(length)) return false;

        bool matchA = (std::memcmp(ref.data(), [bufA contents], length) == 0);
        bool matchB = (std::memcmp(ref.data(), [bufB contents], length) == 0);
        return matchA && matchB;
    }
}

bool AsyncNvmeStreamer::write_cold_nocache_file(const std::string& file_path, uint64_t total_bytes, uint64_t seed) {
    ::unlink(file_path.c_str());
    int wfd = ::open(file_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (wfd < 0) return false;
    // Critical on macOS XNU: enable F_NOCACHE BEFORE writing so pages never enter the Unified Buffer Cache
    (void)::fcntl(wfd, F_NOCACHE, 1);

    constexpr size_t kBlockBytes = 1024 * 1024; // 1 MB write buffer
    std::vector<uint64_t> block(kBlockBytes / sizeof(uint64_t));
    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;

    uint64_t written = 0;
    while (written < total_bytes) {
        const size_t to_write = static_cast<size_t>(std::min<uint64_t>(kBlockBytes, total_bytes - written));
        const size_t words = (to_write + 7) / 8;
        for (size_t i = 0; i < words; ++i) {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            block[i] = state * 2685821657736338717ULL;
        }
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(block.data());
        size_t rem = to_write;
        while (rem > 0) {
            ssize_t n = ::write(wfd, ptr, rem);
            if (n <= 0) {
                ::close(wfd);
                return false;
            }
            ptr += n;
            rem -= static_cast<size_t>(n);
        }
        written += to_write;
    }

    (void)::fcntl(wfd, F_FULLFSYNC, 0);
    ::close(wfd);
    return true;
}

std::vector<NvmeBenchRow> AsyncNvmeStreamer::benchmark_io(const std::string& file_path, uint64_t total_file_bytes) {
    std::vector<NvmeBenchRow> rows;
    if (!is_ready() || total_file_bytes < (4ULL * 1024ULL * 1024ULL)) return rows;

    const std::vector<uint64_t> chunk_sizes = {
        16ULL * 1024ULL,
        64ULL * 1024ULL,
        256ULL * 1024ULL,
        1024ULL * 1024ULL,
        2048ULL * 1024ULL,
        4096ULL * 1024ULL,
    };

    // Build a dedicated Cold NVMe file written strictly with F_NOCACHE + F_FULLFSYNC where every
    // cold sub-measurement reads its own disjoint, never-previously-read NAND flash region.
    // Total disjoint region needed across 6 chunk sizes x 2 patterns x 4 cold methods:
    //   sum((16KB*16 + 64KB*16 + 256KB*16 + 1MB*8 + 2MB*8 + 4MB*8) * 2 patterns * 4 methods)
    //   For scattered_random we spread slots across 2x span so non-adjacent NAND blocks are hit -> ~640 MB.
    const std::string cold_path = file_path + ".cold_nocache";
    uint64_t required_cold_bytes = 0;
    for (uint64_t chunk : chunk_sizes) {
        const uint64_t num_ops = (chunk >= 1024ULL * 1024ULL) ? 8ULL : 16ULL;
        // 2 patterns: contiguous uses 1x span, scattered uses 2x span; 4 methods (pread, mmap, mtlio, hybrid)
        required_cold_bytes += (num_ops * chunk * 1ULL * 4ULL) + (num_ops * chunk * 2ULL * 4ULL);
    }
    required_cold_bytes = ((required_cold_bytes + 4096ULL * 1024ULL - 1ULL) / (4096ULL * 1024ULL)) * (4096ULL * 1024ULL);

    const bool have_cold_file = write_cold_nocache_file(cold_path, required_cold_bytes, 0x5248454E5F434F4CULL);
    int cold_fd = have_cold_file ? ::open(cold_path.c_str(), O_RDONLY) : -1;
    if (cold_fd >= 0) {
        (void)::fcntl(cold_fd, F_NOCACHE, 1);
    }

    // Warm OS Page Cache file: open WITHOUT F_NOCACHE and explicitly fault every page into RAM first
    int warm_fd = ::open(file_path.c_str(), O_RDONLY);
    if (warm_fd < 0) {
        if (cold_fd >= 0) ::close(cold_fd);
        if (have_cold_file) ::unlink(cold_path.c_str());
        return rows;
    }
    (void)::fcntl(warm_fd, F_NOCACHE, 0);
    void* warm_mapped = ::mmap(nullptr, total_file_bytes, PROT_READ, MAP_PRIVATE, warm_fd, 0);
    {
        std::vector<uint8_t> warm_touch(1024 * 1024);
        for (uint64_t off = 0; off < total_file_bytes; off += warm_touch.size()) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(warm_touch.size(), total_file_bytes - off));
            (void)::pread(warm_fd, warm_touch.data(), n, static_cast<off_t>(off));
        }
        if (warm_mapped != MAP_FAILED) {
            volatile uint8_t sink = 0;
            const auto* bytes = static_cast<const uint8_t*>(warm_mapped);
            for (uint64_t off = 0; off < total_file_bytes; off += 4096ULL) {
                sink ^= bytes[off];
            }
            (void)sink;
        }
    }

    @autoreleasepool {
        NSURL* warm_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file_path.c_str()]];
        NSError* err = nil;
        id<MTLIOFileHandle> warm_fh = [impl_->device newIOFileHandleWithURL:warm_url error:&err];
        id<MTLIOFileHandle> cold_fh = nil;
        if (have_cold_file) {
            NSURL* cold_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cold_path.c_str()]];
            cold_fh = [impl_->device newIOFileHandleWithURL:cold_url error:&err];
        }
        if (!warm_fh) {
            if (warm_mapped != MAP_FAILED) ::munmap(warm_mapped, total_file_bytes);
            ::close(warm_fd);
            if (cold_fd >= 0) ::close(cold_fd);
            if (have_cold_file) ::unlink(cold_path.c_str());
            return rows;
        }

        uint64_t cold_cursor = 0;
        const uint64_t page_sz = static_cast<uint64_t>(::getpagesize());

        auto make_cold_offsets = [&](uint64_t chunk, uint32_t num_ops, bool is_contig) -> std::vector<uint64_t> {
            const uint64_t span_mult = is_contig ? 1ULL : 2ULL;
            const uint64_t region_bytes = static_cast<uint64_t>(num_ops) * chunk * span_mult;
            const uint64_t base = cold_cursor;
            cold_cursor += region_bytes;
            std::vector<uint64_t> offs(num_ops);
            for (uint32_t i = 0; i < num_ops; ++i) {
                if (is_contig) {
                    offs[i] = base + static_cast<uint64_t>(i) * chunk;
                } else {
                    // Bijective odd-stride permutation over distinct non-adjacent slots inside [base, base + region_bytes)
                    const uint32_t perm = (i * 5U + 3U) % num_ops;
                    offs[i] = base + (static_cast<uint64_t>(perm) * 2ULL + 1ULL) * chunk;
                }
            }
            return offs;
        };

        for (uint64_t chunk : chunk_sizes) {
            const uint32_t num_ops = (chunk >= 1024ULL * 1024ULL) ? 8U : 16U;
            const uint64_t max_slots = total_file_bytes / chunk;
            if (max_slots == 0) continue;

            for (const std::string& pattern : {std::string("contiguous_superblock"), std::string("scattered_random")}) {
                const bool is_contig = (pattern == "contiguous_superblock");
                std::vector<uint64_t> warm_offsets(num_ops);
                for (uint32_t i = 0; i < num_ops; ++i) {
                    if (is_contig) {
                        warm_offsets[i] = (i % max_slots) * chunk;
                    } else {
                        uint64_t slot = ((static_cast<uint64_t>(i) * 2654435761ULL) >> 8) % max_slots;
                        warm_offsets[i] = slot * chunk;
                    }
                }

                const double total_gb = static_cast<double>(chunk * num_ops) / 1e9;
                NvmeBenchRow row{};
                row.chunk_bytes = chunk;
                row.pattern = pattern;
                row.hybrid_route = select_hybrid_route(chunk, is_contig);

                std::vector<uint8_t> tmp(chunk);
                id<MTLBuffer> bufA = [impl_->device newBufferWithLength:chunk options:MTLResourceStorageModeShared];
                id<MTLBuffer> bufB = [impl_->device newBufferWithLength:chunk options:MTLResourceStorageModeShared];

                // ============================================================
                // A. COLD PHYSICAL NVMe SSD (F_NOCACHE=1 + disjoint NAND regions)
                // ============================================================
                if (cold_fd >= 0 && cold_fh != nil) {
                    // A1) Cold POSIX pread (F_NOCACHE)
                    auto c_pread_offs = make_cold_offsets(chunk, num_ops, is_contig);
                    auto cp0 = std::chrono::steady_clock::now();
                    for (uint64_t off : c_pread_offs) {
                        (void)::pread(cold_fd, tmp.data(), chunk, static_cast<off_t>(off));
                    }
                    auto cp1 = std::chrono::steady_clock::now();
                    row.cold_pread_ms = std::chrono::duration<double, std::milli>(cp1 - cp0).count();
                    row.cold_pread_gbps = total_gb / std::max(row.cold_pread_ms / 1000.0, 1e-9);

                    // A2) Cold mmap demand-faults over unvisited F_NOCACHE region
                    const uint64_t mmap_span = static_cast<uint64_t>(num_ops) * chunk * (is_contig ? 1ULL : 2ULL);
                    const uint64_t mmap_base = (cold_cursor / page_sz) * page_sz;
                    auto c_mmap_offs = make_cold_offsets(chunk, num_ops, is_contig);
                    void* cold_map = ::mmap(nullptr, static_cast<size_t>(mmap_span), PROT_READ, MAP_PRIVATE, cold_fd, static_cast<off_t>(mmap_base));
                    if (cold_map != MAP_FAILED) {
                        auto cm0 = std::chrono::steady_clock::now();
                        for (uint64_t off : c_mmap_offs) {
                            std::memcpy(tmp.data(), static_cast<const uint8_t*>(cold_map) + (off - mmap_base), chunk);
                        }
                        auto cm1 = std::chrono::steady_clock::now();
                        row.cold_mmap_ms = std::chrono::duration<double, std::milli>(cm1 - cm0).count();
                        row.cold_mmap_gbps = total_gb / std::max(row.cold_mmap_ms / 1000.0, 1e-9);
                        ::munmap(cold_map, static_cast<size_t>(mmap_span));
                    }

                    // A3) Cold Double-Buffered MTLIOCommandQueue + MTLSharedEvent over unvisited NAND region
                    auto c_mtl_offs = make_cold_offsets(chunk, num_ops, is_contig);
                    auto cg0 = std::chrono::steady_clock::now();
                    id<MTLIOCommandBuffer> cpending = nil;
                    for (uint32_t i = 0; i < num_ops; ++i) {
                        id<MTLBuffer> dst = (i & 1U) ? bufB : bufA;
                        id<MTLIOCommandBuffer> cb = [impl_->io_queue commandBuffer];
                        [cb loadBuffer:dst offset:0 size:chunk sourceHandle:cold_fh sourceHandleOffset:c_mtl_offs[i]];
                        [cb signalEvent:impl_->shared_event value:impl_->signal_val++];
                        [cb commit];
                        if (cpending) [cpending waitUntilCompleted];
                        cpending = cb;
                    }
                    if (cpending) [cpending waitUntilCompleted];
                    auto cg1 = std::chrono::steady_clock::now();
                    row.cold_mtlio_ms = std::chrono::duration<double, std::milli>(cg1 - cg0).count();
                    row.cold_mtlio_gbps = total_gb / std::max(row.cold_mtlio_ms / 1000.0, 1e-9);

                    // A4) Cold Hybrid Adaptive NVMe Reader over unvisited NAND region
                    if (row.hybrid_route == "mtlio_double_buffer") {
                        auto c_hyb_offs = make_cold_offsets(chunk, num_ops, is_contig);
                        auto ch0 = std::chrono::steady_clock::now();
                        id<MTLIOCommandBuffer> chp = nil;
                        for (uint32_t i = 0; i < num_ops; ++i) {
                            id<MTLBuffer> dst = (i & 1U) ? bufB : bufA;
                            id<MTLIOCommandBuffer> cb = [impl_->io_queue commandBuffer];
                            [cb loadBuffer:dst offset:0 size:chunk sourceHandle:cold_fh sourceHandleOffset:c_hyb_offs[i]];
                            [cb signalEvent:impl_->shared_event value:impl_->signal_val++];
                            [cb commit];
                            if (chp) [chp waitUntilCompleted];
                            chp = cb;
                        }
                        if (chp) [chp waitUntilCompleted];
                        auto ch1 = std::chrono::steady_clock::now();
                        row.cold_hybrid_ms = std::chrono::duration<double, std::milli>(ch1 - ch0).count();
                    } else {
                        const uint64_t h_span = static_cast<uint64_t>(num_ops) * chunk * (is_contig ? 1ULL : 2ULL);
                        const uint64_t h_base = (cold_cursor / page_sz) * page_sz;
                        auto c_hyb_offs = make_cold_offsets(chunk, num_ops, is_contig);
                        void* h_map = ::mmap(nullptr, static_cast<size_t>(h_span), PROT_READ, MAP_PRIVATE, cold_fd, static_cast<off_t>(h_base));
                        if (h_map != MAP_FAILED) {
                            auto ch0 = std::chrono::steady_clock::now();
                            for (uint64_t off : c_hyb_offs) {
                                std::memcpy(tmp.data(), static_cast<const uint8_t*>(h_map) + (off - h_base), chunk);
                            }
                            auto ch1 = std::chrono::steady_clock::now();
                            row.cold_hybrid_ms = std::chrono::duration<double, std::milli>(ch1 - ch0).count();
                            ::munmap(h_map, static_cast<size_t>(h_span));
                        }
                    }
                    row.cold_hybrid_gbps = total_gb / std::max(row.cold_hybrid_ms / 1000.0, 1e-9);
                }

                // ============================================================
                // B. WARM OS PAGE CACHE (Unified Buffer Cache resident)
                // ============================================================
                // B1) Warm POSIX pread
                auto t0 = std::chrono::steady_clock::now();
                for (uint64_t off : warm_offsets) {
                    (void)::pread(warm_fd, tmp.data(), chunk, static_cast<off_t>(off));
                }
                auto t1 = std::chrono::steady_clock::now();
                row.pread_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                row.pread_gbps = total_gb / std::max(row.pread_ms / 1000.0, 1e-9);

                // B2) Warm mmap memcpy
                if (warm_mapped != MAP_FAILED) {
                    auto m0 = std::chrono::steady_clock::now();
                    for (uint64_t off : warm_offsets) {
                        std::memcpy(tmp.data(), static_cast<const uint8_t*>(warm_mapped) + off, chunk);
                    }
                    auto m1 = std::chrono::steady_clock::now();
                    row.mmap_ms = std::chrono::duration<double, std::milli>(m1 - m0).count();
                    row.mmap_gbps = total_gb / std::max(row.mmap_ms / 1000.0, 1e-9);
                }

                // B3) Warm Double-buffered Metal 3 MTLIOCommandQueue + MTLSharedEvent
                auto g0 = std::chrono::steady_clock::now();
                id<MTLIOCommandBuffer> pending = nil;
                for (uint32_t i = 0; i < num_ops; ++i) {
                    id<MTLBuffer> dst = (i & 1U) ? bufB : bufA;
                    id<MTLIOCommandBuffer> cb = [impl_->io_queue commandBuffer];
                    [cb loadBuffer:dst offset:0 size:chunk sourceHandle:warm_fh sourceHandleOffset:warm_offsets[i]];
                    [cb signalEvent:impl_->shared_event value:impl_->signal_val++];
                    [cb commit];
                    if (pending) [pending waitUntilCompleted];
                    pending = cb;
                }
                if (pending) [pending waitUntilCompleted];
                auto g1 = std::chrono::steady_clock::now();

                row.mtlio_ms = std::chrono::duration<double, std::milli>(g1 - g0).count();
                row.mtlio_gbps = total_gb / std::max(row.mtlio_ms / 1000.0, 1e-9);
                row.mtlio_slower_than_pread = row.mtlio_ms > row.pread_ms;
                row.mtlio_slower_than_mmap = (row.mmap_ms > 0.0) && (row.mtlio_ms > row.mmap_ms);

                // B4) Warm Hybrid Adaptive NVMe Reader
                if (row.hybrid_route == "mtlio_double_buffer") {
                    auto h0 = std::chrono::steady_clock::now();
                    id<MTLIOCommandBuffer> hp = nil;
                    for (uint32_t i = 0; i < num_ops; ++i) {
                        id<MTLBuffer> dst = (i & 1U) ? bufB : bufA;
                        id<MTLIOCommandBuffer> cb = [impl_->io_queue commandBuffer];
                        [cb loadBuffer:dst offset:0 size:chunk sourceHandle:warm_fh sourceHandleOffset:warm_offsets[i]];
                        [cb signalEvent:impl_->shared_event value:impl_->signal_val++];
                        [cb commit];
                        if (hp) [hp waitUntilCompleted];
                        hp = cb;
                    }
                    if (hp) [hp waitUntilCompleted];
                    auto h1 = std::chrono::steady_clock::now();
                    row.hybrid_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
                } else if (warm_mapped != MAP_FAILED) {
                    auto h0 = std::chrono::steady_clock::now();
                    for (uint64_t off : warm_offsets) {
                        std::memcpy(tmp.data(), static_cast<const uint8_t*>(warm_mapped) + off, chunk);
                    }
                    auto h1 = std::chrono::steady_clock::now();
                    row.hybrid_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
                }
                row.hybrid_gbps = total_gb / std::max(row.hybrid_ms / 1000.0, 1e-9);

                rows.push_back(row);
            }
        }
    }

    if (warm_mapped != MAP_FAILED) ::munmap(warm_mapped, total_file_bytes);
    ::close(warm_fd);
    if (cold_fd >= 0) ::close(cold_fd);
    if (have_cold_file) ::unlink(cold_path.c_str());
    return rows;
}

} // namespace rhen
