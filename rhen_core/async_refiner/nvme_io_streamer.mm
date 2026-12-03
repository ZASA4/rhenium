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

    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) return rows;
    ::fcntl(fd, F_NOCACHE, 1);

    void* mapped = ::mmap(nullptr, total_file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);

    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:file_path.c_str()]];
        NSError* err = nil;
        id<MTLIOFileHandle> fh = [impl_->device newIOFileHandleWithURL:url error:&err];
        if (!fh) {
            if (mapped != MAP_FAILED) ::munmap(mapped, total_file_bytes);
            ::close(fd);
            return rows;
        }

        for (uint64_t chunk : chunk_sizes) {
            const uint32_t num_ops = (chunk >= 1024ULL * 1024ULL) ? 8U : 16U;
            const uint64_t max_slots = total_file_bytes / chunk;
            if (max_slots == 0) continue;

            for (const std::string& pattern : {std::string("contiguous_superblock"), std::string("scattered_random")}) {
                const bool is_contig = (pattern == "contiguous_superblock");
                std::vector<uint64_t> offsets(num_ops);
                for (uint32_t i = 0; i < num_ops; ++i) {
                    if (is_contig) {
                        offsets[i] = (i % max_slots) * chunk;
                    } else {
                        uint64_t slot = ((static_cast<uint64_t>(i) * 2654435761ULL) >> 8) % max_slots;
                        offsets[i] = slot * chunk;
                    }
                }

                const double total_gb = static_cast<double>(chunk * num_ops) / 1e9;
                NvmeBenchRow row{};
                row.chunk_bytes = chunk;
                row.pattern = pattern;
                row.hybrid_route = select_hybrid_route(chunk, is_contig);

                // 1) POSIX pread
                std::vector<uint8_t> tmp(chunk);
                auto t0 = std::chrono::steady_clock::now();
                for (uint64_t off : offsets) {
                    ::pread(fd, tmp.data(), chunk, static_cast<off_t>(off));
                }
                auto t1 = std::chrono::steady_clock::now();
                row.pread_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                row.pread_gbps = total_gb / std::max(row.pread_ms / 1000.0, 1e-9);

                // 2) mmap memcpy
                if (mapped != MAP_FAILED) {
                    ::madvise(mapped, total_file_bytes, MADV_DONTNEED);
                    auto m0 = std::chrono::steady_clock::now();
                    for (uint64_t off : offsets) {
                        std::memcpy(tmp.data(), static_cast<const uint8_t*>(mapped) + off, chunk);
                    }
                    auto m1 = std::chrono::steady_clock::now();
                    row.mmap_ms = std::chrono::duration<double, std::milli>(m1 - m0).count();
                    row.mmap_gbps = total_gb / std::max(row.mmap_ms / 1000.0, 1e-9);
                }

                // 3) Double-buffered Metal 3 MTLIOCommandQueue + MTLSharedEvent
                id<MTLBuffer> bufA = [impl_->device newBufferWithLength:chunk options:MTLResourceStorageModeShared];
                id<MTLBuffer> bufB = [impl_->device newBufferWithLength:chunk options:MTLResourceStorageModeShared];

                auto g0 = std::chrono::steady_clock::now();
                id<MTLIOCommandBuffer> pending = nil;
                for (uint32_t i = 0; i < num_ops; ++i) {
                    id<MTLBuffer> dst = (i & 1U) ? bufB : bufA;
                    id<MTLIOCommandBuffer> cb = [impl_->io_queue commandBuffer];
                    [cb loadBuffer:dst offset:0 size:chunk sourceHandle:fh sourceHandleOffset:offsets[i]];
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

                // 4) Live Hybrid Adaptive NVMe Reader (< 2 MB or scattered -> mmap; >= 2 MB contiguous -> double-buffered MTLIO)
                if (row.hybrid_route == "mtlio_double_buffer") {
                    auto h0 = std::chrono::steady_clock::now();
                    id<MTLIOCommandBuffer> hp = nil;
                    for (uint32_t i = 0; i < num_ops; ++i) {
                        id<MTLBuffer> dst = (i & 1U) ? bufB : bufA;
                        id<MTLIOCommandBuffer> cb = [impl_->io_queue commandBuffer];
                        [cb loadBuffer:dst offset:0 size:chunk sourceHandle:fh sourceHandleOffset:offsets[i]];
                        [cb signalEvent:impl_->shared_event value:impl_->signal_val++];
                        [cb commit];
                        if (hp) [hp waitUntilCompleted];
                        hp = cb;
                    }
                    if (hp) [hp waitUntilCompleted];
                    auto h1 = std::chrono::steady_clock::now();
                    row.hybrid_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
                } else if (mapped != MAP_FAILED) {
                    ::madvise(mapped, total_file_bytes, MADV_DONTNEED);
                    auto h0 = std::chrono::steady_clock::now();
                    for (uint64_t off : offsets) {
                        std::memcpy(tmp.data(), static_cast<const uint8_t*>(mapped) + off, chunk);
                    }
                    auto h1 = std::chrono::steady_clock::now();
                    row.hybrid_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
                }
                row.hybrid_gbps = total_gb / std::max(row.hybrid_ms / 1000.0, 1e-9);

                rows.push_back(row);
            }
        }
    }

    if (mapped != MAP_FAILED) ::munmap(mapped, total_file_bytes);
    ::close(fd);
    return rows;
}

} // namespace rhen
