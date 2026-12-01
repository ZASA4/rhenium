#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "nvme_io_streamer.hpp"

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

        // Double buffers: Buffer A and Buffer B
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

        // Compare byte-for-byte against POSIX pread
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
        4ULL * 1024ULL * 1024ULL,
    };

    int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) return rows;
    // Disable OS read-ahead cache where possible for fair storage reads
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
                std::vector<uint64_t> offsets(num_ops);
                for (uint32_t i = 0; i < num_ops; ++i) {
                    if (pattern == "contiguous_superblock") {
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
                rows.push_back(row);
            }
        }
    }

    if (mapped != MAP_FAILED) ::munmap(mapped, total_file_bytes);
    ::close(fd);
    return rows;
}

} // namespace rhen
