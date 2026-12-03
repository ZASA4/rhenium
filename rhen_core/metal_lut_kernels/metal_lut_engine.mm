#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <mach/vm_statistics.h>

#include "metal_lut_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>

namespace rhen {

namespace {

struct GemvParamsHost {
    uint32_t rows;
    uint32_t cols;
    uint32_t group_size;
    uint32_t groups_per_row;
    float sparsity_tau;
    uint32_t outlier_count;
    uint32_t fuse_outliers;
    uint32_t pad0;
};

struct OutlierColValHost {
    uint32_t col;
    uint16_t fp16_bits;
    uint16_t pad;
};

struct OutlierCsrHost {
    std::vector<uint32_t> row_ptr;
    std::vector<OutlierColValHost> entries;
};

OutlierCsrHost build_outlier_csr(const std::vector<OutlierEntry>& outliers, uint32_t rows) {
    OutlierCsrHost csr;
    csr.row_ptr.assign(static_cast<size_t>(rows) + 1, 0U);
    std::vector<OutlierEntry> sorted = outliers;
    std::sort(sorted.begin(), sorted.end(), [](const OutlierEntry& a, const OutlierEntry& b) {
        if (a.row != b.row) return a.row < b.row;
        return a.col < b.col;
    });
    csr.entries.reserve(sorted.size());
    for (const auto& o : sorted) {
        if (o.row < rows) {
            csr.row_ptr[static_cast<size_t>(o.row) + 1] += 1U;
            csr.entries.push_back(OutlierColValHost{o.col, o.fp16_bits, 0U});
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        csr.row_ptr[static_cast<size_t>(r) + 1] += csr.row_ptr[r];
    }
    if (csr.entries.empty()) {
        csr.entries.push_back(OutlierColValHost{0U, 0U, 0U});
    }
    return csr;
}

AccuracyMetrics compute_accuracy(const std::vector<float>& ref, const std::vector<float>& cand) {
    AccuracyMetrics m{};
    const size_t n = std::min(ref.size(), cand.size());
    if (n == 0) return m;
    double sq_err = 0.0;
    double max_err = 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = ref[i];
        double b = cand[i];
        double d = std::fabs(a - b);
        sq_err += d * d;
        if (d > max_err) max_err = d;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    m.mse = sq_err / static_cast<double>(n);
    m.rmse = std::sqrt(m.mse);
    m.max_abs_err = max_err;
    m.cosine_similarity = dot / std::sqrt(std::max(na * nb, 1e-24));
    return m;
}

std::vector<float> cpu_fp32_gemv(const std::vector<float>& w, const std::vector<float>& x, uint32_t rows, uint32_t cols) {
    std::vector<float> y(rows, 0.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        const size_t base = static_cast<size_t>(r) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(w[base + c]) * static_cast<double>(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
    return y;
}

} // namespace

struct MetalLutEngine::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> pso_lut_simd = nil;
    id<MTLComputePipelineState> pso_lut_det = nil;
    id<MTLComputePipelineState> pso_lut_v2 = nil;
    id<MTLComputePipelineState> pso_outliers = nil;
    id<MTLComputePipelineState> pso_refine = nil;
    id<MTLComputePipelineState> pso_refine_v2 = nil;
    id<MTLComputePipelineState> pso_fp16 = nil;
    id<MTLComputePipelineState> pso_naive = nil;
    std::string error;
};

MetalLutEngine::MetalLutEngine(const std::string& metal_source_path) : impl_(new Impl()) {
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            impl_->error = "No Metal device available";
            return;
        }
        impl_->queue = [impl_->device newCommandQueue];

        std::ifstream ifs(metal_source_path);
        if (!ifs) {
            impl_->error = "Cannot open Metal shader source: " + metal_source_path;
            return;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];

        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        impl_->library = [impl_->device newLibraryWithSource:src options:opts error:&err];
        if (!impl_->library) {
            impl_->error = err ? [[err localizedDescription] UTF8String] : "Metal shader compilation failed";
            return;
        }

        auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [impl_->library newFunctionWithName:name];
            if (!fn) {
                impl_->error = std::string("Missing Metal kernel function: ") + [name UTF8String];
                return nil;
            }
            NSError* pErr = nil;
            id<MTLComputePipelineState> pso = [impl_->device newComputePipelineStateWithFunction:fn error:&pErr];
            if (!pso) {
                impl_->error = pErr ? [[pErr localizedDescription] UTF8String] : "Pipeline creation failed";
            }
            return pso;
        };

        impl_->pso_lut_simd = make_pso(@"fused_lut_bitplane_gemv_simd");
        impl_->pso_lut_det = make_pso(@"fused_lut_bitplane_gemv_deterministic");
        impl_->pso_lut_v2 = make_pso(@"fused_lut_bitplane_gemv_v2");
        impl_->pso_outliers = make_pso(@"apply_fp16_outliers");
        impl_->pso_refine = make_pso(@"bitplane_refine_accum");
        impl_->pso_refine_v2 = make_pso(@"bitplane_refine_accum_v2");
        impl_->pso_fp16 = make_pso(@"fp16_dense_gemv");
        impl_->pso_naive = make_pso(@"naive_dequant_gemv");
    }
}

MetalLutEngine::~MetalLutEngine() {
    delete impl_;
}

bool MetalLutEngine::is_ready() const {
    return impl_->pso_lut_simd && impl_->pso_lut_det && impl_->pso_lut_v2 &&
           impl_->pso_outliers && impl_->pso_refine && impl_->pso_refine_v2 &&
           impl_->pso_fp16 && impl_->pso_naive;
}

std::string MetalLutEngine::last_error() const { return impl_->error; }

MetalDeviceInfo MetalLutEngine::device_info() const {
    MetalDeviceInfo info{};
    @autoreleasepool {
        if (impl_->device) {
            info.device_name = [[impl_->device name] UTF8String];
            info.recommended_max_working_set_bytes = [impl_->device recommendedMaxWorkingSetSize];
            info.unified_memory = [impl_->device hasUnifiedMemory];
        }
        vm_statistics64_data_t vm_stats{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stats), &count) == KERN_SUCCESS) {
            vm_size_t page_sz = 0;
            host_page_size(mach_host_self(), &page_sz);
            info.os_proc_available_memory_bytes =
                (static_cast<uint64_t>(vm_stats.free_count) + static_cast<uint64_t>(vm_stats.inactive_count)) * page_sz;
        }
    }
    return info;
}

bool MetalLutEngine::execute_lut_v2_gemv(
    const QuantizedMatrix& q,
    const std::vector<float>& x,
    std::vector<float>& y_out,
    bool include_refine,
    float sparsity_tau
) {
    if (!is_ready() || q.rows == 0 || q.cols == 0 || (q.cols % kGroupSize) != 0 || x.size() < q.cols) {
        return false;
    }
    @autoreleasepool {
        const uint32_t gpr = (q.cols + kGroupSize - 1) / kGroupSize;
        const uint32_t row_tiles = (q.rows + 7U) / 8U;
        auto csr = build_outlier_csr(q.outliers, q.rows);

        id<MTLBuffer> buf_base = [impl_->device newBufferWithBytes:q.base_2bit.data() length:q.base_2bit.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sc = [impl_->device newBufferWithBytes:q.scales.data() length:q.scales.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x = [impl_->device newBufferWithBytes:x.data() length:q.cols * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [impl_->device newBufferWithLength:q.rows * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_rptr = [impl_->device newBufferWithBytes:csr.row_ptr.data() length:csr.row_ptr.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_csr = [impl_->device newBufferWithBytes:csr.entries.data() length:csr.entries.size() * sizeof(OutlierColValHost) options:MTLResourceStorageModeShared];

        GemvParamsHost prm{q.rows, q.cols, kGroupSize, gpr, sparsity_tau, static_cast<uint32_t>(q.outliers.size()), 1U, 0U};

        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_lut_v2];
        [enc setBuffer:buf_base offset:0 atIndex:0];
        [enc setBuffer:buf_sc offset:0 atIndex:1];
        [enc setBuffer:buf_x offset:0 atIndex:2];
        [enc setBuffer:buf_y offset:0 atIndex:3];
        [enc setBytes:&prm length:sizeof(prm) atIndex:4];
        [enc setBuffer:buf_rptr offset:0 atIndex:5];
        [enc setBuffer:buf_csr offset:0 atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(row_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];

        if (include_refine) {
            id<MTLBuffer> buf_ref = [impl_->device newBufferWithBytes:q.refine_2bit.data() length:q.refine_2bit.size() options:MTLResourceStorageModeShared];
            id<MTLComputeCommandEncoder> encR = [cb computeCommandEncoder];
            [encR setComputePipelineState:impl_->pso_refine_v2];
            [encR setBuffer:buf_ref offset:0 atIndex:0];
            [encR setBuffer:buf_sc offset:0 atIndex:1];
            [encR setBuffer:buf_x offset:0 atIndex:2];
            [encR setBuffer:buf_y offset:0 atIndex:3];
            [encR setBytes:&prm length:sizeof(prm) atIndex:4];
            [encR dispatchThreadgroups:MTLSizeMake(row_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [encR endEncoding];
        }

        [cb commit];
        [cb waitUntilCompleted];
        y_out.resize(q.rows);
        std::memcpy(y_out.data(), [buf_y contents], q.rows * sizeof(float));
        return true;
    }
}

bool MetalLutEngine::verify_100_run_bit_exact(uint32_t rows, uint32_t cols) {
    if (!is_ready()) return false;
    @autoreleasepool {
        std::mt19937 rng(9911);
        std::normal_distribution<float> dist(0.0f, 0.4f);
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        std::vector<float> x(cols);
        for (auto& v : w) v = dist(rng);
        for (auto& v : x) v = dist(rng);

        auto q = quantize_fp32_bitplanes(w.data(), rows, cols, 0.01f);
        const uint32_t gpr = (cols + kGroupSize - 1) / kGroupSize;

        id<MTLBuffer> buf_base = [impl_->device newBufferWithBytes:q.base_2bit.data() length:q.base_2bit.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sc = [impl_->device newBufferWithBytes:q.scales.data() length:q.scales.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x = [impl_->device newBufferWithBytes:x.data() length:x.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [impl_->device newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];

        GemvParamsHost params{rows, cols, kGroupSize, gpr, 0.0f, static_cast<uint32_t>(q.outliers.size()), 0U, 0U};
        std::vector<float> ref(rows, 0.0f);

        for (int run = 0; run < 100; ++run) {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_lut_det];
            [enc setBuffer:buf_base offset:0 atIndex:0];
            [enc setBuffer:buf_sc offset:0 atIndex:1];
            [enc setBuffer:buf_x offset:0 atIndex:2];
            [enc setBuffer:buf_y offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (run == 0) {
                std::memcpy(ref.data(), [buf_y contents], rows * sizeof(float));
            } else if (std::memcmp(ref.data(), [buf_y contents], rows * sizeof(float)) != 0) {
                return false;
            }
        }
        return true;
    }
}

bool MetalLutEngine::verify_v2_100_run_bit_exact(uint32_t rows, uint32_t cols) {
    if (!is_ready()) return false;
    @autoreleasepool {
        std::mt19937 rng(202604);
        std::normal_distribution<float> dist(0.0f, 0.4f);
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        std::vector<float> x(cols);
        for (auto& v : w) v = dist(rng);
        for (auto& v : x) v = dist(rng);

        auto q = quantize_fp32_bitplanes(w.data(), rows, cols, 0.01f);
        auto csr = build_outlier_csr(q.outliers, rows);
        const uint32_t gpr = (cols + kGroupSize - 1) / kGroupSize;
        const uint32_t row_tiles = (rows + 7U) / 8U;

        id<MTLBuffer> buf_base = [impl_->device newBufferWithBytes:q.base_2bit.data() length:q.base_2bit.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sc = [impl_->device newBufferWithBytes:q.scales.data() length:q.scales.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x = [impl_->device newBufferWithBytes:x.data() length:x.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [impl_->device newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_rptr = [impl_->device newBufferWithBytes:csr.row_ptr.data() length:csr.row_ptr.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_csr = [impl_->device newBufferWithBytes:csr.entries.data() length:csr.entries.size() * sizeof(OutlierColValHost) options:MTLResourceStorageModeShared];

        GemvParamsHost params{rows, cols, kGroupSize, gpr, 0.0f, static_cast<uint32_t>(q.outliers.size()), 1U, 0U};
        std::vector<float> ref(rows, 0.0f);

        for (int run = 0; run < 100; ++run) {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_lut_v2];
            [enc setBuffer:buf_base offset:0 atIndex:0];
            [enc setBuffer:buf_sc offset:0 atIndex:1];
            [enc setBuffer:buf_x offset:0 atIndex:2];
            [enc setBuffer:buf_y offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];
            [enc setBuffer:buf_rptr offset:0 atIndex:5];
            [enc setBuffer:buf_csr offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(row_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            if (run == 0) {
                std::memcpy(ref.data(), [buf_y contents], rows * sizeof(float));
            } else if (std::memcmp(ref.data(), [buf_y contents], rows * sizeof(float)) != 0) {
                return false;
            }
        }
        return true;
    }
}

KernelBenchRow MetalLutEngine::benchmark_shape(uint32_t rows, uint32_t cols, uint32_t warmup, uint32_t iters) {
    KernelBenchRow out{};
    out.rows = rows;
    out.cols = cols;
    if (!is_ready()) return out;

    @autoreleasepool {
        std::mt19937 rng(2026);
        std::normal_distribution<float> dist(0.0f, 0.25f);
        const size_t total = static_cast<size_t>(rows) * cols;
        std::vector<float> w_fp32(total);
        for (size_t i = 0; i < total; ++i) {
            w_fp32[i] = dist(rng);
            if ((i % 101) == 0) w_fp32[i] *= 8.5f;
        }
        std::vector<float> x_dense(cols);
        for (uint32_t c = 0; c < cols; ++c) x_dense[c] = dist(rng);

        auto make_sparse = [&](float zero_frac) {
            std::vector<float> xs = x_dense;
            uint32_t groups = (cols + kGroupSize - 1) / kGroupSize;
            uint32_t zero_groups = static_cast<uint32_t>(groups * zero_frac);
            for (uint32_t g = 0; g < zero_groups; ++g) {
                for (uint32_t c = g * kGroupSize; c < std::min(cols, (g + 1) * kGroupSize); ++c) {
                    xs[c] = 0.0f;
                }
            }
            return xs;
        };
        auto x_30 = make_sparse(0.30f);
        auto x_50 = make_sparse(0.50f);

        auto q = quantize_fp32_bitplanes(w_fp32.data(), rows, cols, 0.01f);
        auto csr = build_outlier_csr(q.outliers, rows);
        std::vector<uint16_t> w_fp16(total);
        for (size_t i = 0; i < total; ++i) w_fp16[i] = float_to_fp16_bits(w_fp32[i]);

        const uint32_t gpr = (cols + kGroupSize - 1) / kGroupSize;
        const uint32_t row_tiles = (rows + 7U) / 8U;
        out.fp16_ram_bytes = total * sizeof(uint16_t);
        out.rhen_base_ram_bytes = q.base_2bit.size() + q.scales.size() * sizeof(float) + q.outliers.size() * sizeof(OutlierEntry);

        id<MTLBuffer> buf_fp16 = [impl_->device newBufferWithBytes:w_fp16.data() length:w_fp16.size() * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_base = [impl_->device newBufferWithBytes:q.base_2bit.data() length:q.base_2bit.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_ref = [impl_->device newBufferWithBytes:q.refine_2bit.data() length:q.refine_2bit.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_sc = [impl_->device newBufferWithBytes:q.scales.data() length:q.scales.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_rptr = [impl_->device newBufferWithBytes:csr.row_ptr.data() length:csr.row_ptr.size() * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_csr = [impl_->device newBufferWithBytes:csr.entries.data() length:csr.entries.size() * sizeof(OutlierColValHost) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x0 = [impl_->device newBufferWithBytes:x_dense.data() length:cols * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x30 = [impl_->device newBufferWithBytes:x_30.data() length:cols * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x50 = [impl_->device newBufferWithBytes:x_50.data() length:cols * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [impl_->device newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];

        auto time_dispatch = [&](auto&& encode_fn) -> double {
            for (uint32_t i = 0; i < warmup; ++i) {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                encode_fn(cb);
                [cb commit];
                [cb waitUntilCompleted];
            }
            double total_ms = 0.0;
            for (uint32_t i = 0; i < iters; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                encode_fn(cb);
                [cb commit];
                [cb waitUntilCompleted];
                auto t1 = std::chrono::steady_clock::now();
                double gpu_dt = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                double wall_dt = std::chrono::duration<double, std::milli>(t1 - t0).count();
                total_ms += (gpu_dt > 0.0) ? gpu_dt : wall_dt;
            }
            return total_ms / iters;
        };

        GemvParamsHost p0{rows, cols, kGroupSize, gpr, 0.0f, static_cast<uint32_t>(q.outliers.size()), 0U, 0U};
        GemvParamsHost p0_fused{rows, cols, kGroupSize, gpr, 0.0f, static_cast<uint32_t>(q.outliers.size()), 1U, 0U};
        GemvParamsHost p_sparse{rows, cols, kGroupSize, gpr, 1e-4f, static_cast<uint32_t>(q.outliers.size()), 0U, 0U};

        out.fp16_dense_ms = time_dispatch([&](id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_fp16];
            [enc setBuffer:buf_fp16 offset:0 atIndex:0];
            [enc setBuffer:buf_x0 offset:0 atIndex:1];
            [enc setBuffer:buf_y offset:0 atIndex:2];
            [enc setBytes:&p0 length:sizeof(p0) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        });

        out.naive_dequant_ms = time_dispatch([&](id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_naive];
            [enc setBuffer:buf_base offset:0 atIndex:0];
            [enc setBuffer:buf_sc offset:0 atIndex:1];
            [enc setBuffer:buf_x0 offset:0 atIndex:2];
            [enc setBuffer:buf_y offset:0 atIndex:3];
            [enc setBytes:&p0 length:sizeof(p0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        });

        auto run_lut_v1 = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> bx, const GemvParamsHost& prm) {
            return time_dispatch([&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf_base offset:0 atIndex:0];
                [enc setBuffer:buf_sc offset:0 atIndex:1];
                [enc setBuffer:bx offset:0 atIndex:2];
                [enc setBuffer:buf_y offset:0 atIndex:3];
                [enc setBytes:&prm length:sizeof(prm) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            });
        };

        auto run_lut_v2 = [&](id<MTLBuffer> bx, const GemvParamsHost& prm) {
            return time_dispatch([&](id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:impl_->pso_lut_v2];
                [enc setBuffer:buf_base offset:0 atIndex:0];
                [enc setBuffer:buf_sc offset:0 atIndex:1];
                [enc setBuffer:bx offset:0 atIndex:2];
                [enc setBuffer:buf_y offset:0 atIndex:3];
                [enc setBytes:&prm length:sizeof(prm) atIndex:4];
                [enc setBuffer:buf_rptr offset:0 atIndex:5];
                [enc setBuffer:buf_csr offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(row_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc endEncoding];
            });
        };

        // v1 measurements
        out.lut_simd_0pct_ms = run_lut_v1(impl_->pso_lut_simd, buf_x0, p0);
        out.lut_simd_30pct_ms = run_lut_v1(impl_->pso_lut_simd, buf_x30, p_sparse);
        out.lut_simd_50pct_ms = run_lut_v1(impl_->pso_lut_simd, buf_x50, p_sparse);
        out.lut_deterministic_ms = run_lut_v1(impl_->pso_lut_det, buf_x0, p0);
        out.determinism_tax_pct = ((out.lut_deterministic_ms - out.lut_simd_0pct_ms) / std::max(out.lut_simd_0pct_ms, 1e-6)) * 100.0;

        out.refine_p2_p3_ms = time_dispatch([&](id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_refine];
            [enc setBuffer:buf_ref offset:0 atIndex:0];
            [enc setBuffer:buf_sc offset:0 atIndex:1];
            [enc setBuffer:buf_x0 offset:0 atIndex:2];
            [enc setBuffer:buf_y offset:0 atIndex:3];
            [enc setBytes:&p0 length:sizeof(p0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        });

        // v2 measurements (already fixed-order tree deterministic!)
        out.lut_v2_0pct_ms = run_lut_v2(buf_x0, p0);
        out.lut_v2_fused_outliers_ms = run_lut_v2(buf_x0, p0_fused);
        out.lut_v2_30pct_ms = run_lut_v2(buf_x30, p_sparse);
        out.lut_v2_50pct_ms = run_lut_v2(buf_x50, p_sparse);

        out.refine_v2_p2_p3_ms = time_dispatch([&](id<MTLCommandBuffer> cb) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:impl_->pso_refine_v2];
            [enc setBuffer:buf_ref offset:0 atIndex:0];
            [enc setBuffer:buf_sc offset:0 atIndex:1];
            [enc setBuffer:buf_x0 offset:0 atIndex:2];
            [enc setBuffer:buf_y offset:0 atIndex:3];
            [enc setBytes:&p0 length:sizeof(p0) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(row_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [enc endEncoding];
        });

        out.v2_speedup_vs_v1 = out.lut_simd_0pct_ms / std::max(out.lut_v2_0pct_ms, 1e-6);
        out.v2_speedup_vs_fp16 = out.fp16_dense_ms / std::max(out.lut_v2_0pct_ms, 1e-6);
        out.fp16_gbps = (static_cast<double>(out.fp16_ram_bytes) / 1e9) / std::max(out.fp16_dense_ms / 1000.0, 1e-9);
        out.lut_effective_gbps = (static_cast<double>(out.fp16_ram_bytes) / 1e9) / std::max(out.lut_simd_0pct_ms / 1000.0, 1e-9);
        out.lut_v2_effective_gbps = (static_cast<double>(out.fp16_ram_bytes) / 1e9) / std::max(out.lut_v2_0pct_ms / 1000.0, 1e-9);

        // Verify numerical accuracy of LUT-GEMM v2 (with fused CSR Top-1% FP16 outliers + v2 P2/P3 refinement) vs CPU FP32!
        std::vector<float> y_base;
        std::vector<float> y_refined;
        execute_lut_v2_gemv(q, x_dense, y_base, false, 0.0f);
        execute_lut_v2_gemv(q, x_dense, y_refined, true, 0.0f);

        auto y_fp32 = cpu_fp32_gemv(w_fp32, x_dense, rows, cols);
        out.acc_base_2bit = compute_accuracy(y_fp32, y_base);
        out.acc_refined_4bit = compute_accuracy(y_fp32, y_refined);
        out.determinism_100_runs_bit_exact = verify_100_run_bit_exact(std::min(rows, 512U), std::min(cols, 512U));
        out.v2_determinism_100_runs_bit_exact = verify_v2_100_run_bit_exact(rows, cols);
    }
    return out;
}

} // namespace rhen
