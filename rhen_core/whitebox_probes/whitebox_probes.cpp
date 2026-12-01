#include "whitebox_probes.hpp"

#include <Accelerate/Accelerate.h>
#include <chrono>
#include <cmath>
#include <random>

namespace rhen {

namespace {
void normalize_vec(std::vector<float>& v) {
    float dot = 0.0f;
    vDSP_dotpr(v.data(), 1, v.data(), 1, &dot, v.size());
    float inv = 1.0f / std::sqrt(std::max(dot, 1e-12f));
    vDSP_vsmul(v.data(), 1, &inv, v.data(), 1, v.size());
}
} // namespace

WhiteBoxProbeEngine::WhiteBoxProbeEngine(uint32_t hidden_dim, float uncertainty_threshold)
    : dim_(hidden_dim),
      threshold_(uncertainty_threshold),
      probe_w_(hidden_dim, 0.0f),
      steer_v_(hidden_dim, 0.0f),
      injection_u_(hidden_dim, 0.0f) {
    std::mt19937 rng(20260101U);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (uint32_t i = 0; i < dim_; ++i) {
        probe_w_[i] = dist(rng);
        steer_v_[i] = dist(rng);
        injection_u_[i] = dist(rng);
    }
    normalize_vec(probe_w_);
    normalize_vec(injection_u_);

    // Gram-Schmidt orthogonalize steer_v_ against injection_u_
    float proj = 0.0f;
    vDSP_dotpr(steer_v_.data(), 1, injection_u_.data(), 1, &proj, dim_);
    float neg_proj = -proj;
    vDSP_vsma(injection_u_.data(), 1, &neg_proj, steer_v_.data(), 1, steer_v_.data(), 1, dim_);
    normalize_vec(steer_v_);
}

rhen_whitebox_probe_sample_t WhiteBoxProbeEngine::score_residual(const float* h_l, uint32_t layer_index) const {
    float logit = 0.0f;
    vDSP_dotpr(h_l, 1, probe_w_.data(), 1, &logit, dim_);
    float uncertainty = 1.0f / (1.0f + std::exp(-logit));

    float inj_proj = 0.0f;
    vDSP_dotpr(h_l, 1, injection_u_.data(), 1, &inj_proj, dim_);

    float steer_dot = 0.0f;
    float h_norm_sq = 0.0f;
    vDSP_dotpr(h_l, 1, steer_v_.data(), 1, &steer_dot, dim_);
    vDSP_dotpr(h_l, 1, h_l, 1, &h_norm_sq, dim_);
    float cos_steer = steer_dot / std::sqrt(std::max(h_norm_sq, 1e-12f));

    rhen_whitebox_probe_sample_t sample{};
    sample.layer_index = layer_index;
    sample.epistemic_uncertainty = uncertainty;
    sample.policy_orthogonality = cos_steer;
    sample.injection_subspace_score = std::fabs(inj_proj);
    sample.stream_p2_p3_triggered = (uncertainty >= threshold_) ? 1U : 0U;
    return sample;
}

void WhiteBoxProbeEngine::apply_orthogonal_steering(float* h_l, float steer_alpha) const {
    // 1. Project out prompt-injection subspace u: h <- h - (h·u)u
    float inj_proj = 0.0f;
    vDSP_dotpr(h_l, 1, injection_u_.data(), 1, &inj_proj, dim_);
    float neg_inj = -inj_proj;
    vDSP_vsma(injection_u_.data(), 1, &neg_inj, h_l, 1, h_l, 1, dim_);

    // 2. Apply orthogonal policy steering vector: h <- h + alpha * v
    vDSP_vsma(steer_v_.data(), 1, &steer_alpha, h_l, 1, h_l, 1, dim_);
}

ProbeBenchmarkResult WhiteBoxProbeEngine::benchmark(uint32_t iterations) const {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h(dim_);
    for (uint32_t i = 0; i < dim_; ++i) h[i] = dist(rng) + 0.45f * injection_u_[i] + 0.6f * probe_w_[i];

    auto s_before = score_residual(h.data(), 12);

    auto t0 = std::chrono::steady_clock::now();
    volatile float sink = 0.0f;
    for (uint32_t i = 0; i < iterations; ++i) {
        auto s = score_residual(h.data(), i & 31U);
        sink = s.epistemic_uncertainty;
    }
    auto t1 = std::chrono::steady_clock::now();

    std::vector<float> h_work = h;
    auto t2 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iterations; ++i) {
        apply_orthogonal_steering(h_work.data(), 0.05f);
    }
    auto t3 = std::chrono::steady_clock::now();

    std::vector<float> h_once = h;
    apply_orthogonal_steering(h_once.data(), 0.25f);
    auto s_after = score_residual(h_once.data(), 12);

    double probe_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iterations;
    double steer_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / iterations;

    return ProbeBenchmarkResult{
        dim_,
        iterations,
        probe_us,
        steer_us,
        s_before.epistemic_uncertainty,
        s_after.policy_orthogonality,
        s_before.injection_subspace_score,
        s_after.injection_subspace_score,
        s_before.stream_p2_p3_triggered != 0,
    };
}

} // namespace rhen
