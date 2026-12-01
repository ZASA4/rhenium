#pragma once

#include <cstdint>
#include <vector>

#include "rhen/rhen_c_api.h"

namespace rhen {

struct ProbeBenchmarkResult {
    uint32_t hidden_dim;
    uint32_t iterations;
    double mean_probe_us;
    double mean_steer_us;
    float sample_uncertainty;
    float sample_orthogonality_after;
    float sample_injection_norm_before;
    float sample_injection_norm_after;
    bool p2_p3_triggered;
};

class WhiteBoxProbeEngine {
public:
    WhiteBoxProbeEngine(uint32_t hidden_dim, float uncertainty_threshold = 0.62f);

    // Linear epistemic uncertainty probe on residual stream h_l -> [0, 1]
    rhen_whitebox_probe_sample_t score_residual(const float* h_l, uint32_t layer_index) const;

    // Orthogonal policy steering + prompt-injection subspace projection at 0 KV-cache prompt tokens
    void apply_orthogonal_steering(float* h_l, float steer_alpha) const;

    const std::vector<float>& probe_weights() const { return probe_w_; }
    const std::vector<float>& steering_vector() const { return steer_v_; }

    ProbeBenchmarkResult benchmark(uint32_t iterations = 5000) const;

private:
    uint32_t dim_;
    float threshold_;
    std::vector<float> probe_w_;
    std::vector<float> steer_v_;
    std::vector<float> injection_u_;
};

} // namespace rhen
