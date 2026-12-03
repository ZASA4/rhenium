#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "rhen/rhen_c_api.h"

namespace rhen::symbolic {

enum class SkillOp : uint8_t {
    PUSH_ARG0 = 0,
    PUSH_ARG1 = 1,
    PUSH_CONST = 2,
    ADD = 3,
    SUB = 4,
    MUL = 5,
    DIV_SAFE = 6,
    MOD_SAFE = 7,
    ABS = 8,
    MIN = 9,
    MAX = 10,
    CLAMP_CONTRACT = 11,
    RET = 12
};

struct SkillInstr {
    SkillOp op = SkillOp::RET;
    int64_t imm = 0;
};

struct SkillContract {
    int64_t arg0_min = -1000000;
    int64_t arg0_max = 1000000;
    int64_t arg1_min = -1000000;
    int64_t arg1_max = 1000000;
    int64_t out_min = -1000000000LL;
    int64_t out_max = 1000000000LL;
    bool require_non_negative_output = false;
    uint32_t max_fuel_steps = 256;
};

struct FuzzExitCertificate {
    uint32_t fuzz_cases_run = 0;
    uint32_t fuzz_failures = 0;
    int32_t exit_code = 0;
    std::array<uint8_t, 32> certificate_sha256{};
};

struct RegisteredSkill {
    std::string name;
    std::vector<SkillInstr> program;
    SkillContract contract{};
    std::array<uint8_t, 32> content_sha256{};
    std::string sha256_hex;
    FuzzExitCertificate fuzz_cert{};
    bool verified = false;
    bool invalidated = false;
};

struct ZeroExpertBypassResult {
    rhen_status_t status = RHEN_STATUS_OK;
    int64_t output = 0;
    uint64_t ssd_bytes_read = 0;          // Strictly 0 on Zero-Expert Bypass
    uint64_t neural_tokens_generated = 0; // Strictly 0 on Zero-Expert Bypass
    double latency_us = 0.0;
};

// Sandboxed Deterministic Micro-Chiplet Skill Vault with Zero-Expert Bypass
class SkillVault {
public:
    SkillVault() = default;

    // Register, hash (SHA-256), and fuzz-validate a deterministic micro-chiplet
    rhen_status_t register_skill(
        const std::string& name,
        const std::vector<SkillInstr>& program,
        const SkillContract& contract,
        std::string* out_sha256_hex = nullptr,
        uint32_t fuzz_trials = 128
    );

    // Execute via Zero-Expert Bypass (0 SSD bytes read, 0 neural tokens)
    ZeroExpertBypassResult execute_zero_expert_bypass(
        const std::string& sha256_hex,
        int64_t arg0,
        int64_t arg1 = 0
    ) const;

    // Reproduce a counterexample against the contract; auto-invalidates the skill if violated
    bool report_counterexample(const std::string& sha256_hex, int64_t arg0, int64_t arg1 = 0);

    const RegisteredSkill* get_skill(const std::string& sha256_hex) const;
    size_t active_verified_count() const;

private:
    static bool eval_sandboxed(
        const std::vector<SkillInstr>& prog,
        const SkillContract& contract,
        int64_t arg0,
        int64_t arg1,
        int64_t& out_val
    );
    static bool check_postcondition(const SkillContract& c, int64_t out_val);

    std::unordered_map<std::string, RegisteredSkill> vault_;
};

} // namespace rhen::symbolic
