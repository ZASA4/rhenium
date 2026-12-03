#include "skill_vault.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

namespace rhen::symbolic {

namespace {

std::string to_hex(const std::array<uint8_t, 32>& d) {
    char buf[65];
    for (size_t i = 0; i < 32; ++i) {
        std::snprintf(buf + i * 2, 3, "%02x", d[i]);
    }
    buf[64] = '\0';
    return std::string(buf);
}

} // namespace

bool SkillVault::eval_sandboxed(
    const std::vector<SkillInstr>& prog,
    const SkillContract& contract,
    int64_t arg0,
    int64_t arg1,
    int64_t& out_val
) {
    if (prog.empty() || prog.size() > contract.max_fuel_steps) return false;
    std::array<int64_t, 64> stack{};
    size_t sp = 0;
    uint32_t steps = 0;

    auto push = [&](int64_t v) -> bool {
        if (sp >= stack.size()) return false;
        stack[sp++] = v;
        return true;
    };
    auto pop = [&](int64_t& v) -> bool {
        if (sp == 0) return false;
        v = stack[--sp];
        return true;
    };

    for (const auto& ins : prog) {
        if (++steps > contract.max_fuel_steps) return false;
        int64_t a = 0, b = 0;
        switch (ins.op) {
            case SkillOp::PUSH_ARG0:
                if (!push(arg0)) return false;
                break;
            case SkillOp::PUSH_ARG1:
                if (!push(arg1)) return false;
                break;
            case SkillOp::PUSH_CONST:
                if (!push(ins.imm)) return false;
                break;
            case SkillOp::ADD:
                if (!pop(b) || !pop(a) || !push(a + b)) return false;
                break;
            case SkillOp::SUB:
                if (!pop(b) || !pop(a) || !push(a - b)) return false;
                break;
            case SkillOp::MUL:
                if (!pop(b) || !pop(a) || !push(a * b)) return false;
                break;
            case SkillOp::DIV_SAFE:
                if (!pop(b) || !pop(a) || !push(b == 0 ? 0 : (a / b))) return false;
                break;
            case SkillOp::MOD_SAFE:
                if (!pop(b) || !pop(a) || !push(b == 0 ? 0 : (a % b))) return false;
                break;
            case SkillOp::ABS:
                if (!pop(a) || !push(a < 0 ? -a : a)) return false;
                break;
            case SkillOp::MIN:
                if (!pop(b) || !pop(a) || !push(std::min(a, b))) return false;
                break;
            case SkillOp::MAX:
                if (!pop(b) || !pop(a) || !push(std::max(a, b))) return false;
                break;
            case SkillOp::CLAMP_CONTRACT:
                if (!pop(a) || !push(std::clamp(a, contract.out_min, contract.out_max))) return false;
                break;
            case SkillOp::RET:
                if (!pop(out_val)) return false;
                return true;
        }
    }
    return false;
}

bool SkillVault::check_postcondition(const SkillContract& c, int64_t out_val) {
    if (out_val < c.out_min || out_val > c.out_max) return false;
    if (c.require_non_negative_output && out_val < 0) return false;
    return true;
}

rhen_status_t SkillVault::register_skill(
    const std::string& name,
    const std::vector<SkillInstr>& program,
    const SkillContract& contract,
    std::string* out_sha256_hex,
    uint32_t fuzz_trials
) {
    if (name.empty() || program.empty() || contract.arg0_min > contract.arg0_max || contract.arg1_min > contract.arg1_max) {
        return RHEN_STATUS_INVALID_ARGUMENT;
    }

    // Compute canonical SHA-256 content hash over (name || contract || bytecode)
    std::vector<uint8_t> blob;
    auto append = [&](const void* p, size_t n) {
        const size_t cur = blob.size();
        blob.resize(cur + n);
        std::memcpy(blob.data() + cur, p, n);
    };
    append(name.data(), name.size());
    append(&contract, sizeof(contract));
    for (const auto& ins : program) {
        uint8_t op_u8 = static_cast<uint8_t>(ins.op);
        append(&op_u8, 1);
        append(&ins.imm, sizeof(ins.imm));
    }

    RegisteredSkill sk{};
    sk.name = name;
    sk.program = program;
    sk.contract = contract;
    CC_SHA256(blob.data(), static_cast<CC_LONG>(blob.size()), sk.content_sha256.data());
    sk.sha256_hex = to_hex(sk.content_sha256);

    // Deterministic boundary + PRNG fuzz validation
    std::vector<std::pair<int64_t, int64_t>> cases = {
        {contract.arg0_min, contract.arg1_min},
        {contract.arg0_max, contract.arg1_max},
        {contract.arg0_min, contract.arg1_max},
        {contract.arg0_max, contract.arg1_min},
        {std::clamp<int64_t>(0, contract.arg0_min, contract.arg0_max), std::clamp<int64_t>(0, contract.arg1_min, contract.arg1_max)},
    };

    std::mt19937_64 rng(0x5248454E534B494CULL);
    std::uniform_int_distribution<int64_t> d0(contract.arg0_min, contract.arg0_max);
    std::uniform_int_distribution<int64_t> d1(contract.arg1_min, contract.arg1_max);
    for (uint32_t i = 0; i < fuzz_trials; ++i) {
        cases.emplace_back(d0(rng), d1(rng));
    }

    uint32_t failures = 0;
    std::string fuzz_transcript = sk.sha256_hex;
    for (const auto& [a0, a1] : cases) {
        int64_t out_v = 0;
        if (!eval_sandboxed(program, contract, a0, a1, out_v) || !check_postcondition(contract, out_v)) {
            ++failures;
        }
        fuzz_transcript += ":" + std::to_string(out_v);
    }

    sk.fuzz_cert.fuzz_cases_run = static_cast<uint32_t>(cases.size());
    sk.fuzz_cert.fuzz_failures = failures;
    sk.fuzz_cert.exit_code = (failures == 0) ? 0 : 1;
    CC_SHA256(fuzz_transcript.data(), static_cast<CC_LONG>(fuzz_transcript.size()), sk.fuzz_cert.certificate_sha256.data());

    if (failures > 0) {
        return RHEN_STATUS_CEGIS_COUNTEREXAMPLE;
    }

    sk.verified = true;
    sk.invalidated = false;
    if (out_sha256_hex) *out_sha256_hex = sk.sha256_hex;
    vault_[sk.sha256_hex] = std::move(sk);
    return RHEN_STATUS_OK;
}

ZeroExpertBypassResult SkillVault::execute_zero_expert_bypass(
    const std::string& sha256_hex,
    int64_t arg0,
    int64_t arg1
) const {
    ZeroExpertBypassResult res{};
    auto t0 = std::chrono::steady_clock::now();
    auto it = vault_.find(sha256_hex);
    if (it == vault_.end() || !it->second.verified || it->second.invalidated) {
        res.status = RHEN_STATUS_INVALID_ARGUMENT;
        return res;
    }
    const auto& sk = it->second;
    if (arg0 < sk.contract.arg0_min || arg0 > sk.contract.arg0_max ||
        arg1 < sk.contract.arg1_min || arg1 > sk.contract.arg1_max) {
        res.status = RHEN_STATUS_INVALID_ARGUMENT;
        return res;
    }
    int64_t out_v = 0;
    if (!eval_sandboxed(sk.program, sk.contract, arg0, arg1, out_v) || !check_postcondition(sk.contract, out_v)) {
        res.status = RHEN_STATUS_CEGIS_COUNTEREXAMPLE;
        return res;
    }
    auto t1 = std::chrono::steady_clock::now();
    res.status = RHEN_STATUS_OK;
    res.output = out_v;
    res.ssd_bytes_read = 0;
    res.neural_tokens_generated = 0;
    res.latency_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return res;
}

bool SkillVault::report_counterexample(const std::string& sha256_hex, int64_t arg0, int64_t arg1) {
    auto it = vault_.find(sha256_hex);
    if (it == vault_.end()) return false;
    auto& sk = it->second;
    if (arg0 < sk.contract.arg0_min || arg0 > sk.contract.arg0_max ||
        arg1 < sk.contract.arg1_min || arg1 > sk.contract.arg1_max) {
        return false; // Out of precondition domain — not a valid counterexample
    }
    int64_t out_v = 0;
    bool ok = eval_sandboxed(sk.program, sk.contract, arg0, arg1, out_v) && check_postcondition(sk.contract, out_v);
    if (!ok) {
        sk.invalidated = true;
        sk.verified = false;
        return true;
    }
    return false;
}

const RegisteredSkill* SkillVault::get_skill(const std::string& sha256_hex) const {
    auto it = vault_.find(sha256_hex);
    return (it == vault_.end()) ? nullptr : &it->second;
}

size_t SkillVault::active_verified_count() const {
    size_t n = 0;
    for (const auto& kv : vault_) {
        if (kv.second.verified && !kv.second.invalidated) ++n;
    }
    return n;
}

} // namespace rhen::symbolic
