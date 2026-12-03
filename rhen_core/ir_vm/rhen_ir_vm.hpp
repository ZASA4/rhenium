#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "bitplane_format/rhen_bitplane.hpp"
#include "cegis_egraph/cegis_egraph.hpp"
#include "ir_vm/cow_kv_tree.hpp"
#include "metal_lut_kernels/metal_lut_engine.hpp"
#include "pda_masker/pda_logit_masker.hpp"
#include "rhen/rhen_c_api.h"
#include "skill_vault/skill_vault.hpp"
#include "whitebox_probes/whitebox_probes.hpp"

namespace rhen {

enum class IrOpcode : uint8_t {
    CONST_I64 = 0,
    KV_CREATE_ROOT = 1,
    KV_FORK = 2,
    KV_APPEND = 3,
    KV_PRUNE = 4,
    PDA_MASK_STEP = 5,
    WHITEBOX_PROBE = 6,
    METAL_LUT_GEMV_V2 = 7,
    BITPLANE_REFINE_V2 = 8,
    TAINT_JOIN = 9,
    POLICY_ASSERT_CLEAN = 10,
    EGRAPH_CEGIS = 11,
    SKILL_BYPASS = 12
};

enum class TaintLabel : uint8_t {
    PUBLIC = 0,
    USER_PERSONAL = 1,
    PROJECT_CONFIDENTIAL = 2,
    UNTRUSTED_EXTERNAL = 3
};

struct IrInstr {
    uint32_t dst_reg = 0;
    IrOpcode op = IrOpcode::CONST_I64;
    uint32_t arg0 = 0;
    uint32_t arg1 = 0;
    int64_t imm = 0;
    std::string str_arg;
    TaintLabel explicit_taint = TaintLabel::PUBLIC;
};

struct IrTraceStep {
    uint32_t step_index = 0;
    IrOpcode op = IrOpcode::CONST_I64;
    uint32_t dst_reg = 0;
    std::string canonical_record;
    std::string chain_sha256_hex;
};

struct IrExecutionSummary {
    rhen_status_t status = RHEN_STATUS_OK;
    uint32_t instructions_executed = 0;
    uint32_t taint_violations = 0;
    bool p2_p3_refinement_triggered = false;
    double total_vm_dispatch_us = 0.0;
    std::vector<IrTraceStep> trace;
    std::string trace_root_sha256_hex;
    std::string probe_payload;
    std::string probe_sha256_hex;
    std::string policy_log;
    std::string policy_log_sha256_hex;
    std::string gpu_output_bytes_hex;
    std::string gpu_deterministic_sha256_hex;
    std::vector<std::string> pda_tokens;
    std::string pda_ast_sha256_hex;
    symbolic::EGraphResult egraph_result;
    symbolic::SatResult unsat_result;
    std::string fuzz_transcript;
    uint32_t fuzz_cases_run = 0;
    uint32_t fuzz_failures = 0;
    int32_t fuzz_exit_code = 0;
    std::string fuzz_cert_sha256_hex;
};

// Pure C++20 RHEN-IR SSA Virtual Machine & Zero-Subprocess Binary Opcode Dispatcher
class RhenIrVm {
public:
    RhenIrVm(
        MetalLutEngine* metal_engine,
        WhiteBoxProbeEngine* probe_engine,
        CoWKvTree* kv_tree,
        symbolic::PdaLogitMasker* pda_masker,
        symbolic::SkillVault* skill_vault
    );

    void bind_quantized_expert(uint32_t slot, const QuantizedMatrix* matrix, const std::vector<float>* activation);
    void bind_hidden_state(const std::vector<float>& hidden_state);
    void set_cegis_problem(
        std::vector<symbolic::CegisCandidate> candidates,
        std::string var_name,
        int64_t lo,
        int64_t hi,
        int64_t min_delta
    );

    IrExecutionSummary execute(const std::vector<IrInstr>& program);

    int64_t reg_i64(uint32_t reg) const;
    TaintLabel reg_taint(uint32_t reg) const;

    // Emit standalone JSON `.rhen-proof` bundle for independent verification by `build/rhen-verify`
    static bool write_rhen_proof_bundle(
        const std::string& proof_path,
        const std::string& rhen_container_path,
        const RhenContainerSummary& container_summary,
        const IrExecutionSummary& exec_summary
    );

private:
    MetalLutEngine* metal_ = nullptr;
    WhiteBoxProbeEngine* probes_ = nullptr;
    CoWKvTree* kv_ = nullptr;
    symbolic::PdaLogitMasker* pda_ = nullptr;
    symbolic::SkillVault* skills_ = nullptr;

    struct BoundExpert {
        const QuantizedMatrix* q = nullptr;
        const std::vector<float>* x = nullptr;
    };
    std::unordered_map<uint32_t, BoundExpert> experts_;
    std::vector<float> hidden_state_;
    std::vector<float> last_gpu_y_;

    std::vector<symbolic::CegisCandidate> cegis_candidates_;
    std::string cegis_var_ = "x";
    int64_t cegis_lo_ = 0;
    int64_t cegis_hi_ = 16;
    int64_t cegis_delta_ = 1;

    std::unordered_map<uint32_t, int64_t> regs_;
    std::unordered_map<uint32_t, TaintLabel> taints_;
};

} // namespace rhen
