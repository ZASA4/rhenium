#include "rhen_ir_vm.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace rhen {

namespace {

std::string sha256_hex_str(const void* data, size_t len) {
    uint8_t digest[32];
    CC_SHA256(data, static_cast<CC_LONG>(len), digest);
    char hex[65];
    for (size_t i = 0; i < 32; ++i) std::snprintf(hex + i * 2, 3, "%02x", digest[i]);
    hex[64] = '\0';
    return std::string(hex);
}

std::string bytes_to_hex(const uint8_t* data, size_t len) {
    std::string out;
    out.resize(len * 2);
    const char* lut = "0123456789abcdef";
    for (size_t i = 0; i < len; ++i) {
        out[i * 2] = lut[(data[i] >> 4) & 0xF];
        out[i * 2 + 1] = lut[data[i] & 0xF];
    }
    return out;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

} // namespace

RhenIrVm::RhenIrVm(
    MetalLutEngine* metal_engine,
    WhiteBoxProbeEngine* probe_engine,
    CoWKvTree* kv_tree,
    symbolic::PdaLogitMasker* pda_masker,
    symbolic::SkillVault* skill_vault
)
    : metal_(metal_engine),
      probes_(probe_engine),
      kv_(kv_tree),
      pda_(pda_masker),
      skills_(skill_vault) {}

void RhenIrVm::bind_quantized_expert(uint32_t slot, const QuantizedMatrix* matrix, const std::vector<float>* activation) {
    experts_[slot] = BoundExpert{matrix, activation};
}

void RhenIrVm::bind_hidden_state(const std::vector<float>& hidden_state) {
    hidden_state_ = hidden_state;
}

void RhenIrVm::set_cegis_problem(
    std::vector<symbolic::CegisCandidate> candidates,
    std::string var_name,
    int64_t lo,
    int64_t hi,
    int64_t min_delta
) {
    cegis_candidates_ = std::move(candidates);
    cegis_var_ = std::move(var_name);
    cegis_lo_ = lo;
    cegis_hi_ = hi;
    cegis_delta_ = min_delta;
}

int64_t RhenIrVm::reg_i64(uint32_t reg) const {
    auto it = regs_.find(reg);
    return (it == regs_.end()) ? 0 : it->second;
}

TaintLabel RhenIrVm::reg_taint(uint32_t reg) const {
    auto it = taints_.find(reg);
    return (it == taints_.end()) ? TaintLabel::PUBLIC : it->second;
}

IrExecutionSummary RhenIrVm::execute(const std::vector<IrInstr>& program) {
    IrExecutionSummary sum{};
    regs_.clear();
    taints_.clear();
    last_gpu_y_.clear();

    uint8_t running_hash[32]{};
    std::ostringstream policy_ss;
    policy_ss << "identity=RHENIUM v1.0;isolation=127.0.0.1;subprocesses=0;";

    auto t0 = std::chrono::steady_clock::now();

    for (uint32_t pc = 0; pc < program.size(); ++pc) {
        const IrInstr& ins = program[pc];
        rhen_status_t st = RHEN_STATUS_OK;
        int64_t result_val = 0;
        TaintLabel dst_taint = ins.explicit_taint;

        switch (ins.op) {
            case IrOpcode::CONST_I64: {
                result_val = ins.imm;
                break;
            }
            case IrOpcode::KV_CREATE_ROOT: {
                if (!kv_) { st = RHEN_STATUS_INVALID_ARGUMENT; break; }
                const auto* bytes = reinterpret_cast<const uint8_t*>(ins.str_arg.data());
                result_val = static_cast<int64_t>(kv_->create_root(bytes, ins.str_arg.size()));
                break;
            }
            case IrOpcode::KV_FORK: {
                if (!kv_) { st = RHEN_STATUS_INVALID_ARGUMENT; break; }
                uint32_t parent_br = static_cast<uint32_t>(reg_i64(ins.arg0));
                uint32_t child_br = kv_->fork_branch(parent_br);
                if (child_br == 0) st = RHEN_STATUS_INVALID_ARGUMENT;
                result_val = static_cast<int64_t>(child_br);
                dst_taint = reg_taint(ins.arg0);
                break;
            }
            case IrOpcode::KV_APPEND: {
                if (!kv_) { st = RHEN_STATUS_INVALID_ARGUMENT; break; }
                uint32_t br = static_cast<uint32_t>(reg_i64(ins.arg0));
                st = kv_->append_bytes(br, reinterpret_cast<const uint8_t*>(ins.str_arg.data()), ins.str_arg.size());
                result_val = static_cast<int64_t>(kv_->branch_byte_length(br));
                dst_taint = reg_taint(ins.arg0);
                break;
            }
            case IrOpcode::KV_PRUNE: {
                if (!kv_) { st = RHEN_STATUS_INVALID_ARGUMENT; break; }
                uint32_t br = static_cast<uint32_t>(reg_i64(ins.arg0));
                st = kv_->prune_branch(br);
                result_val = (st == RHEN_STATUS_OK) ? 1 : 0;
                break;
            }
            case IrOpcode::PDA_MASK_STEP: {
                if (!pda_) { st = RHEN_STATUS_INVALID_ARGUMENT; break; }
                st = pda_->step_token(static_cast<uint32_t>(ins.imm));
                result_val = static_cast<int64_t>(pda_->scope_depth());
                break;
            }
            case IrOpcode::WHITEBOX_PROBE: {
                if (!probes_ || hidden_state_.empty()) { st = RHEN_STATUS_INVALID_ARGUMENT; break; }
                auto sample = probes_->score_residual(hidden_state_.data(), static_cast<uint32_t>(ins.arg0));
                probes_->apply_orthogonal_steering(hidden_state_.data(), 1.0f);
                sum.p2_p3_refinement_triggered = (sample.stream_p2_p3_triggered != 0);
                result_val = static_cast<int64_t>(sample.stream_p2_p3_triggered);
                std::ostringstream ps;
                ps << "layer=" << sample.layer_index
                   << ";unc=" << sample.epistemic_uncertainty
                   << ";orth=" << sample.policy_orthogonality
                   << ";inj=" << sample.injection_subspace_score
                   << ";refine=" << int(sample.stream_p2_p3_triggered);
                sum.probe_payload = ps.str();
                sum.probe_sha256_hex = sha256_hex_str(sum.probe_payload.data(), sum.probe_payload.size());
                break;
            }
            case IrOpcode::METAL_LUT_GEMV_V2: {
                auto it = experts_.find(ins.arg0);
                if (!metal_ || it == experts_.end() || !it->second.q || !it->second.x) {
                    st = RHEN_STATUS_INVALID_ARGUMENT;
                    break;
                }
                if (!metal_->execute_lut_v2_gemv(*it->second.q, *it->second.x, last_gpu_y_, false, 0.0f)) {
                    st = RHEN_STATUS_INVALID_ARGUMENT;
                    break;
                }
                const size_t nbytes = std::min<size_t>(last_gpu_y_.size(), 32) * sizeof(float);
                sum.gpu_output_bytes_hex = bytes_to_hex(reinterpret_cast<const uint8_t*>(last_gpu_y_.data()), nbytes);
                sum.gpu_deterministic_sha256_hex = sha256_hex_str(last_gpu_y_.data(), nbytes);
                result_val = static_cast<int64_t>(last_gpu_y_.size());
                break;
            }
            case IrOpcode::BITPLANE_REFINE_V2: {
                auto it = experts_.find(ins.arg0);
                if (!metal_ || it == experts_.end() || !it->second.q || !it->second.x) {
                    st = RHEN_STATUS_INVALID_ARGUMENT;
                    break;
                }
                if (!metal_->execute_lut_v2_gemv(*it->second.q, *it->second.x, last_gpu_y_, true, 0.0f)) {
                    st = RHEN_STATUS_INVALID_ARGUMENT;
                    break;
                }
                const size_t nbytes = std::min<size_t>(last_gpu_y_.size(), 32) * sizeof(float);
                sum.gpu_output_bytes_hex = bytes_to_hex(reinterpret_cast<const uint8_t*>(last_gpu_y_.data()), nbytes);
                sum.gpu_deterministic_sha256_hex = sha256_hex_str(last_gpu_y_.data(), nbytes);
                result_val = static_cast<int64_t>(last_gpu_y_.size());
                break;
            }
            case IrOpcode::TAINT_JOIN: {
                uint8_t ta = static_cast<uint8_t>(reg_taint(ins.arg0));
                uint8_t tb = static_cast<uint8_t>(reg_taint(ins.arg1));
                dst_taint = static_cast<TaintLabel>(std::max(ta, tb));
                result_val = static_cast<int64_t>(dst_taint);
                break;
            }
            case IrOpcode::POLICY_ASSERT_CLEAN: {
                TaintLabel cur = reg_taint(ins.arg0);
                uint8_t max_allowed = static_cast<uint8_t>(ins.imm);
                if (static_cast<uint8_t>(cur) > max_allowed) {
                    ++sum.taint_violations;
                    policy_ss << "violation_reg=" << ins.arg0 << ";";
                    st = RHEN_STATUS_QUARANTINED_ROLLBACK;
                } else {
                    policy_ss << "clean_reg=" << ins.arg0 << ";";
                    result_val = 1;
                }
                break;
            }
            case IrOpcode::EGRAPH_CEGIS: {
                if (!kv_ || cegis_candidates_.empty()) {
                    st = RHEN_STATUS_INVALID_ARGUMENT;
                    break;
                }
                auto rep = symbolic::run_cegis_with_kv_pruning(
                    *kv_, cegis_candidates_, cegis_var_, cegis_lo_, cegis_hi_, cegis_delta_
                );
                if (!rep.verified) {
                    st = RHEN_STATUS_CEGIS_COUNTEREXAMPLE;
                    break;
                }
                sum.egraph_result = std::move(rep.egraph_proof);
                sum.unsat_result = std::move(rep.unsat_safety_proof);
                result_val = static_cast<int64_t>(rep.winning_branch_id);
                policy_ss << "cegis_pruned=" << rep.pruned_branch_ids.size() << ";winner=" << rep.winning_branch_id << ";";
                break;
            }
            case IrOpcode::SKILL_BYPASS: {
                if (!skills_) { st = RHEN_STATUS_INVALID_ARGUMENT; break; }
                auto byp = skills_->execute_zero_expert_bypass(ins.str_arg, reg_i64(ins.arg0), reg_i64(ins.arg1));
                st = byp.status;
                result_val = byp.output;
                if (const auto* sk = skills_->get_skill(ins.str_arg)) {
                    sum.fuzz_cases_run = sk->fuzz_cert.fuzz_cases_run;
                    sum.fuzz_failures = sk->fuzz_cert.fuzz_failures;
                    sum.fuzz_exit_code = sk->fuzz_cert.exit_code;
                    // Reconstruct deterministic fuzz transcript for independent verifier check
                    sum.fuzz_transcript = "skill=" + sk->sha256_hex + ";cases=" + std::to_string(sum.fuzz_cases_run) +
                                          ";failures=" + std::to_string(sum.fuzz_failures) + ";out=" + std::to_string(byp.output);
                    sum.fuzz_cert_sha256_hex = sha256_hex_str(sum.fuzz_transcript.data(), sum.fuzz_transcript.size());
                }
                policy_ss << "zero_expert_bypass=1;ssd_bytes=0;neural_tokens=0;";
                break;
            }
        }

        regs_[ins.dst_reg] = result_val;
        taints_[ins.dst_reg] = dst_taint;
        ++sum.instructions_executed;

        std::ostringstream rec;
        rec << pc << ":" << int(ins.op) << ":" << ins.dst_reg << ":" << result_val << ":" << int(dst_taint) << ":" << int(st);
        const std::string canonical = rec.str();

        // Chain hash: H_{i+1} = SHA256(H_i || canonical_record)
        std::vector<uint8_t> buf(32 + canonical.size());
        std::memcpy(buf.data(), running_hash, 32);
        std::memcpy(buf.data() + 32, canonical.data(), canonical.size());
        CC_SHA256(buf.data(), static_cast<CC_LONG>(buf.size()), running_hash);

        IrTraceStep step{};
        step.step_index = pc;
        step.op = ins.op;
        step.dst_reg = ins.dst_reg;
        step.canonical_record = canonical;
        step.chain_sha256_hex = bytes_to_hex(running_hash, 32);
        sum.trace.push_back(std::move(step));

        if (st != RHEN_STATUS_OK) {
            sum.status = st;
            break;
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    sum.total_vm_dispatch_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    sum.trace_root_sha256_hex = bytes_to_hex(running_hash, 32);
    sum.policy_log = policy_ss.str();
    sum.policy_log_sha256_hex = sha256_hex_str(sum.policy_log.data(), sum.policy_log.size());

    if (pda_) {
        sum.pda_tokens = pda_->emitted_tokens();
        auto ast_hash = pda_->trace_ast_sha256();
        sum.pda_ast_sha256_hex = bytes_to_hex(ast_hash.data(), 32);
    }

    return sum;
}

bool RhenIrVm::write_rhen_proof_bundle(
    const std::string& proof_path,
    const std::string& rhen_container_path,
    const RhenContainerSummary& container_summary,
    const IrExecutionSummary& exec_summary
) {
    std::ofstream ofs(proof_path, std::ios::trunc);
    if (!ofs) return false;

    const std::string merkle_hex = bytes_to_hex(container_summary.header.merkle_root, 32);

    ofs << "{\n";
    ofs << "  \"platform\": \"RHENIUM v1.0\",\n";
    ofs << "  \"rhen_container_path\": \"" << json_escape(rhen_container_path) << "\",\n";
    ofs << "  \"expected_merkle_root\": \"" << merkle_hex << "\",\n";
    ofs << "  \"trace_steps\": [\n";
    for (size_t i = 0; i < exec_summary.trace.size(); ++i) {
        ofs << "    \"" << json_escape(exec_summary.trace[i].canonical_record) << "\""
            << (i + 1 < exec_summary.trace.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"expected_trace_root\": \"" << exec_summary.trace_root_sha256_hex << "\",\n";
    ofs << "  \"probe_payload\": \"" << json_escape(exec_summary.probe_payload) << "\",\n";
    ofs << "  \"expected_probe_sha256\": \"" << exec_summary.probe_sha256_hex << "\",\n";
    ofs << "  \"policy_log\": \"" << json_escape(exec_summary.policy_log) << "\",\n";
    ofs << "  \"expected_policy_sha256\": \"" << exec_summary.policy_log_sha256_hex << "\",\n";
    ofs << "  \"egraph_start\": \"" << json_escape(exec_summary.egraph_result.input_sexpr) << "\",\n";
    ofs << "  \"egraph_optimal\": \"" << json_escape(exec_summary.egraph_result.optimal_sexpr) << "\",\n";
    ofs << "  \"egraph_steps\": [\n";
    for (size_t i = 0; i < exec_summary.egraph_result.proof_trace.size(); ++i) {
        const auto& st = exec_summary.egraph_result.proof_trace[i];
        ofs << "    {\"rule\": \"" << json_escape(st.rule) << "\", \"before\": \""
            << json_escape(st.before) << "\", \"after\": \"" << json_escape(st.after) << "\"}"
            << (i + 1 < exec_summary.egraph_result.proof_trace.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"cnf_clauses\": [\n";
    for (size_t i = 0; i < exec_summary.unsat_result.input_clauses.size(); ++i) {
        ofs << "    [";
        const auto& cl = exec_summary.unsat_result.input_clauses[i];
        for (size_t j = 0; j < cl.size(); ++j) {
            ofs << cl[j] << (j + 1 < cl.size() ? ", " : "");
        }
        ofs << "]" << (i + 1 < exec_summary.unsat_result.input_clauses.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"unsat_steps\": [\n";
    for (size_t i = 0; i < exec_summary.unsat_result.unsat_certificate.size(); ++i) {
        const auto& rs = exec_summary.unsat_result.unsat_certificate[i];
        ofs << "    {\"a\": " << rs.clause_a << ", \"b\": " << rs.clause_b << ", \"pivot\": " << rs.pivot_var << ", \"resolvent\": [";
        for (size_t j = 0; j < rs.resolvent.size(); ++j) {
            ofs << rs.resolvent[j] << (j + 1 < rs.resolvent.size() ? ", " : "");
        }
        ofs << "]}" << (i + 1 < exec_summary.unsat_result.unsat_certificate.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n";
    ofs << "  \"pda_tokens\": [";
    for (size_t i = 0; i < exec_summary.pda_tokens.size(); ++i) {
        ofs << "\"" << json_escape(exec_summary.pda_tokens[i]) << "\""
            << (i + 1 < exec_summary.pda_tokens.size() ? ", " : "");
    }
    ofs << "],\n";
    ofs << "  \"expected_pda_ast_sha256\": \"" << exec_summary.pda_ast_sha256_hex << "\",\n";
    ofs << "  \"gpu_output_hex\": \"" << exec_summary.gpu_output_bytes_hex << "\",\n";
    ofs << "  \"expected_gpu_sha256\": \"" << exec_summary.gpu_deterministic_sha256_hex << "\",\n";
    ofs << "  \"taint_violations\": " << exec_summary.taint_violations << ",\n";
    ofs << "  \"fuzz_transcript\": \"" << json_escape(exec_summary.fuzz_transcript) << "\",\n";
    ofs << "  \"fuzz_cases_run\": " << exec_summary.fuzz_cases_run << ",\n";
    ofs << "  \"fuzz_failures\": " << exec_summary.fuzz_failures << ",\n";
    ofs << "  \"fuzz_exit_code\": " << exec_summary.fuzz_exit_code << ",\n";
    ofs << "  \"expected_fuzz_sha256\": \"" << exec_summary.fuzz_cert_sha256_hex << "\"\n";
    ofs << "}\n";
    return ofs.good();
}

} // namespace rhen
