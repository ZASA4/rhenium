#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#include "bitplane_format/rhen_bitplane.hpp"
#include "cegis_egraph/cegis_egraph.hpp"
#include "ir_vm/cow_kv_tree.hpp"
#include "ir_vm/rhen_ir_vm.hpp"
#include "metal_lut_kernels/metal_lut_engine.hpp"
#include "pda_masker/pda_logit_masker.hpp"
#include "rhen_verifier.hpp"
#include "skill_vault/skill_vault.hpp"
#include "whitebox_probes/whitebox_probes.hpp"

int main() {
    namespace fs = std::filesystem;
    const std::string root = RHEN_SOURCE_DIR;
    const std::string metal_src = root + "/rhen_core/metal_lut_kernels/rhen_lut_kernels.metal";
    const std::string out_dir = root + "/benchmarks/results";
    fs::create_directories(out_dir);

    rhen::MetalLutEngine gpu(metal_src);
    if (!gpu.is_ready()) {
        std::cerr << "ERROR: MetalLutEngine failed: " << gpu.last_error() << "\n";
        return 1;
    }
    auto dev = gpu.device_info();
    std::cout << "Running RHENIUM v1.0 Block 3 VM, Symbolic & Verifier Benchmark on " << dev.device_name << "...\n";

    // 1. PDA + Type-State Logit Masker (vocab=4,096, 32,000, AND Qwen3/RHENIUM-1 full 152,000) vs POSIX Subprocess JSON
    auto pda_4k = rhen::symbolic::PdaLogitMasker::benchmark_vs_subprocess(4096, 1500);
    auto pda_32k = rhen::symbolic::PdaLogitMasker::benchmark_vs_subprocess(32000, 600);
    auto pda_152k = rhen::symbolic::PdaLogitMasker::benchmark_vs_subprocess(
        rhen::symbolic::PdaLogitMasker::kQwen3ProductionVocabSize, 400
    );

    // 2. RHEN-IR SSA in-memory binary opcode dispatch latency (pure VM + symbolic opcodes)
    rhen::WhiteBoxProbeEngine probes(256, 0.45f);
    rhen::CoWKvTree kv_vm;
    rhen::symbolic::PdaLogitMasker pda_vm(rhen::symbolic::PdaLogitMasker::default_structured_vocab(4096));
    rhen::symbolic::SkillVault vault;

    rhen::symbolic::SkillContract sc{};
    sc.arg0_min = -100000; sc.arg0_max = 100000;
    sc.arg1_min = -100000; sc.arg1_max = 100000;
    sc.out_min = 0; sc.out_max = 400000;
    sc.require_non_negative_output = true;
    std::string skill_sha;
    vault.register_skill(
        "canonical_l1_norm",
        {
            {rhen::symbolic::SkillOp::PUSH_ARG0, 0},
            {rhen::symbolic::SkillOp::ABS, 0},
            {rhen::symbolic::SkillOp::PUSH_ARG1, 0},
            {rhen::symbolic::SkillOp::ABS, 0},
            {rhen::symbolic::SkillOp::ADD, 0},
            {rhen::symbolic::SkillOp::CLAMP_CONTRACT, 0},
            {rhen::symbolic::SkillOp::RET, 0},
        },
        sc, &skill_sha
    );

    std::vector<float> hidden(256, 0.35f);
    rhen::RhenIrVm vm(&gpu, &probes, &kv_vm, &pda_vm, &vault);
    vm.bind_hidden_state(hidden);

    std::vector<rhen::IrInstr> fast_ir = {
        {1, rhen::IrOpcode::CONST_I64, 0, 0, 120, "", rhen::TaintLabel::PUBLIC},
        {2, rhen::IrOpcode::CONST_I64, 0, 0, -80, "", rhen::TaintLabel::USER_PERSONAL},
        {3, rhen::IrOpcode::TAINT_JOIN, 1, 2, 0, "", rhen::TaintLabel::PUBLIC},
        {4, rhen::IrOpcode::POLICY_ASSERT_CLEAN, 3, 0, int64_t(rhen::TaintLabel::PROJECT_CONFIDENTIAL), "", rhen::TaintLabel::PUBLIC},
        {5, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
        {6, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 1, "", rhen::TaintLabel::PUBLIC},
        {7, rhen::IrOpcode::WHITEBOX_PROBE, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
        {8, rhen::IrOpcode::SKILL_BYPASS, 1, 2, 0, skill_sha, rhen::TaintLabel::PUBLIC},
    };

    const int vm_iters = 1000;
    auto v0 = std::chrono::steady_clock::now();
    for (int i = 0; i < vm_iters; ++i) {
        pda_vm.reset();
        (void)vm.execute(fast_ir);
    }
    auto v1 = std::chrono::steady_clock::now();
    const double mean_ir_pda_us = std::chrono::duration<double, std::micro>(v1 - v0).count() / vm_iters;

    // 3. CoW Paged KV-Tree 8-Branch Parallel Reasoning RAM Savings (256 prefix pages = 4MB/layer * 8 branches)
    auto cow_8 = rhen::CoWKvTree::benchmark_parallel_branches(8, 256, 8);

    // 4. Skill Vault Zero-Expert Bypass Latency (10,000 dispatches)
    const int bypass_iters = 10000;
    auto b0 = std::chrono::steady_clock::now();
    uint64_t ssd_total = 0, tok_total = 0;
    for (int i = 0; i < bypass_iters; ++i) {
        auto r = vault.execute_zero_expert_bypass(skill_sha, i % 1000, -250);
        ssd_total += r.ssd_bytes_read;
        tok_total += r.neural_tokens_generated;
    }
    auto b1 = std::chrono::steady_clock::now();
    const double mean_skill_bypass_us = std::chrono::duration<double, std::micro>(b1 - b0).count() / bypass_iters;

    // 5. E-Graph + CDCL UNSAT + End-to-End `.rhen-proof` Verification Latency (`rhen-verify`)
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<float> w(512 * 512), x(512);
    for (auto& val : w) val = dist(rng);
    for (auto& val : x) val = dist(rng);
    auto q = rhen::quantize_fp32_bitplanes(w.data(), 512, 512, 0.01f);

    const std::string rhen_tmp = "/tmp/rhenium_bench_b3.rhen";
    const std::string proof_tmp = "/tmp/rhenium_bench_b3.rhen-proof";
    rhen::RhenContainerSummary csum{};
    rhen::write_rhen_container(rhen_tmp, {q}, probes.probe_weights(), probes.steering_vector(), &csum);

    pda_vm.reset();
    rhen::CoWKvTree kv_cegis;
    uint32_t root_br = kv_cegis.create_root(reinterpret_cast<const uint8_t*>("prefix"), 6);
    uint32_t bad_br = kv_cegis.fork_branch(root_br);
    uint32_t good_br = kv_cegis.fork_branch(root_br);

    using rhen::symbolic::ExprAst;
    using rhen::symbolic::ExprOp;
    ExprAst bad_e = ExprAst::make_bin(ExprOp::SUB, ExprAst::make_var("x"), ExprAst::make_const(1));
    ExprAst good_e = ExprAst::make_bin(
        ExprOp::ADD,
        ExprAst::make_bin(ExprOp::MUL, ExprAst::make_var("x"), ExprAst::make_const(1)),
        ExprAst::make_const(1)
    );

    rhen::RhenIrVm full_vm(&gpu, &probes, &kv_cegis, &pda_vm, &vault);
    full_vm.bind_quantized_expert(0, &q, &x);
    full_vm.bind_hidden_state(hidden);
    full_vm.set_cegis_problem({{bad_br, bad_e}, {good_br, good_e}}, "x", 0, 32, 1);

    auto e0 = std::chrono::steady_clock::now();
    auto eg_res = rhen::symbolic::EGraph{}.saturate_and_extract(
        ExprAst::make_bin(
            ExprOp::ADD,
            ExprAst::make_bin(ExprOp::MUL, ExprAst::make_var("x"), ExprAst::make_const(1)),
            ExprAst::make_bin(ExprOp::ADD, ExprAst::make_var("x"), ExprAst::make_const(0))
        )
    );
    auto e1 = std::chrono::steady_clock::now();
    const double egraph_us = std::chrono::duration<double, std::micro>(e1 - e0).count();

    std::vector<rhen::IrInstr> full_prog = {
        {1, rhen::IrOpcode::CONST_I64, 0, 0, 50, "", rhen::TaintLabel::PUBLIC},
        {2, rhen::IrOpcode::CONST_I64, 0, 0, -25, "", rhen::TaintLabel::PUBLIC},
        {3, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
        {4, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 1, "", rhen::TaintLabel::PUBLIC},
        {5, rhen::IrOpcode::WHITEBOX_PROBE, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
        {6, rhen::IrOpcode::METAL_LUT_GEMV_V2, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
        {7, rhen::IrOpcode::EGRAPH_CEGIS, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
        {8, rhen::IrOpcode::SKILL_BYPASS, 1, 2, 0, skill_sha, rhen::TaintLabel::PUBLIC},
    };
    auto exec = full_vm.execute(full_prog);
    rhen::RhenIrVm::write_rhen_proof_bundle(proof_tmp, rhen_tmp, csum, exec);

    const int ver_iters = 50;
    double ver_total_ms = 0.0;
    rhen::verify::ProofVerificationReport last_rep{};
    for (int i = 0; i < ver_iters; ++i) {
        last_rep = rhen::verify::verify_proof_file(proof_tmp);
        ver_total_ms += last_rep.verification_time_ms;
    }
    const double mean_verify_ms = ver_total_ms / ver_iters;

    fs::remove(proof_tmp);
    fs::remove(rhen_tmp);

    const std::string json_path = out_dir + "/block3_m3_pro.json";
    {
        std::ofstream jf(json_path, std::ios::trunc);
        jf << std::fixed << std::setprecision(4);
        jf << "{\n";
        jf << "  \"version\": \"RHENIUM v1.0\",\n";
        jf << "  \"device\": \"" << dev.device_name << "\",\n";
        jf << "  \"rhen_ir_and_pda\": {\n";
        jf << "    \"ir_8op_dispatch_plus_pda_us\": " << mean_ir_pda_us << ",\n";
        jf << "    \"pda_bitset_4096_vocab_us\": " << pda_4k.mean_bitset_us << ",\n";
        jf << "    \"pda_mask_4096_vocab_us\": " << pda_4k.mean_mask_us << ",\n";
        jf << "    \"pda_mask_32000_vocab_us\": " << pda_32k.mean_mask_us << ",\n";
        jf << "    \"pda_bitset_152000_vocab_us\": " << pda_152k.mean_bitset_us << ",\n";
        jf << "    \"pda_mask_152000_vocab_us\": " << pda_152k.mean_mask_us << ",\n";
        jf << "    \"pda_mask_152000_vocab_ms\": " << pda_152k.mean_mask_ms << ",\n";
        jf << "    \"subprocess_json_roundtrip_us\": " << pda_4k.subprocess_json_roundtrip_us << ",\n";
        jf << "    \"inprocess_speedup_vs_subprocess\": " << (pda_4k.subprocess_json_roundtrip_us / std::max(mean_ir_pda_us, 1e-6)) << ",\n";
        jf << "    \"pda_152k_speedup_vs_subprocess\": " << pda_152k.speedup_vs_subprocess << "\n";
        jf << "  },\n";
        jf << "  \"cow_kv_tree\": {\n";
        jf << "    \"parallel_branches\": " << cow_8.branch_count << ",\n";
        jf << "    \"page_size_bytes\": " << rhen::kKvPageBytes << ",\n";
        jf << "    \"cow_physical_mb\": " << (static_cast<double>(cow_8.cow_physical_bytes) / 1048576.0) << ",\n";
        jf << "    \"naive_full_copy_mb\": " << (static_cast<double>(cow_8.naive_full_copy_bytes) / 1048576.0) << ",\n";
        jf << "    \"ram_savings_pct\": " << cow_8.ram_savings_pct << ",\n";
        jf << "    \"o1_fork_latency_us\": " << cow_8.fork_latency_us << ",\n";
        jf << "    \"leak_free_verified\": " << (cow_8.leak_free_after_prune ? "true" : "false") << "\n";
        jf << "  },\n";
        jf << "  \"symbolic_cegis_and_skill_vault\": {\n";
        jf << "    \"egraph_equality_saturation_us\": " << egraph_us << ",\n";
        jf << "    \"zero_expert_bypass_us\": " << mean_skill_bypass_us << ",\n";
        jf << "    \"bypass_ssd_bytes_read\": " << ssd_total << ",\n";
        jf << "    \"bypass_neural_tokens\": " << tok_total << "\n";
        jf << "  },\n";
        jf << "  \"rhen_verify_tcb\": {\n";
        jf << "    \"tcb_loc\": " << RHEN_VERIFY_TCB_LOC << ",\n";
        jf << "    \"tcb_loc_ceiling\": 1500,\n";
        jf << "    \"zero_ai_dependencies\": true,\n";
        jf << "    \"mean_verify_ms\": " << mean_verify_ms << ",\n";
        jf << "    \"cryptographic_integrity_valid\": " << (last_rep.cryptographic_integrity_valid ? "true" : "false") << ",\n";
        jf << "    \"mathematical_correctness_valid\": " << (last_rep.mathematical_correctness_valid ? "true" : "false") << "\n";
        jf << "  }\n";
        jf << "}\n";
    }

    std::cout << "Wrote raw Block 3 M3 Pro hardware report to " << json_path << "\n";
    return 0;
}
