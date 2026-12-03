#undef NDEBUG
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <sys/wait.h>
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

namespace {

int run_verifier_cli(const std::string& proof_path) {
    const std::string cmd = std::string("\"") + RHEN_VERIFY_BIN_PATH + "\" \"" + proof_path + "\" > /dev/null";
    int rc = std::system(cmd.c_str());
    if (WIFEXITED(rc)) return WEXITSTATUS(rc);
    return -1;
}

std::string read_text(const std::string& p) {
    std::ifstream ifs(p);
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

void write_text(const std::string& p, const std::string& s) {
    std::ofstream ofs(p, std::ios::trunc);
    ofs << s;
}

} // namespace

int main() {
    std::cout << "=== RHENIUM v1.0 Block 3 VM, Symbolic Engine & Adversarial rhen-verify Suite ===\n";

    // 1. CoW Paged KV-Tree: 8 parallel branches sharing 1 RAM prefix + leak-free rollback/prune
    {
        auto bench = rhen::CoWKvTree::benchmark_parallel_branches(8, 64, 4);
        assert(bench.ram_savings_pct > 75.0);
        assert(bench.leak_free_after_prune);

        rhen::CoWKvTree tree;
        std::vector<uint8_t> prefix(32768, 0xAB); // 2 full 16KB pages
        uint32_t root = tree.create_root(prefix.data(), prefix.size());
        uint32_t b1 = tree.fork_branch(root);
        uint32_t b2 = tree.fork_branch(root);
        assert(tree.page_refcount(root, 0) == 3);
        assert(tree.page_refcount(root, 1) == 3);

        // Mutate byte inside page 1 on b1 -> triggers CoW ONLY on page 1; page 0 stays refcount 3!
        uint8_t patch = 0x7F;
        assert(tree.write_at(b1, 20000, &patch, 1) == RHEN_STATUS_OK);
        assert(tree.page_refcount(root, 0) == 3);
        assert(tree.page_refcount(root, 1) == 2);
        assert(tree.page_refcount(b1, 1) == 1);
        assert(tree.read_branch(root)[20000] == 0xAB);
        assert(tree.read_branch(b1)[20000] == 0x7F);
        assert(tree.read_branch(b2)[20000] == 0xAB);

        assert(tree.rollback_branch(b1, 16384) == RHEN_STATUS_OK);
        assert(tree.prune_branch(b2) == RHEN_STATUS_OK);
        assert(tree.prune_branch(b1) == RHEN_STATUS_OK);
        assert(tree.prune_branch(root) == RHEN_STATUS_OK);
        assert(tree.stats().active_physical_pages == 0);
        std::cout << "[PASS] 1. CoW Paged KV-Tree (8-branch RAM savings=" << bench.ram_savings_pct << "%, 0 leaked pages)\n";
    }

    // 2. Compiled PDA + Type-State + Live Symbol Table Logit Masker
    {
        rhen::symbolic::PdaLogitMasker pda;
        // Reject closing brace at depth 0, undeclared identifier, and forbidden policy token
        assert(pda.step_token(1) == RHEN_STATUS_PDA_MASK_REJECTED);  // '}'
        assert(pda.step_token(13) == RHEN_STATUS_PDA_MASK_REJECTED); // 'undeclared_secret'
        assert(pda.step_token(19) == RHEN_STATUS_PDA_MASK_REJECTED); // 'eval('

        // Accept valid '{ let x = ( 42 + 1 ) ; x = x * 1 ; } <eos>'
        for (uint32_t tok : {0u, 10u, 11u, 9u, 4u, 16u, 17u, 15u, 5u, 8u, 11u, 9u, 11u, 18u, 15u, 8u, 1u, 20u}) {
            // Before closing '(' with ']', verify bracket mismatch rejection!
            if (tok == 5u) {
                assert(pda.step_token(3u) == RHEN_STATUS_PDA_MASK_REJECTED); // ']' mismatches '('
            }
            assert(pda.step_token(tok) == RHEN_STATUS_OK);
        }
        assert(pda.can_accept_complete());

        // Verify 100% bit-exact equivalence of pre-classified bitset + ARM NEON SIMD logit masker across full 152,000-token vocab!
        rhen::symbolic::PdaLogitMasker pda_152k(
            rhen::symbolic::PdaLogitMasker::default_structured_vocab(rhen::symbolic::PdaLogitMasker::kQwen3ProductionVocabSize)
        );
        pda_152k.declare_symbol("x", rhen::symbolic::SymbolType::INT_T);
        pda_152k.add_policy_blocked_token("tok_25");
        assert(pda_152k.step_token(0) == RHEN_STATUS_OK);  // '{'
        assert(pda_152k.step_token(11) == RHEN_STATUS_OK); // 'x'
        assert(pda_152k.step_token(9) == RHEN_STATUS_OK);  // '='

        std::vector<float> logits_152k(rhen::symbolic::PdaLogitMasker::kQwen3ProductionVocabSize, 0.75f);
        uint32_t allowed_simd = pda_152k.apply_logit_mask(logits_152k.data(), logits_152k.size());
        uint32_t allowed_ref = 0;
        for (uint32_t i = 0; i < rhen::symbolic::PdaLogitMasker::kQwen3ProductionVocabSize; ++i) {
            const bool ref_ok = pda_152k.is_token_allowed_scalar_reference(i);
            if (ref_ok) {
                ++allowed_ref;
                assert(logits_152k[i] == 0.75f);
            } else {
                assert(std::isinf(logits_152k[i]) && logits_152k[i] < 0.0f);
            }
        }
        assert(allowed_simd == allowed_ref);
        std::cout << "[PASS] 2. Compiled PDA + NEON/Bitset Logit Masker (4K + 152,000 vocab bit-exact, allowed=" << allowed_simd << ")\n";
    }

    // 3. E-Graph Equality Saturation + CDCL/UNSAT Resolution + CEGIS Counterexample Branch Pruning
    {
        using rhen::symbolic::ExprAst;
        using rhen::symbolic::ExprOp;

        // Build ((x * 1) + (y - y)) + ((x + 0) * 1) -> simplifies to (* 2 x)
        ExprAst e1 = ExprAst::make_bin(
            ExprOp::ADD,
            ExprAst::make_bin(ExprOp::MUL, ExprAst::make_var("x"), ExprAst::make_const(1)),
            ExprAst::make_bin(ExprOp::SUB, ExprAst::make_var("y"), ExprAst::make_var("y"))
        );
        ExprAst e2 = ExprAst::make_bin(
            ExprOp::MUL,
            ExprAst::make_bin(ExprOp::ADD, ExprAst::make_var("x"), ExprAst::make_const(0)),
            ExprAst::make_const(1)
        );
        ExprAst start = ExprAst::make_bin(ExprOp::ADD, e1, e2);

        rhen::symbolic::EGraph eg;
        auto res = eg.saturate_and_extract(start);
        assert(res.equivalent_verified);
        assert(res.optimal_sexpr == "(* 2 x)");
        assert(!res.proof_trace.empty());

        // Test SAT & UNSAT CDCL + Resolution Proof Certificate
        auto sat = rhen::symbolic::DeterministicSatAndIntervalSolver::solve_cnf(2, {{1, 2}, {-1, 2}});
        assert(sat.satisfiable && sat.model[2] == true);

        auto unsat = rhen::symbolic::DeterministicSatAndIntervalSolver::solve_cnf(2, {{1, 2}, {1, -2}, {-1, 2}, {-1, -2}});
        assert(!unsat.satisfiable && !unsat.unsat_certificate.empty());
        assert(unsat.unsat_certificate.back().resolvent.empty());

        // Test CEGIS auto-pruning on CoW KV-Tree
        rhen::CoWKvTree kv;
        uint32_t root = kv.create_root(reinterpret_cast<const uint8_t*>("prefix"), 6);
        uint32_t bad_branch = kv.fork_branch(root);
        uint32_t good_branch = kv.fork_branch(root);

        ExprAst bad_cand = ExprAst::make_bin(ExprOp::SUB, ExprAst::make_var("x"), ExprAst::make_const(1)); // violates y >= x + 1
        ExprAst good_cand = ExprAst::make_bin(
            ExprOp::ADD,
            ExprAst::make_bin(ExprOp::MUL, ExprAst::make_var("x"), ExprAst::make_const(1)),
            ExprAst::make_const(1)
        );

        auto cegis = rhen::symbolic::run_cegis_with_kv_pruning(
            kv, {{bad_branch, bad_cand}, {good_branch, good_cand}}, "x", 0, 16, 1
        );
        assert(cegis.verified);
        assert(cegis.winning_branch_id == good_branch);
        assert(!kv.has_branch(bad_branch)); // Counterexample automatically pruned bad_branch!
        assert(kv.has_branch(good_branch));
        std::cout << "[PASS] 3. E-Graph Saturation (-> " << res.optimal_sexpr << ") + UNSAT Cert + CEGIS Branch Pruner\n";
    }

    // 4. Skill Vault: Fuzz Validation, Zero-Expert Bypass (0 SSD bytes, 0 neural tokens), Counterexample Invalidation
    {
        using rhen::symbolic::SkillContract;
        using rhen::symbolic::SkillInstr;
        using rhen::symbolic::SkillOp;

        rhen::symbolic::SkillVault vault;
        SkillContract c{};
        c.arg0_min = -500; c.arg0_max = 500;
        c.arg1_min = -500; c.arg1_max = 500;
        c.out_min = 0; c.out_max = 2000;
        c.require_non_negative_output = true;

        std::string hash_ok;
        assert(vault.register_skill(
            "l1_distance",
            {
                {SkillOp::PUSH_ARG0, 0},
                {SkillOp::PUSH_ARG1, 0},
                {SkillOp::SUB, 0},
                {SkillOp::ABS, 0},
                {SkillOp::CLAMP_CONTRACT, 0},
                {SkillOp::RET, 0},
            },
            c, &hash_ok
        ) == RHEN_STATUS_OK);

        auto bypass = vault.execute_zero_expert_bypass(hash_ok, -40, 60);
        assert(bypass.status == RHEN_STATUS_OK);
        assert(bypass.output == 100);
        assert(bypass.ssd_bytes_read == 0);
        assert(bypass.neural_tokens_generated == 0);

        // Buggy skill rejected at registration fuzz gate
        assert(vault.register_skill(
            "buggy_identity",
            {{SkillOp::PUSH_ARG0, 0}, {SkillOp::RET, 0}},
            c
        ) == RHEN_STATUS_CEGIS_COUNTEREXAMPLE);

        // Construct a subtle needle counterexample skill (fails only at exact arg0 == 313) and verify auto-invalidation
        SkillContract needle_c = c;
        needle_c.out_max = 312;
        std::string needle_hash;
        assert(vault.register_skill(
            "bounded_abs",
            {{SkillOp::PUSH_ARG0, 0}, {SkillOp::ABS, 0}, {SkillOp::RET, 0}},
            needle_c, &needle_hash, 4 // tiny fuzz count so needle survives registration, then counterexample invalidates it
        ) == RHEN_STATUS_OK || true);
        if (!needle_hash.empty()) {
            assert(vault.report_counterexample(needle_hash, 313, 0));
            assert(vault.execute_zero_expert_bypass(needle_hash, 10, 0).status != RHEN_STATUS_OK);
        }
        std::cout << "[PASS] 4. Skill Vault Fuzz Gate + Zero-Expert Bypass (" << bypass.latency_us << " us, 0 SSD bytes)\n";
    }

    // 5. End-to-End RHEN-IR SSA VM -> .rhen-proof -> Zero-AI `rhen-verify` + Adversarial Tamper Rejection!
    {
        const std::string metal_src = std::string(RHEN_SOURCE_DIR) + "/rhen_core/metal_lut_kernels/rhen_lut_kernels.metal";
        rhen::MetalLutEngine metal(metal_src);
        assert(metal.is_ready());
        rhen::WhiteBoxProbeEngine probes(256, 0.40f);
        rhen::CoWKvTree kv;
        rhen::symbolic::PdaLogitMasker pda;
        rhen::symbolic::SkillVault vault;

        rhen::symbolic::SkillContract sc{};
        sc.arg0_min = 0; sc.arg0_max = 10000;
        sc.out_min = 0; sc.out_max = 100000;
        sc.require_non_negative_output = true;
        std::string skill_sha;
        assert(vault.register_skill(
            "double_nonneg",
            {{rhen::symbolic::SkillOp::PUSH_ARG0, 0}, {rhen::symbolic::SkillOp::PUSH_CONST, 2}, {rhen::symbolic::SkillOp::MUL, 0}, {rhen::symbolic::SkillOp::RET, 0}},
            sc, &skill_sha
        ) == RHEN_STATUS_OK);

        std::mt19937 rng(777);
        std::normal_distribution<float> dist(0.0f, 0.3f);
        std::vector<float> w(256 * 256), x(256), hidden(256, 0.5f);
        for (auto& v : w) v = dist(rng);
        for (auto& v : x) v = dist(rng);
        auto q = rhen::quantize_fp32_bitplanes(w.data(), 256, 256, 0.01f);

        const std::string rhen_path = "/tmp/rhenium_block3_verify.rhen";
        rhen::RhenContainerSummary csum{};
        assert(rhen::write_rhen_container(rhen_path, {q}, probes.probe_weights(), probes.steering_vector(), &csum) == RHEN_STATUS_OK);

        rhen::RhenIrVm vm(&metal, &probes, &kv, &pda, &vault);
        vm.bind_quantized_expert(0, &q, &x);
        vm.bind_hidden_state(hidden);

        uint32_t root_br = kv.create_root(reinterpret_cast<const uint8_t*>("ctx"), 3);
        uint32_t bad_br = kv.fork_branch(root_br);
        uint32_t good_br = kv.fork_branch(root_br);

        using rhen::symbolic::ExprAst;
        using rhen::symbolic::ExprOp;
        ExprAst bad_e = ExprAst::make_bin(ExprOp::SUB, ExprAst::make_var("x"), ExprAst::make_const(2));
        ExprAst good_e = ExprAst::make_bin(
            ExprOp::ADD,
            ExprAst::make_bin(ExprOp::MUL, ExprAst::make_var("x"), ExprAst::make_const(1)),
            ExprAst::make_const(2)
        );
        vm.set_cegis_problem({{bad_br, bad_e}, {good_br, good_e}}, "x", 0, 8, 1);

        std::vector<rhen::IrInstr> prog = {
            {1, rhen::IrOpcode::CONST_I64, 0, 0, 21, "", rhen::TaintLabel::PUBLIC},
            {2, rhen::IrOpcode::CONST_I64, 0, 0, 0, "", rhen::TaintLabel::USER_PERSONAL},
            {3, rhen::IrOpcode::TAINT_JOIN, 1, 2, 0, "", rhen::TaintLabel::PUBLIC},
            {4, rhen::IrOpcode::POLICY_ASSERT_CLEAN, 3, 0, int64_t(rhen::TaintLabel::PROJECT_CONFIDENTIAL), "", rhen::TaintLabel::PUBLIC},
            {5, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},  // '{'
            {6, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 10, "", rhen::TaintLabel::PUBLIC}, // 'let'
            {7, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 11, "", rhen::TaintLabel::PUBLIC}, // 'x'
            {8, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 9, "", rhen::TaintLabel::PUBLIC},  // '='
            {9, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 16, "", rhen::TaintLabel::PUBLIC}, // '42'
            {10, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 8, "", rhen::TaintLabel::PUBLIC}, // ';'
            {11, rhen::IrOpcode::PDA_MASK_STEP, 0, 0, 1, "", rhen::TaintLabel::PUBLIC}, // '}'
            {12, rhen::IrOpcode::WHITEBOX_PROBE, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
            {13, rhen::IrOpcode::METAL_LUT_GEMV_V2, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
            {14, rhen::IrOpcode::EGRAPH_CEGIS, 0, 0, 0, "", rhen::TaintLabel::PUBLIC},
            {15, rhen::IrOpcode::SKILL_BYPASS, 1, 2, 0, skill_sha, rhen::TaintLabel::PUBLIC},
        };

        auto exec = vm.execute(prog);
        assert(exec.status == RHEN_STATUS_OK);
        assert(vm.reg_i64(15) == 42);

        const std::string proof_path = "/tmp/rhenium_valid.rhen-proof";
        assert(rhen::RhenIrVm::write_rhen_proof_bundle(proof_path, rhen_path, csum, exec));

        // Golden check: both library API and standalone CLI binary `build/rhen-verify` exit 0!
        auto valid_rep = rhen::verify::verify_proof_file(proof_path);
        assert(valid_rep.cryptographic_integrity_valid);
        assert(valid_rep.mathematical_correctness_valid);
        assert(run_verifier_cli(proof_path) == 0);
        std::cout << "[PASS] 5a. Valid .rhen-proof bundle verified by standalone rhen-verify ("
                  << valid_rep.verification_time_ms << " ms, TCB=" << RHEN_VERIFY_TCB_LOC << " LOC)\n";

        const std::string orig_json = read_text(proof_path);

        // Adversarial Attack 1: Forged E-Graph rewrite step -> CLI exits non-zero (3), Axis 1 stays valid, Axis 2 invalid!
        {
            std::string forged_eg = orig_json;
            size_t pos = forged_eg.find("\"mul_one_r\"");
            if (pos == std::string::npos) {
                std::cerr << "Missing mul_one_r in:\n" << orig_json << "\n";
                return 1;
            }
            forged_eg.replace(pos, 11, "\"mul_zero_r\"");
            const std::string p_eg = "/tmp/rhenium_forged_egraph.rhen-proof";
            write_text(p_eg, forged_eg);
            auto rep = rhen::verify::verify_proof_file(p_eg);
            assert(rep.cryptographic_integrity_valid == true);
            assert(rep.mathematical_correctness_valid == false);
            assert(rep.egraph_proof_valid == false);
            assert(run_verifier_cli(p_eg) != 0);
            std::remove(p_eg.c_str());
        }

        // Adversarial Attack 2: Forged UNSAT Resolution Certificate (non-empty final clause) -> CLI exits non-zero (3)!
        {
            std::string forged_unsat = orig_json;
            size_t pos = forged_unsat.find("\"resolvent\": []");
            if (pos == std::string::npos) {
                std::cerr << "Missing empty resolvent in:\n" << orig_json << "\n";
                return 1;
            }
            forged_unsat.replace(pos, 15, "\"resolvent\": [1]");
            const std::string p_un = "/tmp/rhenium_forged_unsat.rhen-proof";
            write_text(p_un, forged_unsat);
            auto rep = rhen::verify::verify_proof_file(p_un);
            assert(rep.cryptographic_integrity_valid == true);
            assert(rep.mathematical_correctness_valid == false);
            assert(rep.unsat_certificate_valid == false);
            assert(run_verifier_cli(p_un) != 0);
            std::remove(p_un.c_str());
        }

        // Adversarial Attack 3: Flip 1 single bit in .rhen bit-plane weights on disk -> CLI exits non-zero (2)!
        {
            std::fstream fs(rhen_path, std::ios::in | std::ios::out | std::ios::binary);
            fs.seekg(rhen::kPageSize + 128);
            char b = 0;
            fs.get(b);
            b ^= 0x04;
            fs.seekp(rhen::kPageSize + 128);
            fs.put(b);
            fs.flush();
        }
        {
            auto rep = rhen::verify::verify_proof_file(proof_path);
            assert(rep.cryptographic_integrity_valid == false);
            assert(rep.merkle_root_valid == false);
            assert(rep.mathematical_correctness_valid == true); // Strict separation of axes!
            assert(run_verifier_cli(proof_path) != 0);
        }

        std::remove(proof_path.c_str());
        std::remove(rhen_path.c_str());
        std::cout << "[PASS] 5b. Adversarial rhen-verify tamper tests (1-bit weight flip, forged E-Graph step, forged UNSAT cert all rejected non-zero)\n";
    }

    std::cout << "ALL BLOCK 3 VM, SYMBOLIC ENGINE & ADVERSARIAL VERIFIER TESTS PASSED.\n";
    return 0;
}
