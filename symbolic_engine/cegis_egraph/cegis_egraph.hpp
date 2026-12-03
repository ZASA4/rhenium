#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ir_vm/cow_kv_tree.hpp"
#include "rhen/rhen_c_api.h"

namespace rhen::symbolic {

enum class ExprOp : uint8_t {
    CONST = 0,
    VAR = 1,
    ADD = 2,
    SUB = 3,
    MUL = 4
};

struct ExprAst {
    ExprOp op = ExprOp::CONST;
    int64_t const_val = 0;
    std::string var_name;
    std::vector<ExprAst> children;

    static ExprAst make_const(int64_t v);
    static ExprAst make_var(std::string name);
    static ExprAst make_bin(ExprOp op, ExprAst lhs, ExprAst rhs);
    std::string to_sexpr() const;
    int64_t eval(const std::unordered_map<std::string, int64_t>& env) const;
    size_t cost() const;
};

struct RewriteProofStep {
    std::string rule;      // "add_zero_r" | "add_zero_l" | "mul_one_r" | "mul_one_l" | "mul_zero_r" | "mul_zero_l" | "sub_self" | "factor_dist" | "add_self" | "const_fold"
    std::string before;    // canonical S-expression before single-step rewrite
    std::string after;     // canonical S-expression after single-step rewrite
};

struct EGraphResult {
    std::string input_sexpr;
    std::string optimal_sexpr;
    size_t eclasses_created = 0;
    size_t congruence_merges = 0;
    bool equivalent_verified = false;
    std::vector<RewriteProofStep> proof_trace;
};

// Real E-Graph Equality Saturation Engine (Union-Find + Congruence Closure + Proof Trace Emitter)
class EGraph {
public:
    EGraph() = default;

    uint32_t add_expr(const ExprAst& ast);
    uint32_t find(uint32_t id);
    uint32_t merge(uint32_t a, uint32_t b);
    void rebuild(); // Congruence closure fixpoint

    // Run algebraic equality saturation + congruence closure and extract min-cost equivalent AST + machine-checkable proof steps
    EGraphResult saturate_and_extract(const ExprAst& start_ast, uint32_t max_iters = 8);

    size_t num_eclasses() const { return parents_.size(); }
    size_t congruence_merge_count() const { return congruence_merges_; }

private:
    struct ENode {
        ExprOp op = ExprOp::CONST;
        int64_t const_val = 0;
        std::string var_name;
        uint32_t lhs = UINT32_MAX;
        uint32_t rhs = UINT32_MAX;

        bool operator==(const ENode& o) const {
            return op == o.op && const_val == o.const_val && var_name == o.var_name && lhs == o.lhs && rhs == o.rhs;
        }
    };

    struct ENodeHash {
        size_t operator()(const ENode& n) const;
    };

    uint32_t add_enode(ENode n);
    ENode canonicalize(ENode n);

    std::vector<uint32_t> parents_;
    std::vector<std::vector<ENode>> class_nodes_;
    std::unordered_map<ENode, uint32_t, ENodeHash> hashcons_;
    std::vector<uint32_t> worklist_;
    size_t congruence_merges_ = 0;
};

// Resolution Proof Step for UNSAT Certificate (independently checked by rhen-verify)
struct ResolutionStep {
    uint32_t clause_a = 0;      // index into (initial_clauses + derived_clauses)
    uint32_t clause_b = 0;      // index into (initial_clauses + derived_clauses)
    int32_t pivot_var = 0;      // positive variable resolved (+pivot in A, -pivot in B)
    std::vector<int32_t> resolvent;
};

struct SatResult {
    bool satisfiable = false;
    std::unordered_map<int32_t, bool> model;        // Witness assignment when SAT
    std::vector<std::vector<int32_t>> input_clauses;
    std::vector<ResolutionStep> unsat_certificate;  // Machine-checkable resolution chain ending in [] when UNSAT
};

// Deterministic C++20 CDCL / Ordered Resolution SAT Solver + Interval Constraint Solver
class DeterministicSatAndIntervalSolver {
public:
    static SatResult solve_cnf(uint32_t num_vars, const std::vector<std::vector<int32_t>>& clauses);

    // Search integer interval [lo, hi] for a counterexample x where candidate(x) violates spec_min <= y <= spec_max
    static std::optional<int64_t> find_interval_counterexample(
        const ExprAst& candidate,
        const std::string& var_name,
        int64_t lo,
        int64_t hi,
        int64_t required_min_offset_from_x // checks candidate(x) >= x + offset
    );
};

struct CegisCandidate {
    uint32_t kv_branch_id = 0;
    ExprAst expr;
};

struct CegisSynthesisReport {
    bool verified = false;
    uint32_t winning_branch_id = 0;
    std::vector<uint32_t> pruned_branch_ids;
    std::vector<int64_t> counterexample_witnesses;
    EGraphResult egraph_proof;
    SatResult unsat_safety_proof;
};

// Counterexample-Guided Inductive Synthesis (CEGIS) wired directly to CoWKvTree
CegisSynthesisReport run_cegis_with_kv_pruning(
    CoWKvTree& kv_tree,
    const std::vector<CegisCandidate>& candidates,
    const std::string& var_name,
    int64_t domain_lo,
    int64_t domain_hi,
    int64_t min_delta_over_var
);

} // namespace rhen::symbolic
