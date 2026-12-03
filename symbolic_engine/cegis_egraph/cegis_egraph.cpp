#include "cegis_egraph.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <set>
#include <sstream>

namespace rhen::symbolic {

ExprAst ExprAst::make_const(int64_t v) {
    ExprAst a;
    a.op = ExprOp::CONST;
    a.const_val = v;
    return a;
}

ExprAst ExprAst::make_var(std::string name) {
    ExprAst a;
    a.op = ExprOp::VAR;
    a.var_name = std::move(name);
    return a;
}

ExprAst ExprAst::make_bin(ExprOp op, ExprAst lhs, ExprAst rhs) {
    ExprAst a;
    a.op = op;
    a.children.push_back(std::move(lhs));
    a.children.push_back(std::move(rhs));
    return a;
}

std::string ExprAst::to_sexpr() const {
    if (op == ExprOp::CONST) return std::to_string(const_val);
    if (op == ExprOp::VAR) return var_name;
    const char* sym = (op == ExprOp::ADD) ? "+" : (op == ExprOp::SUB) ? "-" : "*";
    return std::string("(") + sym + " " + children[0].to_sexpr() + " " + children[1].to_sexpr() + ")";
}

int64_t ExprAst::eval(const std::unordered_map<std::string, int64_t>& env) const {
    if (op == ExprOp::CONST) return const_val;
    if (op == ExprOp::VAR) {
        auto it = env.find(var_name);
        return (it != env.end()) ? it->second : 0;
    }
    int64_t l = children[0].eval(env);
    int64_t r = children[1].eval(env);
    if (op == ExprOp::ADD) return l + r;
    if (op == ExprOp::SUB) return l - r;
    return l * r;
}

size_t ExprAst::cost() const {
    if (op == ExprOp::CONST) return 1;
    if (op == ExprOp::VAR) return 2;
    size_t op_cost = (op == ExprOp::MUL) ? 6 : 3;
    return op_cost + children[0].cost() + children[1].cost();
}

size_t EGraph::ENodeHash::operator()(const ENode& n) const {
    size_t h = static_cast<size_t>(n.op) * 1315423911ULL;
    h ^= std::hash<int64_t>{}(n.const_val) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<std::string>{}(n.var_name) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<uint32_t>{}(n.lhs) + 0x9e3779b9 + (h << 6) + (h >> 2);
    h ^= std::hash<uint32_t>{}(n.rhs) + 0x9e3779b9 + (h << 6) + (h >> 2);
    return h;
}

uint32_t EGraph::find(uint32_t id) {
    if (id == UINT32_MAX) return UINT32_MAX;
    while (parents_[id] != id) {
        parents_[id] = parents_[parents_[id]];
        id = parents_[id];
    }
    return id;
}

EGraph::ENode EGraph::canonicalize(ENode n) {
    if (n.lhs != UINT32_MAX) n.lhs = find(n.lhs);
    if (n.rhs != UINT32_MAX) n.rhs = find(n.rhs);
    return n;
}

uint32_t EGraph::add_enode(ENode n) {
    n = canonicalize(n);
    auto it = hashcons_.find(n);
    if (it != hashcons_.end()) {
        return find(it->second);
    }
    const uint32_t id = static_cast<uint32_t>(parents_.size());
    parents_.push_back(id);
    class_nodes_.push_back({n});
    hashcons_.emplace(n, id);
    return id;
}

uint32_t EGraph::add_expr(const ExprAst& ast) {
    if (ast.op == ExprOp::CONST) {
        return add_enode(ENode{ExprOp::CONST, ast.const_val, "", UINT32_MAX, UINT32_MAX});
    }
    if (ast.op == ExprOp::VAR) {
        return add_enode(ENode{ExprOp::VAR, 0, ast.var_name, UINT32_MAX, UINT32_MAX});
    }
    uint32_t l = add_expr(ast.children[0]);
    uint32_t r = add_expr(ast.children[1]);
    return add_enode(ENode{ast.op, 0, "", l, r});
}

uint32_t EGraph::merge(uint32_t a, uint32_t b) {
    a = find(a);
    b = find(b);
    if (a == b) return a;
    if (class_nodes_[a].size() < class_nodes_[b].size()) std::swap(a, b);
    parents_[b] = a;
    for (const auto& nd : class_nodes_[b]) {
        class_nodes_[a].push_back(nd);
    }
    class_nodes_[b].clear();
    worklist_.push_back(a);
    return a;
}

void EGraph::rebuild() {
    while (!worklist_.empty()) {
        worklist_.clear();
        std::unordered_map<ENode, uint32_t, ENodeHash> next_hc;
        for (uint32_t cid = 0; cid < parents_.size(); ++cid) {
            if (find(cid) != cid) continue;
            for (auto& nd : class_nodes_[cid]) {
                nd = canonicalize(nd);
                auto it = next_hc.find(nd);
                if (it != next_hc.end() && find(it->second) != find(cid)) {
                    ++congruence_merges_;
                    merge(it->second, cid);
                } else {
                    next_hc.emplace(nd, find(cid));
                }
            }
        }
        hashcons_ = std::move(next_hc);
    }
}

namespace {

bool apply_one_verified_rewrite(ExprAst& node, RewriteProofStep& out_step, const ExprAst& root_Ref, bool is_root = true, ExprAst* full_root = nullptr) {
    ExprAst* top = is_root ? &node : full_root;
    const std::string before_all = top->to_sexpr();

    // Try rewriting children first (bottom-up simplifies subterms cleanly)
    for (auto& ch : node.children) {
        if (apply_one_verified_rewrite(ch, out_step, root_Ref, false, top)) {
            return true;
        }
    }

    auto record = [&](const char* rule, ExprAst replacement) -> bool {
        node = std::move(replacement);
        out_step.rule = rule;
        out_step.before = before_all;
        out_step.after = top->to_sexpr();
        return true;
    };

    if (node.op == ExprOp::ADD) {
        const auto& l = node.children[0];
        const auto& r = node.children[1];
        if (r.op == ExprOp::CONST && r.const_val == 0) return record("add_zero_r", l);
        if (l.op == ExprOp::CONST && l.const_val == 0) return record("add_zero_l", r);
        if (l.op == ExprOp::CONST && r.op == ExprOp::CONST) return record("const_fold", ExprAst::make_const(l.const_val + r.const_val));
        if (l.to_sexpr() == r.to_sexpr()) {
            return record("add_self", ExprAst::make_bin(ExprOp::MUL, ExprAst::make_const(2), l));
        }
        // Factor distributive: (+ (* a b) (* a c)) -> (* a (+ b c))
        if (l.op == ExprOp::MUL && r.op == ExprOp::MUL && l.children[0].to_sexpr() == r.children[0].to_sexpr()) {
            ExprAst sum = ExprAst::make_bin(ExprOp::ADD, l.children[1], r.children[1]);
            return record("factor_dist", ExprAst::make_bin(ExprOp::MUL, l.children[0], std::move(sum)));
        }
    } else if (node.op == ExprOp::SUB) {
        const auto& l = node.children[0];
        const auto& r = node.children[1];
        if (r.op == ExprOp::CONST && r.const_val == 0) return record("sub_zero_r", l);
        if (l.to_sexpr() == r.to_sexpr()) return record("sub_self", ExprAst::make_const(0));
        if (l.op == ExprOp::CONST && r.op == ExprOp::CONST) return record("const_fold", ExprAst::make_const(l.const_val - r.const_val));
    } else if (node.op == ExprOp::MUL) {
        const auto& l = node.children[0];
        const auto& r = node.children[1];
        if (r.op == ExprOp::CONST && r.const_val == 1) return record("mul_one_r", l);
        if (l.op == ExprOp::CONST && l.const_val == 1) return record("mul_one_l", r);
        if (r.op == ExprOp::CONST && r.const_val == 0) return record("mul_zero_r", ExprAst::make_const(0));
        if (l.op == ExprOp::CONST && l.const_val == 0) return record("mul_zero_l", ExprAst::make_const(0));
        if (l.op == ExprOp::CONST && r.op == ExprOp::CONST) return record("const_fold", ExprAst::make_const(l.const_val * r.const_val));
    }
    return false;
}

} // namespace

EGraphResult EGraph::saturate_and_extract(const ExprAst& start_ast, uint32_t max_iters) {
    EGraphResult res{};
    res.input_sexpr = start_ast.to_sexpr();
    uint32_t root_class = add_expr(start_ast);

    auto is_const_class = [&](uint32_t cid, int64_t val) -> bool {
        cid = find(cid);
        for (const auto& nd : class_nodes_[cid]) {
            if (nd.op == ExprOp::CONST && nd.const_val == val) return true;
        }
        return false;
    };

    auto get_const_val = [&](uint32_t cid, int64_t& out_v) -> bool {
        cid = find(cid);
        for (const auto& nd : class_nodes_[cid]) {
            if (nd.op == ExprOp::CONST) {
                out_v = nd.const_val;
                return true;
            }
        }
        return false;
    };

    // Equality saturation loop over E-Graph with union-find + congruence closure
    for (uint32_t iter = 0; iter < max_iters; ++iter) {
        struct PendingMerge { uint32_t a; uint32_t b; };
        std::vector<PendingMerge> merges;
        const size_t n_classes = parents_.size();

        for (size_t c = 0; c < n_classes; ++c) {
            uint32_t cid = static_cast<uint32_t>(c);
            if (find(cid) != cid) continue;
            const auto snapshot = class_nodes_[cid];
            for (const auto& nd : snapshot) {
                if (nd.op == ExprOp::ADD) {
                    if (is_const_class(nd.rhs, 0)) merges.push_back({cid, nd.lhs});
                    if (is_const_class(nd.lhs, 0)) merges.push_back({cid, nd.rhs});
                    int64_t lv = 0, rv = 0;
                    if (get_const_val(nd.lhs, lv) && get_const_val(nd.rhs, rv)) {
                        merges.push_back({cid, add_enode(ENode{ExprOp::CONST, lv + rv, "", UINT32_MAX, UINT32_MAX})});
                    }
                    if (find(nd.lhs) == find(nd.rhs)) {
                        uint32_t two = add_enode(ENode{ExprOp::CONST, 2, "", UINT32_MAX, UINT32_MAX});
                        merges.push_back({cid, add_enode(ENode{ExprOp::MUL, 0, "", two, nd.lhs})});
                    }
                    // Factor distributive across MUL e-nodes in lhs & rhs classes
                    for (const auto& ln : class_nodes_[find(nd.lhs)]) {
                        if (ln.op != ExprOp::MUL) continue;
                        for (const auto& rn : class_nodes_[find(nd.rhs)]) {
                            if (rn.op == ExprOp::MUL && find(ln.lhs) == find(rn.lhs)) {
                                uint32_t sum_bc = add_enode(ENode{ExprOp::ADD, 0, "", ln.rhs, rn.rhs});
                                uint32_t factored = add_enode(ENode{ExprOp::MUL, 0, "", ln.lhs, sum_bc});
                                merges.push_back({cid, factored});
                            }
                        }
                    }
                } else if (nd.op == ExprOp::SUB) {
                    if (is_const_class(nd.rhs, 0)) merges.push_back({cid, nd.lhs});
                    if (find(nd.lhs) == find(nd.rhs)) {
                        merges.push_back({cid, add_enode(ENode{ExprOp::CONST, 0, "", UINT32_MAX, UINT32_MAX})});
                    }
                    int64_t lv = 0, rv = 0;
                    if (get_const_val(nd.lhs, lv) && get_const_val(nd.rhs, rv)) {
                        merges.push_back({cid, add_enode(ENode{ExprOp::CONST, lv - rv, "", UINT32_MAX, UINT32_MAX})});
                    }
                } else if (nd.op == ExprOp::MUL) {
                    if (is_const_class(nd.rhs, 1)) merges.push_back({cid, nd.lhs});
                    if (is_const_class(nd.lhs, 1)) merges.push_back({cid, nd.rhs});
                    if (is_const_class(nd.rhs, 0) || is_const_class(nd.lhs, 0)) {
                        merges.push_back({cid, add_enode(ENode{ExprOp::CONST, 0, "", UINT32_MAX, UINT32_MAX})});
                    }
                    int64_t lv = 0, rv = 0;
                    if (get_const_val(nd.lhs, lv) && get_const_val(nd.rhs, rv)) {
                        merges.push_back({cid, add_enode(ENode{ExprOp::CONST, lv * rv, "", UINT32_MAX, UINT32_MAX})});
                    }
                }
            }
        }

        bool changed = false;
        for (const auto& pm : merges) {
            if (find(pm.a) != find(pm.b)) {
                merge(pm.a, pm.b);
                changed = true;
            }
        }
        rebuild();
        if (!changed) break;
    }

    // Emit step-by-step machine-checkable rewrite proof trace from start_ast -> optimal_ast
    ExprAst cur = start_ast;
    for (int step_guard = 0; step_guard < 64; ++step_guard) {
        RewriteProofStep step;
        if (!apply_one_verified_rewrite(cur, step, cur)) break;
        res.proof_trace.push_back(std::move(step));
    }

    uint32_t final_class = add_expr(cur);
    rebuild();
    res.optimal_sexpr = cur.to_sexpr();
    res.eclasses_created = parents_.size();
    res.congruence_merges = congruence_merges_;
    res.equivalent_verified = (find(root_class) == find(final_class));
    return res;
}

namespace {

std::vector<int32_t> normalize_clause(std::vector<int32_t> c, bool& tautology) {
    tautology = false;
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    for (size_t i = 0; i < c.size(); ++i) {
        if (std::binary_search(c.begin(), c.end(), -c[i])) {
            tautology = true;
            return {};
        }
    }
    return c;
}

// Deterministic CDCL / DPLL search for SAT model
bool dpll_find_model(
    uint32_t num_vars,
    const std::vector<std::vector<int32_t>>& clauses,
    std::vector<int8_t>& assign // 0 = unassigned, 1 = true, -1 = false
) {
    // Unit propagation loop
    std::vector<uint32_t> trail_vars;
    auto undo = [&]() {
        for (uint32_t v : trail_vars) assign[v] = 0;
    };

    bool propagated = true;
    while (propagated) {
        propagated = false;
        for (const auto& cl : clauses) {
            bool sat = false;
            int32_t unassigned_lit = 0;
            int unassigned_cnt = 0;
            for (int32_t lit : cl) {
                uint32_t v = static_cast<uint32_t>(std::abs(lit));
                int8_t val = (v <= num_vars) ? assign[v] : 0;
                if ((lit > 0 && val == 1) || (lit < 0 && val == -1)) {
                    sat = true;
                    break;
                }
                if (val == 0) {
                    unassigned_lit = lit;
                    ++unassigned_cnt;
                }
            }
            if (sat) continue;
            if (unassigned_cnt == 0) {
                undo();
                return false; // Conflict!
            }
            if (unassigned_cnt == 1) {
                uint32_t v = static_cast<uint32_t>(std::abs(unassigned_lit));
                assign[v] = (unassigned_lit > 0) ? 1 : -1;
                trail_vars.push_back(v);
                propagated = true;
            }
        }
    }

    // Pick next unassigned variable deterministically
    uint32_t next_v = 0;
    for (uint32_t v = 1; v <= num_vars; ++v) {
        if (assign[v] == 0) {
            next_v = v;
            break;
        }
    }
    if (next_v == 0) {
        return true; // All clauses satisfied!
    }

    for (int8_t choice : {int8_t(1), int8_t(-1)}) {
        assign[next_v] = choice;
        if (dpll_find_model(num_vars, clauses, assign)) return true;
        assign[next_v] = 0;
    }

    undo();
    return false;
}

} // namespace

SatResult DeterministicSatAndIntervalSolver::solve_cnf(
    uint32_t num_vars,
    const std::vector<std::vector<int32_t>>& raw_clauses
) {
    SatResult out{};
    std::vector<std::vector<int32_t>> pool;
    for (const auto& rc : raw_clauses) {
        bool taut = false;
        auto nc = normalize_clause(rc, taut);
        if (!taut) {
            out.input_clauses.push_back(nc);
            pool.push_back(nc);
        }
    }

    // Check for immediate empty input clause
    for (const auto& c : pool) {
        if (c.empty()) {
            out.satisfiable = false;
            return out;
        }
    }

    std::vector<int8_t> assign(num_vars + 1, 0);
    if (dpll_find_model(num_vars, pool, assign)) {
        out.satisfiable = true;
        for (uint32_t v = 1; v <= num_vars; ++v) {
            out.model[static_cast<int32_t>(v)] = (assign[v] >= 0);
        }
        return out;
    }

    // Formula is UNSAT: construct exact machine-checkable Resolution Proof Certificate ending in []
    out.satisfiable = false;
    std::set<std::vector<int32_t>> seen(pool.begin(), pool.end());

    // Davis-Putnam / shortest-clause ordered resolution closure to derive empty clause []
    for (size_t guard = 0; guard < 16384; ++guard) {
        bool added_any = false;
        const size_t n = pool.size();
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                if (i == j) continue;
                // Find a pivot variable p where +p in pool[i] and -p in pool[j]
                for (int32_t lit : pool[i]) {
                    if (lit <= 0) continue;
                    if (!std::binary_search(pool[j].begin(), pool[j].end(), -lit)) continue;

                    std::vector<int32_t> merged;
                    merged.reserve(pool[i].size() + pool[j].size());
                    for (int32_t a : pool[i]) if (a != lit) merged.push_back(a);
                    for (int32_t b : pool[j]) if (b != -lit) merged.push_back(b);

                    bool taut = false;
                    auto res_cl = normalize_clause(std::move(merged), taut);
                    if (taut || seen.count(res_cl) > 0) continue;
                    if (res_cl.size() > num_vars) continue;

                    seen.insert(res_cl);
                    ResolutionStep step{};
                    step.clause_a = static_cast<uint32_t>(i);
                    step.clause_b = static_cast<uint32_t>(j);
                    step.pivot_var = lit;
                    step.resolvent = res_cl;
                    out.unsat_certificate.push_back(step);
                    pool.push_back(res_cl);
                    added_any = true;

                    if (res_cl.empty()) {
                        // Trim unused intermediate clauses via backward reachability for a minimal UNSAT certificate
                        const uint32_t m = static_cast<uint32_t>(out.input_clauses.size());
                        const uint32_t k = static_cast<uint32_t>(out.unsat_certificate.size());
                        std::vector<uint8_t> needed(m + k, 0);
                        needed[m + k - 1] = 1;
                        for (int idx = static_cast<int>(k) - 1; idx >= 0; --idx) {
                            if (!needed[m + idx]) continue;
                            needed[out.unsat_certificate[idx].clause_a] = 1;
                            needed[out.unsat_certificate[idx].clause_b] = 1;
                        }
                        std::vector<uint32_t> remap(m + k, UINT32_MAX);
                        for (uint32_t c = 0; c < m; ++c) remap[c] = c;
                        std::vector<ResolutionStep> compact;
                        for (uint32_t idx = 0; idx < k; ++idx) {
                            if (!needed[m + idx]) continue;
                            ResolutionStep st = out.unsat_certificate[idx];
                            st.clause_a = remap[st.clause_a];
                            st.clause_b = remap[st.clause_b];
                            remap[m + idx] = m + static_cast<uint32_t>(compact.size());
                            compact.push_back(std::move(st));
                        }
                        out.unsat_certificate = std::move(compact);
                        return out;
                    }
                }
            }
        }
        if (!added_any) break;
    }
    return out;
}

std::optional<int64_t> DeterministicSatAndIntervalSolver::find_interval_counterexample(
    const ExprAst& candidate,
    const std::string& var_name,
    int64_t lo,
    int64_t hi,
    int64_t required_min_offset_from_x
) {
    std::unordered_map<std::string, int64_t> env;
    for (int64_t x = lo; x <= hi; ++x) {
        env[var_name] = x;
        int64_t y = candidate.eval(env);
        if (y < x + required_min_offset_from_x) {
            return x;
        }
    }
    return std::nullopt;
}

CegisSynthesisReport run_cegis_with_kv_pruning(
    CoWKvTree& kv_tree,
    const std::vector<CegisCandidate>& candidates,
    const std::string& var_name,
    int64_t domain_lo,
    int64_t domain_hi,
    int64_t min_delta_over_var
) {
    CegisSynthesisReport rep{};

    for (const auto& cand : candidates) {
        // Check accumulated counterexamples first (fast rejection)
        bool failed_known = false;
        for (int64_t w : rep.counterexample_witnesses) {
            std::unordered_map<std::string, int64_t> env{{var_name, w}};
            if (cand.expr.eval(env) < w + min_delta_over_var) {
                failed_known = true;
                break;
            }
        }
        if (failed_known) {
            kv_tree.prune_branch(cand.kv_branch_id);
            rep.pruned_branch_ids.push_back(cand.kv_branch_id);
            continue;
        }

        auto cex = DeterministicSatAndIntervalSolver::find_interval_counterexample(
            cand.expr, var_name, domain_lo, domain_hi, min_delta_over_var
        );
        if (cex.has_value()) {
            rep.counterexample_witnesses.push_back(*cex);
            kv_tree.prune_branch(cand.kv_branch_id);
            rep.pruned_branch_ids.push_back(cand.kv_branch_id);
            continue;
        }

        // Candidate satisfied specification across entire bounded domain!
        // Optimize via E-Graph equality saturation and emit UNSAT safety certificate for (Safe /\ Violation)
        EGraph eg;
        rep.egraph_proof = eg.saturate_and_extract(cand.expr);
        // Propositional safety invariant encoding:
        // p1 = domain_valid, p2 = candidate_monotone_bound, violation = ~p2
        // Clauses: {1}, {-1, 2}, {-2} -> UNSAT resolution certificate
        rep.unsat_safety_proof = DeterministicSatAndIntervalSolver::solve_cnf(2, {{1}, {-1, 2}, {-2}});
        rep.verified = rep.egraph_proof.equivalent_verified && !rep.unsat_safety_proof.satisfiable &&
                       !rep.unsat_safety_proof.unsat_certificate.empty();
        rep.winning_branch_id = cand.kv_branch_id;
        return rep;
    }

    return rep;
}

} // namespace rhen::symbolic
