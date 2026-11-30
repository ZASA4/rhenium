# RHENIUM v1.0 — `RHEN-IR` Typed SSA Super-Compiler, `CoW KV-Tree` & Symbolic Engine Specification

## 1. Architectural Purpose
`rhen-cc` compiles natural-language policies, typed tool contracts, and multi-agent reasoning graphs into **`RHEN-IR`**, a deterministic Static Single Assignment (SSA) intermediate representation where neural token generation is interleaved with formal symbolic guards.

## 2. `RHEN-IR` Core Instruction Classes
Every `RHEN-IR` module is a typed DAG of basic blocks carrying explicit effect and taint annotations:
- `%ctx = rhen.kv.fork(%parent_ctx) -> !rhen.kv_branch`: Creates a zero-copy branch in the **16KB Copy-on-Write Paged KV-Tree** (`Die 2`) for parallel multi-agent debate or counterfactual replay.
- `%mask = rhen.pda.step(%automaton, %type_state) -> !rhen.logit_mask`: Advances the **Compiled Pushdown Automaton (PDA) + Type-State Machine** and emits a bitmask zeroing all syntactically, schema-wise, or type-state-illegal vocabulary tokens *prior* to sampling.
- `%tok = rhen.infer.step(%ctx, %mask, %probe_cfg) -> (!rhen.token, !rhen.probe)`: Executes a single deterministic LUT-GEMM decode step while capturing `rhen_whitebox_probe_sample_t`.
- `%taint = rhen.taint.join(%src_a, %src_b) -> !rhen.taint_label`: Propagates taint-tracking confidentiality and integrity lattice labels across context slices (`slice_graph`).
- `%eq = rhen.egraph.saturate(%candidate_ast, %spec_smt) -> !rhen.cegis_result`: Invokes equality saturation (`E-Graph`) and CDCL/SMT Counterexample-Guided Inductive Synthesis (`CEGIS`). If a counterexample witness `w` is found, the violating `CoW KV-Tree` branch is deterministically pruned and `w` is injected as a hard negative constraint.
- `%out = rhen.wasm.skill_call(%skill_hash, %typed_args) -> !rhen.verified_val`: Executes a crystallized deterministic WASM routine from `skill_vault` via **`Zero-Expert Bypass`**, skipping neural forward passes for solved algorithmic tasks.

## 3. Copy-on-Write (`CoW`) Paged KV-Tree
- KV states are partitioned into **16KB physical pages** indexed by radix prefix hashes.
- Parallel adversarial debate roles (`Architect`, `Implementer`, `Red-Team Attacker`, `Blue-Team Defender`, `Formal Verifier`, `Meta-Judge`) share identical prompt/context prefix pages with reference counting (`refcount >= 1`).
- Physical page allocation occurs exclusively on divergent token writes, fitting 6–8 concurrent reasoning branches comfortably inside the `18GB` Unified Memory budget on `Apple M3 Pro`.

## 4. `skill_vault` & `Zero-Expert Bypass`
Recurring verified subtasks (parsers, cryptographic canonicalizers, unit/dimensional checks, schema validators) are compiled into sandboxed deterministic WASM modules pinned by SHA-256 digest. When `rhen-cc` matches an intent signature to a verified `skill_vault` contract, `Die 4` routes execution directly through WASM (`0` neural MoE experts activated), cutting latency and eliminating hallucination surface.
