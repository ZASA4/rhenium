# RHENIUM v1.0 — `rhen-verify` Zero-AI Trusted Computing Base (TCB) Specification

## 1. Fundamental Trust Axiom
An AI model must never act as the sole judge of its own safety, security, or correctness. All high-assurance artifacts emitted by `RHENIUM v1.0` are checked by **`rhen-verify`**, an independent microkernel strictly constrained to **`< 1,500` Lines of Code (LOC) of pure C++20** (`Die 5`).

## 2. Hard Isolation Boundaries of `rhen-verify`
1. **Zero Neural / ML Dependencies:** `rhen-verify` links zero ML runtimes, zero Metal shaders, zero Python interpreters, and zero stochastic samplers.
2. **Zero Network / Dynamic Loading:** No sockets (`socket`, `connect`), no `dlopen`, and no mutable environment configuration.
3. **Deterministic Finite Termination:** Every loop in `rhen-verify` is bounded by explicit structural header counts (`max_merkle_depth <= 32`, `max_proof_steps <= 65536`), guaranteeing linear-time `O(N)` verification without divergence.

## 3. Mandatory Bifurcation of Trust (proof-bifurcation Contract)
`rhen-verify` and the `ZeroAIVerifierView` workspace enforce a strict two-axis verdict (`rhen_proof_verdict_t` in `rhen_c_api.h`). Neither axis ever implies the other:

### Axis A — Cryptographic Integrity (`cryptographic_integrity_valid`)
Proves **who** produced the artifact and **that zero bits were altered** since sealing:
- Canonical SHA-256 digest over payload bytes.
- 16KB-page binary Merkle tree inclusion & root verification (`merkle_root[32]`).
- Ed25519 detached signature check over `(identity="RHENIUM v1.0", artifact_sha256, merkle_root, timestamp)`.

### Axis B — Mathematical & Empirical Correctness (`mathematical_correctness_valid`)
Proves **what formal properties hold** over the artifact independent of authorship:
- `RHEN-IR` SSA type-state and taint-tracking non-interference check (no high-sensitivity taint reaching untrusted sink).
- Resolution / DRAT / SMT proof certificate replay confirming absence of `PromptCompiler` contradictions or `CEGIS` counterexamples.
- Fixed-tree deterministic replay digest check when verifying `.rhen` / WASM execution traces.

## 4. `.rhen-proof` Canonical Bundle Schema
```json
{
  "platform": "RHENIUM v1.0",
  "verifier_tcb_loc_ceiling": 1500,
  "artifact_path": "MODULE_MANIFEST.json",
  "cryptographic_integrity": {
    "sha256": "<64-hex>",
    "merkle_root": "<64-hex>",
    "signature_scheme": "Ed25519-LocalVault",
    "valid": true
  },
  "mathematical_correctness": {
    "type_state_invariants_checked": 14,
    "unsat_core_verified": true,
    "deterministic_replay_match": true,
    "valid": true
  }
}
```
