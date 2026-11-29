# RHENIUM v1.0 — Five Sovereign Forensic Labs Specification

Every forensic finding in `RHENIUM v1.0` must report explicit **Evidence Links**, **Confidence Bounds**, and **Known Observability Limits**. In Block 1, `Repo X-Ray` and filesystem `Data Shadow` scans run 100% live against real disk targets, while neural trace instruments for Blocks 2–5 expose interactive `KERNEL SANDBOX TRACE` envelopes until the native Block 4 C++20 backends attach.

---

## Lab 1 — Agent Autopsy Lab (`autopsy_lab` / `AgentAutopsyView`)
- **Objective:** Root-cause multi-step agent failures deterministically rather than guessing from final logs.
- **Causal Execution DAG:** Renders tool calls, memory reads/writes, `CoW KV-Tree` branches, and policy checks on the 120Hz Metal Verlet graph (`ComputeGraph120Hz.metal`).
- **First Point of Divergence (FPOD):** Pinpoints the exact step index $k^*$ where a failed trajectory diverged from a reference or invariant-satisfying trace in state/taint/logit space.
- **Counterfactual Replay:** Switches branches on the `CoW Paged KV-Tree` ("What if Tool `X` returned timeout?", "What if Memory Slot `Y` was masked?") and reports downstream causal delta, confidence score, and non-deterministic external API boundaries.

## Lab 2 — Model Differential Lab (`diff_lab` / `ModelDiffLabView`)
- **Objective:** Quantify behavioral and internal representation drift across quantization (`FP16` vs `.rhen` `P0..P3`), fine-tuning (`Base` vs `QLoRA` `.rhen-cart`), or prompt revisions (`MemDrift` bridge).
- **120Hz Activation Drift Spectrogram:** Dual-distribution oscilloscope (`TelemetryScope120Hz.metal`) plotting Jensen-Shannon divergence, cosine residual shift, and top-k logit rank inversions across transformer layers.
- **Metamorphic & Property-Based Suites:** Evaluates semantic invariance under variable renaming, instruction reordering, and EN/AR translation.
- **Minimal Counterexample Shrinker:** Delta-debugs failing inputs down to the shortest token sequence reproducing a behavioral regression.

## Lab 3 — Prompt Compiler (`prompt_compiler` / `PromptCompilerView`)
- **Objective:** Transform natural-language system/domain prompts into typed `RHEN-IR` specifications, Pushdown Automata (`PDA`), and SMT/CDCL constraints *before* deployment.
- **Five Static Defect Detectors:**
  1. **Direct Contradiction (`ALLOW` + `FORBID`):** Overlapping predicates assigning conflicting deontic modalities.
  2. **Unprovable / Unobservable Rule:** Policies conditioned on hidden user mental state or uninstrumented external side channels.
  3. **Lexical / Scope Ambiguity:** Unbounded quantifiers or unanchored pronouns ("soon", "sensitive", "appropriate") lacking typed thresholds.
  4. **System-vs-Tool Contract Clash:** System policy prohibiting an action that an attached tool schema explicitly requires or auto-triggers.
  5. **Multi-Step Transitive Bypass:** Sequenced allowed steps $s_1 \to s_2 \to s_3$ whose composition violates a forbidden post-condition.
- **Outputs:** Compiled `RHEN-IR` rule table, synthesized adversarial test cases, and runtime policy monitor hooks.

## Lab 4 — Data Shadow Lab (`data_shadow` / `DataShadowView`)
- **Objective:** Track sensitive token residency, taint reachability (`TaintWire`), and cryptographic erasure (`ZeroShadow`) across primary files and auxiliary AI stores.
- **Monitored Store Classes:** (1) Workspace Source/Config Files (live disk scan), (2) Agent Episodic Memory, (3) Prompt/KV Cache, (4) Local Vector Index, (5) Debug/Crash Logs, (6) Temporary Staging Files, (7) Dense Embeddings, and (8) Derived Summaries.
- **Cache / Memory Re-emergence Probe:** Tests whether deleted identifiers resurface via prefix completion, embedding nearest-neighbor inversion, or summary leakage.
- **Strict 3-State Deletion Classification (`rhen_deletion_verdict_t`):**
  - `VERIFIED_DELETED`: Cryptographic pre-hash recorded, pages zeroed (`memset_s` / unlinked), post-scan confirms zero bit/taint reachability.
  - `NOT_FOUND`: No matching digest, pattern, or taint edge observed in scanned scope.
  - `UNVERIFIABLE`: Opaque binary blob, external unmanaged cache, or compressed non-indexed store prevents mathematical certainty.

## Lab 5 — Repo X-Ray (`repo_xray` / `RepoXRayView`)
- **Objective:** 100% live structural, blast-radius, and verification hygiene x-ray of `RHENIUM/` or any local folder selected via macOS `NSOpenPanel`.
- **Live Capabilities (`LiveWorkspaceXRayScanner.swift`):**
  - Asynchronous filesystem walk computing real file counts, Lines of Code (LOC), language breakdown, and `CryptoKit` SHA-256 digests.
  - Real `import` / `#include` dependency parser building directed edges rendered live in `MetalComputeGraphView` (`120Hz`).
  - **Centrality & Blast-Radius Isolation:** Computes in-degree/out-degree transitive impact radius for any clicked module.
  - **Hygiene Auditors:** Cycle detector, orphan/unreferenced module detector, Doc-vs-Code symbol drift check (`specs/` & `MODULE_MANIFEST.json` vs disk), and hollow/inadequate test detector (flagging empty tests or zero-assertion test files) with direct `file:line` evidence links.
