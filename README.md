![RHENIUM v1.0](assets/github-banner.png)

# RHENIUM v1.0

<p align="left">
  <img src="assets/badge-pqc-verified.png" alt="RHENIUM v1.0 PQC Verified" width="120" />
</p>

**Local-First AI Studio, Metal 3 & ARM64 NEON Bit-Serial LUT-GEMM v2 Compute Core, 5-Die Vertical Stack (`rhen-verify` + `rhen-snapshot`), `RHEN-IR` Neural-Symbolic VM & `<1,500 LOC` Zero-AI Formal Verifier**

`RHENIUM v1.0` is a 100% standalone, zero-cloud, zero-paid-API Apple Silicon AI workspace and neural-symbolic compute engine engineered in **C++20**, **Metal 3**, **Swift 6 (`AppKit` + `WKWebView` + Menu Bar Companion)**, **FastAPI (`AES-256-GCM`)**, and **React 19 + Radix UI**.

---

## 1. Hardware Baseline & Security Posture

- **Primary Studio Target:** `MacBook Pro · Apple M3 Pro` (`18GB Unified Memory`, `1TB NVMe SSD`, `macOS`)
- **Standalone Edge Targets:** `iPad Pro M5 13-inch (256GB)` (`RHENIUM v1.0 Edge-Pro`) · `iPhone 15 Pro Max (256GB)` (`RHENIUM v1.0 Pocket`)
- **Budget & Connectivity:** `$0` paid APIs · `127.0.0.1` loopback bind · per-launch 256-bit `X-Rhenium-Token` · `AES-256-GCM` encryption at rest (`macOS Keychain`) · RAM-only Incognito sessions · strict CSP (`default-src 'self'`).

---

## 2. Five-Block Execution Status

| Block | Scope | Status |
| :--- | :--- | :--- |
| **Block 1** | Workspace Bootstrap, 8 Specifications, `rhen_c_api.h`, Frameless Bilingual (`EN`/`AR`) `RHENIUM Studio.app` + Menu Bar Quick-Ask (`⌥Space`), Minimalist Web Studio, `/dev` Typed-AST Personalizer, Auto-Chained Video Studio (`4s`–`1:15`), Raycast-Grade `⌘K` Palette, and 5x APFS CoW Replica Vault | **Complete & Verified** |
| **Block 2** | `rhen_core/` — `.rhen` 16KB-aligned Bit-Plane format (`P0..P3`, Top-1% FP16 Outliers, SHA-256 Merkle), Metal 3 `LUT-GEMM v2` (`8`-row tile, shared 4-activation `16-entry LUT`, `uint4` loads, CSR outlier fusion, 100-run bit-exact determinism), Hybrid Adaptive NVMe Reader, and White-Box Residual Probes | **Complete & Verified** |
| **Block 3** | `rhen_core/ir_vm/` (`RHEN-IR` SSA VM + `16KB` Copy-on-Write Paged KV-Tree), `symbolic_engine/` (Compiled `PDA` + Live Symbol Table Logit Masker, `E-Graph` Equality Saturation + CDCL/UNSAT Resolution + `CEGIS` Branch Pruner, Sandboxed `Skill Vault` `Zero-Expert Bypass`), and `<1,500 LOC` Zero-AI `rhen-verify` | **Complete & Verified** |
| **Block 4** | Extended Forensic Diagnostics & `rhen-doctor` C-ABI Autonomous Self-Heal Daemon | **Scheduled** |
| **Block 5** | Sovereign Local Model Forge (`RHENIUM-1` `Core/Reason/Code/Edge/Router` via Apple MLX, `.rhen-cart` ~25MB isolated domain cartridges with mathematical unlearning, and `edge_slicer`) | **Scheduled** |

---

## 3. Unfiltered Apple M3 Pro Benchmarks (Measured Live)

All numbers below are raw, unfiltered hardware measurements generated on this `MacBook Pro (Apple M3 Pro, 18GB Unified Memory)` by `build/block2_rhen_core_bench` ([block2_m3_pro.json](benchmarks/results/block2_m3_pro.json)) and `build/block3_vm_and_verify_bench` ([block3_m3_pro.json](benchmarks/results/block3_m3_pro.json)).

### 3.1 Block 2 — Metal 3 `LUT-GEMM v1` vs `LUT-GEMM v2` vs `FP16 Dense`

`fused_lut_bitplane_gemv_v2` precomputes the 4-activation `16-entry LUT` once per `K`-tile in `[128][17]` bank-conflict-free threadgroup shared memory across `8` tiled output rows, using coalesced `128-bit` `uint4` bit-plane loads, fused CSR Top-1% FP16 outliers, and fixed-order sub-warp binary tree reduction:

| Matrix Shape | `FP16 Dense` (ms) | `LUT v1` 0% (ms) | `LUT v2` 0% (ms) | `LUT v2 + Outliers` (ms) | `LUT v2` 50% Sparse (ms) | `v2 vs v1` Speedup | `v2 vs FP16` Speedup | Refined 4-bit Cosine vs FP32 | RAM (`FP16` -> `.rhen` Base) | 100-Run Bit-Exact |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `4096×1536` | `0.14272` | `1.67250` | **`0.03160`** | `0.03401` | `0.01941` | **`52.93×`** | **`4.52×`** | `0.99731` | `12.00 MB -> 2.59 MB` | `PASS (memcmp==0)` |
| `4096×4096` | `0.32539` | `4.35635` | **`0.07530`** | `0.08833` | `0.05823` | **`57.85×`** | **`4.32×`** | `0.99737` | `32.00 MB -> 6.92 MB` | `PASS (memcmp==0)` |

- **Tradeoff Note:** Base 2-bit + Top-1% FP16 outliers achieves `0.957–0.958` cosine similarity vs FP32 at `4.6×` RAM reduction; streaming `P2/P3` refinement (`0.033–0.056 ms`) restores `0.9973–0.9974` cosine similarity at the cost of an incremental `uint4` pass.
- **White-Box Residual Probes (`hidden_dim=4096`):** `0.719 µs` epistemic uncertainty probe · `0.617 µs` orthogonal steering (`1.459 -> 0.000` prompt-injection subspace norm).

### 3.2 Block 2 — Hybrid Adaptive NVMe Reader (`< 2 MB` `mmap` · `>= 2 MB` Contiguous `MTLIOCommandQueue`)

`MTLIOCommandQueue` carries `~0.38–0.53 ms` submission overhead on small reads where zero-syscall `mmap` wins by `10×–50×`, whereas double-buffered `MTLIOCommandQueue` + `MTLSharedEvent` wins on `>= 2 MB` contiguous Co-Activation Super-Blocks:

| Chunk Size | Pattern | `mmap` (ms / GB/s) | `MTLIOCommandQueue` (ms / GB/s) | Hybrid Adaptive (ms / GB/s) | Selected Route |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `16 KB` | `contiguous_superblock` | `0.01158 ms / 22.63` | `0.52571 ms / 0.50` | **`0.00950 ms / 27.59`** | `mmap_zero_syscall` |
| `256 KB` | `scattered_random` | `0.17592 ms / 23.84` | `0.50050 ms / 8.38` | **`0.16850 ms / 24.89`** | `mmap_zero_syscall` |
| `1024 KB` | `scattered_random` | `0.32496 ms / 25.81` | `0.48442 ms / 17.32` | **`0.33192 ms / 25.27`** | `mmap_zero_syscall` |
| `2048 KB` | `contiguous_superblock` | `0.88638 ms / 18.93` | `1.15567 ms / 14.52` | **`0.66254 ms / 25.32`** | `mtlio_double_buffer` |
| `4096 KB` | `contiguous_superblock` | `2.39162 ms / 14.03` | `2.44896 ms / 13.70` | **`1.55821 ms / 21.53`** | `mtlio_double_buffer` |

### 3.3 Block 3 — `RHEN-IR` SSA VM, `CoW KV-Tree`, Symbolic Engine & `rhen-verify` TCB

| Subsystem | Measured on Apple M3 Pro | Baseline / Contract | Verdict |
| :--- | ---: | :--- | :--- |
| **`RHEN-IR` 8-Op Dispatch + `PDA` Step** | **`8.4290 µs`** | `618.2900 µs` subprocess JSON (`73.35×` faster) | `PASS` |
| **Compiled `PDA` Logit Mask (`4,096` Vocab)** | **`26.2572 µs`** | Nested `{}[]()` + Live Symbol Table + Policy | `PASS` |
| **`CoW Paged KV-Tree` (`8` Parallel Branches)** | **`5.00 MB` physical RAM** | `33.00 MB` naive copy (**`84.85%` RAM saved**, `1.40 µs` O(1) fork) | `0 LEAKS` |
| **`E-Graph` Equality Saturation** | **`67.1670 µs`** | Union-Find + Congruence Closure + Proof Trace | `PASS` |
| **`Skill Vault` Zero-Expert Bypass** | **`0.0394 µs` (`39.4 ns`)** | `0` SSD bytes read · `0` neural tokens | `PASS` |
| **`rhen-verify` Zero-AI Microkernel** | **`711 LOC` · `0.6000 ms`** | Strictly `< 1,500 LOC` pure C++20 (`libc++`/`libSystem` only) | `VERIFIED` |

---

## 4. Studio Capabilities

- **Minimalist Bilingual Workspace (`EN` / `عربي`):** Centered new-chat canvas, dominant-script BiDi isolation, quiet `Thinking` pill with interactive **Pause & Steer** SVG Thought Map, local Projects with hybrid BM25 `[n]` citations, and `/dev` conversational personalizer (`Core Sealed · Personal Layer Only`).
- **Auto-Chained Video Studio (`4s` up to `59s` & `1:15`):** Splits long clips into `4s–8s` memory-safe segments (`59s -> 8 chained segments`, `75s -> 10 chained segments`), carries trailing frames + locked seeds across segments via `ffmpeg` concat/crossfade, includes collapsible **Scene Beats** (`>= 15s`), Video Model Picker (`LTX-Video 2B` / `Wan2.1-T2V-1.3B`), and 1-click **Smart Export Presets** (`Shorts / Reels 9:16 1080×1920`, `YouTube 16:9 1080p`, `Square 1:1 1080×1080`).
- **Raycast-Grade `⌘K` Command Palette:** Instant keyboard filtering & execution across encrypted chats, `/dev` profiles, `/slash` custom commands, all views & Settings tabs, and 1-click local Ollama engine start/refresh.

---

## 5. Build, Verify & Launch

```zsh
# 1. Build C++20 / Metal 3 cores, Symbolic Engine, and Zero-AI rhen-verify + run CTest
cmake -B build -S . && cmake --build build -j && ctest --test-dir build --output-on-failure

# 2. Run FastAPI security, encryption, /dev firewall, and chained-video test suite (91 tests)
backend/.venv/bin/pytest

# 3. Build Web Studio & frameless macOS RHENIUM Studio.app bundle
(cd web_studio && npx tsc --noEmit && npm run build)
./native_shell/build_native_shell.sh

# 4. Launch RHENIUM v1.0 (--check runs headless auth/401/200/404 smoke verification)
./tools/launch_rhenium.sh --check
./tools/launch_rhenium.sh

# 5. Refresh & verify all 5 APFS Copy-on-Write local replicas
./tools/manage_5x_replicas.sh create
./tools/manage_5x_replicas.sh verify
# 6. Gates F4 & F5 — 3D Vertical Stack Verification & Zero-Trust LAN Cockpit
./scripts/verify_all.sh
backend/.venv/bin/python -m rhenium_stack.verify
backend/.venv/bin/python -m rhenium_stack.snapshot self-test
backend/.venv/bin/python -m rhenium_stack.cockpit_server --host 0.0.0.0 --port 8420
```

See [BENCHMARKS.md](docs/BENCHMARKS.md) and [SECURITY_CARD.md](docs/SECURITY_CARD.md) for unfiltered Apple M3 Pro measurements and CWE-22 / NIST PQC guarantees.

---

## License

Copyright 2026 ZAID SALAH ABDULWAHHAB ALHASHIMI. Licensed under the [Apache License, Version 2.0](LICENSE).
