# RHENIUM v1.0 — Manual + Automatic Self-Editing, Auto-Heal Sandbox & 5x APFS Replica Vault Specification

## 1. Strict Kernel vs Hot-Editable Boundary
`MODULE_MANIFEST.json` and `SpatialPluginRegistry.swift` partition `RHENIUM v1.0` into two strictly enforced rings:
- **Ring 0 — `IMMUTABLE_CORE`:** `rhen_c_api.h`, `MetalContextSingleton`, `SiliconTelemetryEngine`, `AutoHealDoctor`, and `ReplicaVaultController`. Ring 0 files are write-guarded by the in-app self-editor so neither human accidents nor automated patches can brick recovery infrastructure.
- **Ring 1 — `HOT_EDITABLE`:** All 12 Spatial Workspaces, custom dynamically registered workspaces, all 6 `.metal` optical/compute shaders, `StudioLayoutSchema.json` optical uniforms & dock topology, `MODULE_MANIFEST.json` workspace entries, and all 4 Liquid-Glass widgets.

## 2. Transactional Self-Edit & Auto-Heal Lifecycle (`LiveSelfEditEngine` + `AutoHealDoctor`)
Every manual source/shader/layout mutation OR automated self-repair patch executes inside an atomic 5-phase transaction — **with ZERO destructive recursive file deletion anywhere in the codebase**:

1. **Phase 1 — Pre-Edit Snapshot (`_quarantine/checkpoints/<tx_id>/`):**
   Before touching any target file, `LiveSelfEditEngine` records its exact pre-edit bytes and `CryptoKit` SHA-256 digest inside `_quarantine/checkpoints/<tx_id>/`.
2. **Phase 2 — Candidate Write:**
   Writes the proposed Swift, Metal, or JSON modification atomically (`Data.write(..., options: .atomic)`).
3. **Phase 3 — Isolated Multi-Gate Validation (`AutoHealDoctor`):**
   - **Manifest & C-ABI Gate:** Parses JSON schemas, verifies required keys, checks non-empty workspace registry invariants, and confirms Ring 0 paths remain untouched.
   - **Live Metal 3 Compiler Gate:** If a `.metal` shader was edited, compiles the candidate source directly on the hardware `Apple M3 Pro` `MTLDevice` via `device.makeLibrary(source:options:)` and verifies all required kernel/vertex/fragment entry points exist.
   - **Optional Isolated `swift build` Gate:** Invocable on demand or for Swift module edits to verify full Swift 6 type-safety.
4. **Phase 4A — Commit & Hot-Reload (Validation Passed):**
   Updates the live `MetalContextSingleton` pipeline or `SpatialPluginRegistry` state immediately at runtime and logs a signed pass entry.
5. **Phase 4B — Quarantine & Instant Self-Heal Rollback (Validation Failed):**
   - Moves the broken candidate payload cleanly into `_quarantine/failed_<tx_id>_<filename>` for forensic inspection (never deleted).
   - Automatically repairs structural JSON/manifest drift if deterministic schema defaults apply, OR hot-restores the exact pre-edit bytes from `_quarantine/checkpoints/<tx_id>/` (with fallback to `replica_01_GOLDEN_MASTER`), verifying post-rollback SHA-256 parity without crashing or restarting `RHENIUM Studio.app`.

## 3. Sovereign 5x APFS Copy-on-Write (`CoW`) Local Replica Vault
`ReplicaVaultController.swift` and `tools/manage_5x_replicas.sh` maintain **5 complete standalone copies** of the `RHENIUM/` codebase inside gitignored `RHENIUM/_LOCAL_5X_REPLICAS/` using macOS APFS Copy-on-Write clones (`cp -cR`):
- Because APFS shares unchanged 4KB/16KB extents on NVMe, all 5 replicas consume near-zero additional physical SSD blocks while remaining completely independent directory trees.
- Raw external model weights (`models_weights/`, `*.safetensors`, `*.rhen`) and recursive `_LOCAL_5X_REPLICAS/` / `.build/` / `build/` artifacts are excluded from cloning.

### The Five Vault Slots
1. `replica_01_GOLDEN_MASTER` — Sealed read-only (`chmod -R a-w`) reference baseline with `REPLICA_SHA256.manifest`.
2. `replica_02_ACTIVE_DEV` — Primary sandbox for daily manual & automated code evolution.
3. `replica_03_LAB_EXPERIMENTS` — Isolated sandbox for forensic lab & QLoRA/cartridge experiments.
4. `replica_04_UI_DESIGN_SANDBOX` — Dedicated optical shader, `IOR`/Kawase/RK4, and widget customization clone.
5. `replica_05_EMERGENCY_RESERVE` — Cold clean standby copy for instant offline recovery.
