# RHENIUM v1.0 — `.rhen` 16KB-Aligned Bit-Plane & Fused LUT-GEMM Specification

## 1. Design Objective on 18GB Unified Memory
Standard 4-bit quantized formats pack heterogeneous nibbles linearly, forcing runtime dequantization into FP16 registers and preventing progressive precision streaming. The `.rhen` container decomposes weights into **Co-Activation Super-Blocks** aligned strictly to **16,384-byte (`16KB`)** Apple Silicon VM / APFS / Metal pages (`RHEN_PAGE_ALIGNMENT_BYTES = 16384`).

## 2. Binary Layout & Alignment Contract
Every `.rhen` file begins with a 16KB-padded header (`rhen_bitplane_header_t` in `rhen_c_api.h`):
- `magic`: `0x5248454E` (`'RHEN'`)
- `version_major = 1`, `version_minor = 0`
- `page_alignment_bytes = 16384`
- `resident_planes_mask`: Bitplanes `P0` (sign / MSB) and `P1` pinned in wired/active Unified Memory for zero-stall baseline token generation.
- `nvme_stream_planes_mask`: Lower-significance refinement planes `P2` and `P3` stored contiguously on NVMe for asynchronous `MTLIOCommandQueue` page-in whenever `Die 3` (`whitebox_probes`) detects elevated epistemic uncertainty (`epistemic_uncertainty > tau_stream`).
- `fp16_outlier_top_permille = 10`: Top `1.0%` high-salience co-activation channels preserved in dense FP16 sideband lanes to prevent activation collapse without inflating bulk storage.
- `merkle_root[32]`: SHA-256 Merkle root over every 16KB page enabling instant page-level integrity verification before DMA transfer into Metal buffers.

## 3. Co-Activation Super-Block Layout
Channels are permuted offline using calibration Hessian/activation norms so co-activating neurons share contiguous 16KB super-blocks:
1. **Plane `P0` (MSB / Sign-Dominant Plane):** 1 bit per weight, packed in `uint32x4` SIMD lanes.
2. **Plane `P1` (Primary Magnitude Plane):** 1 bit per weight, resident alongside `P0` (`2.02 bits/weight` effective resident footprint including scales).
3. **Planes `P2, P3` (Refinement Planes):** Streamed on demand via double-buffered `MTLIOCommandQueue` synchronized by `MTLSharedEvent` fences without stalling the compute command encoder.
4. **Top-1% Outlier Sideband:** Compressed index table + IEEE FP16 values fused directly in the threadgroup epilogue.

## 4. Fused Metal 3 Bit-Serial LUT-GEMM & Bit-Exact Determinism
- **No FP16 Weight Unpacking:** Within each threadgroup (`simdgroup_size = 32`), 4-element activation groups precompute a 16-entry threadgroup Look-Up Table (LUT). Bit-planes `P0..Pk` index directly into threadgroup/register LUTs via bitwise shifts and `simd_shuffle`, accumulating partial sums scaled by power-of-two plane weights.
- **Activation-Sparsity Skipping:** Sub-threshold activation tiles (`||x_tile||_inf < eps_gate`) bypass `P2..P3` accumulation entirely.
- **Bit-Exact GPU Determinism:** Floating-point non-associativity across threadgroups is eliminated by enforcing a **Fixed-Arity Pairwise Reduction Tree** inside threadgroup shared memory (`threadgroup float`) with canonical tile ordering, guaranteeing identical bit-for-bit logits across repeated executions on `Apple M3 Pro`.

## 5. Isolated `.rhen-cart` (~25MB) Cartridges & Provable Mathematical Unlearning
Domain adaptations (`RHENIUM-1` cartridges) are stored as rank-isolated spectral deltas (`.rhen-cart`, target ~25MB) orthogonalized against the frozen base `.rhen` trunk (spectral-isolation subspace constraint):
- Base `.rhen` pages remain strictly read-only (`PROT_READ`).
- Unmounting and deleting a `.rhen-cart` file zeroes its memory-mapped pages (`memset_s`), evicts associated `CoW Paged KV-Tree` branches, and produces a verifiable SHA-256 zero-residency receipt — achieving **100% mathematical unlearning** of cartridge-specific weights with zero retraining of the base trunk.
