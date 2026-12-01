#ifndef RHEN_C_API_H
#define RHEN_C_API_H

/*
 * RHENIUM v1.0 — Sovereign 3D-Stacked Spatial OS & Neural-Symbolic Engine
 * Authoritative C-ABI Contract Bridging C++20/Metal 3 Compute Cores,
 * Zero-AI Formal Verifier Microkernel (rhen-verify), Forensic Labs,
 * Auto-Heal Daemon, and Swift 6 Spatial Studio / Edge Shells.
 *
 * Permanent Version Lock: RHENIUM v1.0
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RHEN_VERSION_MAJOR 1
#define RHEN_VERSION_MINOR 0
#define RHEN_VERSION_PATCH 0
#define RHEN_IDENTITY_STRING "RHENIUM v1.0"

#define RHEN_PAGE_ALIGNMENT_BYTES 16384U
#define RHEN_MAX_BITPLANES 4U
#define RHEN_SHA256_BYTES 32U
#define RHEN_CHIPLETS_COUNT 7U

/* Status codes shared across Kernel, Symbolic Engine, Labs, and Verifier */
typedef enum rhen_status_t {
    RHEN_STATUS_OK = 0,
    RHEN_STATUS_INVALID_ARGUMENT = 1,
    RHEN_STATUS_ALIGNMENT_VIOLATION = 2,
    RHEN_STATUS_MERKLE_MISMATCH = 3,
    RHEN_STATUS_PDA_MASK_REJECTED = 4,
    RHEN_STATUS_CEGIS_COUNTEREXAMPLE = 5,
    RHEN_STATUS_QUARANTINED_ROLLBACK = 6,
    RHEN_STATUS_OUT_OF_UNIFIED_MEMORY = 7,
    RHEN_STATUS_SANDBOX_PREVIEW_ONLY = 8
} rhen_status_t;

/* 7-Die 3D Vertical Silicon Stack Architecture */
typedef enum rhen_chiplet_id_t {
    RHEN_DIE_0_NVME_BITPLANE_VAULT = 0,
    RHEN_DIE_1_LUT_GEMM_COMPUTE = 1,
    RHEN_DIE_2_COW_PAGED_KV_TREE = 2,
    RHEN_DIE_3_WHITEBOX_PROBES = 3,
    RHEN_DIE_4_SYMBOLIC_PDA_CEGIS = 4,
    RHEN_DIE_5_ZERO_AI_VERIFIER_TCB = 5,
    RHEN_DIE_6_OPTICAL_COMPOSITOR_120HZ = 6
} rhen_chiplet_id_t;

/* Strict Privacy Audit 3-State Deletion & Reachability Classification */
typedef enum rhen_deletion_verdict_t {
    RHEN_DELETION_VERIFIED_DELETED = 0,
    RHEN_DELETION_NOT_FOUND = 1,
    RHEN_DELETION_UNVERIFIABLE = 2
} rhen_deletion_verdict_t;

/* .rhen 16KB-Aligned Co-Activation Super-Block Header (Block 2 Spec Lock) */
typedef struct rhen_bitplane_header_t {
    uint32_t magic;                     /* 0x5248454E ('RHEN') */
    uint16_t version_major;             /* Locked: 1 */
    uint16_t version_minor;             /* Locked: 0 */
    uint32_t page_alignment_bytes;      /* Locked: 16384 (APFS + Metal page) */
    uint32_t superblock_channels;       /* Co-activation grouped channels */
    uint8_t  resident_planes_mask;      /* Bitmask: P0 (MSB), P1 resident in RAM */
    uint8_t  nvme_stream_planes_mask;   /* Bitmask: P2, P3 streamed via MTLIOCommandQueue */
    uint16_t fp16_outlier_top_permille; /* 10 = Top 1.0% FP16 outlier channels */
    uint64_t total_superblocks;
    uint8_t  merkle_root[RHEN_SHA256_BYTES];
} rhen_bitplane_header_t;

/* Whitebox Residual Probe Telemetry Packet */
typedef struct rhen_whitebox_probe_sample_t {
    uint32_t layer_index;
    float    epistemic_uncertainty;     /* [0.0, 1.0] residual entropy probe */
    float    policy_orthogonality;      /* Cosine orthogonality of steering vector */
    float    injection_subspace_score;  /* Prompt-injection projection norm */
    uint8_t  stream_p2_p3_triggered;    /* 1 if uncertainty spiked NVMe P2..P3 fetch */
    uint8_t  reserved[3];
} rhen_whitebox_probe_sample_t;

/* Zero-AI Formal Verifier (.rhen-proof) Dual-Bifurcated Verdict */
typedef struct rhen_proof_verdict_t {
    bool     cryptographic_integrity_valid; /* SHA-256 + Merkle + Ed25519 seal */
    bool     mathematical_correctness_valid;/* Type-state + SMT/CDCL + determinism */
    uint32_t verifier_tcb_loc;              /* Strictly < 1,500 LOC pure C++20 */
    uint8_t  artifact_sha256[RHEN_SHA256_BYTES];
    uint8_t  merkle_root[RHEN_SHA256_BYTES];
} rhen_proof_verdict_t;

/* Isolated Project Cartridge (.rhen-cart ~25MB) Descriptor */
typedef struct rhen_cartridge_descriptor_t {
    char     cartridge_id[64];
    char     domain_sector[48];
    uint64_t footprint_bytes;
    uint8_t  weights_sha256[RHEN_SHA256_BYTES];
    bool     mounted_isolated;
    bool     mathematically_unlearned;
} rhen_cartridge_descriptor_t;

/* Auto-Heal Transactional Checkpoint Record */
typedef struct rhen_checkpoint_record_t {
    char          checkpoint_id[64];
    uint64_t      unix_timestamp_ms;
    rhen_status_t validation_status;
    bool          metal_shader_gate_passed;
    bool          manifest_abi_gate_passed;
    bool          quarantined;
} rhen_checkpoint_record_t;

static inline const char* rhen_version_identity(void) {
    return RHEN_IDENTITY_STRING;
}

static inline bool rhen_is_page_aligned_16k(uint64_t byte_offset) {
    return (byte_offset % RHEN_PAGE_ALIGNMENT_BYTES) == 0ULL;
}

uint32_t rhen_abi_version_code(void);
const char* rhen_abi_identity_banner(void);

#ifdef __cplusplus
}
#endif

#endif /* RHEN_C_API_H */
