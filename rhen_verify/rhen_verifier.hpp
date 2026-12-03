#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "rhen/rhen_c_api.h"

namespace rhen::verify {

struct ProofVerificationReport {
    bool parse_ok = false;

    // Axis 1: Cryptographic Integrity ( strictly separated from Mathematical Correctness )
    bool merkle_root_valid = false;
    bool ir_trace_chain_valid = false;
    bool probe_digest_valid = false;
    bool policy_digest_valid = false;
    bool pqc_envelope_binding_valid = true;
    bool cryptographic_integrity_valid = false;

    // Axis 2: Mathematical & Empirical Correctness
    bool egraph_proof_valid = false;
    bool unsat_certificate_valid = false;
    bool pda_ast_valid = false;
    bool gpu_determinism_valid = false;
    bool taint_noninterference_valid = false;
    bool fuzz_certificate_valid = false;
    bool mathematical_correctness_valid = false;

    uint32_t egraph_steps_checked = 0;
    uint32_t unsat_steps_checked = 0;
    uint32_t ir_trace_steps_checked = 0;
    double verification_time_ms = 0.0;

    std::string computed_merkle_root_hex;
    std::string computed_trace_root_hex;
    std::string failure_reason;

    rhen_proof_verdict_t to_c_verdict(uint32_t tcb_loc = 0) const;
    std::string to_json(uint32_t tcb_loc = 0) const;
};

// Pure C++20 FIPS 180-4 SHA-256 & FIPS 202 SHA3-256 (zero external crypto/OS dependencies)
std::array<uint8_t, 32> sha256_pure(const uint8_t* data, size_t len);
std::string sha256_pure_hex(const uint8_t* data, size_t len);
std::array<uint8_t, 32> sha3_256_pure(const uint8_t* data, size_t len);
std::string sha3_256_pure_hex(const uint8_t* data, size_t len);

// Independently verify a `.rhen-proof` JSON bundle on disk
ProofVerificationReport verify_proof_file(const std::string& proof_path);
ProofVerificationReport verify_proof_json(const std::string& json_text);

} // namespace rhen::verify
