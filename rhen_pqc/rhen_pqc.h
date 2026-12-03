#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Constant-time non-elidable memory zeroization (C11 memset_s on macOS + compiler barrier)
int rhen_pqc_secure_zero(void* ptr, size_t len);

// Returns audited liboqs backend version string (e.g. "0.16.0")
const char* rhen_pqc_liboqs_version(void);

// FIPS 202 SHA3-256 via liboqs (32-byte digest)
int rhen_pqc_sha3_256(const uint8_t* input, size_t input_len, uint8_t out_digest[32]);

// FIPS 203 ML-KEM (alg_name: "ML-KEM-768" or "ML-KEM-1024")
int rhen_pqc_kem_sizes(
    const char* alg_name,
    size_t* pub_len,
    size_t* sec_len,
    size_t* ct_len,
    size_t* ss_len
);

int rhen_pqc_kem_keypair(
    const char* alg_name,
    uint8_t* out_pub,
    size_t pub_cap,
    uint8_t* out_sec,
    size_t sec_cap
);

int rhen_pqc_kem_encaps(
    const char* alg_name,
    const uint8_t* pub_key,
    size_t pub_len,
    uint8_t* out_ct,
    size_t ct_cap,
    uint8_t* out_ss,
    size_t ss_cap
);

int rhen_pqc_kem_decaps(
    const char* alg_name,
    const uint8_t* ct,
    size_t ct_len,
    const uint8_t* sec_key,
    size_t sec_len,
    uint8_t* out_ss,
    size_t ss_cap
);

// FIPS 204 ML-DSA & FIPS 205 SLH-DSA (alg_name: "ML-DSA-65", "SLH_DSA_PURE_SHA2_128F", "SLH_DSA_PURE_SHA2_128S")
int rhen_pqc_sig_sizes(
    const char* alg_name,
    size_t* pub_len,
    size_t* sec_len,
    size_t* max_sig_len
);

int rhen_pqc_sig_keypair(
    const char* alg_name,
    uint8_t* out_pub,
    size_t pub_cap,
    uint8_t* out_sec,
    size_t sec_cap
);

int rhen_pqc_sig_sign(
    const char* alg_name,
    const uint8_t* msg,
    size_t msg_len,
    const uint8_t* sec_key,
    size_t sec_len,
    uint8_t* out_sig,
    size_t sig_cap,
    size_t* out_sig_len
);

int rhen_pqc_sig_verify(
    const char* alg_name,
    const uint8_t* msg,
    size_t msg_len,
    const uint8_t* sig,
    size_t sig_len,
    const uint8_t* pub_key,
    size_t pub_len
);

// Run live hardware microbenchmark across ML-KEM-768, ML-KEM-1024, ML-DSA-65, and SLH-DSA; writes UTF-8 JSON into out_json
int rhen_pqc_benchmark_json(
    int kem_iters,
    int dsa_iters,
    int slh_iters,
    char* out_json,
    size_t json_cap
);

#ifdef __cplusplus
}
#endif
