#define __STDC_WANT_LIB_EXT1__ 1
#include "rhen_pqc.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <oqs/oqs.h>

namespace {

struct KemDeleter {
    void operator()(OQS_KEM* k) const noexcept {
        if (k) OQS_KEM_free(k);
    }
};

struct SigDeleter {
    void operator()(OQS_SIG* s) const noexcept {
        if (s) OQS_SIG_free(s);
    }
};

using ScopedKem = std::unique_ptr<OQS_KEM, KemDeleter>;
using ScopedSig = std::unique_ptr<OQS_SIG, SigDeleter>;

const char* resolve_slh_alg(const char* alg_name) {
    if (!alg_name) return nullptr;
    if (std::strcmp(alg_name, "SLH-DSA-SHA2-128f") == 0 ||
        std::strcmp(alg_name, "SLH-DSA-128f") == 0) {
        if (OQS_SIG_alg_is_enabled("SLH_DSA_PURE_SHA2_128F")) {
            return "SLH_DSA_PURE_SHA2_128F";
        }
        if (OQS_SIG_alg_is_enabled("SPHINCS+-SHA2-128f-simple")) {
            return "SPHINCS+-SHA2-128f-simple";
        }
    }
    if (std::strcmp(alg_name, "SLH-DSA-SHA2-128s") == 0 ||
        std::strcmp(alg_name, "SLH-DSA-128s") == 0) {
        if (OQS_SIG_alg_is_enabled("SLH_DSA_PURE_SHA2_128S")) {
            return "SLH_DSA_PURE_SHA2_128S";
        }
    }
    return alg_name;
}

struct KemBenchMetrics {
    std::string name;
    size_t pub_bytes = 0;
    size_t sec_bytes = 0;
    size_t ct_bytes = 0;
    size_t ss_bytes = 0;
    double keygen_us = 0.0;
    double encaps_us = 0.0;
    double decaps_us = 0.0;
    bool ok = false;
};

struct SigBenchMetrics {
    std::string name;
    size_t pub_bytes = 0;
    size_t sec_bytes = 0;
    size_t sig_bytes = 0;
    double keygen_us = 0.0;
    double sign_us = 0.0;
    double verify_us = 0.0;
    bool ok = false;
};

KemBenchMetrics bench_kem(const char* alg, int iters) {
    KemBenchMetrics m;
    m.name = alg;
    ScopedKem kem(OQS_KEM_new(alg));
    if (!kem || iters < 1) return m;

    m.pub_bytes = kem->length_public_key;
    m.sec_bytes = kem->length_secret_key;
    m.ct_bytes = kem->length_ciphertext;
    m.ss_bytes = kem->length_shared_secret;

    std::vector<uint8_t> pk(m.pub_bytes), sk(m.sec_bytes), ct(m.ct_bytes), ss1(m.ss_bytes), ss2(m.ss_bytes);
    // Warmup
    if (OQS_KEM_keypair(kem.get(), pk.data(), sk.data()) != OQS_SUCCESS) return m;
    if (OQS_KEM_encaps(kem.get(), ct.data(), ss1.data(), pk.data()) != OQS_SUCCESS) return m;
    if (OQS_KEM_decaps(kem.get(), ss2.data(), ct.data(), sk.data()) != OQS_SUCCESS) return m;
    if (std::memcmp(ss1.data(), ss2.data(), m.ss_bytes) != 0) return m;

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        if (OQS_KEM_keypair(kem.get(), pk.data(), sk.data()) != OQS_SUCCESS) return m;
    }
    auto t1 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        if (OQS_KEM_encaps(kem.get(), ct.data(), ss1.data(), pk.data()) != OQS_SUCCESS) return m;
    }
    auto t2 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        if (OQS_KEM_decaps(kem.get(), ss2.data(), ct.data(), sk.data()) != OQS_SUCCESS) return m;
    }
    auto t3 = Clock::now();

    m.keygen_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    m.encaps_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
    m.decaps_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
    m.ok = (std::memcmp(ss1.data(), ss2.data(), m.ss_bytes) == 0);

    rhen_pqc_secure_zero(sk.data(), sk.size());
    rhen_pqc_secure_zero(ss1.data(), ss1.size());
    rhen_pqc_secure_zero(ss2.data(), ss2.size());
    return m;
}

SigBenchMetrics bench_sig(const char* raw_alg, int iters) {
    SigBenchMetrics m;
    const char* alg = resolve_slh_alg(raw_alg);
    m.name = alg ? alg : "";
    ScopedSig sig(OQS_SIG_new(alg));
    if (!sig || iters < 1) return m;

    m.pub_bytes = sig->length_public_key;
    m.sec_bytes = sig->length_secret_key;

    std::vector<uint8_t> pk(m.pub_bytes), sk(m.sec_bytes), sig_buf(sig->length_signature);
    const char* sample = "RHENIUM v1.0 NIST Post-Quantum Supply-Chain Integrity Benchmark";
    const auto* msg = reinterpret_cast<const uint8_t*>(sample);
    const size_t msg_len = std::strlen(sample);
    size_t sig_len = 0;

    if (OQS_SIG_keypair(sig.get(), pk.data(), sk.data()) != OQS_SUCCESS) return m;
    if (OQS_SIG_sign(sig.get(), sig_buf.data(), &sig_len, msg, msg_len, sk.data()) != OQS_SUCCESS) return m;
    if (OQS_SIG_verify(sig.get(), msg, msg_len, sig_buf.data(), sig_len, pk.data()) != OQS_SUCCESS) return m;

    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        if (OQS_SIG_keypair(sig.get(), pk.data(), sk.data()) != OQS_SUCCESS) return m;
    }
    auto t1 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        if (OQS_SIG_sign(sig.get(), sig_buf.data(), &sig_len, msg, msg_len, sk.data()) != OQS_SUCCESS) return m;
    }
    auto t2 = Clock::now();
    for (int i = 0; i < iters; ++i) {
        if (OQS_SIG_verify(sig.get(), msg, msg_len, sig_buf.data(), sig_len, pk.data()) != OQS_SUCCESS) return m;
    }
    auto t3 = Clock::now();

    m.sig_bytes = sig_len;
    m.keygen_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    m.sign_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / iters;
    m.verify_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
    m.ok = true;

    rhen_pqc_secure_zero(sk.data(), sk.size());
    return m;
}

} // namespace

extern "C" {

int rhen_pqc_secure_zero(void* ptr, size_t len) {
    if (!ptr || len == 0) return 0;
#if defined(__APPLE__)
    errno_t rc = memset_s(ptr, len, 0, len);
    OQS_MEM_cleanse(ptr, len);
    return (rc == 0) ? 0 : -1;
#else
    OQS_MEM_cleanse(ptr, len);
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) p[i] = 0;
    return 0;
#endif
}

const char* rhen_pqc_liboqs_version(void) {
    return OQS_version();
}

int rhen_pqc_sha3_256(const uint8_t* input, size_t input_len, uint8_t out_digest[32]) {
    if (!out_digest || (!input && input_len > 0)) return -1;
    static constexpr uint64_t rc[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
    };
    static constexpr int rot[24] = {1,3,6,10,15,21,28,36,45,55,2,14,27,41,56,8,25,43,62,18,39,61,20,44};
    static constexpr int pil[24] = {10,7,11,17,18,3,5,16,8,21,24,4,15,23,19,13,12,2,20,14,22,9,6,1};
    auto rol64 = [](uint64_t x, int s) { return (x << s) | (x >> (64 - s)); };
    auto keccak_f = [&](uint64_t st[25]) {
        uint64_t bc[5];
        for (int r = 0; r < 24; ++r) {
            for (int i = 0; i < 5; ++i) bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
            for (int i = 0; i < 5; ++i) {
                uint64_t t = bc[(i + 4) % 5] ^ rol64(bc[(i + 1) % 5], 1);
                for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
            }
            uint64_t t = st[1];
            for (int i = 0; i < 24; ++i) {
                int j = pil[i];
                bc[0] = st[j];
                st[j] = rol64(t, rot[i]);
                t = bc[0];
            }
            for (int j = 0; j < 25; j += 5) {
                for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
                for (int i = 0; i < 5; ++i) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
            st[0] ^= rc[r];
        }
    };
    uint64_t st[25]{};
    uint8_t blk[136]{};
    size_t off = 0;
    while (input_len - off >= 136) {
        for (int i = 0; i < 17; ++i) {
            uint64_t lane = 0;
            for (int b = 0; b < 8; ++b) lane |= uint64_t(input[off + i * 8 + b]) << (b * 8);
            st[i] ^= lane;
        }
        keccak_f(st);
        off += 136;
    }
    const size_t rem = input_len - off;
    if (rem > 0 && input) std::memcpy(blk, input + off, rem);
    blk[rem] ^= 0x06u;
    blk[135] ^= 0x80u;
    for (int i = 0; i < 17; ++i) {
        uint64_t lane = 0;
        for (int b = 0; b < 8; ++b) lane |= uint64_t(blk[i * 8 + b]) << (b * 8);
        st[i] ^= lane;
    }
    keccak_f(st);
    for (int i = 0; i < 4; ++i) {
        for (int b = 0; b < 8; ++b) out_digest[i * 8 + b] = static_cast<uint8_t>((st[i] >> (b * 8)) & 0xFFu);
    }
    rhen_pqc_secure_zero(st, sizeof(st));
    rhen_pqc_secure_zero(blk, sizeof(blk));
    return 0;
}

int rhen_pqc_kem_sizes(
    const char* alg_name,
    size_t* pub_len,
    size_t* sec_len,
    size_t* ct_len,
    size_t* ss_len
) {
    if (!alg_name) return -1;
    ScopedKem kem(OQS_KEM_new(alg_name));
    if (!kem) return -2;
    if (pub_len) *pub_len = kem->length_public_key;
    if (sec_len) *sec_len = kem->length_secret_key;
    if (ct_len) *ct_len = kem->length_ciphertext;
    if (ss_len) *ss_len = kem->length_shared_secret;
    return 0;
}

int rhen_pqc_kem_keypair(
    const char* alg_name,
    uint8_t* out_pub,
    size_t pub_cap,
    uint8_t* out_sec,
    size_t sec_cap
) {
    if (!alg_name || !out_pub || !out_sec) return -1;
    ScopedKem kem(OQS_KEM_new(alg_name));
    if (!kem) return -2;
    if (pub_cap < kem->length_public_key || sec_cap < kem->length_secret_key) return -3;
    return (OQS_KEM_keypair(kem.get(), out_pub, out_sec) == OQS_SUCCESS) ? 0 : -4;
}

int rhen_pqc_kem_encaps(
    const char* alg_name,
    const uint8_t* pub_key,
    size_t pub_len,
    uint8_t* out_ct,
    size_t ct_cap,
    uint8_t* out_ss,
    size_t ss_cap
) {
    if (!alg_name || !pub_key || !out_ct || !out_ss) return -1;
    ScopedKem kem(OQS_KEM_new(alg_name));
    if (!kem) return -2;
    if (pub_len != kem->length_public_key || ct_cap < kem->length_ciphertext || ss_cap < kem->length_shared_secret) {
        return -3;
    }
    return (OQS_KEM_encaps(kem.get(), out_ct, out_ss, pub_key) == OQS_SUCCESS) ? 0 : -4;
}

int rhen_pqc_kem_decaps(
    const char* alg_name,
    const uint8_t* ct,
    size_t ct_len,
    const uint8_t* sec_key,
    size_t sec_len,
    uint8_t* out_ss,
    size_t ss_cap
) {
    if (!alg_name || !ct || !sec_key || !out_ss) return -1;
    ScopedKem kem(OQS_KEM_new(alg_name));
    if (!kem) return -2;
    if (ct_len != kem->length_ciphertext || sec_len != kem->length_secret_key || ss_cap < kem->length_shared_secret) {
        return -3;
    }
    return (OQS_KEM_decaps(kem.get(), out_ss, ct, sec_key) == OQS_SUCCESS) ? 0 : -4;
}

int rhen_pqc_sig_sizes(
    const char* alg_name,
    size_t* pub_len,
    size_t* sec_len,
    size_t* max_sig_len
) {
    const char* resolved = resolve_slh_alg(alg_name);
    if (!resolved) return -1;
    ScopedSig sig(OQS_SIG_new(resolved));
    if (!sig) return -2;
    if (pub_len) *pub_len = sig->length_public_key;
    if (sec_len) *sec_len = sig->length_secret_key;
    if (max_sig_len) *max_sig_len = sig->length_signature;
    return 0;
}

int rhen_pqc_sig_keypair(
    const char* alg_name,
    uint8_t* out_pub,
    size_t pub_cap,
    uint8_t* out_sec,
    size_t sec_cap
) {
    const char* resolved = resolve_slh_alg(alg_name);
    if (!resolved || !out_pub || !out_sec) return -1;
    ScopedSig sig(OQS_SIG_new(resolved));
    if (!sig) return -2;
    if (pub_cap < sig->length_public_key || sec_cap < sig->length_secret_key) return -3;
    return (OQS_SIG_keypair(sig.get(), out_pub, out_sec) == OQS_SUCCESS) ? 0 : -4;
}

int rhen_pqc_sig_sign(
    const char* alg_name,
    const uint8_t* msg,
    size_t msg_len,
    const uint8_t* sec_key,
    size_t sec_len,
    uint8_t* out_sig,
    size_t sig_cap,
    size_t* out_sig_len
) {
    const char* resolved = resolve_slh_alg(alg_name);
    if (!resolved || (!msg && msg_len > 0) || !sec_key || !out_sig || !out_sig_len) return -1;
    ScopedSig sig(OQS_SIG_new(resolved));
    if (!sig) return -2;
    if (sec_len != sig->length_secret_key || sig_cap < sig->length_signature) return -3;
    static const uint8_t empty_byte = 0;
    return (OQS_SIG_sign(sig.get(), out_sig, out_sig_len, msg ? msg : &empty_byte, msg_len, sec_key) == OQS_SUCCESS) ? 0 : -4;
}

int rhen_pqc_sig_verify(
    const char* alg_name,
    const uint8_t* msg,
    size_t msg_len,
    const uint8_t* sig_bytes,
    size_t sig_len,
    const uint8_t* pub_key,
    size_t pub_len
) {
    const char* resolved = resolve_slh_alg(alg_name);
    if (!resolved || (!msg && msg_len > 0) || !sig_bytes || !pub_key) return -1;
    ScopedSig sig(OQS_SIG_new(resolved));
    if (!sig) return -2;
    if (pub_len != sig->length_public_key || sig_len == 0 || sig_len > sig->length_signature) return -3;
    static const uint8_t empty_byte = 0;
    return (OQS_SIG_verify(sig.get(), msg ? msg : &empty_byte, msg_len, sig_bytes, sig_len, pub_key) == OQS_SUCCESS) ? 0 : -4;
}

int rhen_pqc_benchmark_json(
    int kem_iters,
    int dsa_iters,
    int slh_iters,
    char* out_json,
    size_t json_cap
) {
    if (!out_json || json_cap < 256) return -1;
    auto k768 = bench_kem(OQS_KEM_alg_ml_kem_768, kem_iters > 0 ? kem_iters : 100);
    auto k1024 = bench_kem(OQS_KEM_alg_ml_kem_1024, kem_iters > 0 ? kem_iters : 100);
    auto d65 = bench_sig(OQS_SIG_alg_ml_dsa_65, dsa_iters > 0 ? dsa_iters : 100);
    auto slh = bench_sig("SLH-DSA-SHA2-128f", slh_iters > 0 ? slh_iters : 8);

    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(2);
    oss << "{"
        << "\"platform\":\"RHENIUM v1.0\","
        << "\"backend\":\"liboqs\","
        << "\"liboqs_version\":\"" << OQS_version() << "\","
        << "\"zeroization\":\"memset_s + OQS_MEM_cleanse\","
        << "\"all_passed\":" << ((k768.ok && k1024.ok && d65.ok && slh.ok) ? "true" : "false") << ","
        << "\"kem\":{"
        << "\"ML-KEM-768\":{\"standard\":\"FIPS 203\",\"pub_bytes\":" << k768.pub_bytes
        << ",\"sec_bytes\":" << k768.sec_bytes << ",\"ct_bytes\":" << k768.ct_bytes
        << ",\"ss_bytes\":" << k768.ss_bytes << ",\"keygen_us\":" << k768.keygen_us
        << ",\"encaps_us\":" << k768.encaps_us << ",\"decaps_us\":" << k768.decaps_us
        << ",\"ok\":" << (k768.ok ? "true" : "false") << "},"
        << "\"ML-KEM-1024\":{\"standard\":\"FIPS 203\",\"pub_bytes\":" << k1024.pub_bytes
        << ",\"sec_bytes\":" << k1024.sec_bytes << ",\"ct_bytes\":" << k1024.ct_bytes
        << ",\"ss_bytes\":" << k1024.ss_bytes << ",\"keygen_us\":" << k1024.keygen_us
        << ",\"encaps_us\":" << k1024.encaps_us << ",\"decaps_us\":" << k1024.decaps_us
        << ",\"ok\":" << (k1024.ok ? "true" : "false") << "}"
        << "},"
        << "\"signatures\":{"
        << "\"ML-DSA-65\":{\"standard\":\"FIPS 204\",\"pub_bytes\":" << d65.pub_bytes
        << ",\"sec_bytes\":" << d65.sec_bytes << ",\"sig_bytes\":" << d65.sig_bytes
        << ",\"keygen_us\":" << d65.keygen_us << ",\"sign_us\":" << d65.sign_us
        << ",\"verify_us\":" << d65.verify_us << ",\"ok\":" << (d65.ok ? "true" : "false") << "},"
        << "\"SLH-DSA-SHA2-128f\":{\"standard\":\"FIPS 205\",\"mechanism\":\"" << slh.name << "\","
        << "\"pub_bytes\":" << slh.pub_bytes << ",\"sec_bytes\":" << slh.sec_bytes
        << ",\"sig_bytes\":" << slh.sig_bytes << ",\"keygen_us\":" << slh.keygen_us
        << ",\"sign_us\":" << slh.sign_us << ",\"verify_us\":" << slh.verify_us
        << ",\"ok\":" << (slh.ok ? "true" : "false") << "}"
        << "}"
        << "}";

    std::string s = oss.str();
    if (s.size() + 1 > json_cap) return -2;
    std::memcpy(out_json, s.c_str(), s.size() + 1);
    return (k768.ok && k1024.ok && d65.ok && slh.ok) ? 0 : -3;
}

} // extern "C"
