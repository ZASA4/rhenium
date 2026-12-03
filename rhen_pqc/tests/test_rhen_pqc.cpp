#include "rhen_pqc.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[test_rhen_pqc] CHECK FAILED at line %d: %s\n", line, expr);
        std::exit(1);
    }
}
#define REQUIRE(expr) check((expr), #expr, __LINE__)

std::string hex_encode(const uint8_t* data, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out.push_back(kHex[(data[i] >> 4) & 0x0F]);
        out.push_back(kHex[data[i] & 0x0F]);
    }
    return out;
}

void test_sha3_256_kat() {
    uint8_t digest[32] = {};
    const uint8_t msg[3] = {'a', 'b', 'c'};
    REQUIRE(rhen_pqc_sha3_256(msg, 3, digest) == 0);
    std::string hex = hex_encode(digest, 32);
    REQUIRE(hex == "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532");
}

void test_kem_roundtrip(const char* alg, size_t expected_pk, size_t expected_ct) {
    size_t pk_len = 0, sk_len = 0, ct_len = 0, ss_len = 0;
    REQUIRE(rhen_pqc_kem_sizes(alg, &pk_len, &sk_len, &ct_len, &ss_len) == 0);
    REQUIRE(pk_len == expected_pk);
    REQUIRE(ct_len == expected_ct);
    REQUIRE(ss_len == 32);

    std::vector<uint8_t> pk(pk_len), sk(sk_len), ct(ct_len), ss1(ss_len), ss2(ss_len);
    REQUIRE(rhen_pqc_kem_keypair(alg, pk.data(), pk.size(), sk.data(), sk.size()) == 0);
    REQUIRE(rhen_pqc_kem_encaps(alg, pk.data(), pk.size(), ct.data(), ct.size(), ss1.data(), ss1.size()) == 0);
    REQUIRE(rhen_pqc_kem_decaps(alg, ct.data(), ct.size(), sk.data(), sk.size(), ss2.data(), ss2.size()) == 0);
    REQUIRE(std::memcmp(ss1.data(), ss2.data(), 32) == 0);

    // 1-bit tamper in ciphertext produces implicit-rejection distinct secret
    ct[ct.size() / 2] ^= 0x01;
    std::vector<uint8_t> ss_tampered(ss_len);
    REQUIRE(rhen_pqc_kem_decaps(alg, ct.data(), ct.size(), sk.data(), sk.size(), ss_tampered.data(), ss_tampered.size()) == 0);
    REQUIRE(std::memcmp(ss1.data(), ss_tampered.data(), 32) != 0);

    // Zeroize secret key via memset_s and verify all 0x00
    REQUIRE(rhen_pqc_secure_zero(sk.data(), sk.size()) == 0);
    for (uint8_t b : sk) {
        REQUIRE(b == 0);
    }
}

void test_sig_roundtrip_and_tamper(const char* alg) {
    size_t pk_len = 0, sk_len = 0, max_sig_len = 0;
    REQUIRE(rhen_pqc_sig_sizes(alg, &pk_len, &sk_len, &max_sig_len) == 0);
    REQUIRE(pk_len > 0 && sk_len > 0 && max_sig_len > 0);

    std::vector<uint8_t> pk(pk_len), sk(sk_len), sig(max_sig_len);
    REQUIRE(rhen_pqc_sig_keypair(alg, pk.data(), pk.size(), sk.data(), sk.size()) == 0);

    const std::string payload = "RHENIUM v1.0 supply-chain manifest digest: 9f86d081884c7d659a2feaa0c55ad015";
    size_t sig_len = 0;
    REQUIRE(rhen_pqc_sig_sign(
        alg,
        reinterpret_cast<const uint8_t*>(payload.data()),
        payload.size(),
        sk.data(),
        sk.size(),
        sig.data(),
        sig.size(),
        &sig_len
    ) == 0);
    REQUIRE(sig_len > 0 && sig_len <= max_sig_len);

    REQUIRE(rhen_pqc_sig_verify(
        alg,
        reinterpret_cast<const uint8_t*>(payload.data()),
        payload.size(),
        sig.data(),
        sig_len,
        pk.data(),
        pk.size()
    ) == 0);

    // 1-bit payload tamper MUST fail
    std::string bad_payload = payload;
    bad_payload[12] ^= 0x01;
    REQUIRE(rhen_pqc_sig_verify(
        alg,
        reinterpret_cast<const uint8_t*>(bad_payload.data()),
        bad_payload.size(),
        sig.data(),
        sig_len,
        pk.data(),
        pk.size()
    ) != 0);

    // 1-bit signature tamper MUST fail
    sig[sig_len / 2] ^= 0x01;
    REQUIRE(rhen_pqc_sig_verify(
        alg,
        reinterpret_cast<const uint8_t*>(payload.data()),
        payload.size(),
        sig.data(),
        sig_len,
        pk.data(),
        pk.size()
    ) != 0);

    REQUIRE(rhen_pqc_secure_zero(sk.data(), sk.size()) == 0);
}

} // namespace

int main() {
    std::printf("[rhen_pqc] Running NIST PQC test suite against liboqs %s...\n", rhen_pqc_liboqs_version());
    test_sha3_256_kat();
    test_kem_roundtrip("ML-KEM-768", 1184, 1088);
    test_kem_roundtrip("ML-KEM-1024", 1568, 1568);
    test_sig_roundtrip_and_tamper("ML-DSA-65");
    test_sig_roundtrip_and_tamper("SLH-DSA-SHA2-128f");

    char bench_json[8192] = {};
    REQUIRE(rhen_pqc_benchmark_json(10, 10, 2, bench_json, sizeof(bench_json)) == 0);
    REQUIRE(std::strstr(bench_json, "\"all_passed\":true") != nullptr);
    std::printf("[rhen_pqc] ALL NIST PQC TESTS PASSED: %s\n", bench_json);
    return 0;
}
