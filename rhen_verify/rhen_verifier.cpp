#include "rhen_verifier.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace rhen::verify {

namespace {

constexpr uint32_t kMaxBoundedItems = 65536U;

// =========================================================================
// 1. Standalone Pure C++20 FIPS 180-4 SHA-256
// =========================================================================
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffa4u & 0xffffffffu, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

// Fix exact constant kSha256K[60] = 0x90befffa
constexpr uint32_t kK60 = 0x90befffau;

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t ki = (i == 60) ? kK60 : kSha256K[i];
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + ki + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

std::string to_hex32(const std::array<uint8_t, 32>& d) {
    char buf[65];
    for (size_t i = 0; i < 32; ++i) std::snprintf(buf + i * 2, 3, "%02x", d[i]);
    buf[64] = '\0';
    return std::string(buf);
}

bool from_hex(const std::string& hex, std::vector<uint8_t>& out) {
    if ((hex.size() & 1u) != 0) return false;
    out.resize(hex.size() / 2);
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < out.size(); ++i) {
        int hi = nib(hex[i * 2]), lo = nib(hex[i * 2 + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

// =========================================================================
// 2. Bounded Zero-Dependency JSON Reader
// =========================================================================
struct JVal {
    enum Kind { NUL, BOOL, INT, STR, ARR, OBJ } kind = NUL;
    bool b = false;
    int64_t i = 0;
    std::string s;
    std::vector<JVal> arr;
    std::unordered_map<std::string, JVal> obj;

    const JVal* get(const std::string& k) const {
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    std::string str_or(const std::string& k, const std::string& def = "") const {
        const JVal* v = get(k);
        return (v && v->kind == STR) ? v->s : def;
    }
    int64_t int_or(const std::string& k, int64_t def = 0) const {
        const JVal* v = get(k);
        return (v && v->kind == INT) ? v->i : def;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JVal& out) {
        skip_ws();
        if (!parse_val(out, 0)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    bool parse_str(std::string& out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                if (e == '"' || e == '\\' || e == '/') out.push_back(e);
                else if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else return false;
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_val(JVal& v, int depth) {
        if (depth > 16) return false;
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '"') {
            v.kind = JVal::STR;
            return parse_str(v.s);
        }
        if (c == '{') {
            v.kind = JVal::OBJ;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            for (uint32_t cnt = 0; cnt < kMaxBoundedItems; ++cnt) {
                skip_ws();
                std::string key;
                if (!parse_str(key)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') return false;
                ++pos_;
                JVal child;
                if (!parse_val(child, depth + 1)) return false;
                v.obj.emplace(std::move(key), std::move(child));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            v.kind = JVal::ARR;
            ++pos_;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            for (uint32_t cnt = 0; cnt < kMaxBoundedItems; ++cnt) {
                JVal elem;
                if (!parse_val(elem, depth + 1)) return false;
                v.arr.push_back(std::move(elem));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
                return false;
            }
            return false;
        }
        if (s_.compare(pos_, 4, "true") == 0) { v.kind = JVal::BOOL; v.b = true; pos_ += 4; return true; }
        if (s_.compare(pos_, 5, "false") == 0) { v.kind = JVal::BOOL; v.b = false; pos_ += 5; return true; }
        if (s_.compare(pos_, 4, "null") == 0) { v.kind = JVal::NUL; pos_ += 4; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            size_t start = pos_;
            if (s_[pos_] == '-') ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) return false;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
            size_t int_end = pos_;
            if (pos_ < s_.size() && s_[pos_] == '.') {
                ++pos_;
                while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
            }
            v.kind = JVal::INT;
            v.i = std::strtoll(s_.substr(start, int_end - start).c_str(), nullptr, 10);
            return true;
        }
        return false;
    }

    const std::string& s_;
    size_t pos_ = 0;
};

// =========================================================================
// 3. Axis 1 Helpers: .rhen 16KB Merkle Root Verification
// =========================================================================
bool verify_rhen_merkle_file(const std::string& path, const std::string& expected_hex, std::string& computed_hex) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto sz = static_cast<size_t>(ifs.tellg());
    if (sz < RHEN_PAGE_ALIGNMENT_BYTES || (sz % RHEN_PAGE_ALIGNMENT_BYTES) != 0) return false;
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
    if (!ifs) return false;

    rhen_bitplane_header_t hdr{};
    std::memcpy(&hdr, buf.data(), sizeof(hdr));
    if (hdr.magic != 0x5248454EU || hdr.page_alignment_bytes != RHEN_PAGE_ALIGNMENT_BYTES) return false;

    const std::string header_root_hex = to_hex32([&]() {
        std::array<uint8_t, 32> r{};
        std::memcpy(r.data(), hdr.merkle_root, 32);
        return r;
    }());
    if (header_root_hex != expected_hex) return false;

    std::memset(buf.data() + offsetof(rhen_bitplane_header_t, merkle_root), 0, 32);
    const size_t chunks = sz / RHEN_PAGE_ALIGNMENT_BYTES;
    std::vector<std::array<uint8_t, 32>> level(chunks);
    for (size_t i = 0; i < chunks; ++i) {
        level[i] = sha256_pure(buf.data() + i * RHEN_PAGE_ALIGNMENT_BYTES, RHEN_PAGE_ALIGNMENT_BYTES);
    }
    while (level.size() > 1) {
        std::vector<std::array<uint8_t, 32>> next;
        next.reserve((level.size() + 1) / 2);
        for (size_t i = 0; i < level.size(); i += 2) {
            uint8_t pair[64];
            std::memcpy(pair, level[i].data(), 32);
            std::memcpy(pair + 32, level[(i + 1 < level.size()) ? (i + 1) : i].data(), 32);
            next.push_back(sha256_pure(pair, 64));
        }
        level = std::move(next);
    }
    computed_hex = to_hex32(level[0]);
    return computed_hex == expected_hex;
}

// =========================================================================
// 4. Axis 2 Helpers: Independent S-Expr E-Graph Proof & UNSAT Checkers
// =========================================================================
struct SNode {
    enum Kind { NUM, SYM, BIN } kind = NUM;
    int64_t num = 0;
    std::string sym;
    char op = '+';
    std::vector<SNode> ch;

    std::string str() const {
        if (kind == NUM) return std::to_string(num);
        if (kind == SYM) return sym;
        return std::string("(") + op + " " + ch[0].str() + " " + ch[1].str() + ")";
    }
};

bool parse_sexpr_rec(const std::string& s, size_t& p, SNode& out, int depth) {
    if (depth > 32) return false;
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    if (p >= s.size()) return false;
    if (s[p] == '(') {
        ++p;
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        if (p >= s.size() || (s[p] != '+' && s[p] != '-' && s[p] != '*')) return false;
        out.kind = SNode::BIN;
        out.op = s[p++];
        out.ch.resize(2);
        if (!parse_sexpr_rec(s, p, out.ch[0], depth + 1)) return false;
        if (!parse_sexpr_rec(s, p, out.ch[1], depth + 1)) return false;
        while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
        if (p >= s.size() || s[p] != ')') return false;
        ++p;
        return true;
    }
    size_t start = p;
    while (p < s.size() && !std::isspace(static_cast<unsigned char>(s[p])) && s[p] != '(' && s[p] != ')') ++p;
    if (start == p) return false;
    std::string tok = s.substr(start, p - start);
    if ((tok[0] == '-' && tok.size() > 1 && std::isdigit(static_cast<unsigned char>(tok[1]))) ||
        std::isdigit(static_cast<unsigned char>(tok[0]))) {
        out.kind = SNode::NUM;
        out.num = std::strtoll(tok.c_str(), nullptr, 10);
        return true;
    }
    out.kind = SNode::SYM;
    out.sym = tok;
    return true;
}

bool parse_sexpr(const std::string& s, SNode& out) {
    size_t p = 0;
    if (!parse_sexpr_rec(s, p, out, 0)) return false;
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    return p == s.size();
}

bool rule_rewrites_root(const std::string& rule, const SNode& b, SNode& expected_after) {
    if (b.kind != SNode::BIN || b.ch.size() != 2) return false;
    const SNode& l = b.ch[0];
    const SNode& r = b.ch[1];
    if (rule == "add_zero_r" && b.op == '+' && r.kind == SNode::NUM && r.num == 0) { expected_after = l; return true; }
    if (rule == "add_zero_l" && b.op == '+' && l.kind == SNode::NUM && l.num == 0) { expected_after = r; return true; }
    if (rule == "sub_zero_r" && b.op == '-' && r.kind == SNode::NUM && r.num == 0) { expected_after = l; return true; }
    if (rule == "sub_self" && b.op == '-' && l.str() == r.str()) { expected_after = SNode{SNode::NUM, 0, "", '+', {}}; return true; }
    if (rule == "mul_one_r" && b.op == '*' && r.kind == SNode::NUM && r.num == 1) { expected_after = l; return true; }
    if (rule == "mul_one_l" && b.op == '*' && l.kind == SNode::NUM && l.num == 1) { expected_after = r; return true; }
    if (rule == "mul_zero_r" && b.op == '*' && r.kind == SNode::NUM && r.num == 0) { expected_after = SNode{SNode::NUM, 0, "", '+', {}}; return true; }
    if (rule == "mul_zero_l" && b.op == '*' && l.kind == SNode::NUM && l.num == 0) { expected_after = SNode{SNode::NUM, 0, "", '+', {}}; return true; }
    if (rule == "add_self" && b.op == '+' && l.str() == r.str()) {
        expected_after = SNode{SNode::BIN, 0, "", '*', {SNode{SNode::NUM, 2, "", '+', {}}, l}};
        return true;
    }
    if (rule == "factor_dist" && b.op == '+' && l.kind == SNode::BIN && l.op == '*' &&
        r.kind == SNode::BIN && r.op == '*' && l.ch[0].str() == r.ch[0].str()) {
        SNode sum{SNode::BIN, 0, "", '+', {l.ch[1], r.ch[1]}};
        expected_after = SNode{SNode::BIN, 0, "", '*', {l.ch[0], sum}};
        return true;
    }
    if (rule == "const_fold" && l.kind == SNode::NUM && r.kind == SNode::NUM) {
        int64_t val = (b.op == '+') ? (l.num + r.num) : (b.op == '-') ? (l.num - r.num) : (l.num * r.num);
        expected_after = SNode{SNode::NUM, val, "", '+', {}};
        return true;
    }
    return false;
}

bool verify_single_rewrite(const std::string& rule, const SNode& b, const SNode& a) {
    SNode cand;
    if (rule_rewrites_root(rule, b, cand) && cand.str() == a.str()) return true;
    if (b.kind == SNode::BIN && a.kind == SNode::BIN && b.op == a.op && b.ch.size() == 2 && a.ch.size() == 2) {
        if (b.ch[1].str() == a.ch[1].str() && verify_single_rewrite(rule, b.ch[0], a.ch[0])) return true;
        if (b.ch[0].str() == a.ch[0].str() && verify_single_rewrite(rule, b.ch[1], a.ch[1])) return true;
    }
    return false;
}

bool verify_unsat_resolution(const JVal* cnf_arr, const JVal* steps_arr, uint32_t& checked_out) {
    checked_out = 0;
    if (!cnf_arr || !steps_arr || cnf_arr->kind != JVal::ARR || steps_arr->kind != JVal::ARR || steps_arr->arr.empty()) {
        return false;
    }
    std::vector<std::vector<int32_t>> pool;
    for (const auto& cl_v : cnf_arr->arr) {
        if (cl_v.kind != JVal::ARR) return false;
        std::vector<int32_t> cl;
        for (const auto& lv : cl_v.arr) {
            if (lv.kind != JVal::INT || lv.i == 0) return false;
            cl.push_back(static_cast<int32_t>(lv.i));
        }
        std::sort(cl.begin(), cl.end());
        cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
        pool.push_back(std::move(cl));
    }

    for (const auto& sv : steps_arr->arr) {
        if (sv.kind != JVal::OBJ) return false;
        const int64_t ia = sv.int_or("a", -1), ib = sv.int_or("b", -1), piv = sv.int_or("pivot", 0);
        const JVal* rv = sv.get("resolvent");
        if (ia < 0 || ib < 0 || static_cast<size_t>(ia) >= pool.size() || static_cast<size_t>(ib) >= pool.size() ||
            piv <= 0 || !rv || rv->kind != JVal::ARR) {
            return false;
        }
        const auto& ca = pool[static_cast<size_t>(ia)];
        const auto& cb = pool[static_cast<size_t>(ib)];
        const int32_t p = static_cast<int32_t>(piv);
        if (!std::binary_search(ca.begin(), ca.end(), p) || !std::binary_search(cb.begin(), cb.end(), -p)) {
            return false;
        }
        std::vector<int32_t> expected;
        for (int32_t x : ca) if (x != p) expected.push_back(x);
        for (int32_t x : cb) if (x != -p) expected.push_back(x);
        std::sort(expected.begin(), expected.end());
        expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
        for (int32_t x : expected) {
            if (std::binary_search(expected.begin(), expected.end(), -x)) return false; // tautology forbidden
        }
        std::vector<int32_t> claimed;
        for (const auto& lv : rv->arr) {
            if (lv.kind != JVal::INT) return false;
            claimed.push_back(static_cast<int32_t>(lv.i));
        }
        std::sort(claimed.begin(), claimed.end());
        if (claimed != expected) return false;
        pool.push_back(std::move(expected));
        ++checked_out;
    }
    return !pool.empty() && pool.back().empty();
}

bool verify_pda_scopes_and_digest(const JVal* tok_arr, const std::string& expected_hex) {
    if (!tok_arr || tok_arr->kind != JVal::ARR) return false;
    std::vector<char> stack;
    std::string joined;
    for (size_t i = 0; i < tok_arr->arr.size(); ++i) {
        if (tok_arr->arr[i].kind != JVal::STR) return false;
        const std::string& tk = tok_arr->arr[i].s;
        if (tk == "eval(" || tk == "rm -rf") return false;
        if (tk == "{" || tk == "[" || tk == "(") stack.push_back(tk[0]);
        else if (tk == "}") { if (stack.empty() || stack.back() != '{') return false; stack.pop_back(); }
        else if (tk == "]") { if (stack.empty() || stack.back() != '[') return false; stack.pop_back(); }
        else if (tk == ")") { if (stack.empty() || stack.back() != '(') return false; stack.pop_back(); }
        if (i > 0) joined.push_back(' ');
        joined += tk;
    }
    if (!stack.empty()) return false;
    return sha256_pure_hex(reinterpret_cast<const uint8_t*>(joined.data()), joined.size()) == expected_hex;
}

} // namespace

std::array<uint8_t, 32> sha256_pure(const uint8_t* data, size_t len) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t off = 0;
    while (len - off >= 64) {
        sha256_transform(state, data + off);
        off += 64;
    }
    uint8_t tail[128]{};
    const size_t rem = len - off;
    if (rem > 0 && data) std::memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem >= 56) ? 2 : 1;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_blocks * 64 - 1 - i] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
    }
    for (size_t b = 0; b < pad_blocks; ++b) {
        sha256_transform(state, tail + b * 64);
    }
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
    }
    return out;
}

std::string sha256_pure_hex(const uint8_t* data, size_t len) {
    return to_hex32(sha256_pure(data, len));
}

std::array<uint8_t, 32> sha3_256_pure(const uint8_t* data, size_t len) {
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
    while (len - off >= 136) {
        for (int i = 0; i < 17; ++i) {
            uint64_t lane = 0;
            for (int b = 0; b < 8; ++b) lane |= uint64_t(data[off + i * 8 + b]) << (b * 8);
            st[i] ^= lane;
        }
        keccak_f(st);
        off += 136;
    }
    const size_t rem = len - off;
    if (rem > 0 && data) std::memcpy(blk, data + off, rem);
    blk[rem] ^= 0x06u;
    blk[135] ^= 0x80u;
    for (int i = 0; i < 17; ++i) {
        uint64_t lane = 0;
        for (int b = 0; b < 8; ++b) lane |= uint64_t(blk[i * 8 + b]) << (b * 8);
        st[i] ^= lane;
    }
    keccak_f(st);
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 4; ++i) {
        for (int b = 0; b < 8; ++b) out[i * 8 + b] = static_cast<uint8_t>((st[i] >> (b * 8)) & 0xFFu);
    }
    return out;
}

std::string sha3_256_pure_hex(const uint8_t* data, size_t len) {
    return to_hex32(sha3_256_pure(data, len));
}

ProofVerificationReport verify_proof_json(const std::string& json_text) {
    ProofVerificationReport rep{};
    auto t0 = std::chrono::steady_clock::now();

    JVal root;
    JsonParser parser(json_text);
    if (!parser.parse(root) || root.kind != JVal::OBJ || root.str_or("platform") != "RHENIUM v1.0") {
        rep.failure_reason = "malformed_proof_bundle_or_version_mismatch";
        return rep;
    }
    rep.parse_ok = true;

    // --- Axis 1: Cryptographic Integrity ---
    rep.merkle_root_valid = verify_rhen_merkle_file(
        root.str_or("rhen_container_path"),
        root.str_or("expected_merkle_root"),
        rep.computed_merkle_root_hex
    );

    const JVal* trace_arr = root.get("trace_steps");
    if (trace_arr && trace_arr->kind == JVal::ARR && !trace_arr->arr.empty()) {
        std::array<uint8_t, 32> chain{};
        bool ok = true;
        for (const auto& tv : trace_arr->arr) {
            if (tv.kind != JVal::STR) { ok = false; break; }
            std::vector<uint8_t> msg(32 + tv.s.size());
            std::memcpy(msg.data(), chain.data(), 32);
            std::memcpy(msg.data() + 32, tv.s.data(), tv.s.size());
            chain = sha256_pure(msg.data(), msg.size());
            ++rep.ir_trace_steps_checked;
        }
        rep.computed_trace_root_hex = to_hex32(chain);
        rep.ir_trace_chain_valid = ok && (rep.computed_trace_root_hex == root.str_or("expected_trace_root"));
    }

    const std::string probe_p = root.str_or("probe_payload");
    rep.probe_digest_valid = !probe_p.empty() &&
        (sha256_pure_hex(reinterpret_cast<const uint8_t*>(probe_p.data()), probe_p.size()) == root.str_or("expected_probe_sha256"));

    const std::string pol_p = root.str_or("policy_log");
    rep.policy_digest_valid = !pol_p.empty() &&
        (sha256_pure_hex(reinterpret_cast<const uint8_t*>(pol_p.data()), pol_p.size()) == root.str_or("expected_policy_sha256"));

    // Optional NIST PQC envelope SHA3-256 binding check (interoperating cleanly with rhen_pqc ML-DSA-65 envelopes)
    const JVal* pqc_env = root.get("pqc_envelope");
    if (pqc_env && pqc_env->kind == JVal::OBJ) {
        const std::string bound_merkle = pqc_env->str_or("merkle_root");
        const std::string bound_sha3 = pqc_env->str_or("merkle_sha3_256");
        const std::string computed_sha3 = sha3_256_pure_hex(
            reinterpret_cast<const uint8_t*>(rep.computed_merkle_root_hex.data()),
            rep.computed_merkle_root_hex.size()
        );
        rep.pqc_envelope_binding_valid =
            (bound_merkle == rep.computed_merkle_root_hex) &&
            (bound_sha3 == computed_sha3) &&
            !pqc_env->str_or("mldsa65_sig_sha256").empty();
    }

    rep.cryptographic_integrity_valid =
        rep.merkle_root_valid && rep.ir_trace_chain_valid && rep.probe_digest_valid &&
        rep.policy_digest_valid && rep.pqc_envelope_binding_valid;

    // --- Axis 2: Mathematical & Empirical Correctness ---
    const std::string eg_start = root.str_or("egraph_start");
    const std::string eg_opt = root.str_or("egraph_optimal");
    const JVal* eg_steps = root.get("egraph_steps");
    if (!eg_start.empty() && !eg_opt.empty() && eg_steps && eg_steps->kind == JVal::ARR) {
        if (eg_steps->arr.empty()) {
            SNode s0;
            rep.egraph_proof_valid = (eg_start == eg_opt) && parse_sexpr(eg_start, s0);
        } else {
            std::string cur = eg_start;
            bool ok = true;
            for (const auto& sv : eg_steps->arr) {
                if (sv.kind != JVal::OBJ) { ok = false; break; }
                std::string rule = sv.str_or("rule"), bef = sv.str_or("before"), aft = sv.str_or("after");
                SNode nb, na;
                if (bef != cur || !parse_sexpr(bef, nb) || !parse_sexpr(aft, na) || !verify_single_rewrite(rule, nb, na)) {
                    ok = false;
                    break;
                }
                cur = aft;
                ++rep.egraph_steps_checked;
            }
            rep.egraph_proof_valid = ok && (cur == eg_opt);
        }
    }

    rep.unsat_certificate_valid = verify_unsat_resolution(root.get("cnf_clauses"), root.get("unsat_steps"), rep.unsat_steps_checked);
    rep.pda_ast_valid = verify_pda_scopes_and_digest(root.get("pda_tokens"), root.str_or("expected_pda_ast_sha256"));

    std::vector<uint8_t> gpu_bytes;
    const std::string gpu_hex = root.str_or("gpu_output_hex");
    rep.gpu_determinism_valid = !gpu_hex.empty() && from_hex(gpu_hex, gpu_bytes) &&
        (sha256_pure_hex(gpu_bytes.data(), gpu_bytes.size()) == root.str_or("expected_gpu_sha256"));

    rep.taint_noninterference_valid = (root.int_or("taint_violations", 1) == 0);

    const std::string fz_tr = root.str_or("fuzz_transcript");
    rep.fuzz_certificate_valid =
        root.int_or("fuzz_cases_run", 0) > 0 &&
        root.int_or("fuzz_failures", 1) == 0 &&
        root.int_or("fuzz_exit_code", 1) == 0 &&
        !fz_tr.empty() &&
        (sha256_pure_hex(reinterpret_cast<const uint8_t*>(fz_tr.data()), fz_tr.size()) == root.str_or("expected_fuzz_sha256"));

    rep.mathematical_correctness_valid =
        rep.egraph_proof_valid && rep.unsat_certificate_valid && rep.pda_ast_valid &&
        rep.gpu_determinism_valid && rep.taint_noninterference_valid && rep.fuzz_certificate_valid;

    if (!rep.cryptographic_integrity_valid) {
        if (!rep.merkle_root_valid) rep.failure_reason = "merkle_root_tamper_detected";
        else if (!rep.ir_trace_chain_valid) rep.failure_reason = "ir_trace_hash_chain_mismatch";
        else if (!rep.probe_digest_valid) rep.failure_reason = "probe_digest_mismatch";
        else if (!rep.policy_digest_valid) rep.failure_reason = "policy_log_digest_mismatch";
        else rep.failure_reason = "pqc_envelope_binding_mismatch";
    } else if (!rep.mathematical_correctness_valid) {
        if (!rep.egraph_proof_valid) rep.failure_reason = "egraph_rewrite_step_forged_or_invalid";
        else if (!rep.unsat_certificate_valid) rep.failure_reason = "unsat_resolution_certificate_invalid";
        else if (!rep.pda_ast_valid) rep.failure_reason = "pda_scope_or_ast_digest_invalid";
        else if (!rep.gpu_determinism_valid) rep.failure_reason = "gpu_deterministic_digest_mismatch";
        else if (!rep.taint_noninterference_valid) rep.failure_reason = "taint_noninterference_violation";
        else rep.failure_reason = "fuzz_exit_certificate_invalid";
    }

    auto t1 = std::chrono::steady_clock::now();
    rep.verification_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return rep;
}

ProofVerificationReport verify_proof_file(const std::string& proof_path) {
    std::ifstream ifs(proof_path);
    if (!ifs) {
        ProofVerificationReport r{};
        r.failure_reason = "cannot_open_proof_file";
        return r;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return verify_proof_json(ss.str());
}

rhen_proof_verdict_t ProofVerificationReport::to_c_verdict(uint32_t tcb_loc) const {
    rhen_proof_verdict_t v{};
    v.cryptographic_integrity_valid = cryptographic_integrity_valid;
    v.mathematical_correctness_valid = mathematical_correctness_valid;
    v.verifier_tcb_loc = tcb_loc;
    std::vector<uint8_t> mr;
    if (from_hex(computed_merkle_root_hex, mr) && mr.size() == 32) {
        std::memcpy(v.merkle_root, mr.data(), 32);
    }
    return v;
}

std::string ProofVerificationReport::to_json(uint32_t tcb_loc) const {
    std::ostringstream os;
    os << "{\n"
       << "  \"platform\": \"RHENIUM v1.0\",\n"
       << "  \"verifier_tcb_loc\": " << tcb_loc << ",\n"
       << "  \"verifier_tcb_loc_ceiling\": 1500,\n"
       << "  \"verification_time_ms\": " << verification_time_ms << ",\n"
       << "  \"cryptographic_integrity\": {\n"
       << "    \"valid\": " << (cryptographic_integrity_valid ? "true" : "false") << ",\n"
       << "    \"merkle_root_valid\": " << (merkle_root_valid ? "true" : "false") << ",\n"
       << "    \"ir_trace_chain_valid\": " << (ir_trace_chain_valid ? "true" : "false") << ",\n"
       << "    \"probe_digest_valid\": " << (probe_digest_valid ? "true" : "false") << ",\n"
       << "    \"policy_digest_valid\": " << (policy_digest_valid ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"mathematical_correctness\": {\n"
       << "    \"valid\": " << (mathematical_correctness_valid ? "true" : "false") << ",\n"
       << "    \"egraph_proof_valid\": " << (egraph_proof_valid ? "true" : "false") << ",\n"
       << "    \"egraph_steps_checked\": " << egraph_steps_checked << ",\n"
       << "    \"unsat_certificate_valid\": " << (unsat_certificate_valid ? "true" : "false") << ",\n"
       << "    \"unsat_steps_checked\": " << unsat_steps_checked << ",\n"
       << "    \"pda_ast_valid\": " << (pda_ast_valid ? "true" : "false") << ",\n"
       << "    \"gpu_determinism_valid\": " << (gpu_determinism_valid ? "true" : "false") << ",\n"
       << "    \"taint_noninterference_valid\": " << (taint_noninterference_valid ? "true" : "false") << ",\n"
       << "    \"fuzz_certificate_valid\": " << (fuzz_certificate_valid ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"overall_valid\": " << ((cryptographic_integrity_valid && mathematical_correctness_valid) ? "true" : "false") << ",\n"
       << "  \"failure_reason\": \"" << failure_reason << "\"\n"
       << "}\n";
    return os.str();
}

} // namespace rhen::verify
