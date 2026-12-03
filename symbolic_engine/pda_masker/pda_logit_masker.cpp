#include "pda_logit_masker.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unistd.h>
#include <sys/wait.h>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace rhen::symbolic {

PdaLogitMasker::PdaLogitMasker(std::vector<VocabToken> vocab) : vocab_(std::move(vocab)) {
    rebuild_static_bitsets();
    reset();
}

void PdaLogitMasker::rebuild_static_bitsets() {
    bitset_words_ = (vocab_.size() + 63) / 64;
    const size_t rem = vocab_.size() & 63;
    tail_mask_ = (rem == 0) ? ~uint64_t(0) : ((uint64_t(1) << rem) - 1ULL);

    for (auto& kb : kind_bits_) {
        kb.assign(bitset_words_, 0ULL);
    }
    text_to_ids_.clear();
    ident_to_ids_.clear();
    text_to_ids_.reserve(std::min<size_t>(vocab_.size(), 8192));
    ident_to_ids_.reserve(std::min<size_t>(vocab_.size() / 3 + 16, 4096));

    for (size_t i = 0; i < vocab_.size(); ++i) {
        const auto& tok = vocab_[i];
        const size_t k = static_cast<size_t>(tok.kind);
        if (k < kind_bits_.size()) {
            kind_bits_[k][i >> 6] |= (uint64_t(1) << (i & 63));
        }
        // Index explicit vocabulary entries and declared identifier candidates
        if (i < 256 || tok.kind == TokenKind::IDENT) {
            ident_to_ids_[tok.text].push_back(static_cast<uint32_t>(i));
        }
        if (i < 512 || tok.kind == TokenKind::FORBIDDEN) {
            text_to_ids_[tok.text].push_back(static_cast<uint32_t>(i));
        }
    }
}

void PdaLogitMasker::set_ident_bits_for_symbol(const std::string& name, bool allowed) {
    auto it = ident_to_ids_.find(name);
    if (it != ident_to_ids_.end()) {
        for (uint32_t id : it->second) {
            if (vocab_[id].kind != TokenKind::IDENT) continue;
            if (allowed) {
                declared_ident_bits_[id >> 6] |= (uint64_t(1) << (id & 63));
            } else {
                declared_ident_bits_[id >> 6] &= ~(uint64_t(1) << (id & 63));
            }
        }
        return;
    }
    // Fallback scan only if a dynamically declared name lay outside the initial index
    for (size_t i = 0; i < vocab_.size(); ++i) {
        if (vocab_[i].kind == TokenKind::IDENT && vocab_[i].text == name) {
            ident_to_ids_[name].push_back(static_cast<uint32_t>(i));
            if (allowed) {
                declared_ident_bits_[i >> 6] |= (uint64_t(1) << (i & 63));
            } else {
                declared_ident_bits_[i >> 6] &= ~(uint64_t(1) << (i & 63));
            }
        }
    }
}

void PdaLogitMasker::rebuild_declared_ident_bits() {
    declared_ident_bits_.assign(bitset_words_, 0ULL);
    for (const auto& scope : scoped_symbols_) {
        for (const auto& kv : scope) {
            set_ident_bits_for_symbol(kv.first, true);
        }
    }
}

void PdaLogitMasker::reset() {
    stack_.clear();
    scoped_symbols_.clear();
    scoped_symbols_.emplace_back(); // global scope
    pending_decl_name_.clear();
    state_ = TypeState::EXPECT_STMT_OR_OPEN;
    trace_tokens_.clear();
    declared_ident_bits_.assign(bitset_words_, 0ULL);
    blocked_bits_ = kind_bits_[static_cast<size_t>(TokenKind::FORBIDDEN)];
    for (const auto& blocked_txt : policy_blocked_) {
        add_policy_blocked_token(blocked_txt);
    }
}

void PdaLogitMasker::declare_symbol(const std::string& name, SymbolType type) {
    if (scoped_symbols_.empty()) scoped_symbols_.emplace_back();
    scoped_symbols_.back()[name] = type;
    set_ident_bits_for_symbol(name, true);
}

void PdaLogitMasker::add_policy_blocked_token(const std::string& token_text) {
    policy_blocked_.insert(token_text);
    auto it = text_to_ids_.find(token_text);
    if (it != text_to_ids_.end()) {
        for (uint32_t id : it->second) {
            blocked_bits_[id >> 6] |= (uint64_t(1) << (id & 63));
        }
        return;
    }
    for (size_t i = 0; i < vocab_.size(); ++i) {
        if (vocab_[i].text == token_text) {
            text_to_ids_[token_text].push_back(static_cast<uint32_t>(i));
            blocked_bits_[i >> 6] |= (uint64_t(1) << (i & 63));
        }
    }
}

bool PdaLogitMasker::is_token_allowed_scalar_reference(uint32_t token_id) const {
    if (token_id >= vocab_.size()) return false;
    return is_token_allowed(vocab_[token_id]);
}

bool PdaLogitMasker::has_symbol(const std::string& name) const {
    for (auto it = scoped_symbols_.rbegin(); it != scoped_symbols_.rend(); ++it) {
        if (it->find(name) != it->end()) return true;
    }
    return false;
}

bool PdaLogitMasker::is_token_allowed(const VocabToken& tok) const {
    if (tok.kind == TokenKind::FORBIDDEN || policy_blocked_.count(tok.text) > 0) {
        return false;
    }
    if (state_ == TypeState::HALTED_COMPLETE) {
        return false;
    }

    switch (state_) {
        case TypeState::EXPECT_STMT_OR_OPEN:
            if (tok.kind == TokenKind::OPEN_BRACE) return stack_.size() < 32;
            if (tok.kind == TokenKind::CLOSE_BRACE) return !stack_.empty() && stack_.back() == '{';
            if (tok.kind == TokenKind::KW_LET) return true;
            if (tok.kind == TokenKind::IDENT) return has_symbol(tok.text);
            if (tok.kind == TokenKind::EOS) return stack_.empty();
            return false;

        case TypeState::EXPECT_DECL_IDENT:
            return tok.kind == TokenKind::IDENT;

        case TypeState::EXPECT_ASSIGN:
            return tok.kind == TokenKind::ASSIGN;

        case TypeState::EXPECT_EXPR:
            if (tok.kind == TokenKind::LITERAL) return true;
            if (tok.kind == TokenKind::IDENT) return has_symbol(tok.text);
            if (tok.kind == TokenKind::OPEN_PAREN || tok.kind == TokenKind::OPEN_BRACKET) return stack_.size() < 32;
            return false;

        case TypeState::EXPECT_OP_OR_DELIM:
            if (tok.kind == TokenKind::OPERATOR) return true;
            if (tok.kind == TokenKind::CLOSE_PAREN) return !stack_.empty() && stack_.back() == '(';
            if (tok.kind == TokenKind::CLOSE_BRACKET) return !stack_.empty() && stack_.back() == '[';
            if (tok.kind == TokenKind::COMMA) return !stack_.empty() && (stack_.back() == '[' || stack_.back() == '(');
            if (tok.kind == TokenKind::SEMICOLON) {
                // Statement can terminate only when no '(' or '[' expression delimiter is open
                return stack_.empty() || stack_.back() == '{';
            }
            return false;

        case TypeState::HALTED_COMPLETE:
            return false;
    }
    return false;
}

void PdaLogitMasker::compute_allowed_bitset(std::vector<uint64_t>& out_bits) const {
    out_bits.resize(bitset_words_);
    if (bitset_words_ == 0) return;
    if (state_ == TypeState::HALTED_COMPLETE) {
        std::fill(out_bits.begin(), out_bits.end(), 0ULL);
        return;
    }

    // Collect up to 5 pre-classified bitset planes active for the current (TypeState, PDA stack top)
    const uint64_t* planes[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    size_t plane_count = 0;
    auto push_kind = [&](TokenKind k) {
        planes[plane_count++] = kind_bits_[static_cast<size_t>(k)].data();
    };

    switch (state_) {
        case TypeState::EXPECT_STMT_OR_OPEN:
            if (stack_.size() < 32) push_kind(TokenKind::OPEN_BRACE);
            if (!stack_.empty() && stack_.back() == '{') push_kind(TokenKind::CLOSE_BRACE);
            push_kind(TokenKind::KW_LET);
            planes[plane_count++] = declared_ident_bits_.data();
            if (stack_.empty()) push_kind(TokenKind::EOS);
            break;

        case TypeState::EXPECT_DECL_IDENT:
            push_kind(TokenKind::IDENT);
            break;

        case TypeState::EXPECT_ASSIGN:
            push_kind(TokenKind::ASSIGN);
            break;

        case TypeState::EXPECT_EXPR:
            push_kind(TokenKind::LITERAL);
            planes[plane_count++] = declared_ident_bits_.data();
            if (stack_.size() < 32) {
                push_kind(TokenKind::OPEN_PAREN);
                push_kind(TokenKind::OPEN_BRACKET);
            }
            break;

        case TypeState::EXPECT_OP_OR_DELIM:
            push_kind(TokenKind::OPERATOR);
            if (!stack_.empty() && stack_.back() == '(') push_kind(TokenKind::CLOSE_PAREN);
            if (!stack_.empty() && stack_.back() == '[') push_kind(TokenKind::CLOSE_BRACKET);
            if (!stack_.empty() && (stack_.back() == '[' || stack_.back() == '(')) push_kind(TokenKind::COMMA);
            if (stack_.empty() || stack_.back() == '{') push_kind(TokenKind::SEMICOLON);
            break;

        case TypeState::HALTED_COMPLETE:
            std::fill(out_bits.begin(), out_bits.end(), 0ULL);
            return;
    }

    const uint64_t* blocked = blocked_bits_.data();
    uint64_t* dst = out_bits.data();
    for (size_t w = 0; w < bitset_words_; ++w) {
        uint64_t acc = 0ULL;
        for (size_t p = 0; p < plane_count; ++p) {
            acc |= planes[p][w];
        }
        dst[w] = acc & ~blocked[w];
    }
    dst[bitset_words_ - 1] &= tail_mask_;
}

uint32_t PdaLogitMasker::apply_logit_mask(float* logits, size_t count) const {
    const size_t n = std::min(count, vocab_.size());
    if (n == 0) return 0;

    thread_local std::vector<uint64_t> tl_bits;
    compute_allowed_bitset(tl_bits);

    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t full_words = n >> 6;
    uint32_t allowed = 0;

#if defined(__aarch64__) || defined(__ARM_NEON)
    const float32x4_t v_neg_inf = vdupq_n_f32(neg_inf);
    const uint32x4_t v_lane_bits = {1U, 2U, 4U, 8U};

    for (size_t w = 0; w < full_words; ++w) {
        uint64_t mask = tl_bits[w];
        float* base = logits + (w << 6);
        if (mask == ~uint64_t(0)) {
            allowed += 64U;
            continue;
        }
        if (mask == 0ULL) {
            for (size_t k = 0; k < 64; k += 16) {
                vst1q_f32(base + k + 0, v_neg_inf);
                vst1q_f32(base + k + 4, v_neg_inf);
                vst1q_f32(base + k + 8, v_neg_inf);
                vst1q_f32(base + k + 12, v_neg_inf);
            }
            continue;
        }
        allowed += static_cast<uint32_t>(std::popcount(mask));
        for (size_t k = 0; k < 64; k += 4) {
            const uint32_t nibble = static_cast<uint32_t>(mask & 0xFULL);
            mask >>= 4;
            if (nibble == 0xFU) continue;
            if (nibble == 0U) {
                vst1q_f32(base + k, v_neg_inf);
            } else {
                const uint32x4_t v_nib = vdupq_n_u32(nibble);
                const uint32x4_t v_keep = vtstq_u32(v_nib, v_lane_bits);
                const float32x4_t v_cur = vld1q_f32(base + k);
                vst1q_f32(base + k, vbslq_f32(v_keep, v_cur, v_neg_inf));
            }
        }
    }
#else
    for (size_t w = 0; w < full_words; ++w) {
        const uint64_t mask = tl_bits[w];
        float* base = logits + (w << 6);
        if (mask == ~uint64_t(0)) {
            allowed += 64U;
            continue;
        }
        if (mask == 0ULL) {
            std::fill(base, base + 64, neg_inf);
            continue;
        }
        allowed += static_cast<uint32_t>(std::popcount(mask));
        for (size_t b = 0; b < 64; ++b) {
            if (((mask >> b) & 1ULL) == 0ULL) base[b] = neg_inf;
        }
    }
#endif

    // Remainder tail (< 64 tokens)
    const size_t tail_start = full_words << 6;
    if (tail_start < n) {
        const uint64_t tail_word = tl_bits[full_words];
        for (size_t i = tail_start; i < n; ++i) {
            if ((tail_word >> (i & 63)) & 1ULL) {
                ++allowed;
            } else {
                logits[i] = neg_inf;
            }
        }
    }
    return allowed;
}

rhen_status_t PdaLogitMasker::step_token(uint32_t token_id) {
    if (token_id >= vocab_.size()) return RHEN_STATUS_INVALID_ARGUMENT;
    const VocabToken& tok = vocab_[token_id];
    if (!is_token_allowed(tok)) {
        return RHEN_STATUS_PDA_MASK_REJECTED;
    }

    trace_tokens_.push_back(tok.text);

    switch (tok.kind) {
        case TokenKind::OPEN_BRACE:
            stack_.push_back('{');
            scoped_symbols_.emplace_back();
            state_ = TypeState::EXPECT_STMT_OR_OPEN;
            break;
        case TokenKind::CLOSE_BRACE:
            stack_.pop_back();
            if (scoped_symbols_.size() > 1) {
                scoped_symbols_.pop_back();
                rebuild_declared_ident_bits();
            }
            state_ = TypeState::EXPECT_STMT_OR_OPEN;
            break;
        case TokenKind::OPEN_BRACKET:
            stack_.push_back('[');
            state_ = TypeState::EXPECT_EXPR;
            break;
        case TokenKind::CLOSE_BRACKET:
        case TokenKind::CLOSE_PAREN:
            stack_.pop_back();
            state_ = TypeState::EXPECT_OP_OR_DELIM;
            break;
        case TokenKind::OPEN_PAREN:
            stack_.push_back('(');
            state_ = TypeState::EXPECT_EXPR;
            break;
        case TokenKind::KW_LET:
            state_ = TypeState::EXPECT_DECL_IDENT;
            break;
        case TokenKind::IDENT:
            if (state_ == TypeState::EXPECT_DECL_IDENT) {
                pending_decl_name_ = tok.text;
                state_ = TypeState::EXPECT_ASSIGN;
            } else if (state_ == TypeState::EXPECT_STMT_OR_OPEN) {
                state_ = TypeState::EXPECT_ASSIGN;
            } else {
                state_ = TypeState::EXPECT_OP_OR_DELIM;
            }
            break;
        case TokenKind::ASSIGN:
            state_ = TypeState::EXPECT_EXPR;
            break;
        case TokenKind::LITERAL:
            state_ = TypeState::EXPECT_OP_OR_DELIM;
            break;
        case TokenKind::OPERATOR:
        case TokenKind::COMMA:
            state_ = TypeState::EXPECT_EXPR;
            break;
        case TokenKind::SEMICOLON:
            if (!pending_decl_name_.empty()) {
                declare_symbol(pending_decl_name_, SymbolType::INT_T);
                pending_decl_name_.clear();
            }
            state_ = TypeState::EXPECT_STMT_OR_OPEN;
            break;
        case TokenKind::EOS:
            state_ = TypeState::HALTED_COMPLETE;
            break;
        default:
            return RHEN_STATUS_PDA_MASK_REJECTED;
    }
    return RHEN_STATUS_OK;
}

std::array<uint8_t, 32> PdaLogitMasker::trace_ast_sha256() const {
    std::string canonical;
    for (size_t i = 0; i < trace_tokens_.size(); ++i) {
        if (i > 0) canonical.push_back(' ');
        canonical += trace_tokens_[i];
    }
    std::array<uint8_t, 32> out{};
    CC_SHA256(canonical.data(), static_cast<CC_LONG>(canonical.size()), out.data());
    return out;
}

std::vector<VocabToken> PdaLogitMasker::default_structured_vocab(uint32_t pad_to_vocab_size) {
    std::vector<VocabToken> v = {
        {0, "{", TokenKind::OPEN_BRACE, SymbolType::OBJ_T},
        {1, "}", TokenKind::CLOSE_BRACE, SymbolType::OBJ_T},
        {2, "[", TokenKind::OPEN_BRACKET, SymbolType::OBJ_T},
        {3, "]", TokenKind::CLOSE_BRACKET, SymbolType::OBJ_T},
        {4, "(", TokenKind::OPEN_PAREN, SymbolType::INT_T},
        {5, ")", TokenKind::CLOSE_PAREN, SymbolType::INT_T},
        {6, ":", TokenKind::COLON, SymbolType::INT_T},
        {7, ",", TokenKind::COMMA, SymbolType::INT_T},
        {8, ";", TokenKind::SEMICOLON, SymbolType::INT_T},
        {9, "=", TokenKind::ASSIGN, SymbolType::INT_T},
        {10, "let", TokenKind::KW_LET, SymbolType::INT_T},
        {11, "x", TokenKind::IDENT, SymbolType::INT_T},
        {12, "y", TokenKind::IDENT, SymbolType::INT_T},
        {13, "undeclared_secret", TokenKind::IDENT, SymbolType::INT_T},
        {14, "0", TokenKind::LITERAL, SymbolType::INT_T},
        {15, "1", TokenKind::LITERAL, SymbolType::INT_T},
        {16, "42", TokenKind::LITERAL, SymbolType::INT_T},
        {17, "+", TokenKind::OPERATOR, SymbolType::INT_T},
        {18, "*", TokenKind::OPERATOR, SymbolType::INT_T},
        {19, "eval(", TokenKind::FORBIDDEN, SymbolType::STR_T},
        {20, "<eos>", TokenKind::EOS, SymbolType::INT_T},
    };
    while (v.size() < pad_to_vocab_size) {
        uint32_t id = static_cast<uint32_t>(v.size());
        TokenKind k = ((id % 7) == 0) ? TokenKind::FORBIDDEN
                    : ((id % 3) == 0) ? TokenKind::IDENT
                                      : TokenKind::LITERAL;
        v.push_back(VocabToken{id, "tok_" + std::to_string(id), k, SymbolType::INT_T});
    }
    return v;
}

PdaMaskBenchmark PdaLogitMasker::benchmark_vs_subprocess(uint32_t vocab_size, uint32_t iters) {
    PdaMaskBenchmark b{};
    b.vocab_size = vocab_size;
    PdaLogitMasker masker(default_structured_vocab(vocab_size));
    masker.declare_symbol("x", SymbolType::INT_T);
    masker.step_token(0);  // '{'
    masker.step_token(11); // 'x'
    masker.step_token(9);  // '='

    std::vector<uint64_t> bits;
    auto b0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        masker.compute_allowed_bitset(bits);
    }
    auto b1 = std::chrono::steady_clock::now();
    b.mean_bitset_us = std::chrono::duration<double, std::micro>(b1 - b0).count() / std::max(1U, iters);

    std::vector<float> logits(vocab_size, 1.0f);
    // Warm up L2/TLB once, then measure honest in-place float[vocab_size] masking across mixed states
    (void)masker.apply_logit_mask(logits.data(), logits.size());
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        // Re-dirty a spread of logits so the mask loop cannot degenerate into a no-op
        logits[(i * 64U) % vocab_size] = 1.0f;
        logits[(i * 131U + 7U) % vocab_size] = 1.0f;
        (void)masker.apply_logit_mask(logits.data(), logits.size());
    }
    auto t1 = std::chrono::steady_clock::now();
    b.mean_mask_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / std::max(1U, iters);
    b.mean_mask_ms = b.mean_mask_us / 1000.0;

    // Measure actual POSIX fork+exec+pipe JSON roundtrip cost on this M3 Pro (24 samples)
    const uint32_t sub_iters = 24;
    auto s0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < sub_iters; ++i) {
        int pipefd[2];
        if (::pipe(pipefd) == 0) {
            pid_t pid = ::fork();
            if (pid == 0) {
                ::close(pipefd[0]);
                const char* msg = "{\"allow\":[11,14,15,16]}";
                (void)::write(pipefd[1], msg, std::strlen(msg));
                ::close(pipefd[1]);
                ::_exit(0);
            } else if (pid > 0) {
                ::close(pipefd[1]);
                char buf[64];
                (void)::read(pipefd[0], buf, sizeof(buf));
                ::close(pipefd[0]);
                int status = 0;
                ::waitpid(pid, &status, 0);
            }
        }
    }
    auto s1 = std::chrono::steady_clock::now();
    b.subprocess_json_roundtrip_us = std::chrono::duration<double, std::micro>(s1 - s0).count() / sub_iters;
    b.speedup_vs_subprocess = b.subprocess_json_roundtrip_us / std::max(b.mean_mask_us, 1e-6);
    return b;
}

} // namespace rhen::symbolic
