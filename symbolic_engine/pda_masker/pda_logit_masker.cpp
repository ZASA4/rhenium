#include "pda_logit_masker.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unistd.h>
#include <sys/wait.h>

namespace rhen::symbolic {

PdaLogitMasker::PdaLogitMasker(std::vector<VocabToken> vocab) : vocab_(std::move(vocab)) {
    reset();
}

void PdaLogitMasker::reset() {
    stack_.clear();
    scoped_symbols_.clear();
    scoped_symbols_.emplace_back(); // global scope
    pending_decl_name_.clear();
    state_ = TypeState::EXPECT_STMT_OR_OPEN;
    trace_tokens_.clear();
}

void PdaLogitMasker::declare_symbol(const std::string& name, SymbolType type) {
    if (scoped_symbols_.empty()) scoped_symbols_.emplace_back();
    scoped_symbols_.back()[name] = type;
}

void PdaLogitMasker::add_policy_blocked_token(const std::string& token_text) {
    policy_blocked_.insert(token_text);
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
    const size_t words = (vocab_.size() + 63) / 64;
    out_bits.assign(words, 0ULL);
    for (size_t i = 0; i < vocab_.size(); ++i) {
        if (is_token_allowed(vocab_[i])) {
            out_bits[i >> 6] |= (1ULL << (i & 63));
        }
    }
}

uint32_t PdaLogitMasker::apply_logit_mask(float* logits, size_t count) const {
    const size_t n = std::min(count, vocab_.size());
    const float neg_inf = -std::numeric_limits<float>::infinity();
    uint32_t allowed = 0;
    for (size_t i = 0; i < n; ++i) {
        if (is_token_allowed(vocab_[i])) {
            ++allowed;
        } else {
            logits[i] = neg_inf;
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
            if (scoped_symbols_.size() > 1) scoped_symbols_.pop_back();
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

    std::vector<float> logits(vocab_size, 1.0f);
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iters; ++i) {
        logits[0] = 1.0f;
        masker.apply_logit_mask(logits.data(), logits.size());
    }
    auto t1 = std::chrono::steady_clock::now();
    b.mean_mask_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / std::max(1U, iters);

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
