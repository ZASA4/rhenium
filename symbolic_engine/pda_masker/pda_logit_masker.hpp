#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "rhen/rhen_c_api.h"

namespace rhen::symbolic {

enum class TokenKind : uint8_t {
    OPEN_BRACE = 0,   // '{'
    CLOSE_BRACE = 1,  // '}'
    OPEN_BRACKET = 2, // '['
    CLOSE_BRACKET = 3,// ']'
    OPEN_PAREN = 4,   // '('
    CLOSE_PAREN = 5,  // ')'
    COLON = 6,        // ':'
    COMMA = 7,        // ','
    SEMICOLON = 8,    // ';'
    ASSIGN = 9,       // '='
    KW_LET = 10,      // 'let' (introduces symbol declaration)
    IDENT = 11,       // identifier (checked against live symbol table on use)
    LITERAL = 12,     // number / string literal
    OPERATOR = 13,    // '+', '-', '*', '=='
    FORBIDDEN = 14,   // policy-blocked token (e.g. 'eval(', 'rm -rf', 'unsafe_exec')
    EOS = 15
};

enum class TypeState : uint8_t {
    EXPECT_STMT_OR_OPEN = 0,
    EXPECT_DECL_IDENT = 1,
    EXPECT_ASSIGN = 2,
    EXPECT_EXPR = 3,
    EXPECT_OP_OR_DELIM = 4,
    HALTED_COMPLETE = 5
};

enum class SymbolType : uint8_t {
    INT_T = 0,
    STR_T = 1,
    OBJ_T = 2
};

struct VocabToken {
    uint32_t id = 0;
    std::string text;
    TokenKind kind = TokenKind::LITERAL;
    SymbolType sym_type = SymbolType::INT_T;
};

struct PdaMaskBenchmark {
    uint32_t vocab_size = 0;
    double mean_bitset_us = 0.0;
    double mean_mask_us = 0.0;
    double mean_mask_ms = 0.0;
    double subprocess_json_roundtrip_us = 0.0;
    double speedup_vs_subprocess = 0.0;
};

// Microsecond Compiled Pushdown Automaton (PDA) + Type-State + Live Symbol Table Logit Masker
// Pre-classified token-kind bitsets + ARM NEON SIMD (`vbslq_f32`) support 152,000-token vocabularies in microseconds.
class PdaLogitMasker {
public:
    static constexpr uint32_t kQwen3ProductionVocabSize = 152000;
    static std::vector<VocabToken> default_structured_vocab(uint32_t pad_to_vocab_size = 4096);
    explicit PdaLogitMasker(std::vector<VocabToken> vocab = default_structured_vocab(4096));

    void reset();
    void declare_symbol(const std::string& name, SymbolType type = SymbolType::INT_T);
    void add_policy_blocked_token(const std::string& token_text);

    bool has_symbol(const std::string& name) const;
    bool is_token_allowed_scalar_reference(uint32_t token_id) const;
    size_t scope_depth() const { return stack_.size(); }
    TypeState type_state() const { return state_; }
    const std::vector<VocabToken>& vocab() const { return vocab_; }

    // Compute bitset of legal next tokens [ceil(vocab_size / 64) uint64 words] via pre-classified kind bitsets
    void compute_allowed_bitset(std::vector<uint64_t>& out_bits) const;

    // Mask float logits in-place (sets illegal tokens to -INFINITY via ARM NEON SIMD) and return count of legal tokens
    uint32_t apply_logit_mask(float* logits, size_t count) const;

    // Advance PDA + Type-State + Live Symbol Table on accepted token; returns RHEN_STATUS_PDA_MASK_REJECTED if illegal
    rhen_status_t step_token(uint32_t token_id);

    bool can_accept_complete() const { return stack_.empty() && (state_ == TypeState::EXPECT_STMT_OR_OPEN || state_ == TypeState::HALTED_COMPLETE); }

    // Canonical SHA-256 digest over accepted token trace & balanced AST structure
    std::array<uint8_t, 32> trace_ast_sha256() const;
    const std::vector<std::string>& emitted_tokens() const { return trace_tokens_; }

    static PdaMaskBenchmark benchmark_vs_subprocess(uint32_t vocab_size = 4096, uint32_t iters = 1000);

private:
    bool is_token_allowed(const VocabToken& tok) const;
    void rebuild_static_bitsets();
    void rebuild_declared_ident_bits();
    void set_ident_bits_for_symbol(const std::string& name, bool allowed);

    std::vector<VocabToken> vocab_;
    size_t bitset_words_ = 0;
    uint64_t tail_mask_ = ~uint64_t(0);
    std::array<std::vector<uint64_t>, 16> kind_bits_{};
    std::unordered_map<std::string, std::vector<uint32_t>> text_to_ids_;
    std::unordered_map<std::string, std::vector<uint32_t>> ident_to_ids_;
    std::vector<uint64_t> declared_ident_bits_;
    std::vector<uint64_t> blocked_bits_;

    std::vector<char> stack_; // '{', '[', '('
    std::vector<std::unordered_map<std::string, SymbolType>> scoped_symbols_;
    std::unordered_set<std::string> policy_blocked_;
    std::string pending_decl_name_;
    TypeState state_ = TypeState::EXPECT_STMT_OR_OPEN;
    std::vector<std::string> trace_tokens_;
};

} // namespace rhen::symbolic
