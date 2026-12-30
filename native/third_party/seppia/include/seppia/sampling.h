#pragma once

#include "seppia/types.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace seppia {

enum class FinishReason : uint8_t {
    stop,
    length,
    ctx_limit,
    cancelled,
};

inline constexpr auto k_finish_names = std::to_array<std::pair<std::string_view, FinishReason>>({
    {"stop", FinishReason::stop},
    {"length", FinishReason::length},
    {"ctx_limit", FinishReason::ctx_limit},
    {"cancelled", FinishReason::cancelled},
});

constexpr std::string_view name_of(FinishReason r) noexcept { return lookup_name(k_finish_names, r); }

constexpr FinishReason finish_reason_of(bool cancel, bool stop, bool len,
                                        bool ctx = false) noexcept {
    return stop   ? FinishReason::stop
         : len    ? FinishReason::length
         : ctx    ? FinishReason::ctx_limit
         : cancel ? FinishReason::cancelled
                  : FinishReason::ctx_limit;
}

class TokenConstraint {
  public:
    virtual ~TokenConstraint() = default;

    virtual bool is_active() const noexcept = 0;
    virtual bool may_activate_mid_round() const noexcept { return false; }
    virtual bool may_activate_within(int /*tokens*/) const noexcept {
        return may_activate_mid_round();
    }
    virtual int remaining_before_forced_close() const noexcept { return -1; }
    virtual std::span<const int32_t> pending_forced_tokens() const noexcept { return {}; }
    virtual bool fill_bitmask(uint32_t* dst_words, int word_count) = 0;
    virtual bool try_accept(int32_t token) = 0;
    virtual void accept(int32_t token) = 0;
    virtual int checkpoint() const = 0;
    virtual void rollback_to(int mark) = 0;
    virtual void commit() {}
};

inline constexpr int k_max_logit_bias = 1024;

struct Sampling {
    float temperature = 1.0f;
    float top_p = 1.0f;
    std::optional<int> top_k;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repeat_penalty = 1.0f;
    int repeat_last_n = 0;
    std::vector<std::pair<int32_t, float>> logit_bias;
    std::optional<uint64_t> seed;
    bool logprobs = false;
    int logprobs_top_k = 0;
    std::span<const int32_t> forced;
    std::shared_ptr<TokenConstraint> constraint;

    bool has_penalties() const noexcept {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repeat_penalty != 1.0f;
    }

    bool has_logit_modifiers() const noexcept {
        return has_penalties() || !logit_bias.empty();
    }
};

struct TokenLogprob {
    struct Alt {
        int32_t token_id = 0;
        float logprob = 0.0f;
    };
    int32_t token_id = 0;
    float logprob = 0.0f;
    std::vector<Alt> top;
};

uint64_t resolve_seed(std::optional<uint64_t> seed);

}  // namespace seppia
