#include "extensa/models/qwen4_moe/vk_engine.hpp"

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <algorithm>

namespace extensa::models::qwen4_moe {
namespace {
using S = Qwen4A3BShape;

bool starts_with(std::span<const int32_t> tokens, std::span<const int32_t> prefix) {
    return prefix.size() <= tokens.size() && std::equal(prefix.begin(), prefix.end(), tokens.begin());
}
}  // namespace

bool VkEngine::init(ops::VkIgpuNvfp4& gpu, const std::string& model_dir, uint32_t expert_slots,
                    const VkModel::Memory& memory, std::string& err) {
    if (!model_.init(gpu, model_dir, expert_slots, err, memory)) return false;
    expert_slots_ = expert_slots;
    history_.reserve(max_ctx());
    logits_.resize(S::kVocabSize);
    scratch_.resize(S::kVocabSize);
    return true;
}

bool VkEngine::reset(std::string&) {
    model_.reset();
    history_.clear();
    logits_valid_ = false;
    return true;
}

bool VkEngine::forward(std::span<const int32_t> tokens, bool want_logits, std::string& err) {
    logits_valid_ = false;
    if (history_.size() + tokens.size() > max_ctx()) {
        err = "context length exceeded";
        return false;
    }
    if (!model_.forward(tokens, std::span(logits_).first(want_logits ? S::kVocabSize : 0), err)) {
        std::string ignored;
        reset(ignored);
        return false;
    }
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    tokens_ += tokens.size();
    logits_valid_ = want_logits;
    return true;
}

// Extend the current sequence, a prefix of `target`, to its first `end` tokens.
bool VkEngine::advance(std::span<const int32_t> target, size_t end, bool want_logits, CancelCheck cancel,
                       bool* cancelled, std::string& err) {
    while (history_.size() < end) {
        if (cancel.is_cancelled()) {
            if (cancelled) *cancelled = true;
            err = "cancelled";
            return false;
        }
        const size_t at = history_.size(), n = std::min<size_t>(VkModel::max_window(), end - at);
        if (!forward(target.subspan(at, n), want_logits && at + n == end, err)) return false;
    }
    return true;
}

// The model drops snapshots when another sequence needs their memory.
void VkEngine::forget_lost_snapshots() {
    for (uint32_t i = 0; i < kSnapshots; ++i) {
        if (snapshots_[i].tokens.empty() || model_.has_snapshot(i)) continue;
        snapshots_[i] = {};
        ++prefix_stats_.evictions;
    }
}

// Keep the current state in the least recently used snapshot.
bool VkEngine::save(bool with_logits, std::string& err) {
    forget_lost_snapshots();
    Snapshot* slot = &snapshots_[0];
    for (auto& s : snapshots_) {
        if (s.tokens == history_) {
            slot = &s;
            break;
        }
        if (s.used < slot->used) slot = &s;
    }
    const bool known = slot->tokens == history_;
    if (!known) {
        prefix_stats_.evictions += !slot->tokens.empty();
        slot->tokens.clear();
        slot->logits.clear();
        slot->used = 0;
        if (!model_.save(uint32_t(slot - snapshots_.data()), err)) return false;
        slot->tokens = history_;
    }
    if (with_logits && logits_valid_) slot->logits = logits_;
    slot->used = ++tick_;
    return true;
}

bool VkEngine::restore(Snapshot& s, std::string& err) {
    logits_valid_ = false;
    if (!model_.restore(uint32_t(&s - snapshots_.data()), err)) {
        std::string ignored;
        reset(ignored);
        return false;
    }
    history_ = s.tokens;
    if (!s.logits.empty()) {
        logits_ = s.logits;
        logits_valid_ = true;
    }
    s.used = ++tick_;
    return true;
}

bool VkEngine::prefill_cached(const std::vector<int32_t>& prompt, uint32_t& cached, std::string& err,
                              uint32_t sys_prefix_hint, const std::vector<uint32_t>& hints, CancelCheck cancel,
                              bool* cancelled) {
    cached = 0;
    if (cancelled) *cancelled = false;
    if (prompt.empty() || prompt.size() >= max_ctx()) {
        err = "prompt empty or exceeds context length";
        return false;
    }
    forget_lost_snapshots();
    // The last prompt token must run again unless its logits are known.
    const auto usable = [&](const std::vector<int32_t>& tokens, bool has_logits) {
        return !tokens.empty() && (tokens.size() < prompt.size() || has_logits) && starts_with(prompt, tokens);
    };
    Snapshot* best = nullptr;
    for (auto& s : snapshots_) {
        if (!usable(s.tokens, !s.logits.empty())) continue;
        if (s.tokens.size() == sys_prefix_hint) s.used = ++tick_;  // shared by the whole conversation
        if (!best || s.tokens.size() > best->tokens.size()) best = &s;
    }
    const bool live = usable(history_, logits_valid_);
    if (!live || (best && best->tokens.size() > history_.size())) {
        if (best ? !restore(*best, err) : !reset(err)) return false;
    }
    cached = uint32_t(history_.size());
    ++(cached ? prefix_stats_.hits : prefix_stats_.misses);
    prefix_stats_.cached_tokens_total += cached;

    std::vector<uint32_t> bounds(hints);
    bounds.push_back(sys_prefix_hint);
    std::ranges::sort(bounds);
    for (const uint32_t b : bounds) {
        if (b <= history_.size() || b >= prompt.size()) continue;
        if (!advance(prompt, b, false, cancel, cancelled, err) || !save(false, err)) return false;
    }
    return advance(prompt, prompt.size(), true, cancel, cancelled, err) && save(true, err);
}

server::CompactPrefixStatus VkEngine::compact_prefix(const std::vector<int32_t>& base, const std::vector<int32_t>& suffix,
                                                     CancelCheck cancel, bool& dirty, std::string& err) {
    using Status = server::CompactPrefixStatus;
    dirty = false;
    std::vector<int32_t> target(base);
    target.insert(target.end(), suffix.begin(), suffix.end());
    if (base.empty() || suffix.empty() || target.size() >= max_ctx() || !healthy()) return Status::Skipped;
    forget_lost_snapshots();
    Snapshot* from = nullptr;
    for (auto& s : snapshots_) {
        if (s.tokens == target) return Status::Skipped;
        if (s.tokens == base) from = &s;
    }
    if (!from) return Status::Skipped;
    if (cancel.is_cancelled()) return Status::Preempted;
    bool cancelled = false;
    if (restore(*from, err) && advance(target, target.size(), false, cancel, &cancelled, err) && save(false, err))
        return Status::Compacted;
    return cancelled ? Status::Preempted : Status::Error;
}

void VkEngine::count_decode(const VkLayers::CacheStats& before) {
    const auto after = model_.layers().cache_stats();
    decode_lookups_ += after.lookups - before.lookups;
    decode_misses_ += after.misses - before.misses;
}

bool VkEngine::forward_token(int32_t token, bool compute_logits, std::string& err) {
    const auto before = model_.layers().cache_stats();
    if (!forward(std::span(&token, 1), compute_logits, err)) return false;
    count_decode(before);
    return true;
}

bool VkEngine::speculative_step(int32_t token, uint32_t max_new_tokens, const SamplingParams& params,
                                const std::vector<int32_t>& recent, std::vector<int32_t>& out, std::string& err,
                                server::JsonGrammarRunner* grammar, server::ToolChoiceRunner* tool_choice) {
    out.clear();
    if ((grammar && grammar->is_active()) || (tool_choice && tool_choice->is_active() && tool_choice->is_constraining()) ||
        max_new_tokens < 2 || history_.size() + 2 > max_ctx()) {
        out.resize(1);
        return forward_token(token, true, err) && sample_next(params, recent, out[0], err, grammar, tool_choice);
    }
    // The caller has to see these tokens before the next one can be chosen.
    const auto last = [&](int32_t t) {
        return t == S::kEosTokenId || t == S::kEotTokenId || (grammar && t == grammar->activate_after_tok()) ||
               (tool_choice && (t == tool_choice->activate_after_tok() ||
                                (tool_choice->disable_parallel() && t == tool_choice->tool_call_close_id())));
    };
    std::vector<int32_t> all;  // `recent` and the tokens of this step, for the penalty
    if (params.repetition_penalty != 1.0f) all = recent;
    const auto before = model_.layers().cache_stats();
    logits_valid_ = false;
    const bool ok = model_.speculate(token, max_new_tokens, params, [&](std::span<const float> logits, uint32_t position) {
        std::ranges::copy(logits, scratch_.begin());
        out.push_back(sample_logits(scratch_, all, params, position));
        if (params.repetition_penalty != 1.0f) all.push_back(out.back());
        return !last(out.back());
    }, out, err);
    if (!ok) {
        std::string ignored;
        reset(ignored);
        return false;
    }
    count_decode(before);
    history_.push_back(token);
    history_.insert(history_.end(), out.begin(), out.end() - 1);
    tokens_ += out.size();
    std::ranges::copy(model_.last_logits(), logits_.begin());
    logits_valid_ = true;
    return true;
}

bool VkEngine::sample_next(const SamplingParams& params, const std::vector<int32_t>& recent, int32_t& out,
                           std::string& err, const server::JsonGrammarRunner* grammar,
                           server::ToolChoiceRunner* tool_choice) {
    if (!logits_valid_) {
        err = "no logits to sample from";
        return false;
    }
    const bool by_grammar = grammar && grammar->is_active();
    const bool by_tool = !by_grammar && tool_choice && tool_choice->is_active() && tool_choice->is_constraining();
    if (by_grammar && grammar->is_complete()) {
        out = S::kEosTokenId;
        return true;
    }
    if (by_tool) {
        const auto forced = tool_choice->forced_draft_tokens(1);
        if (!forced.empty()) {
            out = forced[0];
            ++forced_tokens_;
            tool_choice->add_forced_tokens_emitted(1);
            return true;
        }
    }
    std::ranges::copy(logits_, scratch_.begin());  // the penalty changes them
    if (!by_grammar && !by_tool) {
        out = sample_logits(scratch_, recent, params, model_.position());
        return true;
    }
    out = sample_logits(scratch_, recent, params, model_.position(), [&](int32_t id) {
        return by_grammar ? grammar->is_token_allowed(grammar->state(), id)
                          : tool_choice->is_token_allowed(tool_choice->state(), id);
    });
    if (out < 0) {  // nothing suitable among the best candidates
        out = by_grammar ? grammar->select_best_allowed_full_vocab(scratch_.data(), S::kVocabSize)
                         : tool_choice->select_best_allowed_full_vocab_state(tool_choice->state(), scratch_.data(), S::kVocabSize);
        if (out < 0) out = S::kEosTokenId;
    }
    return true;
}

server::ServeEngineStats VkEngine::stats() const {
    const auto cache = model_.layers().cache_stats();
    server::ServeEngineStats out;
    out.tokens_processed = tokens_;
    out.expert_cache_hits = cache.lookups - cache.misses;
    out.expert_cache_misses = cache.misses;
    out.decode_expert_hits = decode_lookups_ - decode_misses_;
    out.decode_expert_misses = decode_misses_;
    out.grammar_forced_tokens = forced_tokens_;
    const auto& spec = model_.speculation_stats();
    out.spec_rounds = spec.steps;
    out.spec_drafted = spec.guesses;
    out.spec_accepted = spec.tokens - spec.steps;
    return out;
}

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
