#pragma once

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/models/qwen4_moe/vk_model.hpp"
#include "extensa/server/engine_iface.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

// VkModel behind the engine interface of the HTTP server. A few snapshots of
// the sequence state let a request continue from the longest known prefix of
// its prompt, because the recurrent layers cannot be rewound.
class VkEngine {
public:
    static constexpr uint32_t kSnapshots = 6, kBanks = 3;  // up to three separate conversations
    static constexpr VkModel::Memory memory(uint32_t context, uint32_t ram_slots = 0) { return {context, kSnapshots, kBanks, ram_slots}; }

    // `gpu` must be an initialized discrete device and outlive this object.
    bool init(ops::VkIgpuNvfp4& gpu, const std::string& model_dir, uint32_t expert_slots, uint32_t ram_slots, uint32_t context,
              std::string& err);

    bool prefill_cached(const std::vector<int32_t>& prompt, uint32_t& cached, std::string& err, uint32_t sys_prefix_hint,
                        const std::vector<uint32_t>& hints, CancelCheck cancel, bool* cancelled);
    // Replace a finished answer by `suffix`, its form in the next prompt.
    server::CompactPrefixStatus compact_prefix(const std::vector<int32_t>& base, const std::vector<int32_t>& suffix,
                                               CancelCheck cancel, bool& dirty, std::string& err);
    // Every forward keeps the state and token history in step, so a decode
    // stopped between two tokens leaves nothing to repair.
    bool salvage_decode_abort(const std::vector<int32_t>&, const std::vector<int32_t>&, std::string&) { return healthy(); }
    bool forward_token(int32_t token, bool compute_logits, std::string& err);
    bool sample_next(const SamplingParams& params, const std::vector<int32_t>& recent, int32_t& out, std::string& err,
                     const server::JsonGrammarRunner* grammar, server::ToolChoiceRunner* tool_choice);
    bool reset(std::string& err);  // the current sequence only, snapshots stay valid

    uint32_t max_ctx() const { return model_.layers().context(); }
    int32_t current_pos() const { return int32_t(model_.position()); }
    uint32_t active_expert_slots() const { return expert_slots_; }
    bool has_drafter() const { return false; }
    bool healthy() const { return model_.layers().healthy(); }
    server::ServeEngineStats stats() const;
    RadixCacheStats radix_cache_stats() const { return prefix_stats_; }
    const VkModel& model() const { return model_; }
    VkModel& model() { return model_; }

private:
    struct Snapshot {
        std::vector<int32_t> tokens;  // empty when unused
        std::vector<float> logits;    // after the last token, or empty
        uint64_t used{0};
    };
    bool forward(std::span<const int32_t> tokens, bool want_logits, std::string& err);
    bool advance(std::span<const int32_t> target, size_t end, bool want_logits, CancelCheck cancel, bool* cancelled,
                 std::string& err);
    bool save(bool with_logits, std::string& err);
    bool restore(Snapshot& s, std::string& err);
    void forget_lost_snapshots();

    VkModel model_;
    uint32_t expert_slots_{0};
    std::vector<int32_t> history_;  // tokens behind the current state
    std::vector<float> logits_, scratch_;
    bool logits_valid_{false};  // logits_ follow the last token of history_
    std::array<Snapshot, kSnapshots> snapshots_;
    uint64_t tick_{0}, decode_lookups_{0}, decode_misses_{0}, forced_tokens_{0}, tokens_{0};
    RadixCacheStats prefix_stats_;
};

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
