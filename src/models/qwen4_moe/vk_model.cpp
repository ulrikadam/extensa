#include "extensa/models/qwen4_moe/vk_model.hpp"

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/ops/philox.hpp"
#include "../../ops/vk_api.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>

namespace extensa::models::qwen4_moe {
namespace {
using S = Qwen4A3BShape;
constexpr uint32_t H = S::kHiddenSize, W = VkLayers::kMaxWindow;
const std::string kPle = "model.language_model.layers.1.ple.ple_embedding.";

float decode_e4m3(uint32_t b) {
    const uint32_t e = (b >> 3) & 15, f = b & 7;
    const float mag = (b & 127) == 127 ? NAN : std::ldexp(float(e ? f + 8 : f), int(e ? e : 1) - 10);
    return b & 128 ? -mag : mag;
}

struct ExpertProfile {
    uint64_t samples{0};      // uses ever counted, without decay
    std::vector<float> uses;  // empty when the file is missing or invalid
};
constexpr char kProfileMagic[8] = {'E', 'X', 'W', 'P', '0', '0', '0', '1'};

ExpertProfile read_profile(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    char magic[8]{};
    uint32_t count = 0;
    ExpertProfile p;
    p.uses.resize(S::kTotalExperts);
    f.read(magic, sizeof(magic));
    f.read(reinterpret_cast<char*>(&count), sizeof(count));
    f.read(reinterpret_cast<char*>(&p.samples), sizeof(p.samples));
    f.read(reinterpret_cast<char*>(p.uses.data()), std::streamsize(p.uses.size() * sizeof(float)));
    if (!f || std::memcmp(magic, kProfileMagic, sizeof(magic)) != 0 || count != S::kTotalExperts ||
        !std::ranges::all_of(p.uses, [](float u) { return std::isfinite(u) && u >= 0; }))
        return {};
    return p;
}
}  // namespace

int32_t sample_logits(std::span<float> logits, std::span<const int32_t> recent, const SamplingParams& params,
                      uint32_t position, const std::function<bool(int32_t)>& allowed) {
    if (params.repetition_penalty != 1.0f) {
        for (const int32_t t : recent) {
            float& v = logits[size_t(t)];
            v = v > 0 ? v / params.repetition_penalty : v * params.repetition_penalty;
        }
    }
    if (params.temperature <= 0 && !allowed) return int32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());

    size_t k = std::min(params.top_k > 0 ? size_t(params.top_k) : size_t(64), logits.size());
    const size_t ranked = allowed ? std::min<size_t>(64, logits.size()) : k;
    std::vector<std::pair<float, int32_t>> top(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) top[i] = {logits[i], int32_t(i)};
    const auto higher = [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    std::partial_sort(top.begin(), top.begin() + ptrdiff_t(ranked), top.end(), higher);
    if (allowed) {
        top.resize(ranked);
        std::erase_if(top, [&](const auto& t) { return !allowed(t.second); });
        if (top.empty()) return -1;
        if (params.temperature <= 0) return top[0].second;
        k = std::min(k, top.size());
    }
    std::vector<double> weight(k);
    double total = 0;
    for (size_t i = 0; i < k; ++i) total += weight[i] = std::exp((double(top[i].first) - top[0].first) / params.temperature);
    size_t cut = 0;
    double kept = 0;
    do kept += weight[cut++];
    while (cut < k && kept < params.top_p * total);
    double r = ops::philox_u01(params.seed, position, ops::kPhiloxSample) * kept;
    for (size_t i = 0; i + 1 < cut; ++i)
        if ((r -= weight[i]) <= 0) return top[i].second;
    return top[cut - 1].second;
}

uint32_t VkModel::default_expert_slots(const ops::VkIgpuNvfp4& gpu, const Memory& memory) {
    // Measured dense weights and buffers, then headroom.
    const uint64_t reserve = ((2332ull + 3072ull) << 20) + memory.snapshots * VkLayers::snapshot_bytes() +
                             memory.banks * VkLayers::kv_bytes(memory.context);
    uint64_t vram = 0;
    if (const auto* ctx = gpu.context())
        for (uint32_t i = 0; i < ctx->memory.memoryHeapCount; ++i)
            if (ctx->memory.memoryHeaps[i].flags & 1u) vram = std::max<uint64_t>(vram, ctx->memory.memoryHeaps[i].size);
    const uint64_t slots = vram > reserve ? (vram - reserve) / S::kExpertSlotBytes : 0;
    return uint32_t(std::clamp<uint64_t>(slots, VkLayers::kMinCacheSlots, S::kTotalExperts));
}

uint32_t VkModel::default_ram_slots() {
    uint64_t total = 0, available = 0, swap = 0;
    compat::query_host_mem_bytes(total, available, swap);
    const uint64_t reserve = 4ull << 30;
    return uint32_t(std::min<uint64_t>(available > reserve ? (available - reserve) / S::kExpertSlotBytes : 0, S::kTotalExperts));
}

bool VkModel::init_ple(std::string& err) {
    auto meta = [&](const char* name, void* dst, size_t bytes) {
        const auto* t = archive_.find(kPle + name);
        if (t && t->nbytes == bytes) return archive_.read_tensor(*t, dst, err);
        err = "missing or invalid tensor " + kPle + name;
        return false;
    };
    float scale = 0;
    if (!meta("ngram_heads_offsets", ple_offsets_.data(), sizeof(ple_offsets_)) ||
        !meta("ngram_heads_vocab_sizes", ple_sizes_.data(), sizeof(ple_sizes_)) ||
        !meta("layer_multipliers", ple_multipliers_.data(), sizeof(ple_multipliers_)) ||
        !VkLayers::safetensors(archive_)(kPle + "ngram_embedding.weight_scale", 1, 1, VkLayers::Kind::F32, &scale, err))
        return false;
    for (uint32_t i = 0; i < 256; ++i) fp8_[i] = decode_e4m3(i) * scale;
    uint64_t rows = 0;
    for (uint32_t s = 0; s < S::kPleNumShards; ++s) {
        const std::string name = kPle + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
        const auto* t = archive_.find(name);
        if (!t || t->dtype != DType::F8_E4M3 || t->shape.size() != 2 || t->shape[1] != S::kPleRowDim || t->shape[0] <= 0 ||
            (s && s + 1 < S::kPleNumShards && uint64_t(t->shape[0]) != ple_shards_[0].rows)) {
            err = "missing or invalid tensor " + name;
            return false;
        }
        ple_shards_.push_back({t->shard_index, t->file_offset, uint64_t(t->shape[0])});
        rows += uint64_t(t->shape[0]);
    }
    for (uint32_t h = 0; h < S::kPleNumHeads; ++h) {
        if (ple_sizes_[h] <= 0 || ple_offsets_[h] < 0 || uint64_t(ple_offsets_[h]) + uint64_t(ple_sizes_[h]) > rows) {
            err = "invalid PLE head ranges";
            return false;
        }
    }
    return true;
}

bool VkModel::init(ops::VkIgpuNvfp4& gpu, const std::string& model_dir, uint32_t expert_slots, std::string& err,
                   const Memory& memory) {
    if (embed_) {
        err = "model already initialized";
        return false;
    }
    if (!archive_.open(model_dir, err) || !init_ple(err)) return false;
    const auto* embed = archive_.find("model.language_model.embed_tokens.weight");
    if (!embed || embed->dtype != DType::BF16 || embed->nbytes != uint64_t(S::kVocabSize) * H * sizeof(uint16_t)) {
        err = "missing or invalid embed_tokens.weight";
        return false;
    }
    std::vector<std::string> paths;
    for (const auto& shard : archive_.shards()) paths.push_back(shard.path);
    if (!disk_.init(paths, 256, false, err) ||
        !layers_.init(gpu, err, 1e-6f, 1e7, memory.context)) return false;
    const auto read = VkLayers::safetensors(archive_);
    for (uint32_t l = 0; l < S::kNumLayers; ++l)
        if (!layers_.load_layer(l, read, err) || !layers_.set_expert_files(l, archive_, err)) return false;
    if (memory.snapshots && !layers_.init_snapshots(memory.snapshots, memory.banks, err)) return false;
    marks_.resize(memory.snapshots);
    if (!layers_.load_head(archive_, err) || !layers_.init_expert_cache(expert_slots, err, memory.ram_slots)) return false;
    embed_bits_.resize(size_t(W) * H);
    ple_bits_.resize(size_t(W) * H);
    residual_.resize(size_t(W) * S::kHcStreamDim);
    ple_.resize(size_t(W) * H);
    reads_.reserve(W * (S::kPleNumHeads + 1));
    embed_ = embed;
    return true;
}

bool VkModel::load_expert_profile(const std::filesystem::path& path, std::string& err) {
    const auto profile = read_profile(path);
    return !profile.uses.empty() && layers_.expect_experts(profile.uses, err);
}

bool VkModel::save_expert_profile(const std::filesystem::path& path, std::string& err) const {
    const auto uses = layers_.expert_uses();
    const uint64_t total = std::accumulate(uses.begin(), uses.end(), uint64_t(0));
    if (!total) return true;
    auto profile = read_profile(path);
    profile.uses.resize(S::kTotalExperts);
    // Past runs fade slowly, as in the CUDA engine.
    for (size_t e = 0; e < uses.size(); ++e) profile.uses[e] = profile.uses[e] * 0.9f + float(uses[e]);
    profile.samples += total;

    // Write a private sibling, then rename it over the old profile.
    auto temporary = path;
    temporary += ".tmp." + std::to_string(compat::current_pid());
    std::ofstream f(temporary, std::ios::binary | std::ios::trunc);
    const uint32_t count = S::kTotalExperts;
    f.write(kProfileMagic, sizeof(kProfileMagic));
    f.write(reinterpret_cast<const char*>(&count), sizeof(count));
    f.write(reinterpret_cast<const char*>(&profile.samples), sizeof(profile.samples));
    f.write(reinterpret_cast<const char*>(profile.uses.data()), std::streamsize(profile.uses.size() * sizeof(float)));
    f.close();
    std::error_code ec;
    if (f) std::filesystem::rename(temporary, path, ec);
    if (f && !ec) return true;
    err = "cannot write the expert profile" + (ec ? ": " + ec.message() : std::string());
    std::filesystem::remove(temporary, ec);
    return false;
}

void VkModel::reset() {
    pos_ = 0;
    prev1_ = prev2_ = -1;
}

bool VkModel::save(uint32_t index, std::string& err) {
    if (!pos_) {
        err = "no sequence to save";
        return false;
    }
    if (!layers_.save_snapshot(index, err)) return false;
    marks_[index] = {prev1_, prev2_, pos_};
    return true;
}

bool VkModel::restore(uint32_t index, std::string& err) {
    if (!layers_.load_snapshot(index, err)) return false;
    prev1_ = marks_[index].prev1;
    prev2_ = marks_[index].prev2;
    pos_ = marks_[index].pos;
    return true;
}

// Hash each token with its one and two predecessors into 16 table rows. An
// end-of-text token hides everything before it. Matches compute_ple_row_ids.
bool VkModel::read_inputs(std::span<const int32_t> tokens, std::string& err) {
    reads_.clear();
    int32_t prev1 = prev1_, prev2 = prev2_;
    for (size_t t = 0; t < tokens.size(); ++t) {
        const int32_t tok = tokens[t];
        if (tok < 0 || uint32_t(tok) >= S::kVocabSize) {
            err = "token outside the vocabulary";
            return false;
        }
        reads_.push_back({embed_->shard_index, embed_->file_offset + uint64_t(tok) * H * sizeof(uint16_t),
                          H * uint32_t(sizeof(uint16_t)), embed_bits_.data() + t * H});
        const bool cut1 = prev1 < 0 || prev1 == S::kEotTokenId, cut2 = cut1 || prev2 < 0 || prev2 == S::kEotTokenId;
        const uint64_t two = uint64_t(tok) * uint64_t(ple_multipliers_[0]) ^
                             uint64_t(cut1 ? S::kEotTokenId : prev1) * uint64_t(ple_multipliers_[1]);
        const uint64_t three = two ^ uint64_t(cut2 ? S::kEotTokenId : prev2) * uint64_t(ple_multipliers_[2]);
        for (uint32_t h = 0; h < S::kPleNumHeads; ++h) {
            const uint64_t row = (h < S::kPleNumHeads / 2 ? two : three) % uint64_t(ple_sizes_[h]) + uint64_t(ple_offsets_[h]);
            const auto& shard = ple_shards_[row / ple_shards_[0].rows];
            reads_.push_back({shard.file, shard.offset + row % ple_shards_[0].rows * S::kPleRowDim, S::kPleRowDim,
                              ple_bits_.data() + t * H + h * S::kPleRowDim});
        }
        prev2 = prev1;
        prev1 = tok;
    }
    if (!disk_.read_batch(reads_.data(), reads_.size(), err)) return false;
    for (size_t i = 0; i < tokens.size() * H; ++i) {
        const float v = std::bit_cast<float>(uint32_t(embed_bits_[i]) << 16);
        for (uint32_t c = 0; c < S::kHcCount; ++c) residual_[(i / H * S::kHcCount + c) * H + i % H] = v;
        ple_[i] = fp8_[ple_bits_[i]];
    }
    prev1_ = prev1;
    prev2_ = prev2;
    return true;
}

bool VkModel::forward(std::span<const int32_t> tokens, std::span<float> logits, std::string& err) {
    if (!embed_ || tokens.empty() || tokens.size() > W) {
        err = "invalid token window";
        return false;
    }
    if (!read_inputs(tokens, err) ||
        !layers_.forward(0, S::kNumLayers, pos_, std::span(residual_).first(tokens.size() * S::kHcStreamDim),
                         std::span<const float>(ple_).first(tokens.size() * H), err, nullptr, logits)) return false;
    pos_ += uint32_t(tokens.size());
    return true;
}

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
