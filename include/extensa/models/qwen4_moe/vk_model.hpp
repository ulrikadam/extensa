#pragma once

#ifdef ENABLE_EXPERIMENTAL_VK_IGPU

#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/models/qwen4_moe/vk_layers.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

// Pick the next token like Qwen4Engine::sample_next: repetition penalty on
// `recent`, then greedy, or temperature with top-k (64 when unset) and top-p.
// The draw depends only on the seed and `position`. May modify `logits`.
// With `allowed`, considers the 64 best tokens and returns -1 if it rejects all.
int32_t sample_logits(std::span<float> logits, std::span<const int32_t> recent, const SamplingParams& params,
                      uint32_t position, const std::function<bool(int32_t)>& allowed = {});

// The full Qwen4-35B-A3B text model on a discrete Vulkan GPU, from token IDs to
// logits. Token embeddings and n-gram (PLE) rows are read from the original
// safetensors files as needed. One sequence of up to `context` tokens.
class VkModel {
public:
    struct Memory {
        uint32_t context{Qwen4A3BShape::kIdxBudget};  // tokens, a multiple of 4
        uint32_t snapshots{0};
        uint32_t banks{1};  // attention caches shared by the snapshots, see VkLayers
        uint32_t ram_slots{0};  // experts kept in host memory after they leave VRAM, at most
    };
    // `gpu` must be an initialized discrete device and outlive this object.
    bool init(ops::VkIgpuNvfp4& gpu, const std::string& model_dir, uint32_t expert_slots, std::string& err,
              const Memory& memory);

    // Expert slots that leave about 3 GiB of VRAM beyond the dense weights for
    // the desktop and other programs.
    static uint32_t default_expert_slots(const ops::VkIgpuNvfp4& gpu, const Memory& memory);
    // Memory::ram_slots that leave 4 GiB of the available host memory free.
    static uint32_t default_ram_slots();

    // Append 1..max_window() tokens. `logits` receives one row for each of the
    // last logits.size() / vocab tokens, and may be empty. After a
    // failure, call reset() before continuing.
    bool forward(std::span<const int32_t> tokens, std::span<float> logits, std::string& err);
    void reset();
    // Keep or bring back the whole sequence state, `index` < `snapshots`.
    bool save(uint32_t index, std::string& err);
    bool restore(uint32_t index, std::string& err);
    // False when never saved, or lost because another sequence took its bank.
    bool has_snapshot(uint32_t index) const { return layers_.has_snapshot(index); }

    // Uses of each expert, summed over past runs, in the file format of the CUDA
    // engine. Loading one before the first forward() lets preload_experts()
    // fill the cache. Returns false without an error when no valid file exists.
    bool load_expert_profile(const std::filesystem::path& path, std::string& err);
    bool save_expert_profile(const std::filesystem::path& path, std::string& err) const;
    bool preload_experts(uint32_t& loaded, std::string& err) { return layers_.preload_experts(loaded, err); }

    static constexpr uint32_t max_window() { return VkLayers::kMaxWindow; }  // tokens per forward()
    uint32_t position() const { return pos_; }
    const VkLayers& layers() const { return layers_; }

private:
    struct PleShard {
        uint32_t file{0};
        uint64_t offset{0}, rows{0};
    };
    bool init_ple(std::string& err);
    bool read_inputs(std::span<const int32_t> tokens, std::string& err);

    SafeTensorsArchive archive_;
    IoUringStore disk_;
    VkLayers layers_;
    const TensorInfo* embed_{nullptr};
    std::vector<PleShard> ple_shards_;
    std::array<int64_t, 16> ple_offsets_{}, ple_sizes_{};
    std::array<int64_t, 3> ple_multipliers_{};
    std::array<float, 256> fp8_{};  // decoded and scaled PLE bytes
    std::vector<IoReadReq> reads_;
    std::vector<uint16_t> embed_bits_;
    std::vector<uint8_t> ple_bits_;
    std::vector<float> residual_, ple_;
    int32_t prev1_{-1}, prev2_{-1};
    uint32_t pos_{0};
    struct Mark {
        int32_t prev1{-1}, prev2{-1};
        uint32_t pos{0};
    };
    std::vector<Mark> marks_;
};

}  // namespace extensa::models::qwen4_moe

#endif  // ENABLE_EXPERIMENTAL_VK_IGPU
