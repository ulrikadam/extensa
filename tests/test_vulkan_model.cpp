// Whole-model check on real text: next-token loss, expert cache behaviour and speed.
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/vk_model.hpp"
#include "vulkan_test.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace {
using S = extensa::models::qwen4_moe::Qwen4A3BShape;
using Model = extensa::models::qwen4_moe::VkModel;
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

struct Score {
    double loss{0};
    uint32_t count{0}, top1{0};
    void add(std::span<const float> logits, int32_t next) {
        const float top = *std::max_element(logits.begin(), logits.end());
        double sum = 0;
        for (const float v : logits) sum += std::exp(double(v - top));
        loss += std::log(sum) - double(logits[size_t(next)] - top);
        top1 += logits[size_t(next)] == top;
        ++count;
    }
};
}  // namespace

bool test_vulkan_sampling() {
    using extensa::models::qwen4_moe::sample_logits;
    const std::vector<float> base{1.0f, 3.0f, -1.0f, 2.0f, 3.0f};
    const auto draw = [&](extensa::SamplingParams p, std::vector<int32_t> recent = {}, uint32_t pos = 0) {
        auto logits = base;
        return sample_logits(logits, recent, p, pos);
    };
    extensa::SamplingParams greedy, one, nucleus, hot;
    one.temperature = nucleus.temperature = hot.temperature = 1;
    one.top_k = 1;
    nucleus.top_p = 0.7f;  // tokens 1 and 4 hold 80% of the mass
    hot.top_k = 0;
    hot.top_p = 1;
    auto penalized = greedy;
    penalized.repetition_penalty = 2;
    const auto limited = [&](extensa::SamplingParams p, int32_t only) {
        auto logits = base;
        return sample_logits(logits, {}, p, 0, [only](int32_t id) { return id == only; });
    };
    bool ok = limited(greedy, 3) == 3 && limited(hot, 0) == 0 && limited(greedy, 9) == -1 && draw(greedy) == 1 && draw(one) == 1 && draw(penalized, {1}) == 4 && draw(penalized, {1, 4}) == 3 &&
              draw(penalized, {1, 4, 3, 3, 3}) == 1;
    constexpr uint32_t draws = 40000;
    std::vector<uint32_t> seen(base.size());
    for (uint32_t i = 0; i < draws; ++i) {
        const int32_t n = draw(nucleus, {}, i), h = draw(hot, {}, i);
        ok = ok && (n == 1 || n == 4) && h == draw(hot, {}, i);
        ++seen[size_t(h)];
    }
    double total = 0;
    for (const float v : base) total += std::exp(double(v));
    for (size_t i = 0; i < base.size(); ++i)
        ok = ok && std::abs(double(seen[i]) / draws - std::exp(double(base[i])) / total) < 0.012;  // about 5 sigma
    if (ok) std::puts("Sampling: greedy, top-k, top-p, penalty and distribution PASS");
    return ok;
}

bool test_vulkan_model(extensa::ops::VkIgpuNvfp4& gpu, const char* model_dir, const char* token_file, uint32_t slots,
                       uint32_t generate) {
    std::string err;
    auto fail = [&](const char* what) {
        std::fprintf(stderr, "%s: %s\n", what, err.c_str());
        return false;
    };
    std::vector<int32_t> tokens;
    std::ifstream file(token_file);
    for (int32_t t; file >> t;) tokens.push_back(t);
    constexpr uint32_t most = extensa::models::qwen4_moe::VkLayers::kMaxContext;
    if (tokens.size() < 2 || tokens.size() + generate > most) return fail("Expected 2 to 262144 token IDs");
    const uint32_t context = std::max(S::kIdxBudget, uint32_t(tokens.size() + generate + 3) / 4 * 4);

    Model model;
    auto start = Clock::now();
    if (!model.init(gpu, model_dir, slots, err, {context, 2, 2})) return fail("Model init failed");
    std::printf("Loaded in %.1f s, VRAM %.0f MiB with %u expert slots\n", seconds(start),
                double(model.layers().vram_bytes()) / (1 << 20), slots);
    constexpr uint32_t scored = 256;  // tokens per window when every row of logits is needed
    std::vector<float> logits(size_t(scored) * S::kVocabSize), last_row;

    auto run = [&](uint32_t window, size_t count) {
        model.reset();
        Score total, part;
        auto last = model.layers().cache_stats();
        double part_time = 0;
        for (size_t pos = 0; pos < count;) {
            const size_t n = std::min<size_t>(window, count - pos);
            const auto out = std::span(logits).first(n * S::kVocabSize);
            const auto begin = Clock::now();
            if (!model.forward(std::span<const int32_t>(tokens).subspan(pos, n), out, err)) return fail("Forward failed");
            part_time += seconds(begin);
            for (size_t t = 0; t < n && pos + t + 1 < tokens.size(); ++t) {
                part.add(out.subspan(t * S::kVocabSize, S::kVocabSize), tokens[pos + t + 1]);
                total.add(out.subspan(t * S::kVocabSize, S::kVocabSize), tokens[pos + t + 1]);
            }
            pos += n;
            if (pos == tokens.size()) last_row.assign(out.end() - S::kVocabSize, out.end());
            if (pos % 256 == 0 || pos == count) {
                const auto now = model.layers().cache_stats();
                const uint64_t lookups = now.lookups - last.lookups, misses = now.misses - last.misses;
                const uint32_t done = std::max(part.count, 1u);
                std::printf("  to %4zu: loss %.3f top1 %.1f%% | %.1f ms/token | VRAM hits %.1f%%, %.1f misses/token, "
                            "%.2f ms reading per miss\n", pos, part.loss / done, 100.0 * part.top1 / done,
                            1e3 * part_time / done, 100.0 * double(lookups - misses) / double(lookups),
                            double(misses) / done, misses ? (now.load_ms - last.load_ms) / double(misses) : 0.0);
                last = now;
                part = {};
                part_time = 0;
            }
        }
        std::printf("window=%u tokens=%zu loss %.4f perplexity %.2f top1 %.1f%%\n", window, count,
                    total.loss / total.count, std::exp(total.loss / total.count), 100.0 * total.top1 / total.count);
        return std::isfinite(total.loss);
    };
    if (!run(scored, tokens.size()) || !run(1, std::min<size_t>(tokens.size(), 256))) return false;

    const std::span<const int32_t> all(tokens);
    const auto feed = [&](std::span<const int32_t> part, std::span<float> out = {}) {
        for (size_t pos = 0; pos < part.size(); pos += Model::max_window()) {
            const size_t n = std::min<size_t>(Model::max_window(), part.size() - pos);
            if (!model.forward(part.subspan(pos, n), pos + n == part.size() ? out : std::span<float>{}, err)) return false;
        }
        return true;
    };
    const auto one = std::span(logits).first(S::kVocabSize);
    model.reset();
    start = Clock::now();
    if (!feed(all, one)) return fail("Longest windows failed");
    const double speed = double(tokens.size()) / seconds(start);
    double worst = 0;
    for (size_t i = 0; i < one.size(); ++i) worst = std::max(worst, std::abs(double(one[i]) - last_row[i]));
    std::printf("window=%u: %.1f tokens/s, last logits differ by %.3g from window=%u\n", Model::max_window(), speed, worst, scored);
    if (!(worst < 0.01)) return fail("The window size changes the result");

    // Bring back a saved state after unrelated text and compare the next logits.
    if (const size_t half = tokens.size() / 2, n = std::min<size_t>(scored, tokens.size() - half); half >= 32) {
        std::vector<float> want(n * S::kVocabSize), got(want.size());
        model.reset();
        std::string unused;
        const bool rejected = !model.save(0, unused) && !model.restore(0, unused) && !model.save(2, unused);
        if (!feed(all.first(half)) || !model.save(0, err) || !model.forward(all.subspan(half, n), want, err)) return fail("Snapshot failed");
        model.reset();
        start = Clock::now();
        if (!feed(all.last(half / 2)) || !model.save(1, err) || !model.restore(0, err)) return fail("Restore failed");
        const bool position = model.position() == half;
        if (!model.forward(all.subspan(half, n), got, err)) return fail("Forward after restore failed");
        if (!rejected || !position || got != want) return fail("Restored state differs");
        // Snapshot 1 now extends snapshot 0 in the same bank. Leaving from
        // snapshot 0 again must not disturb it.
        if (!model.save(1, err) || !model.forward(all.first(n), want, err) || !model.restore(0, err) ||
            !model.forward(all.first(n), {}, err) || !feed(all.first(half / 2)) || !model.has_snapshot(1) ||
            !model.restore(1, err) || !model.forward(all.first(n), got, err)) return fail("Branching failed");
        if (got != want) return fail("Another branch changed a snapshot");
        // A fresh sequence recycles the bank of snapshot 0 only.
        model.reset();
        if (!model.forward(all.first(n), {}, err) || model.has_snapshot(0) || !model.has_snapshot(1) ||
            model.restore(0, unused) || !model.restore(1, err) || !model.forward(all.first(n), got, err) || got != want)
            return fail("Recycling a bank failed");
        start = Clock::now();
        for (uint32_t i = 0; i < 20; ++i)
            if (!model.save(1, err) || !model.restore(1, err)) return fail("Snapshot copy failed");
        std::printf("Snapshot at %zu tokens: bit-exact PASS, %.2f ms per copy of %.1f MiB\n", half, 1e3 * seconds(start) / 40,
                    double(extensa::models::qwen4_moe::VkLayers::snapshot_bytes()) / (1 << 20));
    }

    // The profile file. A used cache refuses a valid profile with an error, and
    // an unreadable one is skipped without any.
    {
        namespace fs = std::filesystem;
        const fs::path path = fs::temp_directory_path() / ("extensa-vk-profile-" + std::to_string(std::random_device{}()));
        std::string first, second;
        const bool missing = !model.load_expert_profile(path, first) && first.empty();
        const bool saved = model.save_expert_profile(path, err) && model.save_expert_profile(path, err);
        const bool valid = !model.load_expert_profile(path, first) && !first.empty();
        std::error_code ec;
        fs::resize_file(path, 1000, ec);
        const bool torn = !ec && !model.load_expert_profile(path, second) && second.empty();
        fs::remove(path, ec);
        if (!missing || !saved || !valid || !torn) return fail("Expert profile file failed");
        std::printf("Expert profile file PASS\n");
    }

    if (generate) {
        model.reset();
        if (!feed(all, one)) return fail("Prompt failed");
        std::printf("generated:");
        start = Clock::now();
        uint32_t made = 0;
        for (; made < generate; ++made) {
            const int32_t next = int32_t(std::max_element(one.begin(), one.end()) - one.begin());
            std::printf(" %d", next);
            if (next == S::kEotTokenId || next == S::kEosTokenId) break;
            if (!model.forward(std::span(&next, 1), one, err)) return fail("Generation failed");
        }
        std::printf("\ngeneration: %.1f ms/token\n", 1e3 * seconds(start) / std::max(made, 1u));
    }
    return true;
}
