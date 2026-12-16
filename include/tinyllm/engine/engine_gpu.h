#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "tinyllm/common/model_config.h"
#include "tinyllm/engine/weights.h"

namespace tinyllm::engine {

class GpuKvCache {
public:
    explicit GpuKvCache(const ModelConfig& config);
    ~GpuKvCache();
    GpuKvCache(GpuKvCache&&) noexcept;
    GpuKvCache& operator=(GpuKvCache&&) noexcept;

    const ModelConfig& config() const { return config_; }
    int pos() const { return pos_; }
    int capacity() const { return config_.max_seq_len; }
    bool full() const { return pos_ >= capacity(); }
    std::size_t bytes() const;

    float* k(int layer);
    float* v(int layer);
    float* conv_history(int layer);

    void advance(int n) { pos_ += n; }
    void reset();

private:
    struct Buffers;
    ModelConfig config_;
    std::unique_ptr<Buffers> buffers_;
    int pos_ = 0;
};

enum class GpuKernels { naive, optimized };

class GpuEngine {
public:
    using Cache = GpuKvCache;

    explicit GpuEngine(const ModelWeights& weights, GpuKernels kernels = GpuKernels::optimized);
    ~GpuEngine();
    GpuEngine(const GpuEngine&) = delete;
    GpuEngine& operator=(const GpuEngine&) = delete;

    const ModelConfig& config() const { return config_; }
    GpuKernels kernels() const { return kernels_; }
    std::size_t weight_bytes() const;

    const float* prefill(const int* tokens, int n, GpuKvCache& cache);
    const float* decode_step(int token, GpuKvCache& cache);
    std::vector<int> generate_greedy(const std::vector<int>& prompt, int n_new);
    std::vector<int> continue_greedy(GpuKvCache& cache, const float* logits, int n_new);
    const float* device_logits() const;

    const float* decode_batch(const int* tokens, GpuKvCache* const* caches, int rows);

private:
    struct Buffers;
    const float* forward(const int* tokens, int n, GpuKvCache& cache);
    void check_cache(const GpuKvCache& cache) const;

    ModelConfig config_;
    GpuKernels kernels_;
    WeightsLayout layout_;
    std::unique_ptr<Buffers> buffers_;
    std::vector<float> host_logits_;
};

}
