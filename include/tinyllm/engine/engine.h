#pragma once

#include <cstddef>
#include <vector>

#include "tinyllm/common/model_config.h"
#include "tinyllm/common/tensor.h"
#include "tinyllm/common/thread_pool.h"
#include "tinyllm/engine/weights.h"

namespace tinyllm::engine {

class KvCache {
public:
    explicit KvCache(const ModelConfig& config);

    const ModelConfig& config() const { return config_; }
    int pos() const { return pos_; }
    int capacity() const { return config_.max_seq_len; }
    bool full() const { return pos_ >= capacity(); }
    std::size_t bytes() const { return k_.bytes() + v_.bytes() + conv_.bytes(); }

    float* k(int layer);
    float* v(int layer);
    float* conv_history(int layer);
    const float* k(int layer) const;
    const float* v(int layer) const;
    const float* conv_history(int layer) const;

    void advance(int n) { pos_ += n; }
    void reset();

private:
    std::size_t kv_layer_floats() const { return static_cast<std::size_t>(config_.max_seq_len) * config_.d_model; }
    std::size_t conv_layer_floats() const { return static_cast<std::size_t>(config_.conv_width - 1) * config_.d_model; }

    ModelConfig config_;
    Tensor<float> k_, v_, conv_;
    int pos_ = 0;
};

int argmax(const float* values, int n);

class CpuEngine {
public:
    using Cache = KvCache;

    explicit CpuEngine(const ModelWeights& weights, ThreadPool* pool = nullptr);

    const ModelConfig& config() const { return config_; }

    const float* prefill(const int* tokens, int n, KvCache& cache);

    const float* decode_step(int token, KvCache& cache);

    std::vector<int> generate_greedy(const std::vector<int>& prompt, int n_new);

    std::vector<int> continue_greedy(KvCache& cache, const float* logits, int n_new);

private:
    const float* forward(const int* tokens, int n, KvCache& cache);
    void check_cache(const KvCache& cache) const;

    const ModelWeights& weights_;
    ThreadPool* pool_;
    ModelConfig config_;
    Tensor<float> x_, normed_, tmp_, qkv_, attn_, hidden_, logits_;
};

}
