#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace tinyllm {

struct ModelConfig {
    int vocab_size = 1024;
    int d_model = 256;
    int n_layers = 6;
    int n_heads = 4;
    int head_dim = 64;
    int max_seq_len = 256;
    int conv_width = 4;
    int window = 0;
    float layernorm_eps = 1e-5f;

    int d_ff() const { return 4 * d_model; }
    bool sliding_window() const { return window > 0; }

    void validate() const;

    std::int64_t num_parameters() const;

    std::size_t kv_cache_bytes(int batch, int seq_len) const;

    std::string to_string() const;

    static ModelConfig trained();
    static ModelConfig scale(int d_model, int n_layers, int max_seq_len, int window = 0);
};

}
