#include "tinyllm/common/model_config.h"

#include <sstream>
#include <stdexcept>

namespace tinyllm {

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::invalid_argument("ModelConfig: " + message);
}

}  // namespace

void ModelConfig::validate() const {
    require(vocab_size > 0, "vocab_size debe ser > 0");
    require(d_model > 0, "d_model debe ser > 0");
    require(n_layers > 0, "n_layers debe ser > 0");
    require(n_heads > 0 && head_dim > 0, "n_heads y head_dim deben ser > 0");
    require(n_heads * head_dim == d_model, "n_heads * head_dim debe ser igual a d_model");
    require(max_seq_len > 0, "max_seq_len debe ser > 0");
    require(conv_width > 0, "conv_width debe ser > 0");
    require(window >= 0, "window debe ser >= 0 (0 = apagada)");
    require(layernorm_eps > 0.0f, "layernorm_eps debe ser > 0");
}

std::int64_t ModelConfig::num_parameters() const {
    const std::int64_t d = d_model, ff = d_ff();
    const std::int64_t embeddings = std::int64_t{vocab_size} * d + std::int64_t{max_seq_len} * d;
    const std::int64_t layernorms = 3 * 2 * d;                 // 3 LN por capa: gamma y beta
    const std::int64_t conv = std::int64_t{conv_width} * d + d;  // filtro depthwise + sesgo
    const std::int64_t attention = 4 * d * d + 4 * d;          // Wq, Wk, Wv, Wo con sesgos
    const std::int64_t mlp = d * ff + ff + ff * d + d;         // d -> 4d -> d con sesgos
    const std::int64_t per_layer = layernorms + conv + attention + mlp;
    const std::int64_t final_ln = 2 * d;
    return embeddings + n_layers * per_layer + final_ln;  // la proyección de salida está atada
}

std::size_t ModelConfig::kv_cache_bytes(int batch, int seq_len) const {
    return 2ull * static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(d_model) * sizeof(float);
}

std::string ModelConfig::to_string() const {
    std::ostringstream os;
    os << "V=" << vocab_size << " d_model=" << d_model << " capas=" << n_layers
       << " cabezas=" << n_heads << "x" << head_dim << " N_max=" << max_seq_len
       << " conv=" << conv_width << " ventana=" << (window > 0 ? std::to_string(window) : "off")
       << " params=" << num_parameters();
    return os.str();
}

ModelConfig ModelConfig::trained() { return ModelConfig{}; }

ModelConfig ModelConfig::scale(int d_model, int n_layers, int max_seq_len, int window) {
    ModelConfig c;
    c.d_model = d_model;
    c.n_layers = n_layers;
    c.head_dim = 64;
    c.n_heads = d_model / c.head_dim;
    c.max_seq_len = max_seq_len;
    c.window = window;
    c.validate();
    return c;
}

}  // namespace tinyllm
