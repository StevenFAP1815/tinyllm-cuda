#include "tinyllm/engine/engine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

#include "tinyllm/engine/ops.h"

namespace tinyllm::engine {
namespace {

std::size_t rows_of(int rows, int width) { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(width); }

}  // namespace

// ---- KvCache --------------------------------------------------------------------------------

KvCache::KvCache(const ModelConfig& config)
    : config_((config.validate(), config)),  // validar antes de reservar
      k_({static_cast<std::size_t>(config.n_layers), rows_of(config.max_seq_len, config.d_model)}),
      v_({static_cast<std::size_t>(config.n_layers), rows_of(config.max_seq_len, config.d_model)}),
      conv_({static_cast<std::size_t>(config.n_layers), rows_of(config.conv_width - 1, config.d_model)}) {}

float* KvCache::k(int layer) { return k_.data() + layer * kv_layer_floats(); }
float* KvCache::v(int layer) { return v_.data() + layer * kv_layer_floats(); }
float* KvCache::conv_history(int layer) { return conv_.data() + layer * conv_layer_floats(); }
const float* KvCache::k(int layer) const { return k_.data() + layer * kv_layer_floats(); }
const float* KvCache::v(int layer) const { return v_.data() + layer * kv_layer_floats(); }
const float* KvCache::conv_history(int layer) const { return conv_.data() + layer * conv_layer_floats(); }

void KvCache::reset() {
    pos_ = 0;
    conv_.fill(0.0f);  // K y V no hace falta borrarlos: solo se leen las posiciones < pos
}

int argmax(const float* values, int n) {
    if (n <= 0) throw std::invalid_argument("argmax: n debe ser > 0");
    int best = 0;
    for (int i = 1; i < n; ++i)
        if (values[i] > values[best]) best = i;  // '>' estricto: ante un empate gana el primero
    return best;
}

// ---- CpuEngine ------------------------------------------------------------------------------

CpuEngine::CpuEngine(const ModelWeights& weights, ThreadPool* pool)
    : weights_(weights),
      pool_(pool),
      config_(weights.config()),
      x_({rows_of(config_.max_seq_len, config_.d_model)}),
      normed_({rows_of(config_.max_seq_len, config_.d_model)}),
      tmp_({rows_of(config_.max_seq_len, config_.d_model)}),
      qkv_({rows_of(config_.max_seq_len, 3 * config_.d_model)}),
      attn_({rows_of(config_.max_seq_len, config_.d_model)}),
      hidden_({rows_of(config_.max_seq_len, config_.d_ff())}),
      logits_({static_cast<std::size_t>(config_.vocab_size)}) {}

void CpuEngine::check_cache(const KvCache& cache) const {
    const ModelConfig& c = cache.config();
    if (c.n_layers != config_.n_layers || c.d_model != config_.d_model || c.max_seq_len != config_.max_seq_len ||
        c.conv_width != config_.conv_width) {
        throw std::invalid_argument("la caché es de otra configuración (" + c.to_string() + ")");
    }
}

const float* CpuEngine::prefill(const int* tokens, int n, KvCache& cache) {
    check_cache(cache);
    if (cache.pos() != 0) throw std::invalid_argument("prefill: la caché no está vacía (usar reset())");
    if (n < 1 || n > config_.max_seq_len) {
        throw std::invalid_argument("prefill: el prompt tiene " + std::to_string(n) + " tokens y el contexto admite 1.." +
                                    std::to_string(config_.max_seq_len));
    }
    return forward(tokens, n, cache);
}

const float* CpuEngine::decode_step(int token, KvCache& cache) {
    check_cache(cache);
    if (cache.full()) throw std::runtime_error("decode: la caché está llena (" + std::to_string(cache.capacity()) + " posiciones)");
    return forward(&token, 1, cache);
}

std::vector<int> CpuEngine::generate_greedy(const std::vector<int>& prompt, int n_new) {
    KvCache cache(config_);
    const float* logits = prefill(prompt.data(), static_cast<int>(prompt.size()), cache);
    return continue_greedy(cache, logits, n_new);
}

std::vector<int> CpuEngine::continue_greedy(KvCache& cache, const float* logits, int n_new) {
    check_cache(cache);
    std::vector<int> out;
    for (int i = 0; i < n_new; ++i) {
        const int token = argmax(logits, config_.vocab_size);
        out.push_back(token);
        if (cache.full()) break;  // el último token se devuelve aunque ya no quepa en la caché
        logits = decode_step(token, cache);
    }
    return out;
}

const float* CpuEngine::forward(const int* tokens, int n, KvCache& cache) {
    namespace ops = cpu;
    const ModelConfig& c = config_;
    const int d = c.d_model, pos = cache.pos(), past = c.conv_width - 1;
    const std::size_t nd = rows_of(n, d);
    float *x = x_.data(), *normed = normed_.data(), *tmp = tmp_.data();
    float *qkv = qkv_.data(), *attn = attn_.data(), *hidden = hidden_.data();

    ops::embed(tokens, n, pos, weights_.tok_emb(), c.vocab_size, weights_.pos_emb(), c.max_seq_len, d, x);

    for (int l = 0; l < c.n_layers; ++l) {
        const LayerWeights w = weights_.layer(l);

        // h = x + CausalConv1d(LN1(x))
        ops::layernorm(x, w.ln1_w, w.ln1_b, normed, n, d, c.layernorm_eps);
        float* history = cache.conv_history(l);
        ops::causal_conv1d(normed, history, w.conv_w, w.conv_b, tmp, n, d, c.conv_width);
        // Nueva historia: las últimas `past` filas de [historia, normed]. La fila r sale de la
        // posición n + r de esa concatenación; se recorre hacia adelante porque n + r > r y
        // nunca se lee una fila ya sobrescrita.
        for (int r = 0; r < past; ++r) {
            const int s = n + r;
            const float* src = s < past ? history + rows_of(s, d) : normed + rows_of(s - past, d);
            std::memmove(history + rows_of(r, d), src, sizeof(float) * d);
        }
        ops::add(x, tmp, nd);

        // h = h + Attn(LN2(h)): K y V nuevos a la caché, la atención lee todo el prefijo.
        ops::layernorm(x, w.ln2_w, w.ln2_b, normed, n, d, c.layernorm_eps);
        ops::linear(normed, w.qkv_w, w.qkv_b, qkv, n, d, 3 * d, pool_);
        for (int i = 0; i < n; ++i) {
            const float* row = qkv + rows_of(i, 3 * d);
            std::memcpy(cache.k(l) + rows_of(pos + i, d), row + d, sizeof(float) * d);
            std::memcpy(cache.v(l) + rows_of(pos + i, d), row + 2 * d, sizeof(float) * d);
        }
        ops::attention(qkv, 3 * d, cache.k(l), cache.v(l), d, attn, d,
                       {n, pos + n, pos, c.n_heads, c.head_dim, c.window}, pool_);
        ops::linear(attn, w.proj_w, w.proj_b, tmp, n, d, d, pool_);
        ops::add(x, tmp, nd);

        // x = h + MLP(LN3(h))
        ops::layernorm(x, w.ln3_w, w.ln3_b, normed, n, d, c.layernorm_eps);
        ops::linear(normed, w.fc1_w, w.fc1_b, hidden, n, d, c.d_ff(), pool_);
        ops::gelu(hidden, rows_of(n, c.d_ff()));
        ops::linear(hidden, w.fc2_w, w.fc2_b, tmp, n, c.d_ff(), d, pool_);
        ops::add(x, tmp, nd);
    }
    cache.advance(n);

    // Solo la última posición necesita logits: LN final y la lineal atada al embedding.
    const float* last = x + rows_of(n - 1, d);
    ops::layernorm(last, weights_.ln_f_w(), weights_.ln_f_b(), normed, 1, d, c.layernorm_eps);
    ops::linear(normed, weights_.tok_emb(), nullptr, logits_.data(), 1, d, c.vocab_size, pool_);
    return logits_.data();
}

}  // namespace tinyllm::engine
