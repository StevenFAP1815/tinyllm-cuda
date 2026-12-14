#include "tinyllm/engine/ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tinyllm::engine::cpu {
namespace {

void require(bool ok, const char* op, const std::string& what) {
    if (!ok) throw std::invalid_argument(std::string(op) + ": " + what);
}

}  // namespace

void embed(const int* tokens, int n, int first_pos, const float* tok_emb, int vocab_size,
           const float* pos_emb, int max_positions, int d, float* x) {
    require(n >= 0 && d > 0 && first_pos >= 0, "embed", "dimensiones inválidas");
    require(first_pos + n <= max_positions, "embed",
            "la posición " + std::to_string(first_pos + n - 1) + " supera el contexto " +
                std::to_string(max_positions));
    for (int i = 0; i < n; ++i) {
        const int t = tokens[i];
        require(t >= 0 && t < vocab_size, "embed", "token " + std::to_string(t) + " fuera del vocabulario");
        const float* te = tok_emb + static_cast<std::size_t>(t) * d;
        const float* pe = pos_emb + static_cast<std::size_t>(first_pos + i) * d;
        float* xi = x + static_cast<std::size_t>(i) * d;
        for (int c = 0; c < d; ++c) xi[c] = te[c] + pe[c];
    }
}

void layernorm(const float* x, const float* w, const float* b, float* y, int rows, int d, float eps) {
    require(rows >= 0 && d > 0, "layernorm", "dimensiones inválidas");
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * d;
        float* yr = y + static_cast<std::size_t>(r) * d;
        // Dos pasadas: E[x²] − E[x]² perdería precisión cuando la media es grande frente a la
        // desviación (cancelación catastrófica).
        float sum = 0.0f;
        for (int c = 0; c < d; ++c) sum += xr[c];
        const float mean = sum / static_cast<float>(d);
        float sq = 0.0f;
        for (int c = 0; c < d; ++c) {
            const float dx = xr[c] - mean;
            sq += dx * dx;
        }
        const float inv_std = 1.0f / std::sqrt(sq / static_cast<float>(d) + eps);
        for (int c = 0; c < d; ++c) yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
    }
}

void linear(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out) {
    require(rows >= 0 && in > 0 && out > 0, "linear", "dimensiones inválidas");
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * in;
        float* yr = y + static_cast<std::size_t>(r) * out;
        for (int o = 0; o < out; ++o) {
            // W es [out, in]: la fila o de W y la fila r de x son contiguas en memoria.
            const float* wo = W + static_cast<std::size_t>(o) * in;
            float acc = 0.0f;
            for (int k = 0; k < in; ++k) acc += xr[k] * wo[k];
            yr[o] = bias ? acc + bias[o] : acc;
        }
    }
}

void gelu(float* x, std::size_t n) {
    constexpr float kInvSqrt2 = 0.70710678118654752f;
    for (std::size_t i = 0; i < n; ++i) x[i] = 0.5f * x[i] * (1.0f + std::erf(x[i] * kInvSqrt2));
}

void add(float* x, const float* y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) x[i] += y[i];
}

void causal_conv1d(const float* x, const float* history, const float* w, const float* b, float* y,
                   int rows, int d, int width) {
    require(rows >= 0 && d > 0 && width > 0, "causal_conv1d", "dimensiones inválidas");
    const int past = width - 1;  // filas anteriores que necesita cada salida
    for (int t = 0; t < rows; ++t) {
        float* yt = y + static_cast<std::size_t>(t) * d;
        for (int c = 0; c < d; ++c) {
            float acc = b[c];
            for (int j = 0; j < width; ++j) {
                const int src = t - past + j;  // fila de entrada; negativa = antes de la fila 0
                float v;
                if (src >= 0) {
                    v = x[static_cast<std::size_t>(src) * d + c];
                } else {
                    v = history ? history[static_cast<std::size_t>(past + src) * d + c] : 0.0f;
                }
                acc += w[static_cast<std::size_t>(c) * width + j] * v;
            }
            yt[c] = acc;
        }
    }
}

void attention(const float* q, int q_stride, const float* k, const float* v, int kv_stride,
               float* out, int out_stride, const AttentionShape& s) {
    require(s.n_queries >= 0 && s.n_heads > 0 && s.head_dim > 0 && s.first_query_pos >= 0 && s.window >= 0,
            "attention", "dimensiones inválidas");
    require(s.first_query_pos + s.n_queries <= s.n_keys, "attention",
            "las consultas llegan a la posición " + std::to_string(s.first_query_pos + s.n_queries - 1) +
                " pero solo hay " + std::to_string(s.n_keys) + " claves");
    const int width = s.n_heads * s.head_dim;
    require(q_stride >= width && kv_stride >= width && out_stride >= width, "attention",
            "un paso entre filas es menor que n_heads · head_dim");

    const float scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
    std::vector<float> scores(static_cast<std::size_t>(std::max(s.n_keys, 1)));
    // Fila por fila: la matriz completa de puntuaciones (N × N por cabeza) no se guarda nunca.
    for (int i = 0; i < s.n_queries; ++i) {
        const int pos = s.first_query_pos + i;
        const int first_key = s.window > 0 ? std::max(0, pos - s.window + 1) : 0;
        for (int h = 0; h < s.n_heads; ++h) {
            const float* qi = q + static_cast<std::size_t>(i) * q_stride + h * s.head_dim;
            float max_score = -INFINITY;
            for (int j = first_key; j <= pos; ++j) {
                const float* kj = k + static_cast<std::size_t>(j) * kv_stride + h * s.head_dim;
                float dot = 0.0f;
                for (int e = 0; e < s.head_dim; ++e) dot += qi[e] * kj[e];
                scores[j] = dot * scale;
                max_score = std::max(max_score, scores[j]);
            }
            // Softmax restando el máximo: exp() nunca desborda y el resultado no cambia.
            float total = 0.0f;
            for (int j = first_key; j <= pos; ++j) {
                scores[j] = std::exp(scores[j] - max_score);
                total += scores[j];
            }
            float* oi = out + static_cast<std::size_t>(i) * out_stride + h * s.head_dim;
            std::fill(oi, oi + s.head_dim, 0.0f);
            for (int j = first_key; j <= pos; ++j) {
                const float p = scores[j] / total;
                const float* vj = v + static_cast<std::size_t>(j) * kv_stride + h * s.head_dim;
                for (int e = 0; e < s.head_dim; ++e) oi[e] += p * vj[e];
            }
        }
    }
}

}  // namespace tinyllm::engine::cpu
