#include "tinyllm/engine/ops.h"

#include "tinyllm/common/thread_pool.h"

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

namespace {

// Bloque de R filas × O salidas con R·O acumuladores independientes (register tiling).
// Cada acumulador suma x[r][k] · W[o][k] para k = 0, 1, ..., in − 1 en ese orden y después el
// sesgo, igual que linear_reference: el resultado es idéntico bit a bit. Lo que cambia es que el
// procesador avanza R·O cadenas de sumas a la vez en lugar de esperar a cada suma (~4 ciclos), y
// cada peso leído se usa en R filas.
template <int R, int O>
void linear_tile(const float* x, const float* W, const float* bias, float* y, int r, int o, int in, int out) {
    float acc[R][O] = {};
    const float* xr[R];
    const float* wo[O];
    for (int i = 0; i < R; ++i) xr[i] = x + static_cast<std::size_t>(r + i) * in;
    for (int j = 0; j < O; ++j) wo[j] = W + static_cast<std::size_t>(o + j) * in;
    for (int k = 0; k < in; ++k) {
        float xv[R];
        for (int i = 0; i < R; ++i) xv[i] = xr[i][k];
        for (int j = 0; j < O; ++j) {
            const float w = wo[j][k];
            for (int i = 0; i < R; ++i) acc[i][j] += xv[i] * w;
        }
    }
    for (int i = 0; i < R; ++i) {
        float* yr = y + static_cast<std::size_t>(r + i) * out;
        for (int j = 0; j < O; ++j) yr[o + j] = bias ? acc[i][j] + bias[o + j] : acc[i][j];
    }
}

constexpr int kTileRows = 4, kTileOuts = 4;

template <int R>
void linear_row_block(const float* x, const float* W, const float* bias, float* y, int r, int in, int out, int o0,
                      int o1) {
    int o = o0;
    for (; o + kTileOuts <= o1; o += kTileOuts) linear_tile<R, kTileOuts>(x, W, bias, y, r, o, in, out);
    for (; o < o1; ++o) linear_tile<R, 1>(x, W, bias, y, r, o, in, out);
}

// Todas las filas, salidas [o0, o1): bloques de 4 filas y luego las que sobran de a una.
void linear_outputs(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out, int o0,
                    int o1) {
    int r = 0;
    for (; r + kTileRows <= rows; r += kTileRows) linear_row_block<kTileRows>(x, W, bias, y, r, in, out, o0, o1);
    for (; r < rows; ++r) linear_row_block<1>(x, W, bias, y, r, in, out, o0, o1);
}

}  // namespace

void linear(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out, ThreadPool* pool) {
    require(rows >= 0 && in > 0 && out > 0, "linear", "dimensiones inválidas");
    if (!pool || pool->num_threads() == 1) {
        linear_outputs(x, W, bias, y, rows, in, out, 0, out);
        return;
    }
    // Cada hilo calcula un rango de salidas para todas las filas: sirve también al decode (una
    // fila) y cada salida la suma un solo hilo en el mismo orden, así que el resultado no depende
    // del número de hilos. Rangos en múltiplos de 16 floats (64 B): dos hilos no escriben en la
    // misma línea de caché de y salvo en los bordes de fila.
    constexpr int kChunk = 16;
    const int blocks = (out + kChunk - 1) / kChunk;
    pool->parallel_for(0, static_cast<std::size_t>(blocks), [&](std::size_t b0, std::size_t b1) {
        linear_outputs(x, W, bias, y, rows, in, out, static_cast<int>(b0) * kChunk,
                       std::min(out, static_cast<int>(b1) * kChunk));
    });
}

void linear_reference(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out) {
    require(rows >= 0 && in > 0 && out > 0, "linear_reference", "dimensiones inválidas");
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

void update_conv_history(float* history, const float* x, int rows, int d, int width) {
    require(rows >= 1 && d > 0 && width > 0, "update_conv_history", "dimensiones inválidas");
    const int past = width - 1;
    for (int r = 0; r < past; ++r) {
        const int s = rows + r;  // posición en [history; x]
        const float* src = s < past ? history + static_cast<std::size_t>(s) * d : x + static_cast<std::size_t>(s - past) * d;
        std::copy(src, src + d, history + static_cast<std::size_t>(r) * d);  // src va después de r: no se pisa
    }
}

void store_kv(const float* qkv, int rows, int d, float* k_cache, float* v_cache, int first_pos) {
    require(rows >= 0 && d > 0 && first_pos >= 0, "store_kv", "dimensiones inválidas");
    for (int i = 0; i < rows; ++i) {
        const float* row = qkv + static_cast<std::size_t>(i) * 3 * d;
        const std::size_t dst = static_cast<std::size_t>(first_pos + i) * d;
        std::copy(row + d, row + 2 * d, k_cache + dst);
        std::copy(row + 2 * d, row + 3 * d, v_cache + dst);
    }
}

namespace {

// Una consulta i y una cabeza h. scores: búfer de al menos n_keys floats, propio del hilo.
void attend_one(const float* q, int q_stride, const float* k, const float* v, int kv_stride, float* out,
                int out_stride, const AttentionShape& s, float scale, int i, int h, float* scores) {
    const int pos = s.first_query_pos + i;
    const int first_key = s.window > 0 ? std::max(0, pos - s.window + 1) : 0;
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

}  // namespace

void attention(const float* q, int q_stride, const float* k, const float* v, int kv_stride,
               float* out, int out_stride, const AttentionShape& s, ThreadPool* pool) {
    require(s.n_queries >= 0 && s.n_heads > 0 && s.head_dim > 0 && s.first_query_pos >= 0 && s.window >= 0,
            "attention", "dimensiones inválidas");
    require(s.first_query_pos + s.n_queries <= s.n_keys, "attention",
            "las consultas llegan a la posición " + std::to_string(s.first_query_pos + s.n_queries - 1) +
                " pero solo hay " + std::to_string(s.n_keys) + " claves");
    const int width = s.n_heads * s.head_dim;
    require(q_stride >= width && kv_stride >= width && out_stride >= width, "attention",
            "un paso entre filas es menor que n_heads · head_dim");

    const float scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
    // Consulta por consulta: la matriz completa de puntuaciones (N × N por cabeza) no se guarda.
    // Cada par (consulta, cabeza) es independiente y lo calcula un solo hilo, siempre igual.
    const auto run = [&](std::size_t p0, std::size_t p1) {
        std::vector<float> scores(static_cast<std::size_t>(std::max(s.n_keys, 1)));
        for (std::size_t p = p0; p < p1; ++p) {
            attend_one(q, q_stride, k, v, kv_stride, out, out_stride, s, scale, static_cast<int>(p) / s.n_heads,
                       static_cast<int>(p) % s.n_heads, scores.data());
        }
    };
    const std::size_t pairs = static_cast<std::size_t>(s.n_queries) * s.n_heads;
    if (!pool || pool->num_threads() == 1) {
        run(0, pairs);
    } else {
        pool->parallel_for(0, pairs, run);
    }
}

// ---- Decode en lote: las funciones de arriba, fila por fila (etapa 6) ----------------------------

void embed_rows(const int* tokens, const int* pos, int rows, const float* tok_emb, int vocab_size,
                const float* pos_emb, int max_positions, int d, float* x) {
    for (int i = 0; i < rows; ++i)
        embed(tokens + i, 1, pos[i], tok_emb, vocab_size, pos_emb, max_positions, d, x + static_cast<std::size_t>(i) * d);
}

void causal_conv1d_rows(const float* x, const float* const* history, const float* w, const float* b, float* y,
                        int rows, int d, int width) {
    for (int i = 0; i < rows; ++i) {
        const std::size_t off = static_cast<std::size_t>(i) * d;
        causal_conv1d(x + off, history[i], w, b, y + off, 1, d, width);
    }
}

void update_conv_history_rows(float* const* history, const float* x, int rows, int d, int width) {
    for (int i = 0; i < rows; ++i) update_conv_history(history[i], x + static_cast<std::size_t>(i) * d, 1, d, width);
}

void store_kv_rows(const float* qkv, int rows, int d, float* const* k_cache, float* const* v_cache, const int* pos) {
    for (int i = 0; i < rows; ++i) store_kv(qkv + static_cast<std::size_t>(i) * 3 * d, 1, d, k_cache[i], v_cache[i], pos[i]);
}

void attention_rows(const float* q, int q_stride, const float* const* k, const float* const* v, int kv_stride,
                    float* out, int out_stride, const int* pos, int rows, int n_heads, int head_dim, int window) {
    for (int i = 0; i < rows; ++i)
        attention(q + static_cast<std::size_t>(i) * q_stride, q_stride, k[i], v[i], kv_stride,
                  out + static_cast<std::size_t>(i) * out_stride, out_stride, {1, pos[i] + 1, pos[i], n_heads, head_dim, window});
}

}  // namespace tinyllm::engine::cpu
