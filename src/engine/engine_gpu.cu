// Motor de inferencia en GPU (4.2, ADR-025). El forward es el de engine_cpu.cpp línea por línea,
// con gpu:: en lugar de cpu:: y punteros de la GPU; ver allí el significado de cada paso.
//
// Todo se lanza en el stream por defecto, así que los kernels se ejecutan en orden sin
// sincronizar entre ellos. La única espera del host es la copia final de los logits: cudaMemcpy
// de la GPU al host espera a que terminen todos los kernels anteriores y devuelve, además, el
// error de cualquiera de ellos que haya fallado durante la ejecución.

// La biblioteca estándar y las cabeceras del proyecto van antes que cuda_compat.h (ADR-019).
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyllm/engine/engine.h"  // argmax
#include "tinyllm/engine/engine_gpu.h"

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"
#include "tinyllm/common/nvtx.h"
#include "tinyllm/engine/ops_gpu.h"

namespace tinyllm::engine {
namespace {

std::size_t rows_of(int rows, int width) { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(width); }

}  // namespace

// ---- GpuKvCache ---------------------------------------------------------------------------------

struct GpuKvCache::Buffers {
    DeviceBuffer<float> k, v, conv;
};

GpuKvCache::GpuKvCache(const ModelConfig& config) : config_((config.validate(), config)) {
    const std::size_t layers = static_cast<std::size_t>(config_.n_layers);
    buffers_ = std::make_unique<Buffers>();
    buffers_->k = DeviceBuffer<float>(layers * rows_of(config_.max_seq_len, config_.d_model));
    buffers_->v = DeviceBuffer<float>(layers * rows_of(config_.max_seq_len, config_.d_model));
    buffers_->conv = DeviceBuffer<float>(layers * rows_of(config_.conv_width - 1, config_.d_model));
    reset();
}

GpuKvCache::~GpuKvCache() = default;
GpuKvCache::GpuKvCache(GpuKvCache&&) noexcept = default;
GpuKvCache& GpuKvCache::operator=(GpuKvCache&&) noexcept = default;

std::size_t GpuKvCache::bytes() const { return buffers_->k.bytes() + buffers_->v.bytes() + buffers_->conv.bytes(); }

float* GpuKvCache::k(int layer) { return buffers_->k.get() + layer * rows_of(config_.max_seq_len, config_.d_model); }
float* GpuKvCache::v(int layer) { return buffers_->v.get() + layer * rows_of(config_.max_seq_len, config_.d_model); }
float* GpuKvCache::conv_history(int layer) {
    return buffers_->conv.get() + layer * rows_of(config_.conv_width - 1, config_.d_model);
}

void GpuKvCache::reset() {
    pos_ = 0;
    // K y V no se borran (solo se leen las posiciones < pos); la historia empieza en ceros.
    if (buffers_->conv.bytes() > 0) TINYLLM_CUDA_CHECK(cudaMemset(buffers_->conv.get(), 0, buffers_->conv.bytes()));
}

// ---- GpuEngine ----------------------------------------------------------------------------------

// Pesos (un solo búfer, el orden de weights.bin) y búferes de trabajo de max_seq_len filas, los
// mismos que CpuEngine.
struct GpuEngine::Buffers {
    DeviceBuffer<float> weights;
    DeviceBuffer<int> tokens;
    DeviceBuffer<float> x, normed, tmp, qkv, attn, hidden, logits;
    DeviceBuffer<float> attn_workspace;  // parciales de la atención split-K (ADR-029)
    // Decode en lote (ADR-032): posiciones, tablas de punteros por capa y fila, logits [filas, V] y
    // parciales de la atención. Crecen solo cuando llega un lote más grande que los anteriores.
    DeviceBuffer<int> batch_pos;
    DeviceBuffer<float*> batch_ptrs;
    DeviceBuffer<float> batch_logits, batch_workspace;
    int batch_capacity = 0;
};

GpuEngine::GpuEngine(const ModelWeights& weights, GpuKernels kernels)
    : config_(weights.config()), kernels_(kernels), layout_(weights.layout()),
      host_logits_(static_cast<std::size_t>(config_.vocab_size)) {
    if (!gpu::available()) throw std::runtime_error("GpuEngine: no hay GPU disponible");
    const int N = config_.max_seq_len, d = config_.d_model;
    buffers_ = std::make_unique<Buffers>();
    Buffers& b = *buffers_;
    b.weights = DeviceBuffer<float>(weights.num_floats());
    b.weights.upload(weights.data(), weights.num_floats());  // la única copia grande: una vez
    b.tokens = DeviceBuffer<int>(static_cast<std::size_t>(N));
    b.x = DeviceBuffer<float>(rows_of(N, d));
    b.normed = DeviceBuffer<float>(rows_of(N, d));
    b.tmp = DeviceBuffer<float>(rows_of(N, d));
    b.qkv = DeviceBuffer<float>(rows_of(N, 3 * d));
    b.attn = DeviceBuffer<float>(rows_of(N, d));
    b.hidden = DeviceBuffer<float>(rows_of(N, config_.d_ff()));
    b.logits = DeviceBuffer<float>(static_cast<std::size_t>(config_.vocab_size));
    // Se reserva una vez para el peor caso (kAttentionSplitMaxQueries consultas que ven todo el
    // contexto): un cudaMalloc dentro del forward sincronizaría la GPU en cada token.
    b.attn_workspace = DeviceBuffer<float>(gpu::attention_split_workspace_floats(
        std::min(gpu::kAttentionSplitMaxQueries, N), config_.n_heads, config_.head_dim, N));
}

GpuEngine::~GpuEngine() = default;

std::size_t GpuEngine::weight_bytes() const { return buffers_->weights.bytes(); }
const float* GpuEngine::device_logits() const { return buffers_->logits.get(); }

void GpuEngine::check_cache(const GpuKvCache& cache) const {
    const ModelConfig& c = cache.config();
    if (c.n_layers != config_.n_layers || c.d_model != config_.d_model || c.max_seq_len != config_.max_seq_len ||
        c.conv_width != config_.conv_width) {
        throw std::invalid_argument("la caché es de otra configuración (" + c.to_string() + ")");
    }
}

const float* GpuEngine::prefill(const int* tokens, int n, GpuKvCache& cache) {
    TINYLLM_NVTX_RANGE("prefill");
    check_cache(cache);
    if (cache.pos() != 0) throw std::invalid_argument("prefill: la caché no está vacía (usar reset())");
    if (n < 1 || n > config_.max_seq_len) {
        throw std::invalid_argument("prefill: el prompt tiene " + std::to_string(n) + " tokens y el contexto admite 1.." +
                                    std::to_string(config_.max_seq_len));
    }
    return forward(tokens, n, cache);
}

const float* GpuEngine::decode_step(int token, GpuKvCache& cache) {
    TINYLLM_NVTX_RANGE("decode");
    check_cache(cache);
    if (cache.full()) throw std::runtime_error("decode: la caché está llena (" + std::to_string(cache.capacity()) + " posiciones)");
    return forward(&token, 1, cache);
}

std::vector<int> GpuEngine::generate_greedy(const std::vector<int>& prompt, int n_new) {
    GpuKvCache cache(config_);
    const float* logits = prefill(prompt.data(), static_cast<int>(prompt.size()), cache);
    return continue_greedy(cache, logits, n_new);
}

std::vector<int> GpuEngine::continue_greedy(GpuKvCache& cache, const float* logits, int n_new) {
    check_cache(cache);
    std::vector<int> out;
    for (int i = 0; i < n_new; ++i) {
        const int token = argmax(logits, config_.vocab_size);  // en el host: el muestreo en GPU es la etapa 5
        out.push_back(token);
        if (cache.full()) break;
        logits = decode_step(token, cache);
    }
    return out;
}

const float* GpuEngine::forward(const int* tokens, int n, GpuKvCache& cache) {
    const ModelConfig& c = config_;
    const int d = c.d_model, pos = cache.pos();
    const std::size_t nd = rows_of(n, d);
    // embed_kernel no puede validar los ids (están en la GPU): se validan aquí, antes de subirlos.
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= c.vocab_size) {
            throw std::invalid_argument("token " + std::to_string(tokens[i]) + " fuera del vocabulario");
        }
    }
    Buffers& b = *buffers_;
    b.tokens.upload(tokens, static_cast<std::size_t>(n));
    const float* W = b.weights.get();
    float *x = b.x.get(), *normed = b.normed.get(), *tmp = b.tmp.get();
    float *qkv = b.qkv.get(), *attn = b.attn.get(), *hidden = b.hidden.get();
    // Las operaciones con versión optimizada son la lineal (4.3a, 4.3b) y la atención (4.3c).
    const bool naive = kernels_ == GpuKernels::naive;
    auto linear = [naive](const float* in_x, const float* w_, const float* bias, float* y, int rows, int in, int out) {
        if (naive) gpu::linear_naive(in_x, w_, bias, y, rows, in, out);
        else gpu::linear(in_x, w_, bias, y, rows, in, out);
    };

    gpu::embed(b.tokens.get(), n, pos, W + layout_.tok_emb(), c.vocab_size, W + layout_.pos_emb(), c.max_seq_len, d, x);

    for (int l = 0; l < c.n_layers; ++l) {
        TINYLLM_NVTX_RANGE("capa");
        const LayerWeights w = layer_weights(layout_, W, l);

        gpu::layernorm(x, w.ln1_w, w.ln1_b, normed, n, d, c.layernorm_eps);
        float* history = cache.conv_history(l);
        gpu::causal_conv1d(normed, history, w.conv_w, w.conv_b, tmp, n, d, c.conv_width);
        gpu::update_conv_history(history, normed, n, d, c.conv_width);  // después de usarla: mismo stream
        gpu::add(x, tmp, nd);

        gpu::layernorm(x, w.ln2_w, w.ln2_b, normed, n, d, c.layernorm_eps);
        linear(normed, w.qkv_w, w.qkv_b, qkv, n, d, 3 * d);
        gpu::store_kv(qkv, n, d, cache.k(l), cache.v(l), pos);
        const gpu::AttentionShape shape{n, pos + n, pos, c.n_heads, c.head_dim, c.window};
        if (naive) gpu::attention_naive(qkv, 3 * d, cache.k(l), cache.v(l), d, attn, d, shape);
        else gpu::attention(qkv, 3 * d, cache.k(l), cache.v(l), d, attn, d, shape, b.attn_workspace.get(), b.attn_workspace.size());
        linear(attn, w.proj_w, w.proj_b, tmp, n, d, d);
        gpu::add(x, tmp, nd);

        gpu::layernorm(x, w.ln3_w, w.ln3_b, normed, n, d, c.layernorm_eps);
        linear(normed, w.fc1_w, w.fc1_b, hidden, n, d, c.d_ff());
        gpu::gelu(hidden, rows_of(n, c.d_ff()));
        linear(hidden, w.fc2_w, w.fc2_b, tmp, n, c.d_ff(), d);
        gpu::add(x, tmp, nd);
    }
    cache.advance(n);

    TINYLLM_NVTX_RANGE("logits");
    const float* last = x + rows_of(n - 1, d);
    gpu::layernorm(last, W + layout_.ln_f_w(), W + layout_.ln_f_b(), normed, 1, d, c.layernorm_eps);
    linear(normed, W + layout_.tok_emb(), nullptr, b.logits.get(), 1, d, c.vocab_size);
    b.logits.download(host_logits_.data(), host_logits_.size());  // espera a toda la cadena
    return host_logits_.data();
}

const float* GpuEngine::decode_batch(const int* tokens, GpuKvCache* const* caches, int rows) {
    TINYLLM_NVTX_RANGE("decode");
    const ModelConfig& c = config_;
    const int d = c.d_model, L = c.n_layers;
    if (rows < 1 || rows > c.max_seq_len) {
        throw std::invalid_argument("decode_batch: " + std::to_string(rows) + " filas; se admiten 1.." +
                                    std::to_string(c.max_seq_len));
    }
    std::vector<int> pos(static_cast<std::size_t>(rows));
    int max_pos = 0;
    for (int i = 0; i < rows; ++i) {
        check_cache(*caches[i]);
        if (caches[i]->full()) throw std::runtime_error("decode_batch: la caché de la fila " + std::to_string(i) + " está llena");
        if (tokens[i] < 0 || tokens[i] >= c.vocab_size) {
            throw std::invalid_argument("token " + std::to_string(tokens[i]) + " fuera del vocabulario");
        }
        pos[i] = caches[i]->pos();
        max_pos = std::max(max_pos, pos[i]);
    }
    Buffers& b = *buffers_;
    if (rows > b.batch_capacity) {  // reservar para este tamaño de lote y el contexto completo
        b.batch_pos = DeviceBuffer<int>(static_cast<std::size_t>(rows));
        b.batch_ptrs = DeviceBuffer<float*>(static_cast<std::size_t>(L) * 3 * rows);
        b.batch_logits = DeviceBuffer<float>(rows_of(rows, c.vocab_size));
        b.batch_workspace = DeviceBuffer<float>(
            gpu::attention_split_workspace_floats(rows, c.n_heads, c.head_dim, c.max_seq_len));
        b.batch_capacity = rows;
    }
    // Tabla de punteros: para la capa l, [K de cada fila][V de cada fila][historia de cada fila].
    std::vector<float*> table(static_cast<std::size_t>(L) * 3 * rows);
    for (int l = 0; l < L; ++l)
        for (int i = 0; i < rows; ++i) {
            table[(static_cast<std::size_t>(l) * 3 + 0) * rows + i] = caches[i]->k(l);
            table[(static_cast<std::size_t>(l) * 3 + 1) * rows + i] = caches[i]->v(l);
            table[(static_cast<std::size_t>(l) * 3 + 2) * rows + i] = caches[i]->conv_history(l);
        }
    b.tokens.upload(tokens, static_cast<std::size_t>(rows));
    b.batch_pos.upload(pos.data(), pos.size());
    b.batch_ptrs.upload(table.data(), table.size());

    const float* W = b.weights.get();
    float *x = b.x.get(), *normed = b.normed.get(), *tmp = b.tmp.get();
    float *qkv = b.qkv.get(), *attn = b.attn.get(), *hidden = b.hidden.get();
    const std::size_t nd = rows_of(rows, d);
    const bool naive = kernels_ == GpuKernels::naive;
    auto linear = [naive](const float* in_x, const float* w_, const float* bias, float* y, int n_rows, int in, int out) {
        if (naive) gpu::linear_naive(in_x, w_, bias, y, n_rows, in, out);
        else gpu::linear(in_x, w_, bias, y, n_rows, in, out);
    };

    gpu::embed_rows(b.tokens.get(), b.batch_pos.get(), rows, W + layout_.tok_emb(), c.vocab_size, W + layout_.pos_emb(),
                    d, x);
    for (int l = 0; l < L; ++l) {
        TINYLLM_NVTX_RANGE("capa");
        const LayerWeights w = layer_weights(layout_, W, l);
        float* const* k_rows = b.batch_ptrs.get() + (static_cast<std::size_t>(l) * 3 + 0) * rows;
        float* const* v_rows = b.batch_ptrs.get() + (static_cast<std::size_t>(l) * 3 + 1) * rows;
        float* const* h_rows = b.batch_ptrs.get() + (static_cast<std::size_t>(l) * 3 + 2) * rows;

        gpu::layernorm(x, w.ln1_w, w.ln1_b, normed, rows, d, c.layernorm_eps);
        gpu::causal_conv1d_rows(normed, h_rows, w.conv_w, w.conv_b, tmp, rows, d, c.conv_width);
        gpu::update_conv_history_rows(h_rows, normed, rows, d, c.conv_width);
        gpu::add(x, tmp, nd);

        gpu::layernorm(x, w.ln2_w, w.ln2_b, normed, rows, d, c.layernorm_eps);
        linear(normed, w.qkv_w, w.qkv_b, qkv, rows, d, 3 * d);
        gpu::store_kv_rows(qkv, rows, d, k_rows, v_rows, b.batch_pos.get());
        gpu::attention_rows(qkv, 3 * d, k_rows, v_rows, d, attn, d, b.batch_pos.get(), rows, c.n_heads, c.head_dim,
                            c.window, max_pos, b.batch_workspace.get(), b.batch_workspace.size());
        linear(attn, w.proj_w, w.proj_b, tmp, rows, d, d);
        gpu::add(x, tmp, nd);

        gpu::layernorm(x, w.ln3_w, w.ln3_b, normed, rows, d, c.layernorm_eps);
        linear(normed, w.fc1_w, w.fc1_b, hidden, rows, d, c.d_ff());
        gpu::gelu(hidden, rows_of(rows, c.d_ff()));
        linear(hidden, w.fc2_w, w.fc2_b, tmp, rows, c.d_ff(), d);
        gpu::add(x, tmp, nd);
    }
    for (int i = 0; i < rows; ++i) caches[i]->advance(1);

    TINYLLM_NVTX_RANGE("logits");
    gpu::layernorm(x, W + layout_.ln_f_w(), W + layout_.ln_f_b(), normed, rows, d, c.layernorm_eps);
    linear(normed, W + layout_.tok_emb(), nullptr, b.batch_logits.get(), rows, d, c.vocab_size);
    return b.batch_logits.get();
}

}  // namespace tinyllm::engine
