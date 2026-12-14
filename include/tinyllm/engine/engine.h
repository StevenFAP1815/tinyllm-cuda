#pragma once
// Motor de inferencia en CPU: prefill, decode y generación greedy (ADR-022).
//
// El estado de una secuencia vive en KvCache, fuera del motor: un motor sirve a muchas
// secuencias, cada una con su caché (la base del servidor de la etapa 6). El motor solo guarda
// búferes de trabajo, reservados una vez para el contexto máximo: prefill y decode no reservan
// memoria. Por eso un CpuEngine no se usa desde dos hilos a la vez.

#include <cstddef>
#include <vector>

#include "tinyllm/common/model_config.h"
#include "tinyllm/common/tensor.h"
#include "tinyllm/common/thread_pool.h"
#include "tinyllm/engine/weights.h"

namespace tinyllm::engine {

// Estado de una secuencia. Por capa:
//   - K y V de cada posición procesada, [max_seq_len, d_model], con las cabezas una tras otra en
//     cada fila (cabeza h = columnas h·head_dim .. +head_dim). Escribir un token nuevo es copiar
//     d floats contiguos y la atención los lee con paso d_model.
//   - La historia de la convolución: las últimas conv_width − 1 salidas de LN1, de la más
//     antigua a la más reciente, [conv_width − 1, d_model]; ceros antes de la posición 0.
class KvCache {
public:
    explicit KvCache(const ModelConfig& config);

    const ModelConfig& config() const { return config_; }
    int pos() const { return pos_; }                   // posiciones ya procesadas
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
    void reset();  // vuelve a la posición 0 con la historia de la convolución en ceros

private:
    std::size_t kv_layer_floats() const { return static_cast<std::size_t>(config_.max_seq_len) * config_.d_model; }
    std::size_t conv_layer_floats() const { return static_cast<std::size_t>(config_.conv_width - 1) * config_.d_model; }

    ModelConfig config_;
    Tensor<float> k_, v_, conv_;
    int pos_ = 0;
};

// Índice del mayor valor; ante un empate, el primero (como torch.argmax).
int argmax(const float* values, int n);

class CpuEngine {
public:
    using Cache = KvCache;  // GpuEngine::Cache es GpuKvCache: el código genérico usa Engine::Cache

    // Guarda una referencia a los pesos (y al pool, si lo hay): deben vivir más que el motor.
    // Con pool, las lineales y la atención se reparten entre sus hilos (CPU-mt); el resultado es
    // idéntico bit a bit al de CPU-seq (ADR-023).
    explicit CpuEngine(const ModelWeights& weights, ThreadPool* pool = nullptr);

    const ModelConfig& config() const { return config_; }

    // Procesa el prompt completo sobre una caché vacía y devuelve los logits de la última
    // posición (vocab_size floats). El puntero vale hasta la siguiente llamada al motor.
    // std::invalid_argument si el prompt está vacío, supera el contexto, tiene un token fuera del
    // vocabulario, la caché no está vacía o es de otra configuración.
    const float* prefill(const int* tokens, int n, KvCache& cache);

    // Procesa un token en la posición cache.pos() y devuelve sus logits.
    // std::runtime_error si la caché está llena.
    const float* decode_step(int token, KvCache& cache);

    // Greedy como reference/model.py: hasta n_new tokens, parando cuando la caché se llena
    // (como máximo max_seq_len − prompt + 1 tokens).
    std::vector<int> generate_greedy(const std::vector<int>& prompt, int n_new);

    // Sigue el greedy sobre una caché ya procesada: logits son los de su última posición (los que
    // devolvió prefill o decode_step). Misma regla de parada que generate_greedy.
    std::vector<int> continue_greedy(KvCache& cache, const float* logits, int n_new);

private:
    // n tokens nuevos en las posiciones cache.pos() .. + n − 1; deja los logits de la última.
    const float* forward(const int* tokens, int n, KvCache& cache);
    void check_cache(const KvCache& cache) const;

    const ModelWeights& weights_;
    ThreadPool* pool_;
    ModelConfig config_;
    // Búferes de trabajo, de max_seq_len filas: x (flujo residual), normed (salida de LN),
    // tmp (salida de conv, proj y fc2), qkv [N, 3d], attn [N, d], hidden [N, 4d].
    Tensor<float> x_, normed_, tmp_, qkv_, attn_, hidden_, logits_;
};

}  // namespace tinyllm::engine
