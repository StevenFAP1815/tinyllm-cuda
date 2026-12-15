#pragma once
// Motor de inferencia en GPU (4.2, ADR-025): el mismo forward que CpuEngine, con los kernels de
// ops_gpu.h y todos los datos en la memoria de la GPU.
//
// La interfaz es la de CpuEngine/KvCache, método por método, para que las pruebas, los benchmarks
// y tinyllm_generate usen los dos motores con el mismo código (`Engine::Cache`).
// Durante el forward solo cruzan el bus PCIe los ids de entrada (n ints) y, al final, los logits
// de la última posición (vocab_size floats): pesos, activaciones y caché viven en la GPU.
//
// La cabecera no incluye cuda_compat.h: los búferes de la GPU están detrás de un puntero a una
// estructura que solo conoce engine_gpu.cu (pimpl). Así quien la incluye es C++ normal, sin las
// macros de la emulación (ADR-019).

#include <cstddef>
#include <memory>
#include <vector>

#include "tinyllm/common/model_config.h"
#include "tinyllm/engine/weights.h"

namespace tinyllm::engine {

// Estado de una secuencia en la GPU, con la misma disposición que KvCache: por capa, K y V
// [max_seq_len, d_model] y la historia de la convolución [conv_width − 1, d_model].
// Los punteros k(), v() y conv_history() son de la GPU.
class GpuKvCache {
public:
    explicit GpuKvCache(const ModelConfig& config);  // historia en ceros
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

// Qué kernels usa el motor (ADR-026). `naive` son los de la 4.1, conservados para medir las
// optimizaciones contra ellos en la misma sesión; los dos dan el mismo resultado salvo el orden
// de las sumas.
enum class GpuKernels { naive, optimized };

class GpuEngine {
public:
    using Cache = GpuKvCache;

    // Copia los pesos a la GPU una vez (no guarda referencia a `weights`) y reserva los búferes
    // de trabajo para el contexto máximo. std::runtime_error si no hay GPU o no hay memoria.
    explicit GpuEngine(const ModelWeights& weights, GpuKernels kernels = GpuKernels::optimized);
    ~GpuEngine();
    GpuEngine(const GpuEngine&) = delete;
    GpuEngine& operator=(const GpuEngine&) = delete;

    const ModelConfig& config() const { return config_; }
    GpuKernels kernels() const { return kernels_; }
    std::size_t weight_bytes() const;

    // Mismo contrato que CpuEngine. Los logits devueltos son una copia en el host, válida hasta
    // la siguiente llamada al motor; device_logits() es la misma fila en la GPU (para el
    // muestreo en GPU de la etapa 5).
    const float* prefill(const int* tokens, int n, GpuKvCache& cache);
    const float* decode_step(int token, GpuKvCache& cache);
    std::vector<int> generate_greedy(const std::vector<int>& prompt, int n_new);
    std::vector<int> continue_greedy(GpuKvCache& cache, const float* logits, int n_new);
    const float* device_logits() const;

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

}  // namespace tinyllm::engine
