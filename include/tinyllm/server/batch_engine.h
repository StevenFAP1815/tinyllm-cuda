#pragma once
// Motor en lote para el servidor (etapa 6, ADR-032): `slots` lugares, cada uno con la caché de
// una petición. El servidor no sabe si corre en CPU o en GPU: habla con esta interfaz.
//
//   prefill(slot, prompt, u)    reinicia el lugar, procesa el prompt y sortea el primer token.
//   decode(slots, tokens, u)    un paso: tokens[i] entra en slots[i] y se sortea el siguiente de
//                               cada uno. En la GPU es un solo forward para todo el lote.
//
// El muestreo va dentro del motor: en la GPU se sortea sobre los logits que ya están allí y solo
// cruzan el bus los tokens (un entero por fila). u es el uniforme de cada fila (sampling::uniform).
// Un motor lo usa un solo hilo (el planificador del servidor): no es seguro entre hilos.
//
// La cabecera no incluye cuda_compat.h (pimpl en la versión GPU, como GpuEngine, ADR-025).

#include <cstddef>
#include <memory>
#include <vector>

#include "tinyllm/common/model_config.h"
#include "tinyllm/common/thread_pool.h"
#include "tinyllm/engine/weights.h"
#include "tinyllm/sampling/sampling.h"

namespace tinyllm::server {

class BatchEngine {
public:
    virtual ~BatchEngine() = default;
    virtual const ModelConfig& config() const = 0;
    virtual int slots() const = 0;
    virtual const char* name() const = 0;  // "CPU" o "GPU", para los informes
    virtual int prefill(int slot, const std::vector<int>& prompt, float u) = 0;
    virtual void decode(const std::vector<int>& slots, const std::vector<int>& tokens, const std::vector<float>& u,
                        std::vector<int>& next) = 0;
    virtual bool full(int slot) const = 0;            // ¿la caché del lugar ya no admite tokens?
    virtual std::size_t kv_bytes_per_slot() const = 0;
};

// CPU: CpuEngine y una KvCache por lugar; el paso de decode recorre los lugares uno por uno (la
// CPU no gana nada juntándolos: cada fila relee los pesos igual). Con pool, CPU-mt dentro de
// cada forward.
class CpuBatchEngine : public BatchEngine {
public:
    CpuBatchEngine(const engine::ModelWeights& weights, int slots, const sampling::SamplingParams& params,
                   ThreadPool* pool = nullptr);
    ~CpuBatchEngine() override;
    const ModelConfig& config() const override;
    int slots() const override;
    const char* name() const override { return "CPU"; }
    int prefill(int slot, const std::vector<int>& prompt, float u) override;
    void decode(const std::vector<int>& slots, const std::vector<int>& tokens, const std::vector<float>& u,
                std::vector<int>& next) override;
    bool full(int slot) const override;
    std::size_t kv_bytes_per_slot() const override;

private:
    struct State;
    std::unique_ptr<State> state_;
};

// GPU: GpuEngine, una GpuKvCache por lugar (reservadas al construir) y decode_batch para el paso.
class GpuBatchEngine : public BatchEngine {
public:
    GpuBatchEngine(const engine::ModelWeights& weights, int slots, const sampling::SamplingParams& params);
    ~GpuBatchEngine() override;
    const ModelConfig& config() const override;
    int slots() const override;
    const char* name() const override { return "GPU"; }
    int prefill(int slot, const std::vector<int>& prompt, float u) override;
    void decode(const std::vector<int>& slots, const std::vector<int>& tokens, const std::vector<float>& u,
                std::vector<int>& next) override;
    bool full(int slot) const override;
    std::size_t kv_bytes_per_slot() const override;

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace tinyllm::server
