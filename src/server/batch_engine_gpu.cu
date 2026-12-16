// Motor en lote sobre GpuEngine (etapa 6, ADR-032): un forward por paso para todo el lote
// (decode_batch) y el muestreo en la GPU; por el bus solo pasan los ids y los tokens elegidos.

// La biblioteca estándar y las cabeceras sin CUDA van antes que cuda_compat.h (ADR-019).
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyllm/engine/engine_gpu.h"
#include "tinyllm/server/batch_engine.h"

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"
#include "tinyllm/sampling/sampling_gpu.h"

namespace tinyllm::server {

struct GpuBatchEngine::State {
    engine::GpuEngine engine;
    std::vector<engine::GpuKvCache> caches;
    sampling::SamplingParams params;
    DeviceBuffer<float> u;   // un uniforme por fila
    DeviceBuffer<int> next;  // el token elegido de cada fila
    std::vector<engine::GpuKvCache*> batch;

    State(const engine::ModelWeights& w, int slots, const sampling::SamplingParams& p)
        : engine(w), params(p), u(static_cast<std::size_t>(slots)), next(static_cast<std::size_t>(slots)) {
        caches.reserve(static_cast<std::size_t>(slots));
        for (int i = 0; i < slots; ++i) caches.emplace_back(w.config());
    }
};

GpuBatchEngine::GpuBatchEngine(const engine::ModelWeights& weights, int slots, const sampling::SamplingParams& params) {
    if (slots < 1) throw std::invalid_argument("GpuBatchEngine: se necesita al menos un lugar");
    params.validate();
    state_ = std::make_unique<State>(weights, slots, params);
}

GpuBatchEngine::~GpuBatchEngine() = default;
const ModelConfig& GpuBatchEngine::config() const { return state_->engine.config(); }
int GpuBatchEngine::slots() const { return static_cast<int>(state_->caches.size()); }
bool GpuBatchEngine::full(int slot) const { return state_->caches.at(slot).full(); }
std::size_t GpuBatchEngine::kv_bytes_per_slot() const { return state_->caches.front().bytes(); }

int GpuBatchEngine::prefill(int slot, const std::vector<int>& prompt, float u) {
    State& s = *state_;
    engine::GpuKvCache& cache = s.caches.at(slot);
    cache.reset();
    s.engine.prefill(prompt.data(), static_cast<int>(prompt.size()), cache);
    s.u.upload(&u, 1);
    sampling::gpu::sample_batch(s.engine.device_logits(), 1, config().vocab_size, s.params, s.u.get(), s.next.get());
    int token = 0;
    s.next.download(&token, 1);
    return token;
}

void GpuBatchEngine::decode(const std::vector<int>& slots, const std::vector<int>& tokens, const std::vector<float>& u,
                            std::vector<int>& next) {
    State& s = *state_;
    const int rows = static_cast<int>(slots.size());
    s.batch.clear();
    for (int slot : slots) s.batch.push_back(&s.caches.at(slot));
    const float* logits = s.engine.decode_batch(tokens.data(), s.batch.data(), rows);
    s.u.upload(u.data(), u.size());
    sampling::gpu::sample_batch(logits, rows, config().vocab_size, s.params, s.u.get(), s.next.get());
    next.resize(slots.size());
    s.next.download(next.data(), next.size());  // la única espera del paso
}

}  // namespace tinyllm::server
