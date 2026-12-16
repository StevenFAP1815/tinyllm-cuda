// Motor en lote sobre CpuEngine (etapa 6): la referencia del servidor y la base de sus pruebas.

#include <stdexcept>
#include <string>

#include "tinyllm/engine/engine.h"
#include "tinyllm/server/batch_engine.h"

namespace tinyllm::server {

struct CpuBatchEngine::State {
    engine::CpuEngine engine;
    std::vector<engine::KvCache> caches;
    sampling::SamplingParams params;

    State(const engine::ModelWeights& w, int slots, const sampling::SamplingParams& p, ThreadPool* pool)
        : engine(w, pool), params(p) {
        for (int i = 0; i < slots; ++i) caches.emplace_back(w.config());
    }
};

CpuBatchEngine::CpuBatchEngine(const engine::ModelWeights& weights, int slots, const sampling::SamplingParams& params,
                               ThreadPool* pool) {
    if (slots < 1) throw std::invalid_argument("CpuBatchEngine: se necesita al menos un lugar");
    params.validate();
    state_ = std::make_unique<State>(weights, slots, params, pool);
}

CpuBatchEngine::~CpuBatchEngine() = default;
const ModelConfig& CpuBatchEngine::config() const { return state_->engine.config(); }
int CpuBatchEngine::slots() const { return static_cast<int>(state_->caches.size()); }
bool CpuBatchEngine::full(int slot) const { return state_->caches.at(slot).full(); }
std::size_t CpuBatchEngine::kv_bytes_per_slot() const { return state_->caches.front().bytes(); }

int CpuBatchEngine::prefill(int slot, const std::vector<int>& prompt, float u) {
    engine::KvCache& cache = state_->caches.at(slot);
    cache.reset();
    const float* logits = state_->engine.prefill(prompt.data(), static_cast<int>(prompt.size()), cache);
    return sampling::sample(logits, config().vocab_size, state_->params, u);
}

void CpuBatchEngine::decode(const std::vector<int>& slots, const std::vector<int>& tokens, const std::vector<float>& u,
                            std::vector<int>& next) {
    next.resize(slots.size());
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const float* logits = state_->engine.decode_step(tokens[i], state_->caches.at(slots[i]));
        next[i] = sampling::sample(logits, config().vocab_size, state_->params, u[i]);
    }
}

}  // namespace tinyllm::server
