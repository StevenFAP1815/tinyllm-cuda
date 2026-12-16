#pragma once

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
    virtual const char* name() const = 0;
    virtual int prefill(int slot, const std::vector<int>& prompt, float u) = 0;
    virtual void decode(const std::vector<int>& slots, const std::vector<int>& tokens, const std::vector<float>& u,
                        std::vector<int>& next) = 0;
    virtual bool full(int slot) const = 0;
    virtual std::size_t kv_bytes_per_slot() const = 0;
};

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

}
