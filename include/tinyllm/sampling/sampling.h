#pragma once

#include <cstdint>

namespace tinyllm::sampling {

struct SamplingParams {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;

    bool greedy() const { return temperature <= 0.0f; }
    void validate() const;
};

float uniform(std::uint64_t seed, std::uint64_t step);

int argmax(const float* logits, int vocab);

int sample(const float* logits, int vocab, const SamplingParams& params, float u);

void sample_batch(const float* logits, int rows, int vocab, const SamplingParams& params, const float* u, int* tokens);

}
