#pragma once

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/sampling/sampling.h"

namespace tinyllm::sampling::gpu {

constexpr int kMaxVocab = 2048;

void sample_batch(const float* logits, int rows, int vocab, const SamplingParams& params, const float* u, int* tokens,
                  cudaStream_t stream = nullptr);

bool available();

}
