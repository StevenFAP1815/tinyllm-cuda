#include <algorithm>
#include <stdexcept>
#include <string>

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/nvtx.h"
#include "tinyllm/sampling/sampling_gpu.h"

namespace tinyllm::sampling::gpu {
namespace {

constexpr unsigned int kThreads = 256;

__device__ float block_sum(float v, float* red) {
    const unsigned int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float total = red[0];
    __syncthreads();
    return total;
}

__device__ float block_max(float v, float* red) {
    const unsigned int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    const float m = red[0];
    __syncthreads();
    return m;
}

__global__ void argmax_kernel(const float* logits, int vocab, int* tokens) {
    __shared__ float values[kThreads];
    __shared__ int indices[kThreads];
    const unsigned int tid = threadIdx.x;
    const float* x = logits + static_cast<std::size_t>(blockIdx.x) * vocab;
    float best = -INFINITY;
    int best_i = vocab;
    for (int i = static_cast<int>(tid); i < vocab; i += static_cast<int>(blockDim.x)) {
        if (best_i == vocab || x[i] > best) {
            best = x[i];
            best_i = i;
        }
    }
    values[tid] = best;
    indices[tid] = best_i;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (tid < s) {
            const float v = values[tid + s];
            const int i = indices[tid + s];
            const bool take = indices[tid] == vocab || (i != vocab && (v > values[tid] || (v == values[tid] && i < indices[tid])));
            if (take) {
                values[tid] = v;
                indices[tid] = i;
            }
        }
        __syncthreads();
    }
    if (tid == 0) tokens[blockIdx.x] = indices[0];
}

__device__ bool ranks_before(const float* key, const int* idx, int a, int b) {
    return key[a] > key[b] || (key[a] == key[b] && idx[a] < idx[b]);
}

__global__ void sample_kernel(const float* logits, int vocab, int n_pad, float temperature, int top_k, float top_p,
                              const float* u, int* tokens) {
    TINYLLM_DYNAMIC_SHARED(float, smem);
    float* key = smem;
    float* cum = smem + n_pad;
    int* idx = reinterpret_cast<int*>(smem + 2 * n_pad);
    __shared__ float red[kThreads];
    const int tid = static_cast<int>(threadIdx.x), threads = static_cast<int>(blockDim.x);
    const float* x = logits + static_cast<std::size_t>(blockIdx.x) * vocab;

    float local_max = -INFINITY;
    for (int i = tid; i < vocab; i += threads) local_max = fmaxf(local_max, x[i]);
    const float max_logit = block_max(local_max, red);
    for (int i = tid; i < n_pad; i += threads) {
        key[i] = i < vocab ? expf((x[i] - max_logit) / temperature) : -1.0f;
        idx[i] = i;
    }
    __syncthreads();

    for (int k = 2; k <= n_pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pad; i += threads) {
                const int partner = i ^ j;
                if (partner > i) {
                    const bool first_half = (i & k) == 0;
                    const bool i_first = ranks_before(key, idx, i, partner);
                    if (first_half != i_first) {
                        const float tk = key[i];
                        key[i] = key[partner];
                        key[partner] = tk;
                        const int ti = idx[i];
                        idx[i] = idx[partner];
                        idx[partner] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }

    const int chunk = (n_pad + threads - 1) / threads;
    const int begin = tid * chunk, end = min(begin + chunk, n_pad);
    float running = 0.0f;
    for (int r = begin; r < end; ++r) {
        running += r < vocab ? key[r] : 0.0f;
        cum[r] = running;
    }
    red[tid] = running;
    __syncthreads();
    for (int offset = 1; offset < threads; offset <<= 1) {
        const float add = tid >= offset ? red[tid - offset] : 0.0f;
        __syncthreads();
        red[tid] += add;
        __syncthreads();
    }
    const float chunk_offset = tid > 0 ? red[tid - 1] : 0.0f;
    for (int r = begin; r < end; ++r) cum[r] += chunk_offset;
    __syncthreads();

    const int k = top_k > 0 ? min(top_k, vocab) : vocab;
    const float mass_k = cum[k - 1];
    float kept = 0.0f;
    for (int r = tid; r < k; r += threads)
        if (r == 0 || cum[r - 1] / mass_k < top_p) kept += 1.0f;
    const int n = static_cast<int>(block_sum(kept, red));
    const float target = u[blockIdx.x] * cum[n - 1];
    float below = 0.0f;
    for (int r = tid; r < n; r += threads)
        if (cum[r] <= target) below += 1.0f;
    const int chosen = min(static_cast<int>(block_sum(below, red)), n - 1);
    if (tid == 0) tokens[blockIdx.x] = idx[chosen];
}

int next_pow2(int v) {
    int p = 1;
    while (p < v) p <<= 1;
    return p;
}

void check_launch(const char* what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + " (GPU): " + cuda_compat::error_string(err));
}

}

void sample_batch(const float* logits, int rows, int vocab, const SamplingParams& params, const float* u, int* tokens,
                  cudaStream_t stream) {
    TINYLLM_NVTX_RANGE("sample");
    params.validate();
    if (rows < 0 || vocab < 1 || vocab > kMaxVocab) {
        throw std::invalid_argument("sample (GPU): filas >= 0 y vocab en 1.." + std::to_string(kMaxVocab));
    }
    if (rows == 0) return;
    if (params.greedy()) {
        TINYLLM_LAUNCH(argmax_kernel, dim3(static_cast<unsigned int>(rows)), dim3(kThreads), 0, stream, logits, vocab,
                       tokens);
        check_launch("argmax");
        return;
    }
    const int n_pad = next_pow2(vocab);
    const std::size_t shared = static_cast<std::size_t>(n_pad) * 3 * sizeof(float);
    TINYLLM_LAUNCH(sample_kernel, dim3(static_cast<unsigned int>(rows)), dim3(kThreads), shared, stream, logits, vocab,
                   n_pad, params.temperature, params.top_k, params.top_p, u, tokens);
    check_launch("sample");
}

bool available() { return cuda_compat::device_available(); }

}
