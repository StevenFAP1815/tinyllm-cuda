// Muestreo en GPU: gemelo de sampling_cpu.cpp (ADR-031). Un bloque de 256 hilos por fila de logits.
//
//   greedy   argmax_kernel: cada hilo recorre i = tid, tid + 256, … quedándose con el primer
//            máximo, y una reducción en árbol combina los 256 candidatos (ante un empate, el
//            índice menor).
//   sample   sample_kernel, en memoria compartida:
//            1. máximo de la fila (reducción) y e_i = exp((logit_i − máx) / T);
//            2. orden bitónico descendente de (e, índice): log2(n)·(log2(n)+1)/2 pasos con una
//               barrera cada uno; en cada paso cada par (i, i XOR j) lo compara un solo hilo, así
//               que no hay carreras. n es la potencia de 2 siguiente al vocabulario; el relleno
//               lleva e = −1 y queda al final;
//            3. masa acumulada: cada hilo suma su trozo de posiciones consecutivas, un scan de
//               Hillis–Steele sobre las 256 sumas da el desplazamiento de cada trozo;
//            4. top-k y top-p marcan un prefijo de las posiciones ordenadas: su largo n es la
//               cuenta de las que quedan (reducción); el token es el de la posición
//               #{r < n : acumulada[r] <= u · M}, que es la primera con acumulada > u · M.
//
// Reglas de cuda_compat.h: TINYLLM_LAUNCH y ningún hilo sale antes de una barrera.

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
    __syncthreads();  // nadie reescribe red antes de que todos lean el total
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
    int best_i = vocab;  // ninguno todavía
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

// ¿La posición a va antes que la b? e descendente; ante un empate, índice ascendente.
__device__ bool ranks_before(const float* key, const int* idx, int a, int b) {
    return key[a] > key[b] || (key[a] == key[b] && idx[a] < idx[b]);
}

__global__ void sample_kernel(const float* logits, int vocab, int n_pad, float temperature, int top_k, float top_p,
                              const float* u, int* tokens) {
    TINYLLM_DYNAMIC_SHARED(float, smem);
    float* key = smem;                                    // e, y después del orden, e ordenada
    float* cum = smem + n_pad;                            // masa acumulada en el orden
    int* idx = reinterpret_cast<int*>(smem + 2 * n_pad);  // índice del token en cada posición
    __shared__ float red[kThreads];
    const int tid = static_cast<int>(threadIdx.x), threads = static_cast<int>(blockDim.x);
    const float* x = logits + static_cast<std::size_t>(blockIdx.x) * vocab;

    // 1. Máximo y exponenciales (división por T, como la CPU, para el mismo redondeo).
    float local_max = -INFINITY;
    for (int i = tid; i < vocab; i += threads) local_max = fmaxf(local_max, x[i]);
    const float max_logit = block_max(local_max, red);
    for (int i = tid; i < n_pad; i += threads) {
        key[i] = i < vocab ? expf((x[i] - max_logit) / temperature) : -1.0f;
        idx[i] = i;
    }
    __syncthreads();

    // 2. Orden bitónico: secuencias de largo k ordenadas en sentidos alternos y luego mezcladas.
    for (int k = 2; k <= n_pad; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n_pad; i += threads) {
                const int partner = i ^ j;
                if (partner > i) {
                    const bool first_half = (i & k) == 0;  // esta mitad va en el orden pedido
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

    // 3. Masa acumulada: trozos consecutivos por hilo y scan de las sumas de los trozos.
    const int chunk = (n_pad + threads - 1) / threads;
    const int begin = tid * chunk, end = min(begin + chunk, n_pad);
    float running = 0.0f;
    for (int r = begin; r < end; ++r) {
        running += r < vocab ? key[r] : 0.0f;
        cum[r] = running;
    }
    red[tid] = running;
    __syncthreads();
    for (int offset = 1; offset < threads; offset <<= 1) {  // Hillis–Steele inclusivo
        const float add = tid >= offset ? red[tid - offset] : 0.0f;
        __syncthreads();
        red[tid] += add;
        __syncthreads();
    }
    const float chunk_offset = tid > 0 ? red[tid - 1] : 0.0f;
    for (int r = begin; r < end; ++r) cum[r] += chunk_offset;
    __syncthreads();

    // 4. top-k, top-p y el sorteo. Las posiciones que quedan forman un prefijo de largo n.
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

}  // namespace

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

}  // namespace tinyllm::sampling::gpu
