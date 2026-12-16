// Muestreo en CPU: la referencia de los kernels de sampling_gpu.cu (ADR-031).
//
// Para un vocabulario de 1024, ordenar la fila entera (n log n ≈ 10 000 comparaciones) cuesta
// microsegundos; el orden completo hace falta para top-p de todos modos. Con top-k sin top-p
// bastaría std::partial_sort, pero un solo camino es más fácil de igualar en la GPU.

#include "tinyllm/sampling/sampling.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace tinyllm::sampling {

void SamplingParams::validate() const {
    if (top_k < 0) throw std::invalid_argument("top_k debe ser >= 0 (0 = sin límite)");
    if (!(top_p > 0.0f && top_p <= 1.0f)) throw std::invalid_argument("top_p debe estar en (0, 1]");
}

float uniform(std::uint64_t seed, std::uint64_t step) {
    // splitmix64 (Steele, Lea y Flood, 2014): mezcla de 64 bits con buena dispersión de bits.
    std::uint64_t z = seed + 0x9E3779B97F4A7C15ull * (step + 1);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);  // 24 bits / 2^24
}

int argmax(const float* logits, int vocab) {
    if (vocab < 1) throw std::invalid_argument("argmax: vocab debe ser >= 1");
    int best = 0;
    for (int i = 1; i < vocab; ++i)
        if (logits[i] > logits[best]) best = i;
    return best;
}

int sample(const float* logits, int vocab, const SamplingParams& params, float u) {
    params.validate();
    if (vocab < 1) throw std::invalid_argument("sample: vocab debe ser >= 1");
    if (params.greedy()) return argmax(logits, vocab);

    const float max_logit = *std::max_element(logits, logits + vocab);
    std::vector<float> e(static_cast<std::size_t>(vocab));
    for (int i = 0; i < vocab; ++i) e[i] = std::exp((logits[i] - max_logit) / params.temperature);

    std::vector<int> order(static_cast<std::size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return e[a] > e[b] || (e[a] == e[b] && a < b); });

    const int k = params.top_k > 0 ? std::min(params.top_k, vocab) : vocab;
    float mass_k = 0.0f;
    for (int r = 0; r < k; ++r) mass_k += e[order[r]];

    // top-p: la posición r queda si la masa de las anteriores, sobre mass_k, es menor que top_p.
    int n = 0;
    float before = 0.0f;
    while (n < k && (n == 0 || before / mass_k < params.top_p)) before += e[order[n++]];
    const float mass = before;  // masa de las n que quedan

    const float target = u * mass;
    float cum = 0.0f;
    for (int r = 0; r < n; ++r) {
        cum += e[order[r]];
        if (cum > target) return order[r];
    }
    return order[n - 1];  // u · M redondeado hasta M: la última que queda
}

void sample_batch(const float* logits, int rows, int vocab, const SamplingParams& params, const float* u, int* tokens) {
    for (int r = 0; r < rows; ++r)
        tokens[r] = sample(logits + static_cast<std::size_t>(r) * vocab, vocab, params, u[r]);
}

}  // namespace tinyllm::sampling
