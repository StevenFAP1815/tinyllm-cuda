#pragma once
// Muestreo del siguiente token a partir de los logits (etapa 5, ADR-031): greedy, temperatura,
// top-k y top-p (nucleus), en CPU (aquí) y en GPU (sampling_gpu.h), con el mismo significado.
//
// Definición (la comparten las dos versiones):
//   1. temperature <= 0: greedy, el índice del mayor logit (el primero ante un empate). Ignora
//      top_k y top_p.
//   2. e_i = exp((logit_i − máx) / T), sin normalizar.
//   3. Orden: e descendente; ante un empate, índice ascendente (así el orden es único).
//   4. top-k: se quedan los K = min(top_k, vocab) primeros (top_k = 0: todos).
//   5. top-p, sobre la distribución de los K: se queda la posición r si la masa de las anteriores
//      es menor que top_p (la primera siempre queda). Es la regla de reference/bench_torch.py
//      (`cumulative - sorted_probs < TOP_P`). top_p >= 1: todas las K.
//   6. Con la masa M de las n que quedan, el token es el primero cuya masa acumulada supera u · M,
//      con u uniforme en [0, 1) (muestreo por la inversa de la distribución acumulada).
//
// El número u lo genera el host con uniform(seed, step): una función pura de la semilla y del paso,
// así la CPU y la GPU sortean con el mismo u y la generación se repite exacta con la misma semilla.

#include <cstdint>

namespace tinyllm::sampling {

struct SamplingParams {
    float temperature = 0.0f;  // 0 = greedy
    int top_k = 0;             // 0 = sin límite
    float top_p = 1.0f;        // 1 = sin límite

    bool greedy() const { return temperature <= 0.0f; }
    void validate() const;  // std::invalid_argument si top_k < 0 o top_p fuera de (0, 1]
};

// Uniforme en [0, 1) a partir de (seed, step), con splitmix64: 24 bits, el ancho de la mantisa de
// un float, así el resultado es exacto en float y nunca llega a 1.
float uniform(std::uint64_t seed, std::uint64_t step);

// Índice del mayor valor; ante un empate, el primero.
int argmax(const float* logits, int vocab);

// Un token de una fila de logits con el número uniforme u.
int sample(const float* logits, int vocab, const SamplingParams& params, float u);

// Una fila por petición: tokens[r] = sample(logits + r · vocab, ..., u[r]).
void sample_batch(const float* logits, int rows, int vocab, const SamplingParams& params, const float* u, int* tokens);

}  // namespace tinyllm::sampling
