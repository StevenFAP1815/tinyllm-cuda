#pragma once
// Muestreo en GPU (etapa 5, ADR-031): el mismo significado que sampling.h, una fila de logits por
// bloque. Todos los punteros son de la GPU; lanza en `stream` y vuelve sin esperar.
//
// Sin bibliotecas (ni CUB ni Thrust): el orden es un ordenamiento bitónico en memoria compartida y
// la masa acumulada un scan por trozos. La fila entera cabe en memoria compartida: vocab <= kMaxVocab.
// Puede elegir otro token que la CPU solo si u · M cae a menos de un redondeo de un límite entre
// tokens (las sumas se hacen en otro orden); las pruebas lo comprueban.

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/sampling/sampling.h"

namespace tinyllm::sampling::gpu {

constexpr int kMaxVocab = 2048;  // 3 arreglos de 2048 × 4 B = 24 KB de memoria compartida

// tokens[r] para cada una de las `rows` filas de logits ([rows, vocab]); u[r] es el uniforme de
// la fila (no se lee en greedy).
void sample_batch(const float* logits, int rows, int vocab, const SamplingParams& params, const float* u, int* tokens,
                  cudaStream_t stream = nullptr);

bool available();

}  // namespace tinyllm::sampling::gpu
