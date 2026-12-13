#pragma once
// Parte GPU de bench_memory (compilada con nvcc o emulada).

#include <cstddef>
#include <vector>

#include "tinyllm/bench/measure.h"
#include "tinyllm/bench/results.h"

namespace tinyllm::bench {

// true si la "GPU" es la emulación en CPU (los tiempos no significan nada).
bool gpu_is_emulated();

// Copias H2D/D2H (memoria paginable y fijada) y copia dentro de la GPU con un kernel.
void run_gpu_memory_benchmarks(const std::vector<std::size_t>& sizes, MeasureConfig cfg,
                               CsvWriter& csv);

}  // namespace tinyllm::bench
