#pragma once
// Medición de una función en CPU: calentamiento + N corridas cronometradas con steady_clock.
// Para GPU usar gpu_timer.h (eventos CUDA), que sigue el mismo protocolo.

#include <cstddef>
#include <functional>
#include <vector>

#include "tinyllm/bench/stats.h"
#include "tinyllm/common/stopwatch.h"

namespace tinyllm::bench {

struct MeasureConfig {
    int warmup = 3;  // corridas descartadas: caches, páginas y frecuencia de CPU se estabilizan
    int runs = 10;   // con menos, la mediana y los percentiles 25/75 son poco estables
};

// Devuelve los tiempos individuales en milisegundos (sin las corridas de calentamiento).
inline std::vector<double> measure_cpu_samples(const std::function<void()>& fn, MeasureConfig cfg = {}) {
    for (int i = 0; i < cfg.warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(cfg.runs));
    for (int i = 0; i < cfg.runs; ++i) samples.push_back(time_ms(fn));
    return samples;
}

inline Stats measure_cpu(const std::function<void()>& fn, MeasureConfig cfg = {}) {
    return summarize(measure_cpu_samples(fn, cfg));
}

// Métricas derivadas para el roofline, a partir de la mediana.
inline double gb_per_s(double bytes, double ms) { return ms > 0 ? bytes / (ms * 1e6) : 0.0; }
inline double gflop_per_s(double flops, double ms) { return ms > 0 ? flops / (ms * 1e6) : 0.0; }

}  // namespace tinyllm::bench
