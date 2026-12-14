#pragma once
// Medición en GPU con eventos CUDA: miden en la propia GPU, sin incluir la latencia de
// lanzamiento ni la sincronización del host. Solo para archivos .cu.
//
// Cada corrida: evento start -> fn() -> evento stop -> esperar a stop. El tiempo es el que
// la GPU tarda entre ambos eventos, sin contar la espera del host.
// fn() puede incluir copias por PCIe (tiempo de extremo a extremo) o solo el kernel.
// En modo emulado los eventos usan steady_clock: sirve para probar, no para medir.

#include <functional>
#include <vector>

#include "tinyllm/bench/measure.h"
#include "tinyllm/common/cuda_compat.h"

namespace tinyllm::bench {

inline std::vector<double> measure_gpu_samples(const std::function<void()>& fn, MeasureConfig cfg = {},
                                               cudaStream_t stream = nullptr) {
    cudaEvent_t start, stop;
    TINYLLM_CUDA_CHECK(cudaEventCreate(&start));
    TINYLLM_CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < cfg.warmup; ++i) fn();
    TINYLLM_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(cfg.runs));
    for (int i = 0; i < cfg.runs; ++i) {
        TINYLLM_CUDA_CHECK(cudaEventRecord(start, stream));
        fn();
        TINYLLM_CUDA_CHECK(cudaEventRecord(stop, stream));
        TINYLLM_CUDA_CHECK(cudaEventSynchronize(stop));
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        float ms = 0.0f;
        TINYLLM_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        samples.push_back(static_cast<double>(ms));
    }

    TINYLLM_CUDA_CHECK(cudaEventDestroy(start));
    TINYLLM_CUDA_CHECK(cudaEventDestroy(stop));
    return samples;
}

inline Stats measure_gpu(const std::function<void()>& fn, MeasureConfig cfg = {},
                         cudaStream_t stream = nullptr) {
    return summarize(measure_gpu_samples(fn, cfg, stream));
}

}  // namespace tinyllm::bench
