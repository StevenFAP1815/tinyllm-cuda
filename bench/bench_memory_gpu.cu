#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "bench_memory.h"
#include "tinyllm/bench/gpu_timer.h"
#include "tinyllm/common/cuda_compat.h"

namespace tinyllm::bench {

namespace {

// Copia vectorizada con float4 (16 bytes por hilo y acceso) y bucle grid-stride.
__global__ void copy_kernel(const float4* __restrict__ src, float4* __restrict__ dst, std::size_t n) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        dst[i] = src[i];
    }
}

void record(CsvWriter& csv, const char* benchmark, const char* impl, std::size_t bytes,
            const Stats& stats, double bytes_moved) {
    Record r;
    r.benchmark = benchmark;
    r.impl = impl;
    r.config = "bytes=" + std::to_string(bytes);
    r.size = static_cast<double>(bytes);
    r.stats = stats;
    r.gbps = gb_per_s(bytes_moved, stats.median);
    csv.write(r);
}

}  // namespace

bool gpu_is_emulated() { return TINYLLM_CUDA_EMULATED != 0; }

void run_gpu_memory_benchmarks(const std::vector<std::size_t>& sizes, MeasureConfig cfg,
                               CsvWriter& csv) {
    if (!cuda_compat::device_available()) {
        std::fprintf(stderr, "bench_memory: no hay GPU disponible, se omiten las mediciones GPU\n");
        return;
    }
    for (std::size_t bytes : sizes) {
        std::vector<unsigned char> pageable(bytes, 1);
        unsigned char* pinned = nullptr;
        unsigned char* dev_a = nullptr;
        unsigned char* dev_b = nullptr;
        TINYLLM_CUDA_CHECK(cudaMallocHost(&pinned, bytes));
        TINYLLM_CUDA_CHECK(cudaMalloc(&dev_a, bytes));
        TINYLLM_CUDA_CHECK(cudaMalloc(&dev_b, bytes));
        std::memset(pinned, 1, bytes);

        // PCIe: un sentido, se cuentan los bytes transferidos una vez.
        record(csv, "h2d", "pageable", bytes, measure_gpu([&] {
                   TINYLLM_CUDA_CHECK(cudaMemcpy(dev_a, pageable.data(), bytes, cudaMemcpyHostToDevice));
               }, cfg), static_cast<double>(bytes));
        record(csv, "h2d", "pinned", bytes, measure_gpu([&] {
                   TINYLLM_CUDA_CHECK(cudaMemcpy(dev_a, pinned, bytes, cudaMemcpyHostToDevice));
               }, cfg), static_cast<double>(bytes));
        record(csv, "d2h", "pinned", bytes, measure_gpu([&] {
                   TINYLLM_CUDA_CHECK(cudaMemcpy(pinned, dev_a, bytes, cudaMemcpyDeviceToHost));
               }, cfg), static_cast<double>(bytes));

        // Memoria global de la GPU: lectura + escritura = 2 x bytes de tráfico.
        const std::size_t n4 = bytes / sizeof(float4);
        if (n4 > 0) {
            const int block = 256;
            const int grid = static_cast<int>(std::min<std::size_t>((n4 + block - 1) / block, 4096));
            const auto* src = reinterpret_cast<const float4*>(dev_a);
            auto* dst = reinterpret_cast<float4*>(dev_b);
            record(csv, "d2d_copy", "GPU-kernel", bytes, measure_gpu([&] {
                       TINYLLM_LAUNCH(copy_kernel, dim3(grid), dim3(block), 0, nullptr, src, dst, n4);
                   }, cfg), 2.0 * static_cast<double>(bytes));
        }

        TINYLLM_CUDA_CHECK(cudaFree(dev_a));
        TINYLLM_CUDA_CHECK(cudaFree(dev_b));
        TINYLLM_CUDA_CHECK(cudaFreeHost(pinned));
    }
}

}  // namespace tinyllm::bench
