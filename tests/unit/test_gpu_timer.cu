// El cronómetro de GPU sigue el protocolo calentamiento + N corridas, emulado o en la T4.
#include <gtest/gtest.h>

#include "tinyllm/bench/gpu_timer.h"

namespace {

__global__ void increment(int* counter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *counter += 1;
}

}  // namespace

TEST(GpuTimer, CountsWarmupAndRuns) {
    if (!tinyllm::cuda_compat::device_available()) GTEST_SKIP() << "no hay GPU disponible";
    int* counter = nullptr;
    TINYLLM_CUDA_CHECK(cudaMalloc(&counter, sizeof(int)));
    TINYLLM_CUDA_CHECK(cudaMemset(counter, 0, sizeof(int)));

    const auto stats = tinyllm::bench::measure_gpu(
        [&] { TINYLLM_LAUNCH(increment, dim3(1), dim3(32), 0, nullptr, counter); },
        tinyllm::bench::MeasureConfig{2, 10});

    int host = 0;
    TINYLLM_CUDA_CHECK(cudaMemcpy(&host, counter, sizeof(int), cudaMemcpyDeviceToHost));
    EXPECT_EQ(host, 12);
    EXPECT_EQ(stats.runs, 10u);
    EXPECT_GE(stats.min, 0.0);
    cudaFree(counter);
}
