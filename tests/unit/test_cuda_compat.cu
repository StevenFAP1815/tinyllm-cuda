#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <vector>

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"

namespace {

template <typename T>
T* to_device(const std::vector<T>& host) {
    T* dev = nullptr;
    TINYLLM_CUDA_CHECK(cudaMalloc(&dev, host.size() * sizeof(T)));
    TINYLLM_CUDA_CHECK(cudaMemcpy(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dev;
}

template <typename T>
std::vector<T> to_host(const T* dev, std::size_t n) {
    std::vector<T> host(n);
    TINYLLM_CUDA_CHECK(cudaMemcpy(host.data(), dev, n * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

template <typename T>
T* zeros_on_device(std::size_t n) {
    T* dev = nullptr;
    TINYLLM_CUDA_CHECK(cudaMalloc(&dev, n * sizeof(T)));
    TINYLLM_CUDA_CHECK(cudaMemset(dev, 0, n * sizeof(T)));
    return dev;
}

__global__ void vector_add(const float* a, const float* b, float* c, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

constexpr int kReduceBlock = 256;
__global__ void block_sum(const float* in, float* out, int n) {
    __shared__ float tile[kReduceBlock];
    const int tid = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + tid;
    tile[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) tile[tid] += tile[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = tile[0];
}

__global__ void warp_sums(const int* in, int* down_out, int* xor_out) {
    const int tid = threadIdx.x;
    const int lane = tid % warpSize;
    const int warp = tid / warpSize;
    int v = in[tid];
    int w = v;
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
        w += __shfl_xor_sync(0xffffffffu, w, offset);
    }
    if (lane == 0) down_out[warp] = v;
    xor_out[tid] = w;
}

__global__ void warp_inclusive_scan(const int* in, int* out) {
    const int lane = threadIdx.x % warpSize;
    int v = in[threadIdx.x];
    for (int offset = 1; offset < warpSize; offset *= 2) {
        const int up = __shfl_up_sync(0xffffffffu, v, offset);
        if (lane >= offset) v += up;
    }
    out[threadIdx.x] = v;
}

__global__ void reverse_block(const int* in, int* out) {
    TINYLLM_DYNAMIC_SHARED(int, buffer);
    const int tid = threadIdx.x;
    const int base = blockIdx.x * blockDim.x;
    buffer[tid] = in[base + tid];
    __syncthreads();
    out[base + tid] = buffer[blockDim.x - 1 - tid];
}

__global__ void histogram(const int* values, int n, int* bins, float* total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(&bins[values[i]], 1);
        atomicAdd(total, 0.5f);
    }
}

__global__ void transpose(const float* in, float* out, int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols) out[c * rows + r] = in[r * cols + c];
}

__global__ void guarded_then_sync(int* out, int active) {
    __shared__ int counter;
    const int tid = threadIdx.x;
    if (tid == 0) counter = 0;
    __syncthreads();
    if (tid < active) atomicAdd(&counter, 1);
    __syncthreads();
    if (tid == 0) out[0] = counter;
}

__global__ void max_key(unsigned long long* best, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const unsigned long long count = static_cast<unsigned long long>((i * 37) % 101);
        atomicMax(best, (count << 32) | (0xFFFFFFFFull - static_cast<unsigned long long>(i)));
    }
}

}

TEST(CudaCompatHeader, UsesProvidedEmulationHeader) {
    EXPECT_STREQ(CUDA_BACKEND, TINYLLM_CUDA_EMULATED ? "CPU emulation (threads)" : "GPU (nvcc)");
}

class CudaCompat : public ::testing::Test {
protected:
    void SetUp() override {
        if (!tinyllm::cuda_compat::device_available()) GTEST_SKIP() << "no hay GPU disponible";
    }
};

TEST_F(CudaCompat, VectorAddWithPartialLastBlock) {
    const int n = 1000;
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; ++i) {
        a[i] = static_cast<float>(i);
        b[i] = 2.0f * static_cast<float>(i);
    }
    float* da = to_device(a);
    float* db = to_device(b);
    float* dc = zeros_on_device<float>(n);

    const int block = 128;
    TINYLLM_LAUNCH(vector_add, dim3((n + block - 1) / block), dim3(block), 0, nullptr, da, db, dc, n);
    TINYLLM_CUDA_CHECK_LAUNCH();

    const auto c = to_host(dc, n);
    for (int i = 0; i < n; ++i) ASSERT_FLOAT_EQ(c[i], 3.0f * static_cast<float>(i)) << "i=" << i;
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
}

TEST_F(CudaCompat, SharedMemoryTreeReduction) {
    const int n = 3 * kReduceBlock + 17;
    const int blocks = (n + kReduceBlock - 1) / kReduceBlock;
    std::vector<float> in(n);
    for (int i = 0; i < n; ++i) in[i] = static_cast<float>(i % 7);
    float* din = to_device(in);
    float* dout = zeros_on_device<float>(blocks);

    TINYLLM_LAUNCH(block_sum, dim3(blocks), dim3(kReduceBlock), 0, nullptr, din, dout, n);
    TINYLLM_CUDA_CHECK_LAUNCH();

    const auto out = to_host(dout, blocks);
    for (int b = 0; b < blocks; ++b) {
        float expected = 0.0f;
        for (int i = b * kReduceBlock; i < std::min(n, (b + 1) * kReduceBlock); ++i) expected += in[i];
        EXPECT_FLOAT_EQ(out[b], expected) << "bloque " << b;
    }
    cudaFree(din);
    cudaFree(dout);
}

TEST_F(CudaCompat, WarpShuffleReductions) {
    const int threads = 64;
    std::vector<int> in(threads);
    std::iota(in.begin(), in.end(), 1);
    int* din = to_device(in);
    int* ddown = zeros_on_device<int>(2);
    int* dxor = zeros_on_device<int>(threads);

    TINYLLM_LAUNCH(warp_sums, dim3(1), dim3(threads), 0, nullptr, din, ddown, dxor);
    TINYLLM_CUDA_CHECK_LAUNCH();

    const int warp0 = 32 * 33 / 2;
    const int warp1 = 64 * 65 / 2 - warp0;
    const auto down = to_host(ddown, 2);
    EXPECT_EQ(down[0], warp0);
    EXPECT_EQ(down[1], warp1);
    const auto x = to_host(dxor, threads);
    for (int t = 0; t < threads; ++t) EXPECT_EQ(x[t], t < 32 ? warp0 : warp1) << "hilo " << t;
    cudaFree(din);
    cudaFree(ddown);
    cudaFree(dxor);
}

TEST_F(CudaCompat, WarpInclusiveScan) {
    const int threads = 32;
    std::vector<int> in(threads, 1);
    in[5] = 10;
    int* din = to_device(in);
    int* dout = zeros_on_device<int>(threads);

    TINYLLM_LAUNCH(warp_inclusive_scan, dim3(1), dim3(threads), 0, nullptr, din, dout);
    TINYLLM_CUDA_CHECK_LAUNCH();

    std::vector<int> expected(threads);
    std::partial_sum(in.begin(), in.end(), expected.begin());
    EXPECT_EQ(to_host(dout, threads), expected);
    cudaFree(din);
    cudaFree(dout);
}

TEST_F(CudaCompat, DynamicSharedMemory) {
    const int block = 64, blocks = 3, n = block * blocks;
    std::vector<int> in(n);
    std::iota(in.begin(), in.end(), 0);
    int* din = to_device(in);
    int* dout = zeros_on_device<int>(n);

    TINYLLM_LAUNCH(reverse_block, dim3(blocks), dim3(block), block * sizeof(int), nullptr, din, dout);
    TINYLLM_CUDA_CHECK_LAUNCH();

    const auto out = to_host(dout, n);
    for (int b = 0; b < blocks; ++b)
        for (int t = 0; t < block; ++t) EXPECT_EQ(out[b * block + t], b * block + block - 1 - t);
    cudaFree(din);
    cudaFree(dout);
}

TEST_F(CudaCompat, AtomicHistogram) {
    const int n = 5000, nbins = 7;
    std::vector<int> values(n);
    std::vector<int> expected(nbins, 0);
    for (int i = 0; i < n; ++i) {
        values[i] = (i * 31) % nbins;
        ++expected[values[i]];
    }
    int* dvalues = to_device(values);
    int* dbins = zeros_on_device<int>(nbins);
    float* dtotal = zeros_on_device<float>(1);

    TINYLLM_LAUNCH(histogram, dim3((n + 255) / 256), dim3(256), 0, nullptr, dvalues, n, dbins, dtotal);
    TINYLLM_CUDA_CHECK_LAUNCH();

    EXPECT_EQ(to_host(dbins, nbins), expected);
    EXPECT_FLOAT_EQ(to_host(dtotal, 1)[0], 0.5f * n);
    cudaFree(dvalues);
    cudaFree(dbins);
    cudaFree(dtotal);
}

TEST_F(CudaCompat, TwoDimensionalGridTranspose) {
    const int rows = 37, cols = 21;
    std::vector<float> in(rows * cols);
    std::iota(in.begin(), in.end(), 0.0f);
    float* din = to_device(in);
    float* dout = zeros_on_device<float>(rows * cols);

    const dim3 block(16, 8);
    const dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    TINYLLM_LAUNCH(transpose, grid, block, 0, nullptr, din, dout, rows, cols);
    TINYLLM_CUDA_CHECK_LAUNCH();

    const auto out = to_host(dout, rows * cols);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) ASSERT_EQ(out[c * rows + r], in[r * cols + c]);
    cudaFree(din);
    cudaFree(dout);
}

TEST_F(CudaCompat, AtomicMaxOn64BitKeys) {
    const int n = 1000;
    unsigned long long expected = 0;
    for (int i = 0; i < n; ++i) {
        const unsigned long long count = static_cast<unsigned long long>((i * 37) % 101);
        expected = std::max(expected, (count << 32) | (0xFFFFFFFFull - static_cast<unsigned long long>(i)));
    }
    unsigned long long* dbest = zeros_on_device<unsigned long long>(1);
    TINYLLM_LAUNCH(max_key, dim3((n + 255) / 256), dim3(256), 0, nullptr, dbest, n);
    TINYLLM_CUDA_CHECK_LAUNCH();
    EXPECT_EQ(to_host(dbest, 1)[0], expected);
    cudaFree(dbest);
}

TEST_F(CudaCompat, GuardedThreadsReachSyncthreads) {
    int* dout = zeros_on_device<int>(1);
    TINYLLM_LAUNCH(guarded_then_sync, dim3(1), dim3(128), 0, nullptr, dout, 40);
    TINYLLM_CUDA_CHECK_LAUNCH();
    EXPECT_EQ(to_host(dout, 1)[0], 40);
    cudaFree(dout);
}

TEST_F(CudaCompat, InvalidLaunchConfigurationIsReported) {
    int* dout = zeros_on_device<int>(1);
    TINYLLM_LAUNCH(guarded_then_sync, dim3(1), dim3(2048), 0, nullptr, dout, 1);
    const cudaError_t err = cudaGetLastError();
    EXPECT_NE(err, cudaSuccess);
    EXPECT_EQ(err, cudaErrorInvalidValue) << tinyllm::cuda_compat::error_string(err);
    EXPECT_STREQ(tinyllm::cuda_compat::error_string(err), "invalid argument");
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    cudaFree(dout);
}

TEST_F(CudaCompat, EventsMeasureElapsedTime) {
    cudaEvent_t start, stop;
    TINYLLM_CUDA_CHECK(cudaEventCreate(&start));
    TINYLLM_CUDA_CHECK(cudaEventCreate(&stop));
    int* dout = zeros_on_device<int>(1);

    TINYLLM_CUDA_CHECK(cudaEventRecord(start));
    TINYLLM_LAUNCH(guarded_then_sync, dim3(1), dim3(32), 0, nullptr, dout, 32);
    TINYLLM_CUDA_CHECK(cudaEventRecord(stop));
    TINYLLM_CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = -1.0f;
    TINYLLM_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    EXPECT_GE(ms, 0.0f);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(dout);
}

TEST_F(CudaCompat, DeviceBufferRoundTripThroughKernel) {
    const int n = 300;
    std::vector<float> a(n), b(n), c(n, -1.0f);
    std::iota(a.begin(), a.end(), 0.0f);
    std::iota(b.begin(), b.end(), 1.0f);
    tinyllm::DeviceBuffer<float> da(n), db(n), dc(n);
    EXPECT_EQ(da.size(), static_cast<std::size_t>(n));
    EXPECT_EQ(da.bytes(), n * sizeof(float));
    da.upload(a.data(), n);
    db.upload(b.data(), n);

    TINYLLM_LAUNCH(vector_add, dim3((n + 127) / 128), dim3(128), 0, nullptr, da.get(), db.get(), dc.get(), n);
    TINYLLM_CUDA_CHECK_LAUNCH();
    dc.download(c.data(), n);
    for (int i = 0; i < n; ++i) ASSERT_EQ(c[i], a[i] + b[i]) << "i=" << i;
}

TEST_F(CudaCompat, DeviceBufferMoveTransfersOwnership) {
    tinyllm::DeviceBuffer<int> src(8);
    int* raw = src.get();
    ASSERT_NE(raw, nullptr);

    tinyllm::DeviceBuffer<int> dst(std::move(src));
    EXPECT_EQ(dst.get(), raw);
    EXPECT_EQ(dst.size(), 8u);
    EXPECT_EQ(src.get(), nullptr);
    EXPECT_EQ(src.size(), 0u);

    tinyllm::DeviceBuffer<int> other(4);
    other = std::move(dst);
    EXPECT_EQ(other.get(), raw);
    EXPECT_EQ(other.size(), 8u);

    tinyllm::DeviceBuffer<int> empty;
    EXPECT_EQ(empty.get(), nullptr);
    EXPECT_EQ(empty.bytes(), 0u);
}
