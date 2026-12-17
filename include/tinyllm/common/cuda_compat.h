#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__)
#include "ec2/common/cuda_compat.h"

#define TINYLLM_CUDA_EMULATED 0
#define TINYLLM_LAUNCH(kernel, grid, block, smem, stream, ...) \
    kernel<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
#define TINYLLM_DYNAMIC_SHARED(type, name) extern __shared__ type name[]

#else
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "ec2/common/cuda_compat.h"

#define TINYLLM_CUDA_EMULATED 1

#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n) alignas(n)

struct alignas(8) float2 {
    float x, y;
};
struct alignas(8) int2 {
    int x, y;
};
struct alignas(16) int4 {
    int x, y, z, w;
};
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorNoDevice = 100;

namespace tinyllm::cuda_compat::detail {

constexpr std::size_t kMaxThreadsPerBlock = 1024;
constexpr std::size_t kMaxSharedBytesPerBlock = 48 * 1024;

inline void set_launch_error(cudaError_t e) { emu::lastLaunchError = e; }

inline std::mutex& launch_mutex() {
    static std::mutex m;
    return m;
}

inline std::vector<unsigned char>& dynamic_shared_buffer() {
    static std::vector<unsigned char> buffer;
    return buffer;
}
inline unsigned char* dynamic_shared_memory() { return dynamic_shared_buffer().data(); }

template <typename Kernel, typename... Args>
void launch(dim3 grid, dim3 block, std::size_t shared_bytes, Kernel kernel, Args... args) {
    const std::size_t threads = std::size_t{block.x} * block.y * block.z;
    if (threads > kMaxThreadsPerBlock) return set_launch_error(cudaErrorInvalidValue);
    if (shared_bytes > kMaxSharedBytesPerBlock) return set_launch_error(cudaErrorInvalidConfiguration);

    std::lock_guard<std::mutex> lock(launch_mutex());
    dynamic_shared_buffer().assign(shared_bytes, 0);
    ::launch(kernel, grid, block, args...);
}

template <typename T>
T atomic_cas_loop_add(T* address, T value) {
    T old;
    __atomic_load(address, &old, emu::kCudaAtomicFunctionOrder);
    T desired = old + value;
    while (!__atomic_compare_exchange(address, &old, &desired, true, emu::kCudaAtomicFunctionOrder,
                                      emu::kCudaAtomicFunctionOrder)) {
        desired = old + value;
    }
    return old;
}

}

inline unsigned long long atomicMax(unsigned long long* a, unsigned long long v) {
    return emu::atomicStoreMaximum(a, v);
}
inline double atomicAdd(double* a, double v) { return tinyllm::cuda_compat::detail::atomic_cas_loop_add(a, v); }
inline unsigned int atomicSub(unsigned int* a, unsigned int v) {
    return __atomic_fetch_sub(a, v, emu::kCudaAtomicFunctionOrder);
}
inline unsigned int atomicExch(unsigned int* a, unsigned int v) {
    return __atomic_exchange_n(a, v, emu::kCudaAtomicFunctionOrder);
}
inline float atomicExch(float* a, float v) {
    float old;
    __atomic_exchange(a, &v, &old, emu::kCudaAtomicFunctionOrder);
    return old;
}
inline unsigned int atomicCAS(unsigned int* a, unsigned int compare, unsigned int value) {
    return emu::atomicCompareAndSwap(a, compare, value);
}

inline float __expf(float x) { return std::exp(x); }
inline float __logf(float x) { return std::log(x); }
inline float __powf(float x, float y) { return std::pow(x, y); }
inline float __fdividef(float x, float y) { return x / y; }
inline float __frcp_rn(float x) { return 1.0f / x; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
inline float __saturatef(float x) { return std::min(1.0f, std::max(0.0f, x)); }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
inline int __float_as_int(float f) {
    int i;
    std::memcpy(&i, &f, sizeof(i));
    return i;
}
inline float __int_as_float(int i) {
    float f;
    std::memcpy(&f, &i, sizeof(f));
    return f;
}
inline unsigned int __float_as_uint(float f) {
    unsigned int u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}
inline float __uint_as_float(unsigned int u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}
template <typename T>
T __ldg(const T* p) {
    return *p;
}
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
inline unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }

template <typename T>
cudaError_t cudaMallocHost(T** ptr, std::size_t bytes) {
    return cudaMalloc(ptr, bytes);
}
inline cudaError_t cudaFreeHost(void* ptr) { return cudaFree(ptr); }

struct CUstream_st {};
using cudaStream_t = CUstream_st*;
struct CUevent_st {
    std::chrono::steady_clock::time_point time;
};
using cudaEvent_t = CUevent_st*;

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind,
                                   cudaStream_t = nullptr) {
    return cudaMemcpy(dst, src, bytes, kind);
}
inline cudaError_t cudaMemsetAsync(void* dst, int value, std::size_t bytes, cudaStream_t = nullptr) {
    return cudaMemset(dst, value, bytes);
}

inline cudaError_t cudaStreamCreate(cudaStream_t* s) {
    *s = new CUstream_st{};
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
    delete s;
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }

inline cudaError_t cudaEventCreate(cudaEvent_t* e) {
    *e = new CUevent_st{};
    return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    delete e;
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t = nullptr) {
    e->time = std::chrono::steady_clock::now();
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t stop) {
    *ms = std::chrono::duration<float, std::milli>(stop->time - start->time).count();
    return cudaSuccess;
}

#define TINYLLM_LAUNCH(kernel, grid, block, smem, stream, ...) \
    ((void)(stream), tinyllm::cuda_compat::detail::launch((grid), (block), (smem), (kernel), __VA_ARGS__))

#define TINYLLM_DYNAMIC_SHARED(type, name) \
    type* name = reinterpret_cast<type*>(tinyllm::cuda_compat::detail::dynamic_shared_memory())

#endif

namespace tinyllm::cuda_compat {

inline bool device_available() {
#if TINYLLM_CUDA_EMULATED
    return true;
#else
    int count = 0;
    const bool ok = cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    cudaGetLastError();
    return ok;
#endif
}

inline const char* error_string(cudaError_t e) {
#if TINYLLM_CUDA_EMULATED
    switch (e) {
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorNoDevice: return "no CUDA-capable device is detected";
        default: break;
    }
#endif
    return cudaGetErrorString(e);
}

}

#define TINYLLM_CUDA_CHECK(call)                                                              \
    do {                                                                                     \
        const cudaError_t tinyllm_err_ = (call);                                             \
        if (tinyllm_err_ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         tinyllm::cuda_compat::error_string(tinyllm_err_));                  \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

#define TINYLLM_CUDA_CHECK_LAUNCH()                  \
    do {                                             \
        TINYLLM_CUDA_CHECK(cudaGetLastError());      \
        TINYLLM_CUDA_CHECK(cudaDeviceSynchronize()); \
    } while (0)
