#pragma once
// =============================================================================
// cuda_compat.h: el mismo código CUDA compila con nvcc (GPU real) o con g++ (emulado en CPU).
//
// La emulación la hace la cabecera provista, external/course/ec2/common/cuda_compat.h, que se usa
// sin modificar (su SHA-256 está en SHA256SUMS). Este archivo es una capa fina sobre ella (ADR-019):
// agrega solo lo que el proyecto usa y la provista no trae.
//   - TINYLLM_LAUNCH: lanzamiento con memoria compartida dinámica y stream, con la validación de
//     la T4 (más de 1024 hilos por bloque -> cudaErrorInvalidValue).
//   - TINYLLM_DYNAMIC_SHARED: memoria compartida dinámica.
//   - Atómicas de 64 bits y de double, eventos, streams, memoria fijada, códigos de error con su
//     texto, __forceinline__ e intrínsecas matemáticas.
// La provista se incluye en los dos modos: así los mismos nombres existen con y sin GPU.
//
// Reglas para escribir kernels portables (se cumplen en ambos modos):
//   1. Lanzar siempre con TINYLLM_LAUNCH(kernel, grid, block, smem, stream, args...), no con <<< >>>.
//   2. Memoria compartida dinámica con TINYLLM_DYNAMIC_SHARED(tipo, nombre), no con extern __shared__.
//   3. No depender del orden entre bloques ni de que corran en paralelo.
//   4. Ningún hilo retorna antes de un __syncthreads: se usan guardas (if (i < n) {...}) y todos
//      los hilos del bloque llegan a cada barrera. En la emulación provista, un `return` temprano
//      bloquea al resto del bloque para siempre; en CUDA, una barrera en código divergente es
//      comportamiento no definido.
//   5. Los shuffles y __syncwarp los llaman todos los carriles del warp.
//   6. No usar para otra cosa los nombres globales de la provista: launch, CHECK, Timer, cdiv,
//      imin, imax, fminf_, fmaxf_, BY_BACKEND, CUDA_BACKEND.
//
// La emulación busca corrección, no velocidad: sirve para probar kernels sin GPU, nunca para medir.
// =============================================================================

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#if defined(__CUDACC__)
// ---------------------------------------------------------------------------------------------
// Modo GPU real
// ---------------------------------------------------------------------------------------------
#include "ec2/common/cuda_compat.h"

#define TINYLLM_CUDA_EMULATED 0
#define TINYLLM_LAUNCH(kernel, grid, block, smem, stream, ...) \
    kernel<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
#define TINYLLM_DYNAMIC_SHARED(type, name) extern __shared__ type name[]

#else
// ---------------------------------------------------------------------------------------------
// Modo emulado en CPU
// ---------------------------------------------------------------------------------------------
// Primero la biblioteca estándar: la provista define macros (__shared__, __restrict__, ...) que
// no deben alcanzar a otras cabeceras.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <vector>

#include "ec2/common/cuda_compat.h"

#define TINYLLM_CUDA_EMULATED 1

// --- Calificadores que la provista no define --------------------------------------------------
// __noinline__ no se define a propósito: GCC reciente usa __attribute__((__noinline__)) en la
// biblioteca estándar y la macro la rompería (P-009).
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n) alignas(n)

// --- Tipos vectoriales que faltan (float4 y dim3 vienen de la provista) -------------------------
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

// --- Códigos de error que faltan (la provista define cudaSuccess y cudaErrorInvalidConfiguration)
constexpr cudaError_t cudaErrorInvalidValue = 1;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr cudaError_t cudaErrorNoDevice = 100;

namespace tinyllm::cuda_compat::detail {

constexpr std::size_t kMaxThreadsPerBlock = 1024;
constexpr std::size_t kMaxSharedBytesPerBlock = 48 * 1024;  // límite por defecto de la T4

// Registra un error de lanzamiento donde lo lee cudaGetLastError de la provista.
inline void set_launch_error(cudaError_t e) { emu::lastLaunchError = e; }

// La provista guarda en variables globales la barrera del bloque, blockDim y gridDim: dos
// lanzamientos simultáneos desde hilos distintos del host se pisarían. Se serializan.
inline std::mutex& launch_mutex() {
    static std::mutex m;
    return m;
}

// Memoria compartida dinámica: un búfer por lanzamiento. Los bloques corren de a uno, así que
// basta uno para todos. operator new lo alinea a 16 bytes (float4, double).
inline std::vector<unsigned char>& dynamic_shared_buffer() {
    static std::vector<unsigned char> buffer;
    return buffer;
}
inline unsigned char* dynamic_shared_memory() { return dynamic_shared_buffer().data(); }

template <typename Kernel, typename... Args>
void launch(dim3 grid, dim3 block, std::size_t shared_bytes, Kernel kernel, Args... args) {
    const std::size_t threads = std::size_t{block.x} * block.y * block.z;
    // Mismo código que la T4 con CUDA 12; la provista daría cudaErrorInvalidConfiguration.
    if (threads > kMaxThreadsPerBlock) return set_launch_error(cudaErrorInvalidValue);
    if (shared_bytes > kMaxSharedBytesPerBlock) return set_launch_error(cudaErrorInvalidConfiguration);

    std::lock_guard<std::mutex> lock(launch_mutex());
    dynamic_shared_buffer().assign(shared_bytes, 0);
    ::launch(kernel, grid, block, args...);  // la provista valida el resto de la configuración
}

template <typename T>
T atomic_cas_loop_add(T* address, T value) {
    T old;
    __atomic_load(address, &old, emu::kCudaAtomicFunctionOrder);  // lectura atómica: si no, es una carrera
    T desired = old + value;
    while (!__atomic_compare_exchange(address, &old, &desired, true, emu::kCudaAtomicFunctionOrder,
                                      emu::kCudaAtomicFunctionOrder)) {
        desired = old + value;
    }
    return old;
}

}  // namespace tinyllm::cuda_compat::detail

// --- Atómicas que faltan (con el mismo orden de memoria relajado que las de la provista) ---------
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

// --- Funciones matemáticas e intrínsecas de dispositivo -----------------------------------------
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
// En CUDA, min y max existen sin calificar en código de dispositivo.
inline int min(int a, int b) { return a < b ? a : b; }
inline int max(int a, int b) { return a > b ? a : b; }
inline unsigned int min(unsigned int a, unsigned int b) { return a < b ? a : b; }
inline unsigned int max(unsigned int a, unsigned int b) { return a > b ? a : b; }

// --- Runtime que falta: memoria fijada, copias asíncronas, streams y eventos --------------------
// Todo es síncrono: cuando una función vuelve, el trabajo ya está hecho.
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

// --- Macros portables ------------------------------------------------------------------------------
#define TINYLLM_LAUNCH(kernel, grid, block, smem, stream, ...) \
    ((void)(stream), tinyllm::cuda_compat::detail::launch((grid), (block), (smem), (kernel), __VA_ARGS__))

#define TINYLLM_DYNAMIC_SHARED(type, name) \
    type* name = reinterpret_cast<type*>(tinyllm::cuda_compat::detail::dynamic_shared_memory())

#endif  // __CUDACC__

// --- Común a ambos modos ---------------------------------------------------------------------------
namespace tinyllm::cuda_compat {

// ¿Se pueden ejecutar kernels? En modo emulado siempre (la "GPU" es la CPU). Con nvcc, solo si
// hay una GPU y un driver; las pruebas lo usan para omitirse en máquinas sin GPU.
inline bool device_available() {
#if TINYLLM_CUDA_EMULATED
    return true;
#else
    int count = 0;
    const bool ok = cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
    cudaGetLastError();  // limpia el error si no hay GPU
    return ok;
#endif
}

// Texto de un código de error. En modo emulado, cudaGetErrorString de la provista solo conoce
// cudaErrorInvalidConfiguration y para el resto diría "no error": aquí se completan los demás.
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

}  // namespace tinyllm::cuda_compat

// Verifica una llamada al runtime y aborta con archivo y línea si falla.
#define TINYLLM_CUDA_CHECK(call)                                                              \
    do {                                                                                     \
        const cudaError_t tinyllm_err_ = (call);                                             \
        if (tinyllm_err_ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         tinyllm::cuda_compat::error_string(tinyllm_err_));                  \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

// Comprueba el último lanzamiento (errores de configuración) y espera a que termine.
#define TINYLLM_CUDA_CHECK_LAUNCH()                  \
    do {                                             \
        TINYLLM_CUDA_CHECK(cudaGetLastError());      \
        TINYLLM_CUDA_CHECK(cudaDeviceSynchronize()); \
    } while (0)
