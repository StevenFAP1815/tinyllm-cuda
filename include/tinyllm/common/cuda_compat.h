#pragma once
// =============================================================================
// cuda_compat.h: el mismo código CUDA compila con nvcc (GPU real) o con g++ (emulado en CPU).
//
// Con nvcc (__CUDACC__ definido) solo incluye el runtime de CUDA y define las macros portables.
// Sin nvcc emula el modelo de ejecución de CUDA en CPU:
//   - Cada lanzamiento crea blockDim hilos de sistema; los bloques se ejecutan uno tras otro.
//   - threadIdx/blockIdx/blockDim/gridDim son variables thread_local.
//   - __syncthreads y __syncwarp son barreras reales entre esos hilos.
//   - __shared__ estático es una variable `static` (visible por todos los hilos del bloque).
//   - Shuffles de warp con un búfer por warp; atómicas con las primitivas __atomic de GCC.
//   - cudaMalloc/cudaMemcpy/eventos/streams sobre memoria del host, de forma síncrona.
//
// Reglas para escribir kernels portables (se cumplen en ambos modos):
//   1. Lanzar siempre con TINYLLM_LAUNCH(kernel, grid, block, smem, stream, args...), no con <<< >>>.
//   2. Memoria compartida dinámica con TINYLLM_DYNAMIC_SHARED(tipo, nombre), no con extern __shared__.
//   3. No depender del orden entre bloques ni de que corran en paralelo.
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
#include <cuda_runtime.h>

#define TINYLLM_CUDA_EMULATED 0
#define TINYLLM_LAUNCH(kernel, grid, block, smem, stream, ...) \
    kernel<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
#define TINYLLM_DYNAMIC_SHARED(type, name) extern __shared__ type name[]

#else
// ---------------------------------------------------------------------------------------------
// Modo emulado en CPU
// ---------------------------------------------------------------------------------------------
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#define TINYLLM_CUDA_EMULATED 1

// --- Calificadores: en CPU no significan nada, salvo __shared__ ------------------------------
#define __global__
#define __device__
#define __host__
#define __constant__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define __launch_bounds__(...)
#define __align__(n) alignas(n)
// Los bloques se ejecutan de a uno, así que una variable `static` dentro del kernel es
// exactamente "una copia por bloque visible por todos sus hilos".
#define __shared__ static

// --- Tipos de índice -------------------------------------------------------------------------
struct uint3 {
    unsigned int x, y, z;
};

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
    constexpr dim3(uint3 v) : x(v.x), y(v.y), z(v.z) {}
    constexpr operator uint3() const { return uint3{x, y, z}; }
};

// Tipos vectoriales con la alineación de CUDA (permiten accesos de 8 y 16 bytes).
struct alignas(8) float2 {
    float x, y;
};
struct alignas(16) float4 {
    float x, y, z, w;
};
struct alignas(8) int2 {
    int x, y;
};
struct alignas(16) int4 {
    int x, y, z, w;
};
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

inline thread_local uint3 threadIdx{0, 0, 0};
inline thread_local uint3 blockIdx{0, 0, 0};
inline thread_local dim3 blockDim{1, 1, 1};
inline thread_local dim3 gridDim{1, 1, 1};
constexpr int warpSize = 32;

// --- Errores ----------------------------------------------------------------------------------
enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorInvalidValue = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidConfiguration = 9,
    cudaErrorNoDevice = 100,
};
using cudaError = cudaError_t;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

namespace tinyllm::cuda_compat::detail {

inline thread_local cudaError_t last_error = cudaSuccess;

inline cudaError_t set_error(cudaError_t e) {
    if (e != cudaSuccess) last_error = e;
    return e;
}

// Barrera reutilizable con "abandono": un hilo que termina el kernel deja de contar para
// los __syncthreads de los demás (como en GPU, donde un hilo que retornó no bloquea al resto).
class Barrier {
public:
    void reset(int expected) {
        std::lock_guard<std::mutex> lock(mutex_);
        expected_ = expected;
        count_ = 0;
    }

    void arrive_and_wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const unsigned long generation = generation_;
        if (++count_ >= expected_) {
            release();
        } else {
            cv_.wait(lock, [&] { return generation_ != generation; });
        }
    }

    void arrive_and_drop() {
        std::lock_guard<std::mutex> lock(mutex_);
        --expected_;
        if (count_ > 0 && count_ >= expected_) release();
    }

private:
    void release() {
        count_ = 0;
        ++generation_;
        cv_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable cv_;
    int expected_ = 0;
    int count_ = 0;
    unsigned long generation_ = 0;
};

// Estado de un bloque en ejecución, compartido por sus hilos.
struct BlockContext {
    Barrier block_barrier;                       // __syncthreads
    std::vector<std::unique_ptr<Barrier>> warps;  // __syncwarp y shuffles
    std::vector<std::uint64_t> shuffle_slots;     // un valor por hilo para los shuffles
    std::vector<int> warp_sizes;                  // hilos de cada warp (el último puede ser parcial)
    std::unique_ptr<unsigned char[]> dynamic_shared;
};

inline thread_local BlockContext* current_block = nullptr;
inline thread_local int linear_tid = 0;

inline int lane_id() { return linear_tid % warpSize; }
inline int warp_id() { return linear_tid / warpSize; }

// Los lanzamientos se serializan: los __shared__ `static` no pueden compartirse entre dos
// kernels que corran a la vez desde hilos distintos del host.
inline std::mutex& launch_mutex() {
    static std::mutex m;
    return m;
}

constexpr std::size_t kMaxThreadsPerBlock = 1024;
constexpr std::size_t kMaxSharedBytesPerBlock = 48 * 1024;  // límite por defecto de la T4

template <typename Kernel, typename... Args>
cudaError_t launch(dim3 grid, dim3 block, std::size_t shared_bytes, Kernel kernel, Args... args) {
    const std::size_t threads = std::size_t{block.x} * block.y * block.z;
    const std::size_t blocks = std::size_t{grid.x} * grid.y * grid.z;
    // Mismos códigos que la T4 con CUDA 12: más de 1024 hilos por bloque -> cudaErrorInvalidValue.
    if (threads > kMaxThreadsPerBlock) return set_error(cudaErrorInvalidValue);
    if (threads == 0 || blocks == 0 || shared_bytes > kMaxSharedBytesPerBlock) {
        return set_error(cudaErrorInvalidConfiguration);
    }

    std::lock_guard<std::mutex> launch_lock(launch_mutex());

    const int nthreads = static_cast<int>(threads);
    const int nwarps = (nthreads + warpSize - 1) / warpSize;

    BlockContext ctx;
    ctx.shuffle_slots.assign(threads, 0);
    ctx.warp_sizes.resize(static_cast<std::size_t>(nwarps));
    for (int w = 0; w < nwarps; ++w) {
        ctx.warp_sizes[static_cast<std::size_t>(w)] = std::min(warpSize, nthreads - w * warpSize);
        ctx.warps.push_back(std::make_unique<Barrier>());
    }
    if (shared_bytes > 0) ctx.dynamic_shared.reset(new unsigned char[shared_bytes]);

    // Dos fases al final de cada bloque: todos terminan, el hilo 0 reinicia las barreras,
    // y recién entonces empieza el siguiente bloque.
    Barrier end_of_block;
    end_of_block.reset(nthreads);
    auto reset_barriers = [&] {
        ctx.block_barrier.reset(nthreads);
        for (int w = 0; w < nwarps; ++w) {
            ctx.warps[static_cast<std::size_t>(w)]->reset(ctx.warp_sizes[static_cast<std::size_t>(w)]);
        }
    };
    reset_barriers();

    auto worker = [&](int tid) {
        current_block = &ctx;
        linear_tid = tid;
        blockDim = block;
        gridDim = grid;
        const unsigned int t = static_cast<unsigned int>(tid);
        threadIdx = uint3{t % block.x, (t / block.x) % block.y, t / (block.x * block.y)};

        for (unsigned int bz = 0; bz < grid.z; ++bz) {
            for (unsigned int by = 0; by < grid.y; ++by) {
                for (unsigned int bx = 0; bx < grid.x; ++bx) {
                    blockIdx = uint3{bx, by, bz};
                    kernel(args...);
                    // Este hilo terminó: ya no participa en barreras de este bloque.
                    ctx.block_barrier.arrive_and_drop();
                    ctx.warps[static_cast<std::size_t>(warp_id())]->arrive_and_drop();

                    end_of_block.arrive_and_wait();
                    if (tid == 0) reset_barriers();
                    end_of_block.arrive_and_wait();
                }
            }
        }
        current_block = nullptr;
    };

    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int tid = 0; tid < nthreads; ++tid) pool.emplace_back(worker, tid);
    for (auto& th : pool) th.join();
    return cudaSuccess;
}

// Intercambio de un valor entre los hilos de un warp.
template <typename T>
T warp_exchange(T value, int src_lane) {
    static_assert(sizeof(T) <= sizeof(std::uint64_t), "shuffle de tipos de hasta 8 bytes");
    static_assert(std::is_trivially_copyable<T>::value, "shuffle de tipos triviales");
    BlockContext& ctx = *current_block;
    Barrier& warp = *ctx.warps[static_cast<std::size_t>(warp_id())];
    const int base = warp_id() * warpSize;
    const int active = ctx.warp_sizes[static_cast<std::size_t>(warp_id())];

    std::uint64_t raw = 0;
    std::memcpy(&raw, &value, sizeof(T));
    ctx.shuffle_slots[static_cast<std::size_t>(linear_tid)] = raw;
    warp.arrive_and_wait();  // todos escribieron

    T result = value;  // un carril fuera de rango devuelve su propio valor
    if (src_lane >= 0 && src_lane < active) {
        std::memcpy(&result, &ctx.shuffle_slots[static_cast<std::size_t>(base + src_lane)], sizeof(T));
    }
    warp.arrive_and_wait();  // todos leyeron: el búfer se puede reutilizar
    return result;
}

template <typename T>
T atomic_cas_loop_add(T* address, T value) {
    T old;
    __atomic_load(address, &old, __ATOMIC_SEQ_CST);  // lectura atómica: si no, es una carrera
    T desired;
    do {
        desired = old + value;
    } while (!__atomic_compare_exchange(address, &old, &desired, false, __ATOMIC_SEQ_CST,
                                        __ATOMIC_SEQ_CST));
    return old;
}

}  // namespace tinyllm::cuda_compat::detail

// --- Sincronización y warps --------------------------------------------------------------------
inline void __syncthreads() {
    tinyllm::cuda_compat::detail::current_block->block_barrier.arrive_and_wait();
}

inline void __syncwarp(unsigned int /*mask*/ = 0xffffffffu) {
    namespace d = tinyllm::cuda_compat::detail;
    d::current_block->warps[static_cast<std::size_t>(d::warp_id())]->arrive_and_wait();
}

template <typename T>
T __shfl_sync(unsigned int /*mask*/, T value, int src_lane, int width = warpSize) {
    namespace d = tinyllm::cuda_compat::detail;
    const int segment = d::lane_id() / width * width;
    return d::warp_exchange(value, segment + (src_lane % width));
}

template <typename T>
T __shfl_down_sync(unsigned int /*mask*/, T value, unsigned int delta, int width = warpSize) {
    namespace d = tinyllm::cuda_compat::detail;
    const int lane = d::lane_id();
    const int src = lane + static_cast<int>(delta);
    const bool inside = (src / width) == (lane / width);
    return d::warp_exchange(value, inside ? src : lane);
}

template <typename T>
T __shfl_up_sync(unsigned int /*mask*/, T value, unsigned int delta, int width = warpSize) {
    namespace d = tinyllm::cuda_compat::detail;
    const int lane = d::lane_id();
    const int src = lane - static_cast<int>(delta);
    const bool inside = src >= 0 && (src / width) == (lane / width);
    return d::warp_exchange(value, inside ? src : lane);
}

template <typename T>
T __shfl_xor_sync(unsigned int /*mask*/, T value, int lane_mask, int width = warpSize) {
    namespace d = tinyllm::cuda_compat::detail;
    const int lane = d::lane_id();
    const int src = lane ^ lane_mask;
    const bool inside = (src / width) == (lane / width);
    return d::warp_exchange(value, inside ? src : lane);
}

// --- Atómicas ------------------------------------------------------------------------------------
inline int atomicAdd(int* a, int v) { return __atomic_fetch_add(a, v, __ATOMIC_SEQ_CST); }
inline unsigned int atomicAdd(unsigned int* a, unsigned int v) {
    return __atomic_fetch_add(a, v, __ATOMIC_SEQ_CST);
}
inline unsigned long long atomicAdd(unsigned long long* a, unsigned long long v) {
    return __atomic_fetch_add(a, v, __ATOMIC_SEQ_CST);
}
inline float atomicAdd(float* a, float v) {
    return tinyllm::cuda_compat::detail::atomic_cas_loop_add(a, v);
}
inline double atomicAdd(double* a, double v) {
    return tinyllm::cuda_compat::detail::atomic_cas_loop_add(a, v);
}
inline int atomicSub(int* a, int v) { return __atomic_fetch_sub(a, v, __ATOMIC_SEQ_CST); }
inline unsigned int atomicSub(unsigned int* a, unsigned int v) {
    return __atomic_fetch_sub(a, v, __ATOMIC_SEQ_CST);
}

template <typename T>
T tinyllm_atomic_minmax(T* a, T v, bool want_max) {
    T old = __atomic_load_n(a, __ATOMIC_SEQ_CST);
    while ((want_max ? v > old : v < old) &&
           !__atomic_compare_exchange_n(a, &old, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
    }
    return old;
}
inline int atomicMax(int* a, int v) { return tinyllm_atomic_minmax(a, v, true); }
inline unsigned int atomicMax(unsigned int* a, unsigned int v) {
    return tinyllm_atomic_minmax(a, v, true);
}
inline unsigned long long atomicMax(unsigned long long* a, unsigned long long v) {
    return tinyllm_atomic_minmax(a, v, true);
}
inline int atomicMin(int* a, int v) { return tinyllm_atomic_minmax(a, v, false); }
inline unsigned int atomicMin(unsigned int* a, unsigned int v) {
    return tinyllm_atomic_minmax(a, v, false);
}

template <typename T>
T tinyllm_atomic_cas(T* a, T compare, T value) {
    __atomic_compare_exchange_n(a, &compare, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return compare;  // en caso de fallo, compare contiene el valor que había
}
inline int atomicCAS(int* a, int c, int v) { return tinyllm_atomic_cas(a, c, v); }
inline unsigned int atomicCAS(unsigned int* a, unsigned int c, unsigned int v) {
    return tinyllm_atomic_cas(a, c, v);
}
inline unsigned long long atomicCAS(unsigned long long* a, unsigned long long c,
                                    unsigned long long v) {
    return tinyllm_atomic_cas(a, c, v);
}
inline int atomicExch(int* a, int v) { return __atomic_exchange_n(a, v, __ATOMIC_SEQ_CST); }
inline unsigned int atomicExch(unsigned int* a, unsigned int v) {
    return __atomic_exchange_n(a, v, __ATOMIC_SEQ_CST);
}
inline float atomicExch(float* a, float v) {
    float old;
    __atomic_exchange(a, &v, &old, __ATOMIC_SEQ_CST);
    return old;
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

// --- Runtime: memoria, streams, eventos ----------------------------------------------------------
struct CUstream_st {};
using cudaStream_t = CUstream_st*;
struct CUevent_st {
    std::chrono::steady_clock::time_point time;
};
using cudaEvent_t = CUevent_st*;

inline const char* cudaGetErrorString(cudaError_t e) {
    switch (e) {
        case cudaSuccess: return "no error";
        case cudaErrorInvalidValue: return "invalid argument";
        case cudaErrorMemoryAllocation: return "out of memory";
        case cudaErrorInvalidConfiguration: return "invalid configuration argument";
        case cudaErrorNoDevice: return "no CUDA-capable device is detected";
    }
    return "unknown error";
}
inline cudaError_t cudaGetLastError() {
    const cudaError_t e = tinyllm::cuda_compat::detail::last_error;
    tinyllm::cuda_compat::detail::last_error = cudaSuccess;
    return e;
}
inline cudaError_t cudaPeekAtLastError() { return tinyllm::cuda_compat::detail::last_error; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }  // todo es síncrono

inline cudaError_t cudaMalloc(void** ptr, std::size_t bytes) {
    if (ptr == nullptr) return tinyllm::cuda_compat::detail::set_error(cudaErrorInvalidValue);
    *ptr = std::malloc(bytes == 0 ? 1 : bytes);
    return *ptr ? cudaSuccess : tinyllm::cuda_compat::detail::set_error(cudaErrorMemoryAllocation);
}
template <typename T>
cudaError_t cudaMalloc(T** ptr, std::size_t bytes) {
    return cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
}
inline cudaError_t cudaFree(void* ptr) {
    std::free(ptr);
    return cudaSuccess;
}
inline cudaError_t cudaMallocHost(void** ptr, std::size_t bytes) { return cudaMalloc(ptr, bytes); }
template <typename T>
cudaError_t cudaMallocHost(T** ptr, std::size_t bytes) {
    return cudaMalloc(reinterpret_cast<void**>(ptr), bytes);
}
inline cudaError_t cudaFreeHost(void* ptr) { return cudaFree(ptr); }

inline cudaError_t cudaMemcpy(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind) {
    if (bytes > 0) std::memmove(dst, src, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                   cudaMemcpyKind kind, cudaStream_t = nullptr) {
    return cudaMemcpy(dst, src, bytes, kind);
}
inline cudaError_t cudaMemset(void* dst, int value, std::size_t bytes) {
    std::memset(dst, value, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemsetAsync(void* dst, int value, std::size_t bytes,
                                   cudaStream_t = nullptr) {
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
inline cudaError_t cudaGetDeviceCount(int* count) {
    *count = 0;
    return tinyllm::cuda_compat::detail::set_error(cudaErrorNoDevice);
}

// --- Macros portables ------------------------------------------------------------------------------
#define TINYLLM_LAUNCH(kernel, grid, block, smem, stream, ...)                                    \
    ((void)(stream), tinyllm::cuda_compat::detail::set_error(                                     \
                         tinyllm::cuda_compat::detail::launch((grid), (block), (smem), (kernel), \
                                                              __VA_ARGS__)))

#define TINYLLM_DYNAMIC_SHARED(type, name) \
    type* name = reinterpret_cast<type*>(tinyllm::cuda_compat::detail::current_block->dynamic_shared.get())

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

}  // namespace tinyllm::cuda_compat

// Verifica una llamada al runtime y aborta con archivo y línea si falla.
#define TINYLLM_CUDA_CHECK(call)                                                              \
    do {                                                                                     \
        const cudaError_t tinyllm_err_ = (call);                                             \
        if (tinyllm_err_ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(tinyllm_err_));                                  \
            std::abort();                                                                    \
        }                                                                                    \
    } while (0)

// Comprueba el último lanzamiento (errores de configuración) y espera a que termine.
#define TINYLLM_CUDA_CHECK_LAUNCH()                  \
    do {                                             \
        TINYLLM_CUDA_CHECK(cudaGetLastError());      \
        TINYLLM_CUDA_CHECK(cudaDeviceSynchronize()); \
    } while (0)
