// Entrenamiento del BPE en GPU (subetapa 1.5, ADR-017). Mismas reglas que train_bpe (ADR-013) y
// el mismo esquema de tres fases que CPU-mt (ADR-015), ahora con miles de hilos:
//
//   1. Conteo:    histograma V x V en memoria global; un hilo por par adyacente, atomicAdd.
//   2. Elección:  reducción del máximo sobre la tabla con una clave de 64 bits que codifica la
//                 regla de desempate; warp (shuffles) -> bloque (memoria compartida) -> atomicMax.
//   3. Fusión:    compactación con scan en tres kernels: cada bloque cuenta cuántos tokens deja,
//                 un bloque calcula el prefijo exclusivo de esos conteos y cada bloque escribe los
//                 suyos en su desplazamiento. Es el contar -> prefijo -> escribir de CPU-mt.
//
// El host solo recibe 8 bytes (el mejor par) y 4 bytes (la nueva longitud) por iteración.
// Compila con nvcc (GPU) o con g++ a través de cuda_compat.h (emulado, solo para probar).

#include "tinyllm/tokenizer/bpe_trainer.h"
#include "tinyllm/tokenizer/tokenizer.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"

namespace tinyllm::tokenizer {

namespace {

constexpr unsigned int kBlock = 256;          // hilos por bloque en todos los kernels
constexpr unsigned int kWarp = 32;
constexpr unsigned int kWarpsPerBlock = kBlock / kWarp;
constexpr unsigned int kFullMask = 0xffffffffu;
constexpr unsigned int kMaxCountBlocks = 1024;  // conteo: bucle grid-stride
constexpr unsigned int kMaxArgmaxBlocks = 256;  // reducción: ~6 bloques por SM en la T4 (40 SM)
constexpr unsigned int kArgmaxItemsPerThread = 16;

// --- Clave del mejor par ---------------------------------------------------------------------------
// Conteo en los 32 bits altos y (0xFFFFFFFF - índice) en los bajos: el máximo de la clave es el
// par con mayor conteo y, a igual conteo, el de menor índice a * V + b (la regla de ADR-013).
// Una tabla vacía da la clave 0, que se lee como conteo 0.
__device__ __forceinline__ unsigned long long pack_key(std::uint32_t count, std::uint32_t index) {
    return (static_cast<unsigned long long>(count) << 32) | (0xFFFFFFFFull - index);
}

__device__ __forceinline__ unsigned long long max_key(unsigned long long x, unsigned long long y) {
    return x > y ? x : y;
}

// --- Regla de fusión de izquierda a derecha, decidida por posición ---------------------------------
// ¿Empieza en i una fusión del par (a, b)? Si a != b, toda aparición se fusiona. Si a == b, en una
// racha de a's que empieza en r se fusionan r, r+2, r+4... (ADR-015): se busca el inicio de la
// racha hacia atrás y decide la paridad. Las rachas del texto son cortas, así que el recorrido
// hacia atrás cuesta poco; con una racha de L tokens el peor caso es O(L^2) en total.
__device__ __forceinline__ bool starts_merge(const std::uint32_t* seq, std::size_t n, std::size_t i,
                                             std::uint32_t a, std::uint32_t b) {
    if (i + 1 >= n || seq[i] != a || seq[i + 1] != b) return false;
    if (a != b) return true;
    std::size_t r = i;
    while (r > 0 && seq[r - 1] == a) --r;
    return (i - r) % 2 == 0;
}

// La posición i deja un token en la salida salvo que sea la mitad derecha de una fusión.
__device__ __forceinline__ std::uint32_t keeps_token(const std::uint32_t* seq, std::size_t n, std::size_t i,
                                                     std::uint32_t a, std::uint32_t b) {
    if (i >= n) return 0;
    return (i > 0 && starts_merge(seq, n, i - 1, a, b)) ? 0u : 1u;
}

// --- Scan exclusivo de un bloque de kBlock hilos -----------------------------------------------------
// Dos niveles: scan inclusivo dentro de cada warp con __shfl_up_sync (sin memoria compartida), y
// scan de los totales de los 8 warps en el warp 0. Devuelve el prefijo exclusivo del hilo y deja
// en *block_total la suma del bloque. Todos los hilos del bloque deben llamarla.
__device__ std::uint32_t block_exclusive_scan(std::uint32_t value, std::uint32_t* block_total) {
    __shared__ std::uint32_t warp_sums[kWarpsPerBlock];
    const unsigned int lane = threadIdx.x % kWarp;
    const unsigned int warp = threadIdx.x / kWarp;

    std::uint32_t inclusive = value;
    for (unsigned int d = 1; d < kWarp; d <<= 1) {
        const std::uint32_t y = __shfl_up_sync(kFullMask, inclusive, d);
        if (lane >= d) inclusive += y;
    }
    if (lane == kWarp - 1) warp_sums[warp] = inclusive;
    __syncthreads();

    if (warp == 0) {
        std::uint32_t s = lane < kWarpsPerBlock ? warp_sums[lane] : 0;
        for (unsigned int d = 1; d < kWarpsPerBlock; d <<= 1) {
            const std::uint32_t y = __shfl_up_sync(kFullMask, s, d);
            if (lane >= d) s += y;
        }
        if (lane < kWarpsPerBlock) warp_sums[lane] = s;  // ahora inclusivo entre warps
    }
    __syncthreads();

    const std::uint32_t warp_offset = warp > 0 ? warp_sums[warp - 1] : 0;
    *block_total = warp_sums[kWarpsPerBlock - 1];
    __syncthreads();  // todos leyeron: warp_sums se puede reutilizar en la próxima llamada
    return warp_offset + inclusive - value;
}

// --- Kernels -------------------------------------------------------------------------------------------

// Fase 1: un hilo por par (seq[i], seq[i+1]). Los pares calientes (e·, a·) compiten por la misma
// celda: la atómica serializa esas actualizaciones, pero el resultado es exacto.
__global__ void count_pairs_kernel(const std::uint32_t* seq, std::size_t n, std::uint32_t V,
                                   std::uint32_t* counts) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i + 1 < n;
         i += stride) {
        atomicAdd(&counts[seq[i] * V + seq[i + 1]], 1u);
    }
}

// Fase 2: máximo de la clave sobre las V x V celdas. Cada hilo recorre varias celdas, el warp
// reduce con __shfl_down_sync, el bloque con memoria compartida y un solo atomicMax por bloque.
__global__ void argmax_kernel(const std::uint32_t* counts, std::size_t cells, unsigned long long* best) {
    __shared__ unsigned long long warp_best[kWarpsPerBlock];
    unsigned long long key = 0;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < cells;
         i += stride) {
        const std::uint32_t c = counts[i];
        if (c > 0) key = max_key(key, pack_key(c, static_cast<std::uint32_t>(i)));
    }
    for (unsigned int d = kWarp / 2; d > 0; d >>= 1) {
        key = max_key(key, __shfl_down_sync(kFullMask, key, d));
    }
    const unsigned int lane = threadIdx.x % kWarp;
    const unsigned int warp = threadIdx.x / kWarp;
    if (lane == 0) warp_best[warp] = key;
    __syncthreads();
    if (warp == 0) {
        key = lane < kWarpsPerBlock ? warp_best[lane] : 0;
        for (unsigned int d = kWarp / 2; d > 0; d >>= 1) {
            key = max_key(key, __shfl_down_sync(kFullMask, key, d));
        }
        if (lane == 0 && key > 0) atomicMax(best, key);
    }
}

// Fase 3a (contar): cuántos tokens deja cada bloque de kBlock posiciones.
__global__ void merge_count_kernel(const std::uint32_t* seq, std::size_t n, std::uint32_t a, std::uint32_t b,
                                   std::uint32_t* block_sums) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kBlock + threadIdx.x;
    std::uint32_t total = 0;
    block_exclusive_scan(keeps_token(seq, n, i, a, b), &total);
    if (threadIdx.x == 0) block_sums[blockIdx.x] = total;
}

// Fase 3b (prefijo): scan exclusivo de los conteos de todos los bloques, con un solo bloque que
// avanza de kBlock en kBlock arrastrando el acumulado. Deja la nueva longitud en *new_length.
__global__ void scan_block_sums_kernel(std::uint32_t* sums, std::uint32_t num_blocks, std::uint32_t* new_length) {
    std::uint32_t carry = 0;
    for (std::uint32_t base = 0; base < num_blocks; base += kBlock) {
        const std::uint32_t idx = base + threadIdx.x;
        const std::uint32_t v = idx < num_blocks ? sums[idx] : 0;
        std::uint32_t tile_total = 0;
        const std::uint32_t exclusive = block_exclusive_scan(v, &tile_total);
        if (idx < num_blocks) sums[idx] = carry + exclusive;
        carry += tile_total;
    }
    if (threadIdx.x == 0) *new_length = carry;
}

// Fase 3c (escribir): cada posición que sobrevive escribe su token (el nuevo id si empieza una
// fusión) en desplazamiento del bloque + prefijo dentro del bloque. Sin huecos y en orden.
__global__ void merge_write_kernel(const std::uint32_t* seq, std::size_t n, std::uint32_t a, std::uint32_t b,
                                   std::uint32_t id, const std::uint32_t* block_offsets, std::uint32_t* out) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kBlock + threadIdx.x;
    const std::uint32_t keep = keeps_token(seq, n, i, a, b);
    std::uint32_t total = 0;
    const std::uint32_t pos = block_exclusive_scan(keep, &total);
    if (keep) out[block_offsets[blockIdx.x] + pos] = starts_merge(seq, n, i, a, b) ? id : seq[i];
}

unsigned int blocks_for(std::size_t items, std::size_t per_block, unsigned int max_blocks) {
    const std::size_t blocks = (items + per_block - 1) / per_block;
    if (blocks == 0) return 1;
    return static_cast<unsigned int>(blocks < max_blocks ? blocks : max_blocks);
}

// Eventos CUDA para separar las fases; solo se usan si se piden los tiempos.
class PhaseTimer {
public:
    explicit PhaseTimer(bool enabled) : enabled_(enabled) {
        if (!enabled_) return;
        for (auto& e : events_) TINYLLM_CUDA_CHECK(cudaEventCreate(&e));
    }
    ~PhaseTimer() {
        if (!enabled_) return;
        for (auto& e : events_) cudaEventDestroy(e);
    }
    PhaseTimer(const PhaseTimer&) = delete;
    PhaseTimer& operator=(const PhaseTimer&) = delete;

    void mark(int k) {
        if (enabled_) TINYLLM_CUDA_CHECK(cudaEventRecord(events_[k]));
    }
    // Milisegundos entre las marcas `from` y `to` (espera a que `to` ocurra).
    double elapsed(int from, int to) {
        if (!enabled_) return 0;
        TINYLLM_CUDA_CHECK(cudaEventSynchronize(events_[to]));
        float ms = 0;
        TINYLLM_CUDA_CHECK(cudaEventElapsedTime(&ms, events_[from], events_[to]));
        return ms;
    }

private:
    bool enabled_;
    cudaEvent_t events_[5]{};
};

}  // namespace

bool bpe_gpu_available() { return cuda_compat::device_available(); }
bool bpe_gpu_emulated() { return TINYLLM_CUDA_EMULATED != 0; }

BpeTrainResult train_bpe_gpu(std::string_view text, const BpeTrainConfig& config, BpeGpuTimings* timings) {
    config.validate();
    if (config.vocab_size > kMaxGpuVocabSize) {
        throw std::invalid_argument("train_bpe_gpu: vocab_size debe ser <= " + std::to_string(kMaxGpuVocabSize) +
                                    ", es " + std::to_string(config.vocab_size));
    }
    if (text.size() >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("train_bpe_gpu: el texto supera los 4 GiB que admiten los índices de 32 bits");
    }
    const auto V = static_cast<std::uint32_t>(config.vocab_size);
    const std::size_t cells = static_cast<std::size_t>(V) * V;

    BpeTrainResult result;
    result.input_bytes = text.size();
    result.vocab.reserve(V);
    for (int byte = 0; byte < kNumByteTokens; ++byte) result.vocab.emplace_back(1, static_cast<char>(byte));

    std::vector<TokenId> host_seq(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) host_seq[i] = static_cast<unsigned char>(text[i]);
    BpeGpuTimings local_timings;
    if (text.size() < 2 || V == kNumByteTokens) {  // nada que fusionar: no se toca la GPU
        result.tokens = std::move(host_seq);
        if (timings) *timings = local_timings;
        return result;
    }

    std::size_t n = text.size();
    const std::size_t max_blocks = (n + kBlock - 1) / kBlock;
    DeviceBuffer<std::uint32_t> d_seq(n), d_next(n), d_counts(cells), d_block_sums(max_blocks), d_length(1);
    DeviceBuffer<unsigned long long> d_best(1);
    std::uint32_t* seq = d_seq.get();
    std::uint32_t* next = d_next.get();

    PhaseTimer timer(timings != nullptr);
    timer.mark(0);
    TINYLLM_CUDA_CHECK(cudaMemcpy(seq, host_seq.data(), n * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    timer.mark(1);
    local_timings.upload_ms = timer.elapsed(0, 1);

    while (result.vocab.size() < V && n >= 2) {
        // 1. Conteo.
        timer.mark(0);
        TINYLLM_CUDA_CHECK(cudaMemset(d_counts.get(), 0, d_counts.bytes()));
        TINYLLM_LAUNCH(count_pairs_kernel, dim3(blocks_for(n - 1, kBlock, kMaxCountBlocks)), dim3(kBlock), 0,
                       nullptr, seq, n, V, d_counts.get());
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        timer.mark(1);

        // 2. Mejor par: reducción en la GPU, 8 bytes al host.
        TINYLLM_CUDA_CHECK(cudaMemset(d_best.get(), 0, d_best.bytes()));
        TINYLLM_LAUNCH(argmax_kernel, dim3(blocks_for(cells, kBlock * kArgmaxItemsPerThread, kMaxArgmaxBlocks)),
                       dim3(kBlock), 0, nullptr, d_counts.get(), cells, d_best.get());
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        unsigned long long best = 0;
        TINYLLM_CUDA_CHECK(cudaMemcpy(&best, d_best.get(), sizeof best, cudaMemcpyDeviceToHost));
        timer.mark(2);

        const auto best_count = static_cast<std::uint32_t>(best >> 32);
        const auto best_index = static_cast<std::uint32_t>(0xFFFFFFFFull - (best & 0xFFFFFFFFull));
        if (best_count == 0 || best_count < config.min_frequency) {
            if (timings) {
                local_timings.count_ms += timer.elapsed(0, 1);
                local_timings.argmax_ms += timer.elapsed(1, 2);
            }
            break;
        }
        const TokenId a = best_index / V;
        const TokenId b = best_index % V;
        const auto id = static_cast<TokenId>(result.vocab.size());

        // 3. Fusión: contar -> prefijo -> escribir, y la nueva longitud al host (4 bytes).
        const auto blocks = static_cast<std::uint32_t>((n + kBlock - 1) / kBlock);
        TINYLLM_LAUNCH(merge_count_kernel, dim3(blocks), dim3(kBlock), 0, nullptr, seq, n, a, b,
                       d_block_sums.get());
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        TINYLLM_LAUNCH(scan_block_sums_kernel, dim3(1), dim3(kBlock), 0, nullptr, d_block_sums.get(), blocks,
                       d_length.get());
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        TINYLLM_LAUNCH(merge_write_kernel, dim3(blocks), dim3(kBlock), 0, nullptr, seq, n, a, b, id,
                       d_block_sums.get(), next);
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        std::uint32_t new_length = 0;
        TINYLLM_CUDA_CHECK(cudaMemcpy(&new_length, d_length.get(), sizeof new_length, cudaMemcpyDeviceToHost));
        timer.mark(3);

        if (timings) {
            local_timings.count_ms += timer.elapsed(0, 1);
            local_timings.argmax_ms += timer.elapsed(1, 2);
            local_timings.merge_ms += timer.elapsed(2, 3);
        }
        std::swap(seq, next);
        n = new_length;
        result.merges.push_back({a, b, id, best_count});
        result.vocab.push_back(result.vocab[a] + result.vocab[b]);
    }

    host_seq.resize(n);
    timer.mark(0);
    TINYLLM_CUDA_CHECK(cudaMemcpy(host_seq.data(), seq, n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    timer.mark(4);
    local_timings.download_ms = timer.elapsed(0, 4);
    local_timings.iterations = static_cast<int>(result.merges.size());
    result.tokens = std::move(host_seq);
    if (timings) *timings = local_timings;
    return result;
}

// encode en la GPU (etapa 7, ADR-033): las fusiones del tokenizer en orden de rango, cada una con
// los tres kernels de fusión del entrenamiento. Tras contar y hacer el prefijo se lee la nueva
// longitud (4 bytes); si no cambió, la fusión no aparece en el texto y se salta la escritura.
std::vector<TokenId> encode_gpu(const Tokenizer& tokenizer, std::string_view text, EncodeGpuTimings* timings) {
    if (text.size() >= std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("encode_gpu: el texto supera los 4 GiB que admiten los índices de 32 bits");
    }
    std::vector<TokenId> host_seq(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) host_seq[i] = static_cast<unsigned char>(text[i]);
    EncodeGpuTimings local;
    if (text.size() < 2 || tokenizer.merges().empty()) {
        if (timings) *timings = local;
        return host_seq;
    }

    std::size_t n = text.size();
    const std::size_t max_blocks = (n + kBlock - 1) / kBlock;
    DeviceBuffer<std::uint32_t> d_seq(n), d_next(n), d_block_sums(max_blocks), d_length(1);
    std::uint32_t* seq = d_seq.get();
    std::uint32_t* next = d_next.get();

    PhaseTimer timer(timings != nullptr);
    timer.mark(0);
    TINYLLM_CUDA_CHECK(cudaMemcpy(seq, host_seq.data(), n * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    timer.mark(1);
    const auto& merges = tokenizer.merges();
    for (std::size_t k = 0; k < merges.size() && n >= 2; ++k) {
        const TokenId a = merges[k].first, b = merges[k].second;
        const auto id = static_cast<TokenId>(kNumByteTokens + k);
        const auto blocks = static_cast<std::uint32_t>((n + kBlock - 1) / kBlock);
        TINYLLM_LAUNCH(merge_count_kernel, dim3(blocks), dim3(kBlock), 0, nullptr, seq, n, a, b, d_block_sums.get());
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        TINYLLM_LAUNCH(scan_block_sums_kernel, dim3(1), dim3(kBlock), 0, nullptr, d_block_sums.get(), blocks,
                       d_length.get());
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        std::uint32_t new_length = 0;
        TINYLLM_CUDA_CHECK(cudaMemcpy(&new_length, d_length.get(), sizeof new_length, cudaMemcpyDeviceToHost));
        if (new_length == n) continue;  // el par no aparece
        TINYLLM_LAUNCH(merge_write_kernel, dim3(blocks), dim3(kBlock), 0, nullptr, seq, n, a, b, id,
                       d_block_sums.get(), next);
        TINYLLM_CUDA_CHECK(cudaGetLastError());
        std::swap(seq, next);
        n = new_length;
    }
    timer.mark(2);
    host_seq.resize(n);
    TINYLLM_CUDA_CHECK(cudaMemcpy(host_seq.data(), seq, n * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
    timer.mark(3);
    if (timings) {
        local.upload_ms = timer.elapsed(0, 1);
        local.merge_ms = timer.elapsed(1, 2);
        local.download_ms = timer.elapsed(2, 3);
        *timings = local;
    }
    return host_seq;
}

}  // namespace tinyllm::tokenizer
