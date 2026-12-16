// Pruebas del motor en GPU (4.2): GpuEngine contra CpuEngine en modelos diminutos con pesos
// aleatorios. La comparación con PyTorch, con los modelos exportados, es la del notebook 09.
//
// Tolerancia: error absoluto máximo de los logits <= 1e-3, el criterio de la validación contra
// PyTorch (3.4). Los kernels ya se comparan uno a uno con su cota por elemento (test_ops_gpu); aquí
// se busca otra clase de error: un paso mal encadenado (caché, historia, posiciones, desplazamientos
// de los pesos), que da diferencias del tamaño de los logits mismos.
//
// El decode se compara con "teacher forcing": los dos motores reciben en cada paso el mismo token
// (el que eligió la CPU). Si cada uno siguiera su propio greedy, un casi empate entre los dos
// mejores logits podría hacerlos divergir sin que haya un error, y desde ahí todo sería distinto.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyllm/engine/engine.h"
#include "tinyllm/engine/engine_gpu.h"
#include "tinyllm/engine/ops_gpu.h"
#include "tinyllm/common/cuda_compat.h"

namespace {

using tinyllm::ModelConfig;
using tinyllm::engine::argmax;
using tinyllm::engine::CpuEngine;
using tinyllm::engine::GpuEngine;
using tinyllm::engine::GpuKernels;
using tinyllm::engine::GpuKvCache;
using tinyllm::engine::KvCache;
using tinyllm::engine::ModelWeights;

constexpr double kTolerance = 1e-3;

ModelConfig tiny_config(int window = 0) {
    ModelConfig c;
    c.vocab_size = 40;
    c.d_model = 16;
    c.n_layers = 2;
    c.n_heads = 2;
    c.head_dim = 8;
    c.max_seq_len = 12;
    c.conv_width = 4;
    c.window = window;
    return c;
}

ModelWeights random_model(const ModelConfig& c, unsigned seed = 1) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<float> data(static_cast<std::size_t>(c.num_parameters()));
    for (auto& x : data) x = dist(rng);
    return ModelWeights::from_data(c, data);
}

std::vector<int> random_tokens(int n, int vocab, unsigned seed = 2) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, vocab - 1);
    std::vector<int> t(n);
    for (auto& x : t) x = dist(rng);
    return t;
}

double max_abs_diff(const float* a, const float* b, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(static_cast<double>(a[i]) - b[i]));
    return m;
}

class EngineGpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!tinyllm::engine::gpu::available()) GTEST_SKIP() << "no hay GPU disponible";
    }
};

// Prefill de cada largo (1 token, intermedio y el contexto completo) y luego decode hasta llenar
// la caché, comparando los logits de cada paso. Imprime el peor error (lo lee el notebook 09).
// `kernels`: los optimizados (por defecto) o los naive de la 4.1 (ADR-026).
void check_against_cpu(const ModelConfig& c, int prompt_len, const std::string& what,
                       GpuKernels kernels = GpuKernels::optimized) {
    const ModelWeights w = random_model(c);
    CpuEngine cpu(w);
    GpuEngine gpu(w, kernels);
    KvCache cpu_cache(c);
    GpuKvCache gpu_cache(c);
    const auto prompt = random_tokens(prompt_len, c.vocab_size);

    const float* lc = cpu.prefill(prompt.data(), prompt_len, cpu_cache);
    const float* lg = gpu.prefill(prompt.data(), prompt_len, gpu_cache);
    double worst = max_abs_diff(lg, lc, c.vocab_size);
    EXPECT_LE(worst, kTolerance) << what << ", prefill";
    int steps = 0;
    while (!cpu_cache.full()) {
        const int token = argmax(lc, c.vocab_size);  // el mismo token para los dos (teacher forcing)
        lc = cpu.decode_step(token, cpu_cache);
        lg = gpu.decode_step(token, gpu_cache);
        const double e = max_abs_diff(lg, lc, c.vocab_size);
        EXPECT_LE(e, kTolerance) << what << ", decode en la posición " << cpu_cache.pos() - 1;
        worst = std::max(worst, e);
        ++steps;
    }
    EXPECT_EQ(gpu_cache.pos(), cpu_cache.pos());
    std::printf("[motor] %-28s prefill %2d + decode %2d: error abs. máx. %.3g\n", what.c_str(), prompt_len, steps, worst);
}

TEST_F(EngineGpu, PrefillAndDecodeMatchCpu) {
    for (int n : {1, 5, 12}) check_against_cpu(tiny_config(), n, "causal");
    // Los kernels naive también se siguen probando: son la línea base de cada medición.
    for (int n : {1, 5}) check_against_cpu(tiny_config(), n, "causal, naive", GpuKernels::naive);
}

TEST_F(EngineGpu, SlidingWindowMatchesCpu) {
    for (int n : {2, 7}) check_against_cpu(tiny_config(3), n, "ventana 3");
}

TEST_F(EngineGpu, LargerShapeWithPartialBlocksMatchesCpu) {
    // d = 48 y d_ff = 192: ni d ni la lineal llenan un bloque de 256 hilos; 3 capas, 3 cabezas.
    ModelConfig c = tiny_config();
    c.d_model = 48;
    c.n_heads = 3;
    c.head_dim = 16;
    c.n_layers = 3;
    c.max_seq_len = 10;
    check_against_cpu(c, 4, "d 48, 3 capas");
}

TEST_F(EngineGpu, LongPromptUsesTheTiledLinear) {
    // Un prompt largo pasa las lineales del prefill a los mosaicos (ADR-028); el decode que sigue
    // vuelve al warp por salida. Las W del modelo diminuto caben en L2: hacen falta
    // kTiledMinRowsSmallW filas.
    namespace gpu = tinyllm::engine::gpu;
    ModelConfig c = tiny_config();
    const int prompt = gpu::kTiledMinRowsSmallW + 4;
    c.max_seq_len = prompt + 6;
    ASSERT_TRUE(gpu::linear_uses_tiles(prompt, c.d_model, 3 * c.d_model));
    check_against_cpu(c, prompt, "prompt largo (mosaicos)");
}

TEST_F(EngineGpu, GreedyStopsWhenTheContextIsFull) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    GpuEngine gpu(w);
    const auto prompt = random_tokens(9, c.vocab_size);
    // Caben 12 posiciones: 3 decodes más y el último token se devuelve sin procesarlo.
    EXPECT_EQ(gpu.generate_greedy(prompt, 50).size(), 4u);
    EXPECT_EQ(gpu.generate_greedy(prompt, 2).size(), 2u);
}

TEST_F(EngineGpu, ResetCacheGivesTheSameLogitsAgain) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    GpuEngine gpu(w);
    GpuKvCache cache(c);
    const auto a = random_tokens(6, c.vocab_size, 3), b = random_tokens(4, c.vocab_size, 4);
    const float* p = gpu.prefill(a.data(), 6, cache);
    const std::vector<float> first(p, p + c.vocab_size);
    gpu.decode_step(1, cache);
    cache.reset();
    gpu.prefill(b.data(), 4, cache);  // otra secuencia entre medio: la historia debe volver a ceros
    cache.reset();
    p = gpu.prefill(a.data(), 6, cache);
    EXPECT_EQ(std::vector<float>(p, p + c.vocab_size), first);
}

TEST_F(EngineGpu, RejectsInvalidInputs) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    GpuEngine gpu(w);
    GpuKvCache cache(c);
    const std::vector<int> bad = {1, c.vocab_size};
    EXPECT_THROW(gpu.prefill(bad.data(), 2, cache), std::invalid_argument);
    EXPECT_THROW(gpu.prefill(bad.data(), 0, cache), std::invalid_argument);
    const auto full = random_tokens(c.max_seq_len, c.vocab_size);
    gpu.prefill(full.data(), c.max_seq_len, cache);
    EXPECT_THROW(gpu.prefill(full.data(), 1, cache), std::invalid_argument);  // caché no vacía
    EXPECT_THROW(gpu.decode_step(0, cache), std::runtime_error);              // caché llena
    ModelConfig other = c;
    other.d_model = 24;
    other.head_dim = 12;
    GpuKvCache wrong(other);
    EXPECT_THROW(gpu.prefill(full.data(), 1, wrong), std::invalid_argument);
}

// Decode en lote (etapa 6): 4 secuencias con prompts de largos distintos avanzan juntas con
// decode_batch; cada paso debe dar, fila por fila, los logits de CpuEngine::decode_step sobre su
// propia caché. Cuando una secuencia llena su caché sale del lote (el lote se achica).
void check_batch_against_cpu(const ModelConfig& c, const std::string& what) {
    const ModelWeights w = random_model(c);
    CpuEngine cpu(w);
    GpuEngine gpu(w);
    const std::vector<int> lens = {1, 3, 6, 9};
    std::vector<KvCache> cpu_caches;
    std::vector<GpuKvCache> gpu_caches;
    std::vector<int> next;
    for (std::size_t s = 0; s < lens.size(); ++s) {
        cpu_caches.emplace_back(c);
        gpu_caches.emplace_back(c);
        const auto prompt = random_tokens(lens[s], c.vocab_size, 10 + static_cast<unsigned>(s));
        next.push_back(argmax(cpu.prefill(prompt.data(), lens[s], cpu_caches[s]), c.vocab_size));
        gpu.prefill(prompt.data(), lens[s], gpu_caches[s]);
    }
    double worst = 0;
    int steps = 0;
    for (;;) {
        std::vector<int> active, tokens;
        std::vector<GpuKvCache*> caches;
        for (std::size_t s = 0; s < lens.size(); ++s)
            if (!cpu_caches[s].full()) {
                active.push_back(static_cast<int>(s));
                tokens.push_back(next[s]);
                caches.push_back(&gpu_caches[s]);
            }
        if (active.empty()) break;
        const int rows = static_cast<int>(active.size());
        const float* dl = gpu.decode_batch(tokens.data(), caches.data(), rows);
        std::vector<float> lg(static_cast<std::size_t>(rows) * c.vocab_size);
        cudaMemcpy(lg.data(), dl, lg.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int r = 0; r < rows; ++r) {
            const int s = active[r];
            const float* lc = cpu.decode_step(next[s], cpu_caches[s]);
            const double e = max_abs_diff(lg.data() + static_cast<std::size_t>(r) * c.vocab_size, lc, c.vocab_size);
            EXPECT_LE(e, kTolerance) << what << ", secuencia " << s << " en la posición " << cpu_caches[s].pos() - 1;
            worst = std::max(worst, e);
            next[s] = argmax(lc, c.vocab_size);  // teacher forcing con el token de la CPU
            EXPECT_EQ(gpu_caches[s].pos(), cpu_caches[s].pos());
        }
        ++steps;
    }
    std::printf("[motor] %-28s lote de 4, %2d pasos: error abs. máx. %.3g\n", what.c_str(), steps, worst);
}

TEST_F(EngineGpu, DecodeBatchMatchesCpuPerSequence) {
    check_batch_against_cpu(tiny_config(), "lote, causal");
    check_batch_against_cpu(tiny_config(3), "lote, ventana 3");
}

TEST_F(EngineGpu, DecodeBatchRejectsFullCachesAndBadSizes) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    GpuEngine gpu(w);
    GpuKvCache cache(c);
    GpuKvCache* caches[] = {&cache};
    const int token = 1;
    EXPECT_THROW(gpu.decode_batch(&token, caches, 0), std::invalid_argument);
    const auto prompt = random_tokens(c.max_seq_len, c.vocab_size);
    gpu.prefill(prompt.data(), c.max_seq_len, cache);
    EXPECT_THROW(gpu.decode_batch(&token, caches, 1), std::runtime_error);
}
}  // namespace
