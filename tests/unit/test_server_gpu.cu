// El servidor con el motor en lote de la GPU (etapa 6): mismas respuestas que con el de la CPU.
// Greedy, con peticiones que entran y salen del lote (decode_batch con 1, 2 y 3 filas). Los logits
// difieren en el redondeo (cota de 1e-3, test_engine_gpu); con pesos aleatorios los dos mejores
// logits no están casi empatados, así que el greedy coincide.

#include <gtest/gtest.h>

#include <future>
#include <random>
#include <vector>

#include "tinyllm/server/batch_engine.h"
#include "tinyllm/server/server.h"

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/sampling/sampling_gpu.h"

namespace {

using namespace tinyllm;
using namespace tinyllm::server;

TEST(ServerGpu, SameAnswersAsTheCpuEngine) {
    if (!sampling::gpu::available()) GTEST_SKIP() << "no hay GPU disponible";
    ModelConfig c;
    c.vocab_size = 40;
    c.d_model = 16;
    c.n_layers = 2;
    c.n_heads = 2;
    c.head_dim = 8;
    c.max_seq_len = 12;
    c.conv_width = 4;
    std::mt19937 rng(1);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<float> data(static_cast<std::size_t>(c.num_parameters()));
    for (auto& x : data) x = dist(rng);
    const auto w = engine::ModelWeights::from_data(c, data);

    const std::vector<std::vector<int>> prompts = {{1, 2, 3}, {7}, {5, 9, 11, 13, 2}};
    const std::vector<int> news = {4, 6, 2};
    auto run = [&](BatchEngine& engine) {
        Server server(engine, nullptr, 3);
        std::vector<std::future<Completion>> pending;
        for (std::size_t i = 0; i < prompts.size(); ++i) pending.push_back(server.submit_tokens(prompts[i], news[i], 0));
        std::vector<std::vector<int>> out;
        for (auto& f : pending) out.push_back(f.get().tokens);
        return out;
    };
    CpuBatchEngine cpu(w, 3, sampling::SamplingParams{});
    GpuBatchEngine gpu(w, 3, sampling::SamplingParams{});
    EXPECT_EQ(run(gpu), run(cpu));
}

}  // namespace
