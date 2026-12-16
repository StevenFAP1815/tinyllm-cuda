// Pruebas del servidor (etapa 6) con el motor en CPU y un modelo diminuto de pesos aleatorios.
// Lo que se comprueba es la concurrencia y el batching, no el modelo: que cada petición reciba
// exactamente una respuesta, que juntar peticiones en un lote no cambie ningún resultado y que una
// petición mala no afecte a las demás. ThreadSanitizer corre estas mismas pruebas en Colab.

#include <gtest/gtest.h>

#include <algorithm>
#include <future>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

#include "tinyllm/engine/engine.h"
#include "tinyllm/server/batch_engine.h"
#include "tinyllm/server/server.h"

namespace {

using namespace tinyllm;
using namespace tinyllm::server;

ModelConfig tiny_config() {
    ModelConfig c;
    c.vocab_size = 40;
    c.d_model = 16;
    c.n_layers = 2;
    c.n_heads = 2;
    c.head_dim = 8;
    c.max_seq_len = 16;
    c.conv_width = 4;
    return c;
}

engine::ModelWeights random_model(const ModelConfig& c) {
    std::mt19937 rng(1);
    std::normal_distribution<float> dist(0.0f, 0.3f);
    std::vector<float> data(static_cast<std::size_t>(c.num_parameters()));
    for (auto& x : data) x = dist(rng);
    return engine::ModelWeights::from_data(c, data);
}

std::vector<int> prompt_of(int len, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 39);
    std::vector<int> p(static_cast<std::size_t>(len));
    for (auto& t : p) t = dist(rng);
    return p;
}

sampling::SamplingParams sampled() {
    sampling::SamplingParams p;
    p.temperature = 0.9f;
    p.top_k = 10;
    p.top_p = 0.9f;
    return p;
}

TEST(Server, AnswersEveryRequestExactlyOnce) {
    const auto w = random_model(tiny_config());
    CpuBatchEngine engine(w, 3, sampled());
    std::vector<Completion> results;
    std::mutex m;
    {
        Server server(engine, nullptr, 3);
        std::vector<std::thread> clients;
        for (int c = 0; c < 6; ++c) {
            clients.emplace_back([&, c] {
                std::vector<std::future<Completion>> pending;
                for (int r = 0; r < 5; ++r)
                    pending.push_back(server.submit_tokens(prompt_of(1 + (c + r) % 5, c * 10 + r), 3 + r, c * 10 + r));
                for (auto& f : pending) {
                    Completion done = f.get();
                    std::lock_guard<std::mutex> lock(m);
                    results.push_back(std::move(done));
                }
            });
        }
        for (auto& t : clients) t.join();
        const Metrics& mt = server.metrics();
        EXPECT_EQ(mt.requests_done.load(), 30);
        EXPECT_EQ(mt.in_flight.load(), 0);
        long tokens = 0;
        for (const auto& r : results) tokens += static_cast<long>(r.tokens.size());
        EXPECT_EQ(mt.tokens_generated.load(), tokens);
        EXPECT_LE(mt.batch_rows.load(), 3 * mt.decode_steps.load());  // nunca más de 3 por paso
    }
    ASSERT_EQ(results.size(), 30u);
    std::set<int> ids;
    for (const auto& r : results) {
        ids.insert(r.id);
        EXPECT_LE(r.queue_ms, r.first_token_ms);
        EXPECT_LE(r.first_token_ms, r.total_ms);
    }
    EXPECT_EQ(ids.size(), 30u);  // ningún id repetido: cada petición, una sola respuesta
}

// Con greedy, el servidor (lote de 4, peticiones que entran y salen) debe dar los mismos tokens que
// generar cada prompt solo con CpuEngine, también cuando el prompt llena el contexto.
TEST(Server, GreedyMatchesSequentialGeneration) {
    const ModelConfig c = tiny_config();
    const auto w = random_model(c);
    CpuBatchEngine engine(w, 4, sampling::SamplingParams{});
    engine::CpuEngine reference(w);
    const std::vector<int> lens = {1, 4, 9, 16, 2, 7, 12};
    const std::vector<int> news = {5, 12, 3, 8, 20, 1, 6};
    Server server(engine, nullptr, 4);
    std::vector<std::future<Completion>> pending;
    for (std::size_t i = 0; i < lens.size(); ++i)
        pending.push_back(server.submit_tokens(prompt_of(lens[i], 50 + static_cast<unsigned>(i)), news[i], 0));
    for (std::size_t i = 0; i < lens.size(); ++i) {
        const Completion r = pending[i].get();
        EXPECT_EQ(r.tokens, reference.generate_greedy(prompt_of(lens[i], 50 + static_cast<unsigned>(i)), news[i]))
            << "petición " << i;
    }
}

// El sorteo de cada petición depende solo de su semilla y del paso: el resultado es el mismo sola
// (lote de 1) que compartiendo el lote con otras.
TEST(Server, SamplingIsTheSameAloneOrInABatch) {
    const auto w = random_model(tiny_config());
    std::vector<std::vector<int>> alone, batched;
    {
        CpuBatchEngine engine(w, 1, sampled());
        Server server(engine, nullptr, 1);
        for (int i = 0; i < 4; ++i) alone.push_back(server.submit_tokens(prompt_of(3, 70 + i), 8, 900 + i).get().tokens);
    }
    {
        CpuBatchEngine engine(w, 4, sampled());
        Server server(engine, nullptr, 4);
        std::vector<std::future<Completion>> pending;
        for (int i = 0; i < 4; ++i) pending.push_back(server.submit_tokens(prompt_of(3, 70 + i), 8, 900 + i));
        for (auto& f : pending) batched.push_back(f.get().tokens);
    }
    EXPECT_EQ(alone, batched);
}

TEST(Server, InvalidRequestsFailOnlyTheirOwnFuture) {
    const ModelConfig c = tiny_config();
    const auto w = random_model(c);
    CpuBatchEngine engine(w, 2, sampling::SamplingParams{});
    Server server(engine, nullptr, 2);
    auto ok1 = server.submit_tokens(prompt_of(3, 1), 4, 0);
    auto empty = server.submit_tokens({}, 4, 0);
    auto too_long = server.submit_tokens(prompt_of(c.max_seq_len + 1, 2), 4, 0);
    auto bad_token = server.submit_tokens({1, 99}, 4, 0);
    auto ok2 = server.submit_tokens(prompt_of(5, 3), 4, 0);
    EXPECT_EQ(ok1.get().tokens.size(), 4u);
    EXPECT_THROW(empty.get(), std::invalid_argument);
    EXPECT_THROW(too_long.get(), std::invalid_argument);
    EXPECT_THROW(bad_token.get(), std::invalid_argument);
    EXPECT_EQ(ok2.get().tokens.size(), 4u);
    EXPECT_THROW(server.submit_tokens(prompt_of(2, 4), 0, 0), std::invalid_argument);  // max_new_tokens < 1
    EXPECT_THROW(server.submit("hola", 3, 0), std::invalid_argument);                  // sin tokenizer
}

TEST(Server, ShutdownFinishesPendingRequestsAndRejectsNewOnes) {
    const auto w = random_model(tiny_config());
    CpuBatchEngine engine(w, 2, sampling::SamplingParams{});
    Server server(engine, nullptr, 2);
    std::vector<std::future<Completion>> pending;
    for (int i = 0; i < 8; ++i) pending.push_back(server.submit_tokens(prompt_of(2, 30 + i), 6, 0));
    server.shutdown();  // vuelve cuando la cola y el lote quedaron vacíos
    for (auto& f : pending) {
        ASSERT_EQ(f.wait_for(std::chrono::seconds(0)), std::future_status::ready);
        EXPECT_EQ(f.get().tokens.size(), 6u);
    }
    EXPECT_THROW(server.submit_tokens(prompt_of(2, 1), 3, 0), std::runtime_error);
    server.shutdown();  // una segunda vez no hace nada
}

// Cuando future.get() vuelve, las métricas ya cuentan esa respuesta: el servidor las actualiza
// antes de cumplir la promesa (EXP-022; en el orden inverso, fallaba de vez en cuando bajo TSan).
TEST(Server, MetricsCountAnAnswerBeforeTheClientGetsIt) {
    const auto w = random_model(tiny_config());
    CpuBatchEngine engine(w, 1, sampling::SamplingParams{});
    Server server(engine, nullptr, 1);
    for (int i = 0; i < 300; ++i) {
        server.submit_tokens(prompt_of(1, i), 1, 0).get();
        ASSERT_EQ(server.metrics().requests_done.load(), i + 1) << "respuesta " << i;
        ASSERT_EQ(server.metrics().in_flight.load(), 0) << "respuesta " << i;
    }
}

TEST(Server, RejectsAMaxBatchLargerThanTheEngine) {
    const auto w = random_model(tiny_config());
    CpuBatchEngine engine(w, 2, sampling::SamplingParams{});
    EXPECT_THROW(Server(engine, nullptr, 3), std::invalid_argument);
    EXPECT_THROW(Server(engine, nullptr, 0), std::invalid_argument);
}

}  // namespace
