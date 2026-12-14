// Pruebas del motor en CPU (3.3): consistencia entre prefill y decode, caché KV y greedy.
//
// Se usan modelos diminutos con pesos aleatorios (ModelWeights::from_data). La comparación con
// PyTorch es la 3.4; aquí se comprueba que el motor es coherente consigo mismo: procesar un
// prompt de una vez o un prefijo y luego token a token debe dar los mismos logits y la misma
// caché. Tolerancia: la de compare() (atol 1e-5, rtol 1e-4), por el mismo motivo que en test_ops.

#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>

#include "tinyllm/common/compare.h"
#include "tinyllm/engine/engine.h"
#include "tinyllm/engine/ops.h"

namespace {

using tinyllm::ModelConfig;
using tinyllm::compare;
using tinyllm::engine::argmax;
using tinyllm::engine::CpuEngine;
using tinyllm::engine::KvCache;
using tinyllm::engine::ModelWeights;

ModelConfig tiny_config(int window = 0) {
    ModelConfig c;
    c.vocab_size = 32;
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

std::vector<float> copy_logits(const float* p, const ModelConfig& c) { return {p, p + c.vocab_size}; }

void expect_close(const float* actual, const float* expected, std::size_t n, const char* what) {
    const auto r = compare(actual, expected, n);
    EXPECT_TRUE(r.ok) << what << ": " << r.summary();
}

// Forward completo sin caché, escrito aquí con las operaciones de la 3.2: la atención lee K y V
// directamente de la salida de qkv. Comparar el motor contra esto detecta errores de la caché
// que la comparación del motor consigo mismo no ve (por ejemplo, no guardar V: los dos caminos
// leerían los mismos ceros).
std::vector<float> logits_without_cache(const ModelWeights& w, const std::vector<int>& tokens) {
    namespace ops = tinyllm::engine::cpu;
    const ModelConfig& c = w.config();
    const int n = static_cast<int>(tokens.size()), d = c.d_model;
    std::vector<float> x(n * d), normed(n * d), tmp(n * d), qkv(n * 3 * d), attn(n * d), hidden(n * c.d_ff());
    ops::embed(tokens.data(), n, 0, w.tok_emb(), c.vocab_size, w.pos_emb(), c.max_seq_len, d, x.data());
    for (int l = 0; l < c.n_layers; ++l) {
        const auto L = w.layer(l);
        ops::layernorm(x.data(), L.ln1_w, L.ln1_b, normed.data(), n, d, c.layernorm_eps);
        ops::causal_conv1d(normed.data(), nullptr, L.conv_w, L.conv_b, tmp.data(), n, d, c.conv_width);
        ops::add(x.data(), tmp.data(), x.size());
        ops::layernorm(x.data(), L.ln2_w, L.ln2_b, normed.data(), n, d, c.layernorm_eps);
        ops::linear(normed.data(), L.qkv_w, L.qkv_b, qkv.data(), n, d, 3 * d);
        ops::attention(qkv.data(), 3 * d, qkv.data() + d, qkv.data() + 2 * d, 3 * d, attn.data(), d,
                       {n, n, 0, c.n_heads, c.head_dim, c.window});
        ops::linear(attn.data(), L.proj_w, L.proj_b, tmp.data(), n, d, d);
        ops::add(x.data(), tmp.data(), x.size());
        ops::layernorm(x.data(), L.ln3_w, L.ln3_b, normed.data(), n, d, c.layernorm_eps);
        ops::linear(normed.data(), L.fc1_w, L.fc1_b, hidden.data(), n, d, c.d_ff());
        ops::gelu(hidden.data(), hidden.size());
        ops::linear(hidden.data(), L.fc2_w, L.fc2_b, tmp.data(), n, c.d_ff(), d);
        ops::add(x.data(), tmp.data(), x.size());
    }
    std::vector<float> logits(c.vocab_size);
    ops::layernorm(x.data() + (n - 1) * d, w.ln_f_w(), w.ln_f_b(), normed.data(), 1, d, c.layernorm_eps);
    ops::linear(normed.data(), w.tok_emb(), nullptr, logits.data(), 1, d, c.vocab_size);
    return logits;
}

// ---- Consistencia prefill / decode ----------------------------------------------------------

TEST(Engine, PrefillAndDecodeMatchAForwardWithoutCache) {
    for (int window : {0, 3}) {
        SCOPED_TRACE("ventana " + std::to_string(window));
        const ModelConfig c = tiny_config(window);
        const ModelWeights w = random_model(c);
        CpuEngine engine(w);
        const auto prompt = random_tokens(10, c.vocab_size);
        KvCache cache(c);
        const float* logits = engine.prefill(prompt.data(), 6, cache);
        expect_close(logits, logits_without_cache(w, {prompt.begin(), prompt.begin() + 6}).data(), c.vocab_size,
                     "prefill");
        for (int i = 6; i < 10; ++i) {
            logits = engine.decode_step(prompt[i], cache);
            expect_close(logits, logits_without_cache(w, {prompt.begin(), prompt.begin() + i + 1}).data(),
                         c.vocab_size, "decode");
        }
    }
}

TEST(Engine, PrefillEqualsPrefixPrefillPlusDecodeSteps) {
    // Si la caché (K, V e historia de la convolución) guarda bien el pasado, partir el prompt en
    // cualquier punto no cambia nada. Los cortes 1 y 2 dejan la historia con ceros.
    for (int window : {0, 3}) {
        const ModelConfig c = tiny_config(window);
        const ModelWeights w = random_model(c);
        CpuEngine engine(w);
        const auto prompt = random_tokens(10, c.vocab_size);

        KvCache full(c);
        const auto want = copy_logits(engine.prefill(prompt.data(), 10, full), c);

        for (int split : {1, 2, 3, 5, 9}) {
            SCOPED_TRACE("ventana " + std::to_string(window) + ", corte " + std::to_string(split));
            KvCache cache(c);
            const float* logits = engine.prefill(prompt.data(), split, cache);
            for (int i = split; i < 10; ++i) logits = engine.decode_step(prompt[i], cache);
            EXPECT_EQ(cache.pos(), 10);
            expect_close(logits, want.data(), want.size(), "logits");
            for (int l = 0; l < c.n_layers; ++l) {
                const std::size_t n = 10u * c.d_model;
                expect_close(cache.k(l), full.k(l), n, "K");
                expect_close(cache.v(l), full.v(l), n, "V");
                expect_close(cache.conv_history(l), full.conv_history(l), 3u * c.d_model, "historia de la convolución");
            }
        }
    }
}

TEST(Engine, ShortPromptLeavesZerosInTheConvolutionHistory) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    CpuEngine engine(w);
    KvCache cache(c);
    const int token = 7;
    engine.prefill(&token, 1, cache);
    for (int l = 0; l < c.n_layers; ++l) {
        const float* h = cache.conv_history(l);
        for (int i = 0; i < 2 * c.d_model; ++i) EXPECT_EQ(h[i], 0.0f) << "capa " << l;
        bool nonzero = false;
        for (int i = 2 * c.d_model; i < 3 * c.d_model; ++i) nonzero |= h[i] != 0.0f;
        EXPECT_TRUE(nonzero) << "la fila más reciente debe ser la salida de LN1 del token";
    }
}

TEST(Engine, ResetGivesTheSameResultAgain) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    CpuEngine engine(w);
    const auto prompt = random_tokens(6, c.vocab_size);
    KvCache cache(c);
    const auto first = copy_logits(engine.prefill(prompt.data(), 6, cache), c);
    engine.decode_step(3, cache);
    cache.reset();
    EXPECT_EQ(cache.pos(), 0);
    EXPECT_EQ(copy_logits(engine.prefill(prompt.data(), 6, cache), c), first);
}

TEST(Engine, OneEngineServesInterleavedSequences) {
    // El estado vive en la caché, no en el motor: alternar dos secuencias con un mismo motor da
    // lo mismo que procesarlas por separado (lo que necesitará el servidor de la etapa 6).
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    const auto a = random_tokens(8, c.vocab_size, 3), b = random_tokens(8, c.vocab_size, 4);

    auto alone = [&](const std::vector<int>& p) {
        CpuEngine e(w);
        KvCache k(c);
        const float* logits = e.prefill(p.data(), 4, k);
        for (int i = 4; i < 8; ++i) logits = e.decode_step(p[i], k);
        return copy_logits(logits, c);
    };
    CpuEngine engine(w);
    KvCache ka(c), kb(c);
    engine.prefill(a.data(), 4, ka);
    engine.prefill(b.data(), 4, kb);
    std::vector<float> la, lb;
    for (int i = 4; i < 8; ++i) {
        la = copy_logits(engine.decode_step(a[i], ka), c);
        lb = copy_logits(engine.decode_step(b[i], kb), c);
    }
    EXPECT_EQ(la, alone(a));
    EXPECT_EQ(lb, alone(b));
}

// ---- Greedy ---------------------------------------------------------------------------------

TEST(Engine, GreedyFollowsTheArgmaxOfEachStep) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    CpuEngine engine(w);
    const auto prompt = random_tokens(4, c.vocab_size);
    const auto got = engine.generate_greedy(prompt, 5);

    KvCache cache(c);
    const float* logits = engine.prefill(prompt.data(), 4, cache);
    std::vector<int> want;
    for (int i = 0; i < 5; ++i) {
        want.push_back(argmax(logits, c.vocab_size));
        logits = engine.decode_step(want.back(), cache);
    }
    EXPECT_EQ(got, want);
}

TEST(Engine, GreedyStopsWhenTheContextIsFull) {
    // Como reference/model.py: con un prompt de N tokens y contexto C salen como máximo
    // C − N + 1 tokens (el último se devuelve aunque ya no quepa en la caché).
    const ModelConfig c = tiny_config();  // contexto 12
    const ModelWeights w = random_model(c);
    CpuEngine engine(w);
    EXPECT_EQ(engine.generate_greedy(random_tokens(5, c.vocab_size), 50).size(), 8u);
    EXPECT_EQ(engine.generate_greedy(random_tokens(12, c.vocab_size), 50).size(), 1u);
    EXPECT_EQ(engine.generate_greedy(random_tokens(5, c.vocab_size), 3).size(), 3u);
    EXPECT_TRUE(engine.generate_greedy(random_tokens(5, c.vocab_size), 0).empty());
}

TEST(Engine, ArgmaxReturnsTheFirstOfTies) {
    const std::vector<float> v = {0.5f, 2.0f, -1.0f, 2.0f};
    EXPECT_EQ(argmax(v.data(), 4), 1);
    EXPECT_THROW(argmax(v.data(), 0), std::invalid_argument);
}

// ---- Errores y memoria ----------------------------------------------------------------------

TEST(Engine, RejectsInvalidPromptsAndCaches) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    CpuEngine engine(w);
    KvCache cache(c);
    const auto long_prompt = random_tokens(13, c.vocab_size);
    EXPECT_THROW(engine.prefill(long_prompt.data(), 0, cache), std::invalid_argument);
    EXPECT_THROW(engine.prefill(long_prompt.data(), 13, cache), std::invalid_argument);
    const std::vector<int> bad = {1, 32};
    EXPECT_THROW(engine.prefill(bad.data(), 2, cache), std::invalid_argument);
    EXPECT_EQ(cache.pos(), 0) << "un error no debe avanzar la caché";

    engine.prefill(long_prompt.data(), 2, cache);
    EXPECT_THROW(engine.prefill(long_prompt.data(), 2, cache), std::invalid_argument);  // no vacía

    ModelConfig other = c;
    other.max_seq_len = 16;
    KvCache foreign(other);
    EXPECT_THROW(engine.prefill(long_prompt.data(), 2, foreign), std::invalid_argument);
}

TEST(Engine, DecodeOnAFullCacheThrows) {
    const ModelConfig c = tiny_config();
    const ModelWeights w = random_model(c);
    CpuEngine engine(w);
    KvCache cache(c);
    const auto prompt = random_tokens(12, c.vocab_size);
    engine.prefill(prompt.data(), 12, cache);
    EXPECT_TRUE(cache.full());
    EXPECT_THROW(engine.decode_step(1, cache), std::runtime_error);
}

TEST(Engine, CacheMemoryMatchesTheConfigFormula) {
    const ModelConfig c = tiny_config();
    const KvCache cache(c);
    EXPECT_EQ(cache.bytes(), c.kv_cache_bytes(1, c.max_seq_len) + sizeof(float) * c.n_layers * 3 * c.d_model);
}

// ---- CPU-mt ---------------------------------------------------------------------------------

TEST(Engine, MultithreadedEngineIsBitIdenticalToSequential) {
    // Cada salida de las lineales y cada par (consulta, cabeza) de la atención lo calcula un solo
    // hilo en el mismo orden: logits, caché y greedy no dependen del número de hilos (ADR-023).
    for (int window : {0, 3}) {
        const ModelConfig c = tiny_config(window);
        const ModelWeights w = random_model(c);
        const auto prompt = random_tokens(7, c.vocab_size);
        CpuEngine seq(w);
        KvCache cs(c);
        const auto want = copy_logits(seq.prefill(prompt.data(), 7, cs), c);
        const auto want_greedy = seq.generate_greedy(prompt, 5);
        for (int threads : {2, 3, 4}) {
            SCOPED_TRACE(std::to_string(threads) + " hilos, ventana " + std::to_string(window));
            tinyllm::ThreadPool pool(threads);
            CpuEngine mt(w, &pool);
            KvCache cm(c);
            EXPECT_EQ(copy_logits(mt.prefill(prompt.data(), 7, cm), c), want);
            for (int l = 0; l < c.n_layers; ++l) {
                const std::size_t n = 7u * c.d_model;
                EXPECT_TRUE(std::equal(cm.k(l), cm.k(l) + n, cs.k(l)));
                EXPECT_TRUE(std::equal(cm.v(l), cm.v(l) + n, cs.v(l)));
            }
            EXPECT_EQ(mt.generate_greedy(prompt, 5), want_greedy);
        }
    }
}

}  // namespace
