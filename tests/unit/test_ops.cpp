// Pruebas de las operaciones del motor en CPU (3.2).
//
// Dos tipos de prueba:
//   - Contra una referencia ingenua en double, escrita aquí directamente de la fórmula de
//     reference/model.py. Tolerancia: la de compare() (atol 1e-5, rtol 1e-4). El error de sumar K
//     productos en float crece como √K · ε; con K = 4096 (fc2 del modelo más grande) y
//     ε = 1,2e-7 queda en ~8e-6 relativo, unas 10 veces por debajo.
//   - Propiedades que detectan errores de significado y no de redondeo: causalidad, ventana,
//     equivalencia entre procesar todo de una vez y paso a paso (lo que usará el decode).

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include "tinyllm/common/compare.h"
#include "tinyllm/common/thread_pool.h"
#include "tinyllm/engine/ops.h"

namespace {

namespace ops = tinyllm::engine::cpu;
using tinyllm::compare;

std::vector<float> random_vector(std::size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

std::vector<float> to_float(const std::vector<double>& v) { return {v.begin(), v.end()}; }

#define EXPECT_CLOSE(actual, expected)                                                         \
    do {                                                                                       \
        ASSERT_EQ((actual).size(), (expected).size());                                         \
        const auto r = compare((actual).data(), (expected).data(), (actual).size());           \
        EXPECT_TRUE(r.ok) << r.summary();                                                      \
    } while (0)

// ---- Referencias en double, escritas directamente de la definición -------------------------

std::vector<double> ref_layernorm(const std::vector<float>& x, const std::vector<float>& w,
                                  const std::vector<float>& b, int rows, int d, double eps) {
    std::vector<double> y(x.size());
    for (int r = 0; r < rows; ++r) {
        double mean = 0, var = 0;
        for (int c = 0; c < d; ++c) mean += x[r * d + c];
        mean /= d;
        for (int c = 0; c < d; ++c) var += (x[r * d + c] - mean) * (x[r * d + c] - mean);
        var /= d;
        for (int c = 0; c < d; ++c) y[r * d + c] = (x[r * d + c] - mean) / std::sqrt(var + eps) * w[c] + b[c];
    }
    return y;
}

std::vector<double> ref_linear(const std::vector<float>& x, const std::vector<float>& W, const float* bias,
                               int rows, int in, int out) {
    std::vector<double> y(static_cast<std::size_t>(rows) * out);
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o < out; ++o) {
            double acc = bias ? bias[o] : 0.0;
            for (int k = 0; k < in; ++k) acc += static_cast<double>(x[r * in + k]) * W[static_cast<std::size_t>(o) * in + k];
            y[static_cast<std::size_t>(r) * out + o] = acc;
        }
    return y;
}

std::vector<double> ref_conv(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& b,
                             int rows, int d, int width) {
    std::vector<double> y(x.size());
    for (int t = 0; t < rows; ++t)
        for (int c = 0; c < d; ++c) {
            double acc = b[c];
            for (int j = 0; j < width; ++j) {
                const int src = t - (width - 1) + j;
                if (src >= 0) acc += static_cast<double>(w[c * width + j]) * x[src * d + c];
            }
            y[t * d + c] = acc;
        }
    return y;
}

// q, k, v en un solo búfer [n, 3·d], como la salida de la capa qkv.
std::vector<double> ref_attention(const std::vector<float>& qkv, int n, int heads, int hd, int window) {
    const int d = heads * hd;
    std::vector<double> out(static_cast<std::size_t>(n) * d, 0.0);
    for (int i = 0; i < n; ++i)
        for (int h = 0; h < heads; ++h) {
            std::vector<double> s(n, -INFINITY);
            double mx = -INFINITY;
            for (int j = 0; j <= i; ++j) {
                if (window > 0 && i - j >= window) continue;
                double dot = 0;
                for (int e = 0; e < hd; ++e) dot += static_cast<double>(qkv[i * 3 * d + h * hd + e]) * qkv[j * 3 * d + d + h * hd + e];
                s[j] = dot / std::sqrt(static_cast<double>(hd));
                mx = std::max(mx, s[j]);
            }
            double total = 0;
            for (int j = 0; j <= i; ++j) total += std::isinf(s[j]) ? 0.0 : std::exp(s[j] - mx);
            for (int j = 0; j <= i; ++j) {
                if (std::isinf(s[j])) continue;
                const double p = std::exp(s[j] - mx) / total;
                for (int e = 0; e < hd; ++e) out[i * d + h * hd + e] += p * qkv[j * 3 * d + 2 * d + h * hd + e];
            }
        }
    return out;
}

// Atención con q, k y v leídos de un búfer qkv [n, 3·d] y salida [n, d].
std::vector<float> run_attention(const std::vector<float>& qkv, int n, int heads, int hd, int window) {
    const int d = heads * hd;
    std::vector<float> out(static_cast<std::size_t>(n) * d);
    ops::attention(qkv.data(), 3 * d, qkv.data() + d, qkv.data() + 2 * d, 3 * d, out.data(), d,
                   {n, n, 0, heads, hd, window});
    return out;
}

// ---- Embedding ------------------------------------------------------------------------------

TEST(OpsEmbed, AddsTokenAndPositionRows) {
    const int V = 5, P = 4, d = 3;
    const auto tok = random_vector(V * d, 1), pos = random_vector(P * d, 2);
    const std::vector<int> tokens = {4, 0, 2};
    std::vector<float> x(tokens.size() * d);
    ops::embed(tokens.data(), 3, 1, tok.data(), V, pos.data(), P, d, x.data());
    for (int i = 0; i < 3; ++i)
        for (int c = 0; c < d; ++c) EXPECT_EQ(x[i * d + c], tok[tokens[i] * d + c] + pos[(1 + i) * d + c]);
}

TEST(OpsEmbed, RejectsTokensAndPositionsOutOfRange) {
    const auto tok = random_vector(5 * 3, 1), pos = random_vector(4 * 3, 2);
    std::vector<float> x(3 * 3);
    const std::vector<int> bad_token = {1, 5};
    EXPECT_THROW(ops::embed(bad_token.data(), 2, 0, tok.data(), 5, pos.data(), 4, 3, x.data()), std::invalid_argument);
    const std::vector<int> ok = {1, 2, 3};
    EXPECT_THROW(ops::embed(ok.data(), 3, 2, tok.data(), 5, pos.data(), 4, 3, x.data()), std::invalid_argument);
}

// ---- LayerNorm ------------------------------------------------------------------------------

TEST(OpsLayerNorm, MatchesDoubleReference) {
    for (int d : {16, 256, 1024}) {
        const int rows = 5;
        const auto x = random_vector(rows * d, 3, 2.0f), w = random_vector(d, 4), b = random_vector(d, 5);
        std::vector<float> y(x.size());
        ops::layernorm(x.data(), w.data(), b.data(), y.data(), rows, d, 1e-5f);
        EXPECT_CLOSE(y, to_float(ref_layernorm(x, w, b, rows, d, 1e-5))) ;
    }
}

TEST(OpsLayerNorm, NormalizesToZeroMeanAndUnitBiasedVariance) {
    const int d = 64;
    auto x = random_vector(d, 6, 3.0f);
    for (auto& v : x) v += 100.0f;  // media grande: aquí fallaría E[x²] − E[x]²
    const std::vector<float> ones(d, 1.0f), zeros(d, 0.0f);
    std::vector<float> y(d);
    ops::layernorm(x.data(), ones.data(), zeros.data(), y.data(), 1, d, 1e-5f);
    double mean = 0, var = 0;
    for (float v : y) mean += v;
    mean /= d;
    for (float v : y) var += (v - mean) * (v - mean);
    EXPECT_NEAR(mean, 0.0, 1e-5);
    EXPECT_NEAR(var / d, 1.0, 1e-3);  // varianza sesgada (entre d), como nn.LayerNorm
}

TEST(OpsLayerNorm, ConstantRowGivesTheBias) {
    const int d = 8;
    const std::vector<float> x(d, 7.5f), w = random_vector(d, 7), b = random_vector(d, 8);
    std::vector<float> y(d);
    ops::layernorm(x.data(), w.data(), b.data(), y.data(), 1, d, 1e-5f);
    for (int c = 0; c < d; ++c) EXPECT_FLOAT_EQ(y[c], b[c]);
}

TEST(OpsLayerNorm, WorksInPlace) {
    const int d = 32;
    const auto x = random_vector(2 * d, 9), w = random_vector(d, 10), b = random_vector(d, 11);
    std::vector<float> y(x.size()), z = x;
    ops::layernorm(x.data(), w.data(), b.data(), y.data(), 2, d, 1e-5f);
    ops::layernorm(z.data(), w.data(), b.data(), z.data(), 2, d, 1e-5f);
    EXPECT_EQ(y, z);
}

// ---- Lineal ---------------------------------------------------------------------------------

TEST(OpsLinear, MatchesDoubleReferenceAtModelSizes) {
    struct Case { int rows, in, out; };
    // qkv, fc1 y fc2 del modelo entrenado; fc2 y logits del modelo más grande (K = 4096, V = 1024).
    for (const Case c : {Case{7, 256, 768}, Case{3, 256, 1024}, Case{2, 1024, 256}, Case{1, 4096, 64}, Case{2, 1024, 1024}}) {
        const auto x = random_vector(static_cast<std::size_t>(c.rows) * c.in, 12);
        const auto W = random_vector(static_cast<std::size_t>(c.out) * c.in, 13, 0.02f);
        const auto b = random_vector(c.out, 14);
        std::vector<float> y(static_cast<std::size_t>(c.rows) * c.out);
        ops::linear(x.data(), W.data(), b.data(), y.data(), c.rows, c.in, c.out);
        EXPECT_CLOSE(y, to_float(ref_linear(x, W, b.data(), c.rows, c.in, c.out)));
    }
}

TEST(OpsLinear, UsesWeightAsOutByInLikeNnLinear) {
    // W = [[1, 2], [3, 4], [5, 6]] (out 3, in 2); x = [1, 10] -> y = [21, 43, 65] + bias.
    const std::vector<float> x = {1, 10}, W = {1, 2, 3, 4, 5, 6}, b = {0.5f, 0, -1};
    std::vector<float> y(3);
    ops::linear(x.data(), W.data(), b.data(), y.data(), 1, 2, 3);
    EXPECT_EQ(y, (std::vector<float>{21.5f, 43, 64}));
    ops::linear(x.data(), W.data(), nullptr, y.data(), 1, 2, 3);  // sin sesgo (logits)
    EXPECT_EQ(y, (std::vector<float>{21, 43, 65}));
}

TEST(OpsLinear, EachRowIsIndependent) {
    // La misma fila da el mismo resultado sola (decode) o dentro de un lote (prefill).
    const int in = 64, out = 32;
    const auto x = random_vector(4 * in, 15), W = random_vector(out * in, 16), b = random_vector(out, 17);
    std::vector<float> all(4 * out), one(out);
    ops::linear(x.data(), W.data(), b.data(), all.data(), 4, in, out);
    ops::linear(x.data() + 2 * in, W.data(), b.data(), one.data(), 1, in, out);
    EXPECT_EQ(std::vector<float>(all.begin() + 2 * out, all.begin() + 3 * out), one);
}

// ---- GELU y residual ------------------------------------------------------------------------

TEST(OpsGelu, MatchesExactErfFormAndKnownValues) {
    std::vector<float> x = {0.0f, 1.0f, -1.0f, 3.0f, -6.0f};
    ops::gelu(x.data(), x.size());
    EXPECT_EQ(x[0], 0.0f);
    EXPECT_NEAR(x[1], 0.8413447f, 1e-6);   // Φ(1) = 0,8413447
    EXPECT_NEAR(x[2], -0.1586553f, 1e-6);
    EXPECT_NEAR(x[3], 2.9959502f, 1e-6);
    EXPECT_NEAR(x[4], 0.0f, 1e-7);         // cola negativa: tiende a 0
    // La aproximación con tanh daría 0,8411920 en x = 1: la diferencia (1,5e-4) se detecta.
    EXPECT_GT(std::fabs(x[1] - 0.8411920f), 1e-4f);

    auto v = random_vector(1000, 18, 3.0f);
    std::vector<double> want(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) want[i] = 0.5 * v[i] * (1.0 + std::erf(v[i] / std::sqrt(2.0)));
    ops::gelu(v.data(), v.size());
    EXPECT_CLOSE(v, to_float(want));
}

TEST(OpsAdd, AddsElementwise) {
    std::vector<float> x = {1, 2, 3};
    const std::vector<float> y = {10, 20, 30};
    ops::add(x.data(), y.data(), 3);
    EXPECT_EQ(x, (std::vector<float>{11, 22, 33}));
}

// ---- Convolución causal ---------------------------------------------------------------------

TEST(OpsConv, MatchesDoubleReference) {
    const int rows = 9, d = 16, width = 4;
    const auto x = random_vector(rows * d, 19), w = random_vector(d * width, 20), b = random_vector(d, 21);
    std::vector<float> y(x.size());
    ops::causal_conv1d(x.data(), nullptr, w.data(), b.data(), y.data(), rows, d, width);
    EXPECT_CLOSE(y, to_float(ref_conv(x, w, b, rows, d, width)));
}

TEST(OpsConv, ImpulseReturnsTheFilterReversedInTime) {
    // Un 1 en t = 0 del canal c: la salida en t es b + w[c][width − 1 − t]. Fija qué extremo del
    // filtro multiplica al token actual (j = width − 1) y cuál al más antiguo (j = 0).
    const int rows = 6, d = 2, width = 4;
    std::vector<float> x(rows * d, 0.0f);
    x[0 * d + 1] = 1.0f;
    const std::vector<float> w = {0, 0, 0, 0, 1, 2, 3, 4}, b = {0, 0.5f};
    std::vector<float> y(x.size());
    ops::causal_conv1d(x.data(), nullptr, w.data(), b.data(), y.data(), rows, d, width);
    const float want[rows] = {4.5f, 3.5f, 2.5f, 1.5f, 0.5f, 0.5f};
    for (int t = 0; t < rows; ++t) {
        EXPECT_EQ(y[t * d + 1], want[t]) << "t = " << t;
        EXPECT_EQ(y[t * d + 0], 0.0f);
    }
}

TEST(OpsConv, IsCausal) {
    const int rows = 8, d = 4, width = 4;
    auto x = random_vector(rows * d, 22);
    const auto w = random_vector(d * width, 23), b = random_vector(d, 24);
    std::vector<float> y1(x.size()), y2(x.size());
    ops::causal_conv1d(x.data(), nullptr, w.data(), b.data(), y1.data(), rows, d, width);
    for (int c = 0; c < d; ++c) x[5 * d + c] += 100.0f;  // cambia la fila 5
    ops::causal_conv1d(x.data(), nullptr, w.data(), b.data(), y2.data(), rows, d, width);
    for (int i = 0; i < 5 * d; ++i) EXPECT_EQ(y1[i], y2[i]) << "una fila anterior a 5 cambió";
}

TEST(OpsConv, StepWithHistoryMatchesFullSequence) {
    // Lo que hará el decode: cada fila nueva con las width − 1 anteriores como historia.
    const int rows = 7, d = 8, width = 4;
    const auto x = random_vector(rows * d, 25), w = random_vector(d * width, 26), b = random_vector(d, 27);
    std::vector<float> full(x.size());
    ops::causal_conv1d(x.data(), nullptr, w.data(), b.data(), full.data(), rows, d, width);
    for (int t = width - 1; t < rows; ++t) {
        std::vector<float> one(d);
        ops::causal_conv1d(x.data() + t * d, x.data() + (t - width + 1) * d, w.data(), b.data(), one.data(), 1, d, width);
        for (int c = 0; c < d; ++c) EXPECT_EQ(one[c], full[t * d + c]) << "t = " << t;
    }
    // Historia de ceros equivale a nullptr.
    const std::vector<float> zeros((width - 1) * d, 0.0f);
    std::vector<float> with_zeros(x.size());
    ops::causal_conv1d(x.data(), zeros.data(), w.data(), b.data(), with_zeros.data(), rows, d, width);
    EXPECT_EQ(with_zeros, full);
}

TEST(OpsConvHistory, KeepsTheLastRowsOfHistoryPlusInput) {
    // Historia [h0, h1, h2] y entrada de 1, 2, 3 y 5 filas: queda la cola de [h0, h1, h2, x...].
    const int d = 4, width = 4, past = width - 1;
    for (int rows : {1, 2, 3, 5}) {
        std::vector<float> history(past * d), x(rows * d), all;
        for (int i = 0; i < past * d; ++i) history[i] = 100.0f + i;
        for (int i = 0; i < rows * d; ++i) x[i] = 200.0f + i;
        all = history;
        all.insert(all.end(), x.begin(), x.end());
        ops::update_conv_history(history.data(), x.data(), rows, d, width);
        const std::vector<float> want(all.end() - past * d, all.end());
        EXPECT_EQ(history, want) << "rows = " << rows;
    }
}

TEST(OpsConvHistory, DecodeStepsReproduceTheFullConvolution) {
    // Prefill de 2 filas y luego decode fila por fila, actualizando la historia como el motor:
    // cada salida debe coincidir con la convolución de la secuencia completa.
    const int rows = 9, d = 6, width = 4;
    const auto x = random_vector(rows * d, 31), w = random_vector(d * width, 32), b = random_vector(d, 33);
    std::vector<float> full(x.size()), history((width - 1) * d, 0.0f), got(x.size());
    ops::causal_conv1d(x.data(), nullptr, w.data(), b.data(), full.data(), rows, d, width);
    ops::causal_conv1d(x.data(), history.data(), w.data(), b.data(), got.data(), 2, d, width);
    ops::update_conv_history(history.data(), x.data(), 2, d, width);
    for (int t = 2; t < rows; ++t) {
        ops::causal_conv1d(x.data() + t * d, history.data(), w.data(), b.data(), got.data() + t * d, 1, d, width);
        ops::update_conv_history(history.data(), x.data() + t * d, 1, d, width);
    }
    EXPECT_EQ(got, full);
}

TEST(OpsStoreKv, CopiesKeyAndValueColumnsToTheirPositions) {
    const int rows = 3, d = 4, capacity = 8, first = 2;
    std::vector<float> qkv(rows * 3 * d);
    for (std::size_t i = 0; i < qkv.size(); ++i) qkv[i] = static_cast<float>(i);
    std::vector<float> k(capacity * d, -1.0f), v(capacity * d, -1.0f);
    ops::store_kv(qkv.data(), rows, d, k.data(), v.data(), first);
    for (int p = 0; p < capacity; ++p)
        for (int c = 0; c < d; ++c) {
            const bool written = p >= first && p < first + rows;
            const int i = p - first;
            EXPECT_EQ(k[p * d + c], written ? qkv[i * 3 * d + d + c] : -1.0f) << "k, p = " << p;
            EXPECT_EQ(v[p * d + c], written ? qkv[i * 3 * d + 2 * d + c] : -1.0f) << "v, p = " << p;
        }
}

// ---- Atención -------------------------------------------------------------------------------

TEST(OpsAttention, MatchesDoubleReferenceCausalAndWindowed) {
    struct Case { int n, heads, hd, window; };
    for (const Case c : {Case{1, 2, 8, 0}, Case{13, 4, 16, 0}, Case{13, 4, 16, 5}, Case{40, 2, 64, 0}, Case{40, 2, 64, 1}}) {
        const auto qkv = random_vector(static_cast<std::size_t>(c.n) * 3 * c.heads * c.hd, 28);
        EXPECT_CLOSE(run_attention(qkv, c.n, c.heads, c.hd, c.window),
                     to_float(ref_attention(qkv, c.n, c.heads, c.hd, c.window)));
    }
}

TEST(OpsAttention, FirstPositionReturnsItsOwnValue) {
    // Con una sola clave visible el softmax vale 1: la salida es v[0] en cada cabeza.
    const int heads = 3, hd = 4, d = heads * hd;
    const auto qkv = random_vector(3 * d, 29);
    const auto out = run_attention(qkv, 1, heads, hd, 0);
    for (int e = 0; e < d; ++e) EXPECT_FLOAT_EQ(out[e], qkv[2 * d + e]);
}

TEST(OpsAttention, ZeroQueryAveragesTheVisibleValues) {
    // q = 0: todas las puntuaciones son iguales y la salida es la media de los v visibles.
    const int n = 6, heads = 1, hd = 2, d = 2, window = 3;
    auto qkv = random_vector(n * 3 * d, 30);
    for (int i = 0; i < n; ++i) qkv[i * 3 * d] = qkv[i * 3 * d + 1] = 0.0f;
    const auto out = run_attention(qkv, n, heads, hd, window);
    for (int e = 0; e < hd; ++e) {  // la consulta 5 ve las claves 3, 4 y 5
        const float mean = (qkv[3 * 3 * d + 2 * d + e] + qkv[4 * 3 * d + 2 * d + e] + qkv[5 * 3 * d + 2 * d + e]) / 3.0f;
        EXPECT_NEAR(out[5 * d + e], mean, 1e-6);
    }
}

TEST(OpsAttention, FutureKeysAndValuesDoNotChangeThePast) {
    const int n = 10, heads = 2, hd = 8, d = heads * hd;
    auto qkv = random_vector(n * 3 * d, 31);
    const auto before = run_attention(qkv, n, heads, hd, 0);
    for (int e = d; e < 3 * d; ++e) qkv[7 * 3 * d + e] += 50.0f;  // k y v de la posición 7
    const auto after = run_attention(qkv, n, heads, hd, 0);
    for (int i = 0; i < 7 * d; ++i) EXPECT_EQ(before[i], after[i]) << "cambió una posición anterior a 7";
    EXPECT_NE(before[7 * d], after[7 * d]);
}

TEST(OpsAttention, KeysOutsideTheWindowAreIgnored) {
    const int n = 12, heads = 2, hd = 4, d = heads * hd, window = 4;
    auto qkv = random_vector(n * 3 * d, 32);
    const auto before = run_attention(qkv, n, heads, hd, window);
    for (int e = d; e < 3 * d; ++e) qkv[2 * 3 * d + e] += 50.0f;  // posición 2: la ven las consultas 2..5
    const auto after = run_attention(qkv, n, heads, hd, window);
    for (int i = 6; i < n; ++i)
        for (int e = 0; e < d; ++e) EXPECT_EQ(before[i * d + e], after[i * d + e]) << "consulta " << i;
    EXPECT_NE(before[5 * d], after[5 * d]);  // 5 − 2 = 3 < 4: todavía la ve
}

TEST(OpsAttention, OneQueryAgainstACacheMatchesTheFullPass) {
    // Lo que hará el decode: la última consulta sola, con first_query_pos = n − 1, y K y V en un
    // búfer con paso d (como la caché), da lo mismo que la fila n − 1 del cálculo completo.
    const int n = 9, heads = 2, hd = 8, d = heads * hd;
    const auto qkv = random_vector(n * 3 * d, 33);
    for (int window : {0, 3}) {
        const auto full = run_attention(qkv, n, heads, hd, window);
        std::vector<float> kc(n * d), vc(n * d), q(qkv.begin() + (n - 1) * 3 * d, qkv.begin() + (n - 1) * 3 * d + d);
        for (int j = 0; j < n; ++j)
            for (int e = 0; e < d; ++e) {
                kc[j * d + e] = qkv[j * 3 * d + d + e];
                vc[j * d + e] = qkv[j * 3 * d + 2 * d + e];
            }
        std::vector<float> one(d);
        ops::attention(q.data(), d, kc.data(), vc.data(), d, one.data(), d, {1, n, n - 1, heads, hd, window});
        for (int e = 0; e < d; ++e) EXPECT_EQ(one[e], full[(n - 1) * d + e]) << "ventana " << window;
    }
}

TEST(OpsAttention, LargeScoresDoNotOverflow) {
    // Puntuaciones de ~1e4: exp() desbordaría sin restar el máximo.
    const int n = 4, heads = 1, hd = 4, d = 4;
    auto qkv = random_vector(n * 3 * d, 34);
    for (auto& v : qkv) v *= 100.0f;
    for (float v : run_attention(qkv, n, heads, hd, 0)) EXPECT_TRUE(std::isfinite(v));
}

TEST(OpsAttention, RejectsQueriesBeyondTheKeys) {
    std::vector<float> buf(64, 0.0f), out(16);
    EXPECT_THROW(ops::attention(buf.data(), 4, buf.data(), buf.data(), 4, out.data(), 4, {2, 3, 2, 1, 4, 0}),
                 std::invalid_argument);
    EXPECT_THROW(ops::attention(buf.data(), 2, buf.data(), buf.data(), 4, out.data(), 4, {1, 1, 0, 1, 4, 0}),
                 std::invalid_argument);
}

// ---- Tiling y multihilo: mismos bits que la versión directa (ADR-023) ------------------------

TEST(OpsLinear, TiledMatchesReferenceBitForBit) {
    // Formas que no son múltiplo del bloque (4 filas × 4 salidas) para cubrir los bordes.
    for (int rows : {1, 3, 4, 5, 9})
        for (int out : {1, 3, 4, 17, 33})
            for (int in : {1, 5, 64}) {
                const auto x = random_vector(static_cast<std::size_t>(rows) * in, 40);
                const auto W = random_vector(static_cast<std::size_t>(out) * in, 41);
                const auto b = random_vector(out, 42);
                for (const float* bias : {b.data(), static_cast<const float*>(nullptr)}) {
                    std::vector<float> got(static_cast<std::size_t>(rows) * out), want(got.size());
                    ops::linear(x.data(), W.data(), bias, got.data(), rows, in, out);
                    ops::linear_reference(x.data(), W.data(), bias, want.data(), rows, in, out);
                    EXPECT_EQ(got, want) << rows << "x" << in << " -> " << out << (bias ? "" : " sin sesgo");
                }
            }
}

TEST(OpsLinear, ThreadsGiveBitIdenticalResults) {
    struct Case { int rows, in, out; };
    for (int threads : {2, 3, 4}) {
        tinyllm::ThreadPool pool(threads);
        // Decode (1 fila), prefill, salidas menos que hilos y salidas que no son múltiplo de 16.
        for (const Case c : {Case{1, 256, 768}, Case{7, 64, 1000}, Case{5, 32, 3}, Case{2, 16, 33}}) {
            const auto x = random_vector(static_cast<std::size_t>(c.rows) * c.in, 43);
            const auto W = random_vector(static_cast<std::size_t>(c.out) * c.in, 44);
            const auto b = random_vector(c.out, 45);
            std::vector<float> seq(static_cast<std::size_t>(c.rows) * c.out), mt(seq.size());
            ops::linear(x.data(), W.data(), b.data(), seq.data(), c.rows, c.in, c.out);
            ops::linear(x.data(), W.data(), b.data(), mt.data(), c.rows, c.in, c.out, &pool);
            EXPECT_EQ(seq, mt) << threads << " hilos, " << c.rows << "x" << c.in << " -> " << c.out;
        }
    }
}

TEST(OpsAttention, ThreadsGiveBitIdenticalResults) {
    const int n = 13, heads = 4, hd = 16, d = heads * hd;
    const auto qkv = random_vector(static_cast<std::size_t>(n) * 3 * d, 46);
    for (int threads : {2, 3, 4}) {
        tinyllm::ThreadPool pool(threads);
        for (int window : {0, 3}) {
            std::vector<float> seq(static_cast<std::size_t>(n) * d), mt(seq.size());
            const ops::AttentionShape s{n, n, 0, heads, hd, window};
            ops::attention(qkv.data(), 3 * d, qkv.data() + d, qkv.data() + 2 * d, 3 * d, seq.data(), d, s);
            ops::attention(qkv.data(), 3 * d, qkv.data() + d, qkv.data() + 2 * d, 3 * d, mt.data(), d, s, &pool);
            EXPECT_EQ(seq, mt) << threads << " hilos, ventana " << window;
            // Una sola consulta (decode): solo hay `heads` pares para repartir.
            std::vector<float> one_seq(d), one_mt(d);
            const ops::AttentionShape last{1, n, n - 1, heads, hd, window};
            const float* q = qkv.data() + static_cast<std::size_t>(n - 1) * 3 * d;
            ops::attention(q, 3 * d, qkv.data() + d, qkv.data() + 2 * d, 3 * d, one_seq.data(), d, last);
            ops::attention(q, 3 * d, qkv.data() + d, qkv.data() + 2 * d, 3 * d, one_mt.data(), d, last, &pool);
            EXPECT_EQ(one_seq, one_mt) << threads << " hilos, decode";
        }
    }
}

}  // namespace
