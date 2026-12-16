// Pruebas de las operaciones del motor en GPU (4.1): cada kernel contra su gemelo CPU (3.2).
//
// Tolerancia (ADR-024): una cota por elemento, c · √k · ε · magnitud (rounding_bound), donde k es
// el largo de la reducción y la magnitud es el tamaño de lo que se sumó, no el del resultado. Así
// la prueba no falla sin motivo cuando los términos se cancelan, y tampoco deja pasar un error de
// significado: un índice o una máscara equivocados dan errores del tamaño de los valores mismos,
// miles de veces por encima de la cota. Cada prueba imprime "error/cota máx": el margen que sobró.
//   - embed, add: una sola suma por elemento en los dos lados, mismo redondeo IEEE: cota 0.
//   - gelu: erff de CUDA y std::erf difieren en unos pocos ulp; el error de erf se multiplica por
//     0,5·|x|, así que la magnitud es |x| + |y|.
//   - conv, linear: k = términos + sesgo; magnitud Σ|w·x| + |b|.
//   - layernorm: la media y la varianza suman d términos; magnitud |w|·(|x̂| + media(|x|)·inv_std)
//     + |b| (el primer término por el error relativo de inv_std, el segundo por el de la media).
//   - attention: el error de cada puntuación (head_dim términos) se vuelve error relativo de su
//     probabilidad al pasar por exp; la suma ponderada agrega n_visible términos. k = head_dim +
//     n_visible; magnitud Σ p_j·|v_j|·(1 + 2·S), con S la mayor Σ|q·k|·escala (entran dos
//     puntuaciones en cada p_j: la propia y el máximo).
//
// Con la emulación (sin GPU) los kernels corren en la CPU, en el mismo orden y sin FMA: los
// errores son casi nulos. La comparación de verdad es en la T4; las pruebas con los tamaños del
// modelo (RealSizes) solo corren ahí, porque la emulación crea un hilo del sistema por hilo CUDA.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tinyllm/common/compare.h"
#include "tinyllm/engine/ops.h"
#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"
#include "tinyllm/engine/ops_gpu.h"

namespace {

namespace cpu = tinyllm::engine::cpu;
namespace gpu = tinyllm::engine::gpu;
using tinyllm::DeviceBuffer;
using tinyllm::rounding_bound;

// ---- Utilidades -----------------------------------------------------------------------------------

std::vector<float> random_vector(std::size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

template <typename T>
DeviceBuffer<T> to_device(const std::vector<T>& host) {
    DeviceBuffer<T> d(host.size());
    d.upload(host.data(), host.size());
    return d;
}

std::vector<float> to_host(const DeviceBuffer<float>& d) {
    std::vector<float> h(d.size());
    d.download(h.data(), h.size());
    return h;
}

// Compara con la cota por elemento e imprime el margen (lo lee el notebook 09).
void expect_within(const std::string& what, const std::vector<float>& actual, const std::vector<float>& expected,
                   const std::vector<double>& bounds) {
    ASSERT_EQ(actual.size(), expected.size());
    ASSERT_EQ(actual.size(), bounds.size());
    const std::vector<float> fb(bounds.begin(), bounds.end());
    const auto r = tinyllm::compare_with_bounds(actual.data(), expected.data(), fb.data(), actual.size());
    std::printf("[cota] %-34s %s\n", what.c_str(), r.summary().c_str());
    EXPECT_TRUE(r.ok) << what << ": " << r.summary();
}

class OpsGpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!gpu::available()) GTEST_SKIP() << "no hay GPU disponible";
    }
};

// Tamaños del modelo: en la emulación serían minutos (un hilo del sistema por hilo CUDA).
class OpsGpuRealSizes : public OpsGpu {
protected:
    void SetUp() override {
        OpsGpu::SetUp();
        if (TINYLLM_CUDA_EMULATED) GTEST_SKIP() << "tamaños reales: solo en la GPU";
    }
};

// ---- Casos por operación (los usan las pruebas pequeñas y las de tamaño real) ---------------------

// Las versiones de la lineal (ADR-026): cada prueba de la lineal corre con todas, contra la misma CPU.
using LinearFn = void (*)(const float*, const float*, const float*, float*, int, int, int, cudaStream_t);
struct LinearVersion {
    const char* name;
    LinearFn fn;
};
const LinearVersion kLinearVersions[] = {{"naive", gpu::linear_naive},   {"warp", gpu::linear_warp},
                                         {"tiled", gpu::linear_tiled},   {"tiled4x4", gpu::linear_tiled4x4},
                                         {"linear", gpu::linear}};

void check_linear(const LinearVersion& version, int rows, int in, int out, bool with_bias, unsigned seed) {
    const auto x = random_vector(static_cast<std::size_t>(rows) * in, seed);
    const auto W = random_vector(static_cast<std::size_t>(out) * in, seed + 1, 0.05f);
    const auto b = random_vector(out, seed + 2, 0.1f);
    const float* bias = with_bias ? b.data() : nullptr;

    std::vector<float> expected(static_cast<std::size_t>(rows) * out);
    cpu::linear(x.data(), W.data(), bias, expected.data(), rows, in, out);

    auto dx = to_device(x), dW = to_device(W), db = to_device(b);
    DeviceBuffer<float> dy(expected.size());
    version.fn(dx.get(), dW.get(), with_bias ? db.get() : nullptr, dy.get(), rows, in, out, nullptr);

    std::vector<double> bounds(expected.size());
    for (int r = 0; r < rows; ++r)
        for (int o = 0; o < out; ++o) {
            double mag = with_bias ? std::fabs(b[o]) : 0.0;
            for (int k = 0; k < in; ++k)
                mag += std::fabs(static_cast<double>(x[static_cast<std::size_t>(r) * in + k]) *
                                 W[static_cast<std::size_t>(o) * in + k]);
            bounds[static_cast<std::size_t>(r) * out + o] = rounding_bound(in + 1, mag);
        }
    expect_within(std::string("linear ") + version.name + " " + std::to_string(rows) + "x" + std::to_string(in) +
                      "->" + std::to_string(out),
                  to_host(dy), expected, bounds);
}

void check_linear(int rows, int in, int out, bool with_bias, unsigned seed) {
    for (const LinearVersion& v : kLinearVersions) check_linear(v, rows, in, out, with_bias, seed);
}

void check_layernorm(int rows, int d, unsigned seed, float offset = 0.0f) {
    auto x = random_vector(static_cast<std::size_t>(rows) * d, seed, 2.0f);
    for (auto& v : x) v += offset;
    const auto w = random_vector(d, seed + 1, 0.5f);
    const auto b = random_vector(d, seed + 2, 0.5f);
    const float eps = 1e-5f;

    std::vector<float> expected(x.size());
    cpu::layernorm(x.data(), w.data(), b.data(), expected.data(), rows, d, eps);

    auto dx = to_device(x), dw = to_device(w), db = to_device(b);
    DeviceBuffer<float> dy(x.size());
    gpu::layernorm(dx.get(), dw.get(), db.get(), dy.get(), rows, d, eps);

    std::vector<double> bounds(x.size());
    for (int r = 0; r < rows; ++r) {
        const float* xr = x.data() + static_cast<std::size_t>(r) * d;
        double mean = 0, mean_abs = 0, var = 0;
        for (int c = 0; c < d; ++c) {
            mean += xr[c];
            mean_abs += std::fabs(xr[c]);
        }
        mean /= d;
        mean_abs /= d;
        for (int c = 0; c < d; ++c) var += (xr[c] - mean) * (xr[c] - mean);
        const double inv_std = 1.0 / std::sqrt(var / d + eps);
        for (int c = 0; c < d; ++c) {
            const double xhat = (xr[c] - mean) * inv_std;
            const double mag = std::fabs(w[c]) * (std::fabs(xhat) + mean_abs * inv_std) + std::fabs(b[c]);
            bounds[static_cast<std::size_t>(r) * d + c] = rounding_bound(d, mag);
        }
    }
    expect_within("layernorm " + std::to_string(rows) + "x" + std::to_string(d), to_host(dy), expected, bounds);
}

// q, k y v dentro de un búfer qkv [n_keys, 3·d] como la salida de la capa qkv (paso 3·d), o k y v
// en una caché aparte (paso d), como en el motor.
void check_attention(int n_queries, int n_keys, int heads, int hd, int window, bool cache_layout, unsigned seed) {
    const int d = heads * hd;
    const int first = n_keys - n_queries;
    const auto qkv = random_vector(static_cast<std::size_t>(n_keys) * 3 * d, seed);
    // Las consultas son las últimas n_queries filas de qkv.
    const float* q_host = qkv.data() + static_cast<std::size_t>(first) * 3 * d;
    std::vector<float> k_cache, v_cache;
    const float *k_host = qkv.data() + d, *v_host = qkv.data() + 2 * d;
    int kv_stride = 3 * d;
    if (cache_layout) {
        k_cache.resize(static_cast<std::size_t>(n_keys) * d);
        v_cache.resize(k_cache.size());
        for (int j = 0; j < n_keys; ++j)
            for (int c = 0; c < d; ++c) {
                k_cache[static_cast<std::size_t>(j) * d + c] = qkv[static_cast<std::size_t>(j) * 3 * d + d + c];
                v_cache[static_cast<std::size_t>(j) * d + c] = qkv[static_cast<std::size_t>(j) * 3 * d + 2 * d + c];
            }
        k_host = k_cache.data();
        v_host = v_cache.data();
        kv_stride = d;
    }
    const cpu::AttentionShape shape{n_queries, n_keys, first, heads, hd, window};

    std::vector<float> expected(static_cast<std::size_t>(n_queries) * d);
    cpu::attention(q_host, 3 * d, k_host, v_host, kv_stride, expected.data(), d, shape);

    auto dqkv = to_device(qkv);
    DeviceBuffer<float> dk, dv;
    const float *dq = dqkv.get() + static_cast<std::size_t>(first) * 3 * d, *dkp = dqkv.get() + d,
                *dvp = dqkv.get() + 2 * d;
    if (cache_layout) {
        dk = to_device(k_cache);
        dv = to_device(v_cache);
        dkp = dk.get();
        dvp = dv.get();
    }
    // Las tres entradas de la atención (ADR-029): naive (si las claves caben), split y attention().
    const int max_visible = window > 0 ? std::min(window, n_keys) : n_keys;
    const std::size_t ws_floats = gpu::attention_split_workspace_floats(n_queries, heads, hd, max_visible);
    DeviceBuffer<float> workspace(ws_floats);
    std::vector<std::pair<std::string, std::vector<float>>> results;
    for (const char* version : {"naive", "split", "attention"}) {
        const std::string name(version);
        if (name == "naive" && max_visible > gpu::kMaxAttentionKeys) continue;
        DeviceBuffer<float> dout(expected.size());
        if (name == "naive") gpu::attention_naive(dq, 3 * d, dkp, dvp, kv_stride, dout.get(), d, shape);
        else if (name == "split")
            gpu::attention_split(dq, 3 * d, dkp, dvp, kv_stride, dout.get(), d, shape, workspace.get(), ws_floats);
        else gpu::attention(dq, 3 * d, dkp, dvp, kv_stride, dout.get(), d, shape, workspace.get(), ws_floats);
        results.emplace_back(name, to_host(dout));
    }

    // Cotas desde las entradas, en double.
    const double scale = 1.0 / std::sqrt(static_cast<double>(hd));
    std::vector<double> bounds(expected.size());
    for (int i = 0; i < n_queries; ++i) {
        const int pos = first + i;
        const int first_key = window > 0 ? std::max(0, pos - window + 1) : 0;
        const int visible = pos - first_key + 1;
        for (int h = 0; h < heads; ++h) {
            const float* qi = q_host + static_cast<std::size_t>(i) * 3 * d + h * hd;
            std::vector<double> s(visible);
            double mx = -INFINITY, s_abs_max = 0, total = 0;
            for (int t = 0; t < visible; ++t) {
                const float* kj = k_host + static_cast<std::size_t>(first_key + t) * kv_stride + h * hd;
                double dot = 0, dot_abs = 0;
                for (int e = 0; e < hd; ++e) {
                    dot += static_cast<double>(qi[e]) * kj[e];
                    dot_abs += std::fabs(static_cast<double>(qi[e]) * kj[e]);
                }
                s[t] = dot * scale;
                mx = std::max(mx, s[t]);
                s_abs_max = std::max(s_abs_max, dot_abs * scale);
            }
            for (int t = 0; t < visible; ++t) total += std::exp(s[t] - mx);
            for (int e = 0; e < hd; ++e) {
                double mag = 0;
                for (int t = 0; t < visible; ++t) {
                    const float* vj = v_host + static_cast<std::size_t>(first_key + t) * kv_stride + h * hd;
                    mag += std::exp(s[t] - mx) / total * std::fabs(vj[e]);
                }
                bounds[static_cast<std::size_t>(i) * d + h * hd + e] =
                    rounding_bound(hd + visible, mag * (1.0 + 2.0 * s_abs_max));
            }
        }
    }
    for (const auto& [name, actual] : results)
        expect_within("attention " + name + " q=" + std::to_string(n_queries) + " k=" + std::to_string(n_keys) +
                          " h=" + std::to_string(heads) + " w=" + std::to_string(window) +
                          (cache_layout ? " (caché)" : ""),
                      actual, expected, bounds);
}

// ---- embed, add, gelu ------------------------------------------------------------------------------

TEST_F(OpsGpu, EmbedIsExact) {
    const int V = 50, P = 20, d = 70, n = 7, first = 9;
    const auto tok = random_vector(static_cast<std::size_t>(V) * d, 1);
    const auto pos = random_vector(static_cast<std::size_t>(P) * d, 2);
    const std::vector<int> tokens = {0, 49, 3, 3, 17, 25, 1};
    std::vector<float> expected(static_cast<std::size_t>(n) * d);
    cpu::embed(tokens.data(), n, first, tok.data(), V, pos.data(), P, d, expected.data());

    auto dtokens = to_device(tokens);
    auto dtok = to_device(tok), dpos = to_device(pos);
    DeviceBuffer<float> dx(expected.size());
    gpu::embed(dtokens.get(), n, first, dtok.get(), V, dpos.get(), P, d, dx.get());
    expect_within("embed", to_host(dx), expected, std::vector<double>(expected.size(), 0.0));
}

TEST_F(OpsGpu, EmbedMarksInvalidTokensWithNan) {
    const int V = 4, d = 3;
    const std::vector<float> tok(V * d, 1.0f), pos(2 * d, 0.5f);
    const std::vector<int> tokens = {2, 7};  // 7 no existe
    auto dtokens = to_device(tokens);
    auto dtok = to_device(tok), dpos = to_device(pos);
    DeviceBuffer<float> dx(2 * d);
    gpu::embed(dtokens.get(), 2, 0, dtok.get(), V, dpos.get(), 2, d, dx.get());
    const auto x = to_host(dx);
    for (int c = 0; c < d; ++c) {
        EXPECT_EQ(x[c], 1.5f);
        EXPECT_TRUE(std::isnan(x[d + c]));
    }
}

TEST_F(OpsGpu, AddIsExactAcrossPartialBlocks) {
    const std::size_t n = 1000;  // 3 bloques llenos de 256 y uno parcial
    auto x = random_vector(n, 3);
    const auto y = random_vector(n, 4);
    auto dx = to_device(x), dy = to_device(y);
    gpu::add(dx.get(), dy.get(), n);
    cpu::add(x.data(), y.data(), n);
    expect_within("add", to_host(dx), x, std::vector<double>(n, 0.0));
}

// Las dos copias de la caché no hacen cuentas: GPU y CPU deben coincidir bit a bit (cota 0).
TEST_F(OpsGpu, ConvHistoryIsExactForPrefillAndDecode) {
    const int d = 300, width = 4;  // d no múltiplo de 256: un bloque parcial
    for (int rows : {1, 2, 3, 7}) {
        auto history = random_vector(static_cast<std::size_t>(width - 1) * d, 40 + rows);
        const auto x = random_vector(static_cast<std::size_t>(rows) * d, 50 + rows);
        auto dh = to_device(history), dx = to_device(x);
        gpu::update_conv_history(dh.get(), dx.get(), rows, d, width);
        cpu::update_conv_history(history.data(), x.data(), rows, d, width);
        expect_within("conv_history rows=" + std::to_string(rows), to_host(dh), history,
                      std::vector<double>(history.size(), 0.0));
    }
}

TEST_F(OpsGpu, StoreKvIsExactAndLeavesOtherPositionsAlone) {
    const int rows = 5, d = 96, capacity = 12, first = 4;
    const auto qkv = random_vector(static_cast<std::size_t>(rows) * 3 * d, 60);
    auto k = random_vector(static_cast<std::size_t>(capacity) * d, 61), v = random_vector(k.size(), 62);
    auto dqkv = to_device(qkv), dk = to_device(k), dv = to_device(v);
    gpu::store_kv(dqkv.get(), rows, d, dk.get(), dv.get(), first);
    cpu::store_kv(qkv.data(), rows, d, k.data(), v.data(), first);
    expect_within("store_kv k", to_host(dk), k, std::vector<double>(k.size(), 0.0));
    expect_within("store_kv v", to_host(dv), v, std::vector<double>(v.size(), 0.0));
}

TEST_F(OpsGpu, GeluMatchesCpuIncludingTails) {
    auto x = random_vector(777, 5, 3.0f);
    x[0] = 0.0f, x[1] = -8.0f, x[2] = 8.0f, x[3] = -3.0f;  // cero y colas donde 1 + erf se cancela
    auto dx = to_device(x);
    gpu::gelu(dx.get(), x.size());
    std::vector<float> expected = x;
    cpu::gelu(expected.data(), expected.size());
    std::vector<double> bounds(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) bounds[i] = rounding_bound(1, std::fabs(x[i]) + std::fabs(expected[i]));
    expect_within("gelu", to_host(dx), expected, bounds);
}

TEST_F(OpsGpu, EmptyInputsLaunchNothing) {
    DeviceBuffer<float> d(4);
    EXPECT_NO_THROW(gpu::add(d.get(), d.get(), 0));
    EXPECT_NO_THROW(gpu::gelu(d.get(), 0));
    for (const LinearVersion& v : kLinearVersions) EXPECT_NO_THROW(v.fn(d.get(), d.get(), nullptr, d.get(), 0, 2, 2, nullptr));
    EXPECT_NO_THROW(gpu::layernorm(d.get(), d.get(), d.get(), d.get(), 0, 2, 1e-5f));
    EXPECT_NO_THROW(gpu::causal_conv1d(d.get(), nullptr, d.get(), d.get(), d.get(), 0, 2, 4));
}

// ---- layernorm ----------------------------------------------------------------------------------------

TEST_F(OpsGpu, LayerNormMatchesCpu) {
    check_layernorm(3, 256, 10);  // d = un bloque exacto
    check_layernorm(2, 100, 11);  // d < bloque: hilos sin columnas
    check_layernorm(2, 700, 12);  // d > bloque, no múltiplo: varias vueltas por hilo
}

// Media grande frente a la desviación: el caso que justifica las dos pasadas.
TEST_F(OpsGpu, LayerNormWithLargeOffset) { check_layernorm(2, 256, 13, 1000.0f); }

TEST_F(OpsGpu, LayerNormInPlace) {
    const int rows = 2, d = 300;
    const auto x = random_vector(rows * d, 14);
    const auto w = random_vector(d, 15), b = random_vector(d, 16);
    std::vector<float> separate(x.size());
    auto dx = to_device(x), dw = to_device(w), db = to_device(b);
    DeviceBuffer<float> dy(x.size());
    gpu::layernorm(dx.get(), dw.get(), db.get(), dy.get(), rows, d, 1e-5f);
    gpu::layernorm(dx.get(), dw.get(), db.get(), dx.get(), rows, d, 1e-5f);
    EXPECT_EQ(to_host(dx), to_host(dy));  // el mismo kernel con los mismos datos: idéntico
}

// ---- linear -------------------------------------------------------------------------------------------

TEST_F(OpsGpu, LinearMatchesCpu) {
    check_linear(5, 64, 70, true, 20);   // salidas que no llenan el último bloque
    check_linear(1, 96, 300, true, 21);  // decode: una fila
    check_linear(3, 33, 17, false, 22);  // sin sesgo (los logits)
    check_linear(2, 5, 9, true, 26);     // in < 32: la mayoría de los carriles del warp no suma nada
}

// Mosaicos (4.3b): formas que no son múltiplos de ningún mosaico, en las filas, las salidas y k.
TEST_F(OpsGpu, LinearTilesWithPartialEdges) {
    check_linear(70, 37, 45, true, 27);   // 70 filas: 2 mosaicos de 64 y 3 de 32; k: 3 trozos de 16, 2 de 32
    check_linear(65, 80, 130, false, 28); // una fila de más sobre un mosaico de 64; 130 salidas
    check_linear(gpu::kTiledMinRowsSmallW, 3, 64, true, 29);      // justo en el umbral; in < un trozo de k
    check_linear(gpu::kTiledMinRowsSmallW - 1, 40, 33, true, 30); // justo debajo: linear usa el warp
}

// La regla de linear (ADR-028): el umbral de filas depende de si W cabe en la caché L2.
TEST_F(OpsGpu, LinearChoosesTilesByRowsAndWeightSize) {
    const std::size_t half_l2_floats = gpu::l2_cache_bytes() / 2 / sizeof(float);
    const int in = 1024;
    const int out_fits = static_cast<int>(half_l2_floats / in);  // W = la mitad de la L2: cabe
    const int out_large = out_fits + 1;                          // una fila de W más: ya no cabe
    EXPECT_FALSE(gpu::linear_uses_tiles(gpu::kTiledMinRowsSmallW - 1, in, out_fits));
    EXPECT_TRUE(gpu::linear_uses_tiles(gpu::kTiledMinRowsSmallW, in, out_fits));
    EXPECT_FALSE(gpu::linear_uses_tiles(gpu::kTiledMinRowsLargeW - 1, in, out_large));
    EXPECT_TRUE(gpu::linear_uses_tiles(gpu::kTiledMinRowsLargeW, in, out_large));
    EXPECT_FALSE(gpu::linear_uses_tiles(1, 4096, 4096));  // el decode nunca usa mosaicos
    // La proyección de salida de d = 1024 (W de 4 MB, toda la L2 de la T4) no cabe: con 64 filas
    // usaba el warp y el prefill del 154 M empeoraba de 16,9 a 20,0 ms (EXP-019).
    if (gpu::l2_cache_bytes() == gpu::kT4L2CacheBytes) EXPECT_TRUE(gpu::linear_uses_tiles(64, 1024, 1024));
    EXPECT_GT(gpu::l2_cache_bytes(), 0u);
}

// Términos que se cancelan: la mitad de cada producto punto anula a la otra salvo un ruido
// pequeño. El resultado es ~100 veces menor que los términos; una tolerancia relativa al
// resultado sería 100 veces más estricta que el redondeo real. La cota por magnitud no.
TEST_F(OpsGpu, LinearWithCancellingTerms) {
    const int in = 128, out = 40, half = in / 2;
    auto x = random_vector(in, 23);
    auto W = random_vector(static_cast<std::size_t>(out) * in, 24);
    const auto noise = random_vector(static_cast<std::size_t>(out) * half, 25, 0.01f);
    for (int k = 0; k < half; ++k) x[half + k] = x[k];
    for (int o = 0; o < out; ++o)
        for (int k = 0; k < half; ++k)
            W[static_cast<std::size_t>(o) * in + half + k] =
                -W[static_cast<std::size_t>(o) * in + k] + noise[static_cast<std::size_t>(o) * half + k];

    std::vector<float> expected(out);
    cpu::linear(x.data(), W.data(), nullptr, expected.data(), 1, in, out);
    auto dx = to_device(x), dW = to_device(W);
    std::vector<double> bounds(out);
    for (int o = 0; o < out; ++o) {
        double mag = 0;
        for (int k = 0; k < in; ++k) mag += std::fabs(static_cast<double>(x[k]) * W[static_cast<std::size_t>(o) * in + k]);
        bounds[o] = rounding_bound(in, mag);
    }
    for (const LinearVersion& v : kLinearVersions) {
        DeviceBuffer<float> dy(out);
        v.fn(dx.get(), dW.get(), nullptr, dy.get(), 1, in, out, nullptr);
        expect_within(std::string("linear ") + v.name + " con cancelación", to_host(dy), expected, bounds);
    }
}

// ---- causal_conv1d --------------------------------------------------------------------------------------

TEST_F(OpsGpu, CausalConvMatchesCpuWithAndWithoutHistory) {
    const int d = 300, width = 4, past = width - 1;
    for (const int rows : {1, 2, 9}) {  // menos filas que el ancho, y más
        for (const bool with_history : {false, true}) {
            const auto x = random_vector(static_cast<std::size_t>(rows) * d, 30 + rows);
            const auto hist = random_vector(static_cast<std::size_t>(past) * d, 40 + rows);
            const auto w = random_vector(static_cast<std::size_t>(d) * width, 50);
            const auto b = random_vector(d, 51);
            const float* h = with_history ? hist.data() : nullptr;
            std::vector<float> expected(x.size());
            cpu::causal_conv1d(x.data(), h, w.data(), b.data(), expected.data(), rows, d, width);

            auto dx = to_device(x), dh = to_device(hist), dw = to_device(w), db = to_device(b);
            DeviceBuffer<float> dy(x.size());
            gpu::causal_conv1d(dx.get(), with_history ? dh.get() : nullptr, dw.get(), db.get(), dy.get(), rows, d,
                               width);

            std::vector<double> bounds(x.size());
            for (int t = 0; t < rows; ++t)
                for (int c = 0; c < d; ++c) {
                    double mag = std::fabs(b[c]);
                    for (int j = 0; j < width; ++j) {
                        const int src = t - past + j;
                        const float v = src >= 0 ? x[static_cast<std::size_t>(src) * d + c]
                                                 : (h ? hist[static_cast<std::size_t>(past + src) * d + c] : 0.0f);
                        mag += std::fabs(w[static_cast<std::size_t>(c) * width + j] * v);
                    }
                    bounds[static_cast<std::size_t>(t) * d + c] = rounding_bound(width + 1, mag);
                }
            expect_within("conv rows=" + std::to_string(rows) + (with_history ? " con historia" : " sin historia"),
                          to_host(dy), expected, bounds);
        }
    }
}

// ---- attention ---------------------------------------------------------------------------------------------

TEST_F(OpsGpu, AttentionPrefillMatchesCpu) {
    check_attention(6, 6, 2, 16, 0, false, 60);    // causal completa, q/k/v dentro de qkv
    check_attention(9, 9, 2, 64, 3, false, 61);    // ventana más corta que el prompt
    check_attention(5, 5, 1, 8, 50, false, 62);    // ventana más larga que todo: como sin ventana
}

TEST_F(OpsGpu, AttentionDecodeAndChunkReadFromCache) {
    check_attention(1, 300, 2, 64, 0, true, 63);   // decode: más claves que hilos del bloque
    check_attention(1, 300, 2, 64, 128, true, 64); // decode con ventana
    check_attention(4, 20, 2, 16, 0, true, 65);    // trozo de prompt sobre una caché ya llena
    check_attention(1, 1, 2, 16, 0, true, 66);     // una sola clave: un trozo
    check_attention(3, 97, 1, 40, 33, true, 67);   // head_dim que no es múltiplo de 32, trozo final parcial
    check_attention(9, 70, 2, 128, 0, true, 68);   // head_dim máximo de split; 9 consultas: attention() usa naive
}

// split-K no guarda las puntuaciones: no tiene el límite de kMaxAttentionKeys (ADR-029).
TEST_F(OpsGpu, AttentionSplitHasNoKeyLimit) {
    check_attention(1, gpu::kMaxAttentionKeys + 300, 1, 8, 0, true, 69);
}

TEST_F(OpsGpu, RejectsInvalidArguments) {
    DeviceBuffer<float> d(16);
    DeviceBuffer<int> t(2);
    EXPECT_THROW(gpu::embed(t.get(), 2, 5, d.get(), 4, d.get(), 6, 2, d.get()), std::invalid_argument);
    for (const LinearVersion& v : kLinearVersions)
        EXPECT_THROW(v.fn(d.get(), d.get(), nullptr, d.get(), 1, 0, 2, nullptr), std::invalid_argument);
    EXPECT_THROW(gpu::layernorm(d.get(), d.get(), d.get(), d.get(), -1, 2, 1e-5f), std::invalid_argument);
    EXPECT_THROW(gpu::causal_conv1d(d.get(), nullptr, d.get(), d.get(), d.get(), 1, 2, 0), std::invalid_argument);
    EXPECT_THROW(gpu::update_conv_history(d.get(), d.get(), 0, 2, 4), std::invalid_argument);
    EXPECT_THROW(gpu::store_kv(d.get(), 1, 2, d.get(), d.get(), -1), std::invalid_argument);
    // Más consultas que claves, paso menor que el ancho, y más claves de las que caben.
    EXPECT_THROW(gpu::attention_naive(d.get(), 8, d.get(), d.get(), 8, d.get(), 8, {3, 2, 0, 2, 4, 0}), std::invalid_argument);
    EXPECT_THROW(gpu::attention_naive(d.get(), 4, d.get(), d.get(), 8, d.get(), 8, {1, 1, 0, 2, 4, 0}), std::invalid_argument);
    // split sin búfer de trabajo, o con uno corto.
    EXPECT_THROW(gpu::attention_split(d.get(), 8, d.get(), d.get(), 8, d.get(), 8, {1, 2, 1, 2, 4, 0}, nullptr, 0),
                 std::invalid_argument);
    EXPECT_THROW(gpu::attention_split(d.get(), 8, d.get(), d.get(), 8, d.get(), 8, {1, 2, 1, 2, 4, 0}, d.get(), 3),
                 std::invalid_argument);
    EXPECT_THROW(gpu::attention_naive(d.get(), 8, d.get(), d.get(), 8, d.get(), 8,
                                {1, gpu::kMaxAttentionKeys + 1, gpu::kMaxAttentionKeys, 2, 4, 0}),
                 std::invalid_argument);
}

// ---- Decode en lote (etapa 6): cada fila es otra secuencia, con su caché y su posición ----------------

TEST_F(OpsGpu, DecodeRowsMatchCpu) {
    const int heads = 2, hd = 16, d = heads * hd, width = 4, cap = 48, V = 20;
    const std::vector<int> pos = {0, 3, 40, 7, 33};
    const int rows = static_cast<int>(pos.size());
    std::vector<std::vector<float>> k, v, hist;
    for (int i = 0; i < rows; ++i) {
        k.push_back(random_vector(static_cast<std::size_t>(cap) * d, 100 + i));
        v.push_back(random_vector(static_cast<std::size_t>(cap) * d, 200 + i));
        hist.push_back(random_vector(static_cast<std::size_t>(width - 1) * d, 300 + i));
    }
    const auto qkv = random_vector(static_cast<std::size_t>(rows) * 3 * d, 400);
    const auto x = random_vector(static_cast<std::size_t>(rows) * d, 401);
    const auto w = random_vector(static_cast<std::size_t>(d) * width, 402, 0.5f);
    const auto b = random_vector(d, 403, 0.1f);
    const auto tok_emb = random_vector(static_cast<std::size_t>(V) * d, 404);
    const auto pos_emb = random_vector(static_cast<std::size_t>(cap) * d, 405);
    const std::vector<int> tokens = {3, 0, 19, 7, 7};

    // Copias en la GPU y tablas de punteros (una entrada por fila).
    std::vector<DeviceBuffer<float>> dk, dv, dh;
    std::vector<float*> pk, pv, ph;
    for (int i = 0; i < rows; ++i) {
        dk.push_back(to_device(k[i]));
        dv.push_back(to_device(v[i]));
        dh.push_back(to_device(hist[i]));
        pk.push_back(dk.back().get());
        pv.push_back(dv.back().get());
        ph.push_back(dh.back().get());
    }
    DeviceBuffer<float*> tk(rows), tv(rows), th(rows);
    tk.upload(pk.data(), pk.size());
    tv.upload(pv.data(), pv.size());
    th.upload(ph.data(), ph.size());
    auto dpos = to_device(pos), dtok = to_device(tokens);
    auto dqkv = to_device(qkv), dx = to_device(x), dw = to_device(w), db = to_device(b);
    auto dte = to_device(tok_emb), dpe = to_device(pos_emb);
    std::vector<const float*> ck, cv, chc;
    std::vector<float*> mk, mv, mh;
    for (int i = 0; i < rows; ++i) {
        ck.push_back(k[i].data());
        cv.push_back(v[i].data());
        chc.push_back(hist[i].data());
    }

    // embed: una suma por elemento, exacta.
    std::vector<float> e_cpu(static_cast<std::size_t>(rows) * d);
    cpu::embed_rows(tokens.data(), pos.data(), rows, tok_emb.data(), V, pos_emb.data(), cap, d, e_cpu.data());
    DeviceBuffer<float> de(e_cpu.size());
    gpu::embed_rows(dtok.get(), dpos.get(), rows, dte.get(), V, dpe.get(), d, de.get());
    EXPECT_EQ(to_host(de), e_cpu);

    // conv: cota de ADR-024 con k = width + 1 términos.
    std::vector<float> y_cpu(static_cast<std::size_t>(rows) * d);
    cpu::causal_conv1d_rows(x.data(), chc.data(), w.data(), b.data(), y_cpu.data(), rows, d, width);
    DeviceBuffer<float> dy(y_cpu.size());
    gpu::causal_conv1d_rows(dx.get(), reinterpret_cast<const float* const*>(th.get()), dw.get(), db.get(), dy.get(), rows,
                            d, width);
    std::vector<double> conv_bounds(y_cpu.size());
    for (int i = 0; i < rows; ++i)
        for (int c = 0; c < d; ++c) {
            double mag = std::fabs(b[c]);
            for (int j = 0; j < width; ++j) {
                const float val = j < width - 1 ? hist[i][static_cast<std::size_t>(j) * d + c] : x[static_cast<std::size_t>(i) * d + c];
                mag += std::fabs(static_cast<double>(w[static_cast<std::size_t>(c) * width + j]) * val);
            }
            conv_bounds[static_cast<std::size_t>(i) * d + c] = rounding_bound(width + 1, mag);
        }
    expect_within("conv_rows", to_host(dy), y_cpu, conv_bounds);

    // attention: con y sin ventana, contra la CPU fila por fila (las mismas cotas que attention).
    for (int window : {0, 8}) {
        std::vector<float> a_cpu(static_cast<std::size_t>(rows) * d);
        cpu::attention_rows(qkv.data(), 3 * d, ck.data(), cv.data(), d, a_cpu.data(), d, pos.data(), rows, heads, hd,
                            window);
        const int max_pos = *std::max_element(pos.begin(), pos.end());
        const int max_visible = window > 0 ? std::min(window, max_pos + 1) : max_pos + 1;
        const std::size_t ws = gpu::attention_split_workspace_floats(rows, heads, hd, max_visible);
        DeviceBuffer<float> dws(ws), da(a_cpu.size());
        gpu::attention_rows(dqkv.get(), 3 * d, reinterpret_cast<const float* const*>(tk.get()),
                            reinterpret_cast<const float* const*>(tv.get()), d, da.get(), d, dpos.get(), rows, heads, hd,
                            window, max_pos, dws.get(), ws);
        // Cota: la de check_attention, con |v| ≤ máx y puntuaciones acotadas por Σ|q·k|.
        std::vector<double> bounds(a_cpu.size());
        for (int i = 0; i < rows; ++i)
            for (int h = 0; h < heads; ++h) {
                const float* qi = qkv.data() + static_cast<std::size_t>(i) * 3 * d + h * hd;
                const int first_key = window > 0 ? std::max(0, pos[i] - window + 1) : 0;
                double s_abs_max = 0, v_abs_max = 0;
                for (int j = first_key; j <= pos[i]; ++j) {
                    double dot_abs = 0;
                    for (int e = 0; e < hd; ++e) {
                        dot_abs += std::fabs(static_cast<double>(qi[e]) * k[i][static_cast<std::size_t>(j) * d + h * hd + e]);
                        v_abs_max = std::max(v_abs_max, static_cast<double>(std::fabs(v[i][static_cast<std::size_t>(j) * d + h * hd + e])));
                    }
                    s_abs_max = std::max(s_abs_max, dot_abs / std::sqrt(static_cast<double>(hd)));
                }
                for (int e = 0; e < hd; ++e)
                    bounds[static_cast<std::size_t>(i) * d + h * hd + e] =
                        rounding_bound(hd + pos[i] - first_key + 1, v_abs_max * (1.0 + 2.0 * s_abs_max));
            }
        expect_within("attention_rows w=" + std::to_string(window), to_host(da), a_cpu, bounds);
    }

    // store_kv y la historia: copias, exactas. Se comparan las cachés y las historias completas.
    for (int i = 0; i < rows; ++i) {
        mk.push_back(k[i].data());
        mv.push_back(v[i].data());
        mh.push_back(hist[i].data());
    }
    cpu::store_kv_rows(qkv.data(), rows, d, mk.data(), mv.data(), pos.data());
    cpu::update_conv_history_rows(mh.data(), x.data(), rows, d, width);
    gpu::store_kv_rows(dqkv.get(), rows, d, tk.get(), tv.get(), dpos.get());
    gpu::update_conv_history_rows(th.get(), dx.get(), rows, d, width);
    for (int i = 0; i < rows; ++i) {
        EXPECT_EQ(to_host(dk[i]), k[i]) << "K de la fila " << i;
        EXPECT_EQ(to_host(dv[i]), v[i]) << "V de la fila " << i;
        EXPECT_EQ(to_host(dh[i]), hist[i]) << "historia de la fila " << i;
    }
}

// ---- Tamaños del modelo (solo en la T4) ------------------------------------------------------------------// Entrenado: d = 256, 4 cabezas × 64, contexto 256. Escala más grande: d = 1024, 16 cabezas × 64,
// d_ff = 4096, contexto 2048 (las formas de reference/model.py exportadas en la 2.3).

TEST_F(OpsGpuRealSizes, LinearModelShapes) {
    check_linear(256, 256, 768, true, 70);    // qkv, prefill del modelo entrenado
    check_linear(1, 256, 1024, false, 71);    // logits (decode)
    check_linear(64, 1024, 4096, true, 72);   // fc1 de la escala
    check_linear(64, 4096, 1024, true, 73);   // fc2: la reducción más larga, K = 4096
}

TEST_F(OpsGpuRealSizes, LayerNormModelShapes) {
    check_layernorm(256, 256, 74);
    check_layernorm(2048, 1024, 75);
}

TEST_F(OpsGpuRealSizes, AttentionModelShapes) {
    check_attention(256, 256, 4, 64, 0, false, 76);     // prefill completo del modelo entrenado
    check_attention(512, 512, 16, 64, 128, false, 77);  // escala con ventana
    check_attention(1, 2048, 16, 64, 0, true, 78);      // decode al final del contexto más largo
    check_attention(1, 2048, 16, 64, 512, true, 79);
}

}  // namespace
