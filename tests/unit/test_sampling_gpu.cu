// Pruebas del muestreo en GPU (etapa 5): cada kernel contra su gemelo CPU (sampling_cpu.cpp).
//
// Tolerancia (ADR-031): el token debe ser el mismo. Puede cambiar solo si el sorteo cae justo en un
// límite, porque la GPU suma la masa acumulada en otro orden (por trozos) que la CPU: si u · M, o la
// masa previa de un token frente a top_p, está a menos de un redondeo de un límite, la diferencia
// se acepta y se cuenta. Cada prueba imprime cuántos casos comparó y cuántos cayeron en un límite.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "tinyllm/sampling/sampling.h"
#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"
#include "tinyllm/sampling/sampling_gpu.h"

namespace {

using namespace tinyllm::sampling;
using tinyllm::DeviceBuffer;

class SamplingGpu : public ::testing::Test {
protected:
    void SetUp() override {
        if (!gpu::available()) GTEST_SKIP() << "no hay GPU disponible";
    }
};

std::vector<float> random_logits(int rows, int vocab, unsigned seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> l(static_cast<std::size_t>(rows) * vocab);
    for (auto& v : l) v = dist(rng);
    return l;
}

std::vector<int> run_gpu(const std::vector<float>& logits, int rows, int vocab, const SamplingParams& p,
                         const std::vector<float>& u) {
    DeviceBuffer<float> dl(logits.size()), du(u.size());
    dl.upload(logits.data(), logits.size());
    du.upload(u.data(), u.size());
    DeviceBuffer<int> dt(static_cast<std::size_t>(rows));
    gpu::sample_batch(dl.get(), rows, vocab, p, du.get(), dt.get());
    std::vector<int> t(static_cast<std::size_t>(rows));
    dt.download(t.data(), t.size());
    return t;
}

// Distancia relativa (en double) del sorteo al límite más cercano: entre tokens (u · M frente a la
// masa acumulada) o del corte de top-p (masa previa / masa de los K frente a top_p).
double distance_to_a_boundary(const float* logits, int vocab, const SamplingParams& p, float u) {
    const double mx = *std::max_element(logits, logits + vocab);
    std::vector<double> e(static_cast<std::size_t>(vocab));
    for (int i = 0; i < vocab; ++i) e[i] = std::exp((logits[i] - mx) / p.temperature);
    std::vector<int> order(static_cast<std::size_t>(vocab));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return e[a] > e[b] || (e[a] == e[b] && a < b); });
    const int k = p.top_k > 0 ? std::min(p.top_k, vocab) : vocab;
    double mass_k = 0;
    for (int r = 0; r < k; ++r) mass_k += e[order[r]];
    double best = 1e30, before = 0;
    int n = 0;
    while (n < k) {
        if (n > 0) best = std::min(best, std::fabs(before / mass_k - p.top_p));
        if (n > 0 && before / mass_k >= p.top_p) break;
        before += e[order[n++]];
    }
    const double target = u * before;
    double cum = 0;
    for (int r = 0; r < n; ++r) {
        cum += e[order[r]];
        best = std::min(best, std::fabs(cum - target) / before);
    }
    return best;
}

void check_against_cpu(int rows, int vocab, const SamplingParams& p, unsigned seed, float scale = 2.0f) {
    const auto logits = random_logits(rows, vocab, seed, scale);
    std::vector<float> u(static_cast<std::size_t>(rows));
    for (int r = 0; r < rows; ++r) u[r] = uniform(seed, static_cast<std::uint64_t>(r));
    std::vector<int> expected(static_cast<std::size_t>(rows));
    sample_batch(logits.data(), rows, vocab, p, u.data(), expected.data());
    const auto actual = run_gpu(logits, rows, vocab, p, u);
    int at_boundary = 0;
    for (int r = 0; r < rows; ++r) {
        if (actual[r] == expected[r]) continue;
        const double dist = distance_to_a_boundary(logits.data() + static_cast<std::size_t>(r) * vocab, vocab, p, u[r]);
        EXPECT_LT(dist, 1e-5) << "fila " << r << ": GPU " << actual[r] << ", CPU " << expected[r];
        ++at_boundary;
    }
    std::printf("[sample] vocab=%d T=%.2f k=%d p=%.2f: %d filas, %d en un límite\n", vocab, p.temperature, p.top_k,
                p.top_p, rows, at_boundary);
}

SamplingParams params(float t, int k, float top_p) {
    SamplingParams p;
    p.temperature = t;
    p.top_k = k;
    p.top_p = top_p;
    return p;
}

// En la emulación cada hilo CUDA es un hilo del sistema: menos filas para no tardar minutos.
int rows_for_mode() { return TINYLLM_CUDA_EMULATED ? 16 : 64; }

TEST_F(SamplingGpu, GreedyMatchesCpuIncludingTies) {
    const int rows = rows_for_mode(), vocab = 1024;
    auto logits = random_logits(rows, vocab, 1, 1.0f);
    // Empates: en la fila 0 el máximo aparece en 3 lugares; debe ganar el primero.
    for (int i : {700, 5, 300}) logits[i] = 10.0f;
    std::vector<float> u(static_cast<std::size_t>(rows), 0.5f);
    std::vector<int> expected(static_cast<std::size_t>(rows));
    sample_batch(logits.data(), rows, vocab, SamplingParams{}, u.data(), expected.data());
    EXPECT_EQ(run_gpu(logits, rows, vocab, SamplingParams{}, u), expected);
    EXPECT_EQ(expected[0], 5);
}

TEST_F(SamplingGpu, SampleMatchesCpu) {
    const int rows = rows_for_mode();
    check_against_cpu(rows, 1024, params(1.0f, 0, 1.0f), 2);    // sin filtros
    check_against_cpu(rows, 1024, params(1.0f, 0, 0.9f), 3);    // top-p del marcador (S5)
    check_against_cpu(rows, 1024, params(0.7f, 40, 0.95f), 4);  // los tres juntos
    check_against_cpu(rows, 1024, params(1.5f, 1, 1.0f), 5);    // top-k = 1: greedy
    check_against_cpu(rows, 1000, params(1.0f, 0, 0.5f), 6);    // vocabulario que no es potencia de 2
    check_against_cpu(rows, 10, params(1.0f, 3, 1.0f), 7);      // menos posiciones que hilos
    check_against_cpu(2, gpu::kMaxVocab, params(1.0f, 0, 0.9f), 8);
}

TEST_F(SamplingGpu, FlatAndPeakedLogits) {
    const int rows = rows_for_mode();
    check_against_cpu(rows, 1024, params(1.0f, 0, 0.9f), 9, 0.01f);  // casi plana: muchos tokens quedan
    check_against_cpu(rows, 1024, params(1.0f, 0, 0.9f), 10, 20.0f); // muy picuda: queda uno o dos
}

TEST_F(SamplingGpu, RejectsInvalidArguments) {
    DeviceBuffer<float> d(8);
    DeviceBuffer<int> t(2);
    EXPECT_THROW(gpu::sample_batch(d.get(), 1, gpu::kMaxVocab + 1, params(1, 0, 1), d.get(), t.get()),
                 std::invalid_argument);
    EXPECT_THROW(gpu::sample_batch(d.get(), 1, 4, params(1, 0, 0), d.get(), t.get()), std::invalid_argument);
    EXPECT_THROW(gpu::sample_batch(d.get(), -1, 4, params(1, 0, 1), d.get(), t.get()), std::invalid_argument);
}

}  // namespace
