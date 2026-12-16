// Mide el motor en CPU: la lineal aislada y el prefill y el decode de punta a punta (ADR-009).
//
//   bench_engine_cpu --out DIR [--threads 1,2] [--warmup 3] [--runs 10] [--skip-linear 1]
//                    [--weights W.bin --name NOMBRE [--prefill 256[,...]] [--decode-from 128[,...]] [--decode 32]] ...
//
// 1. Lineal (pesos aleatorios, formas reales del modelo entrenado y del de 154 M, con 1 fila como
//    en el decode y 256 como en un prefill): linear_reference ("CPU-ref"), linear con tiling en un
//    hilo ("CPU-seq") y con N hilos ("CPU-mt"). Separa el efecto del tiling del de los hilos.
// 2. Por cada --weights: prefill de cada largo de --prefill y decode de --decode tokens tras un
//    prompt de cada largo de --decode-from, con CPU-seq y CPU-mt. Las opciones --warmup/--runs/--prefill que siguen
//    a un --weights valen solo para ese modelo (para reducir las corridas del modelo grande).
//
// Escribe DIR/engine_cpu.csv (formato de bench/results.h) y DIR/engine_cpu.env.json, e imprime
// una tabla. GFLOP/s cuenta solo las multiplicaciones de las lineales (2 FLOP por peso y fila).

#include "tinyllm/bench/measure.h"
#include "tinyllm/bench/results.h"
#include "tinyllm/common/thread_pool.h"
#include "tinyllm/engine/engine.h"
#include "tinyllm/engine/ops.h"
#include "tinyllm/engine/weights.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace tinyllm;
using namespace tinyllm::engine;

namespace {

struct ModelRun {
    std::string weights, name;
    std::vector<int> prefill = {256}, decode_from = {128};
    int decode = 32;
    bench::MeasureConfig cfg;
};

struct Args {
    std::string out;
    std::vector<int> threads = {1, 2};
    bool skip_linear = false;
    bench::MeasureConfig cfg;
    std::vector<ModelRun> models;
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr,
                 "error: %s\nuso: bench_engine_cpu --out DIR [--threads 1,2] [--warmup 3] [--runs 10]\n"
                 "       [--weights W.bin --name NOMBRE [--prefill 256] [--decode-from 128] [--decode 32]"
                 " [--warmup N] [--runs N]] ...\n",
                 why.c_str());
    std::exit(2);
}

int to_int(const std::string& k, const std::string& v, int min) {
    try {
        const int x = std::stoi(v);
        if (x >= min) return x;
    } catch (const std::exception&) {
    }
    usage(k + " debe ser un entero >= " + std::to_string(min));
}

std::vector<int> to_ints(const std::string& k, const std::string& v) {
    std::vector<int> out;
    std::stringstream ss(v);
    for (std::string p; std::getline(ss, p, ',');) out.push_back(to_int(k, p, 1));
    return out;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (i + 1 >= argc) usage("falta el valor de " + k);
        const std::string v = argv[++i];
        ModelRun* m = a.models.empty() ? nullptr : &a.models.back();
        bench::MeasureConfig& cfg = m ? m->cfg : a.cfg;
        if (k == "--out") a.out = v;
        else if (k == "--threads") {
            a.threads.clear();
            std::stringstream ss(v);
            for (std::string t; std::getline(ss, t, ',');) a.threads.push_back(to_int(k, t, 1));
        } else if (k == "--warmup") cfg.warmup = to_int(k, v, 0);
        else if (k == "--runs") cfg.runs = to_int(k, v, 1);
        else if (k == "--weights") {
            a.models.push_back({v, "", {256}, {128}, 32, a.cfg});
        } else if (k == "--skip-linear") a.skip_linear = to_int(k, v, 0) != 0;
        else if (!m && (k == "--name" || k == "--prefill" || k == "--decode-from" || k == "--decode")) {
            usage(k + " va después de un --weights");
        } else if (k == "--name") m->name = v;
        else if (k == "--prefill") m->prefill = to_ints(k, v);
        else if (k == "--decode-from") m->decode_from = to_ints(k, v);
        else if (k == "--decode") m->decode = to_int(k, v, 1);
        else usage("opción desconocida: " + k);
    }
    if (a.out.empty()) usage("--out es obligatorio");
    for (auto& m : a.models)
        if (m.name.empty()) m.name = m.weights;
    return a;
}

std::string impl_name(int threads) { return threads == 1 ? "CPU-seq" : "CPU-mt"; }

void report(bench::CsvWriter& csv, const bench::Record& r) {
    csv.write(r);
    std::printf("%-8s %-8s %-52s mediana %10.3f ms  [p25 %.3f, p75 %.3f]  %7.2f GFLOP/s\n", r.benchmark.c_str(),
                r.impl.c_str(), r.config.c_str(), r.stats.median, r.stats.p25, r.stats.p75, r.gflops);
    std::fflush(stdout);
}

// ---- 1. La lineal aislada --------------------------------------------------------------------

void bench_linear(const Args& a, bench::CsvWriter& csv) {
    struct Shape { const char* what; int in, out; };
    const Shape shapes[] = {{"qkv d256", 256, 768},   {"fc1 d256", 256, 1024},   {"fc2 d256", 1024, 256},
                            {"qkv d1024", 1024, 3072}, {"fc2 d1024", 4096, 1024}};
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (const Shape& s : shapes) {
        for (int rows : {1, 256}) {
            std::vector<float> x(static_cast<std::size_t>(rows) * s.in), W(static_cast<std::size_t>(s.out) * s.in),
                b(s.out), y(static_cast<std::size_t>(rows) * s.out);
            for (auto* v : {&x, &W, &b})
                for (auto& e : *v) e = dist(rng);
            const double flops = 2.0 * rows * s.in * s.out;
            const std::string base = std::string(s.what) + ";rows=" + std::to_string(rows) + ";in=" +
                                     std::to_string(s.in) + ";out=" + std::to_string(s.out);
            auto record = [&](const std::string& impl, int threads, const std::function<void()>& fn) {
                bench::Record r;
                r.benchmark = "linear";
                r.impl = impl;
                r.config = base + ";threads=" + std::to_string(threads);
                r.size = rows;
                r.stats = bench::measure_cpu(fn, a.cfg);
                r.gflops = bench::gflop_per_s(flops, r.stats.median);
                report(csv, r);
            };
            record("CPU-ref", 1, [&] { cpu::linear_reference(x.data(), W.data(), b.data(), y.data(), rows, s.in, s.out); });
            for (int t : a.threads) {
                ThreadPool pool(static_cast<std::size_t>(t));
                record(impl_name(t), t,
                       [&] { cpu::linear(x.data(), W.data(), b.data(), y.data(), rows, s.in, s.out, t > 1 ? &pool : nullptr); });
            }
        }
    }
}

// ---- 2. Prefill y decode de punta a punta ----------------------------------------------------

double linear_flops_per_token(const ModelConfig& c) {
    // Pesos de las lineales de cada capa (qkv, proj, fc1, fc2) × 2 FLOP; los logits van aparte.
    const double d = c.d_model;
    return 2.0 * c.n_layers * (3 * d * d + d * d + 2 * 4 * d * d);
}

void bench_model(const Args& a, const ModelRun& m, bench::CsvWriter& csv) {
    const ModelWeights w = ModelWeights::load(m.weights);
    const ModelConfig& c = w.config();
    if (c.max_seq_len - m.decode < 1) throw std::runtime_error(m.name + ": el contexto no admite --decode tokens de decode");
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> tok(0, c.vocab_size - 1);
    std::vector<int> prompt(static_cast<std::size_t>(c.max_seq_len));
    for (auto& t : prompt) t = tok(rng);
    const double per_token = linear_flops_per_token(c), logits = 2.0 * c.d_model * c.vocab_size;

    for (int t : a.threads) {
        ThreadPool pool(static_cast<std::size_t>(t));
        CpuEngine engine(w, t > 1 ? &pool : nullptr);
        KvCache cache(c);
        const std::string cfg = "model=" + m.name + ";threads=" + std::to_string(t);

        for (int requested : m.prefill) {
            const int prefill = std::min(requested, c.max_seq_len);
            bench::Record r;
            r.benchmark = "prefill";
            r.impl = impl_name(t);
            r.config = cfg + ";tokens=" + std::to_string(prefill) + ";runs=" + std::to_string(m.cfg.runs);
            r.size = prefill;
            r.stats = bench::measure_cpu(
                [&] {
                    cache.reset();
                    engine.prefill(prompt.data(), prefill, cache);
                },
                m.cfg);
            r.gflops = bench::gflop_per_s(per_token * prefill + logits, r.stats.median);
            report(csv, r);
        }

        // Decode: el prefill de decode_from tokens queda fuera del tiempo; se mide el bloque de
        // `decode` pasos y se informa por token.
        for (int requested : m.decode_from) {
            const int decode_from = std::min(requested, c.max_seq_len - m.decode);
            std::vector<double> samples;
            for (int i = 0; i < m.cfg.warmup + m.cfg.runs; ++i) {
                cache.reset();
                const float* l = engine.prefill(prompt.data(), decode_from, cache);
                int next = argmax(l, c.vocab_size);
                Stopwatch sw;
                for (int s = 0; s < m.decode; ++s) next = argmax(engine.decode_step(next, cache), c.vocab_size);
                if (i >= m.cfg.warmup) samples.push_back(sw.elapsed_ms() / m.decode);
            }
            bench::Record d;
            d.benchmark = "decode";
            d.impl = impl_name(t);
            d.config = cfg + ";from=" + std::to_string(decode_from) + ";steps=" + std::to_string(m.decode) +
                       ";runs=" + std::to_string(m.cfg.runs);
            d.size = 1;
            d.stats = bench::summarize(samples);
            d.gflops = bench::gflop_per_s(per_token + logits, d.stats.median);
            report(csv, d);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        bench::CsvWriter csv(a.out + "/engine_cpu.csv");  // crea DIR si no existe
        bench::write_environment(a.out + "/engine_cpu.env.json");
        if (!a.skip_linear) bench_linear(a, csv);
        for (const ModelRun& m : a.models) bench_model(a, m, csv);
        std::printf("\nresultados: %s\n", csv.path().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
