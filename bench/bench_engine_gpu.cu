// Mide el motor en GPU naive (4.2): la línea base que la 4.3 tiene que superar (ADR-009, ADR-025).
//
//   bench_engine_gpu --out DIR [--warmup 3] [--runs 10] [--skip-linear 1]
//                    [--weights W.bin --name NOMBRE [--prefill 256] [--decode-from 128] [--decode 32]] ...
//
// 1. Lineal naive aislada (gpu::linear), con las mismas formas y filas (1 y 256) que
//    bench_engine_cpu: solo el kernel, con los datos ya en la GPU.
// 2. Por cada --weights: prefill de --prefill tokens y decode de --decode tokens tras un prompt de
//    --decode-from tokens, de punta a punta: subir los ids, todos los kernels y bajar los logits
//    (en el decode, también el argmax en el host entre pasos, que deja a la GPU esperando).
//
// Tiempos con eventos CUDA (bench/gpu_timer.h): mediana de --runs corridas tras --warmup.
// Escribe DIR/engine_gpu.csv y DIR/engine_gpu.env.json. GFLOP/s cuenta solo las lineales, como
// bench_engine_cpu, para comparar las dos tablas fila por fila.
// Sin GPU corre emulado: sirve para comprobar que funciona, nunca para medir (ADR-019); con
// --skip-linear 1 se salta la sección 1, que emulada lanzaría cientos de miles de hilos del sistema.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyllm/bench/results.h"
#include "tinyllm/engine/engine.h"  // argmax
#include "tinyllm/engine/engine_gpu.h"
#include "tinyllm/engine/weights.h"

#include "tinyllm/bench/gpu_timer.h"
#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"
#include "tinyllm/engine/ops_gpu.h"

using namespace tinyllm;
using namespace tinyllm::engine;

namespace {

struct ModelRun {
    std::string weights, name;
    int prefill = 256, decode_from = 128, decode = 32;
    bench::MeasureConfig cfg;
};

struct Args {
    std::string out;
    bool skip_linear = false;
    bench::MeasureConfig cfg;
    std::vector<ModelRun> models;
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr,
                 "error: %s\nuso: bench_engine_gpu --out DIR [--warmup 3] [--runs 10] [--skip-linear 1]\n"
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

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (i + 1 >= argc) usage("falta el valor de " + k);
        const std::string v = argv[++i];
        ModelRun* m = a.models.empty() ? nullptr : &a.models.back();
        bench::MeasureConfig& cfg = m ? m->cfg : a.cfg;
        if (k == "--out") a.out = v;
        else if (k == "--skip-linear") a.skip_linear = to_int(k, v, 0) != 0;
        else if (k == "--warmup") cfg.warmup = to_int(k, v, 0);
        else if (k == "--runs") cfg.runs = to_int(k, v, 1);
        else if (k == "--weights") a.models.push_back({v, "", 256, 128, 32, a.cfg});
        else if (!m && (k == "--name" || k == "--prefill" || k == "--decode-from" || k == "--decode")) {
            usage(k + " va después de un --weights");
        } else if (k == "--name") m->name = v;
        else if (k == "--prefill") m->prefill = to_int(k, v, 1);
        else if (k == "--decode-from") m->decode_from = to_int(k, v, 1);
        else if (k == "--decode") m->decode = to_int(k, v, 1);
        else usage("opción desconocida: " + k);
    }
    if (a.out.empty()) usage("--out es obligatorio");
    for (auto& m : a.models)
        if (m.name.empty()) m.name = m.weights;
    return a;
}

void report(bench::CsvWriter& csv, const bench::Record& r) {
    csv.write(r);
    std::printf("%-8s %-9s %-48s mediana %10.3f ms  [p25 %.3f, p75 %.3f]  %8.2f GFLOP/s\n", r.benchmark.c_str(),
                r.impl.c_str(), r.config.c_str(), r.stats.median, r.stats.p25, r.stats.p75, r.gflops);
    std::fflush(stdout);
}

// ---- 1. La lineal naive aislada ------------------------------------------------------------------

void bench_linear(const Args& a, bench::CsvWriter& csv) {
    struct Shape { const char* what; int in, out; };
    const Shape shapes[] = {{"qkv d256", 256, 768},   {"fc1 d256", 256, 1024},   {"fc2 d256", 1024, 256},
                            {"qkv d1024", 1024, 3072}, {"fc2 d1024", 4096, 1024}};
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (const Shape& s : shapes) {
        for (int rows : {1, 256}) {
            std::vector<float> x(static_cast<std::size_t>(rows) * s.in), W(static_cast<std::size_t>(s.out) * s.in), b(s.out);
            for (auto* v : {&x, &W, &b})
                for (auto& e : *v) e = dist(rng);
            DeviceBuffer<float> dx(x.size()), dW(W.size()), db(b.size()), dy(static_cast<std::size_t>(rows) * s.out);
            dx.upload(x.data(), x.size());
            dW.upload(W.data(), W.size());
            db.upload(b.data(), b.size());
            bench::Record r;
            r.benchmark = "linear";
            r.impl = "GPU-naive";
            r.config = std::string(s.what) + ";rows=" + std::to_string(rows) + ";in=" + std::to_string(s.in) +
                       ";out=" + std::to_string(s.out);
            r.size = rows;
            r.stats = bench::measure_gpu([&] { gpu::linear(dx.get(), dW.get(), db.get(), dy.get(), rows, s.in, s.out); }, a.cfg);
            r.gflops = bench::gflop_per_s(2.0 * rows * s.in * s.out, r.stats.median);
            report(csv, r);
        }
    }
}

// ---- 2. Prefill y decode de punta a punta --------------------------------------------------------

double linear_flops_per_token(const ModelConfig& c) {
    const double d = c.d_model;
    return 2.0 * c.n_layers * (3 * d * d + d * d + 2 * 4 * d * d);
}

void bench_model(const ModelRun& m, bench::CsvWriter& csv) {
    const ModelWeights w = ModelWeights::load(m.weights);
    const ModelConfig& c = w.config();
    const int prefill = std::min(m.prefill, c.max_seq_len);
    const int decode_from = std::min(m.decode_from, c.max_seq_len - m.decode);
    if (decode_from < 1) throw std::runtime_error(m.name + ": el contexto no admite --decode tokens de decode");
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> tok(0, c.vocab_size - 1);
    std::vector<int> prompt(static_cast<std::size_t>(std::max(prefill, decode_from)));
    for (auto& t : prompt) t = tok(rng);
    const double per_token = linear_flops_per_token(c), logits = 2.0 * c.d_model * c.vocab_size;

    GpuEngine engine(w);
    GpuKvCache cache(c);
    const std::string cfg = "model=" + m.name;

    bench::Record r;
    r.benchmark = "prefill";
    r.impl = "GPU-naive";
    r.config = cfg + ";tokens=" + std::to_string(prefill) + ";runs=" + std::to_string(m.cfg.runs);
    r.size = prefill;
    r.stats = bench::measure_gpu(
        [&] {
            cache.reset();
            engine.prefill(prompt.data(), prefill, cache);
        },
        m.cfg);
    r.gflops = bench::gflop_per_s(per_token * prefill + logits, r.stats.median);
    report(csv, r);

    // Decode: el prefill de decode_from tokens va antes de cada medición y queda fuera; se mide
    // el bloque de `decode` pasos (con un evento antes y otro después) y se informa por token.
    std::vector<double> samples;
    cudaEvent_t start, stop;
    TINYLLM_CUDA_CHECK(cudaEventCreate(&start));
    TINYLLM_CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < m.cfg.warmup + m.cfg.runs; ++i) {
        cache.reset();
        int next = argmax(engine.prefill(prompt.data(), decode_from, cache), c.vocab_size);
        TINYLLM_CUDA_CHECK(cudaEventRecord(start));
        for (int s = 0; s < m.decode; ++s) next = argmax(engine.decode_step(next, cache), c.vocab_size);
        TINYLLM_CUDA_CHECK(cudaEventRecord(stop));
        TINYLLM_CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        TINYLLM_CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        if (i >= m.cfg.warmup) samples.push_back(static_cast<double>(ms) / m.decode);
    }
    TINYLLM_CUDA_CHECK(cudaEventDestroy(start));
    TINYLLM_CUDA_CHECK(cudaEventDestroy(stop));

    bench::Record d;
    d.benchmark = "decode";
    d.impl = "GPU-naive";
    d.config = cfg + ";from=" + std::to_string(decode_from) + ";steps=" + std::to_string(m.decode) +
               ";runs=" + std::to_string(m.cfg.runs);
    d.size = 1;
    d.stats = bench::summarize(samples);
    d.gflops = bench::gflop_per_s(per_token + logits, d.stats.median);
    report(csv, d);
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        if (!gpu::available()) throw std::runtime_error("no hay GPU disponible");
        if (TINYLLM_CUDA_EMULATED) std::fprintf(stderr, "aviso: GPU emulada; los tiempos no son mediciones\n");
        bench::CsvWriter csv(a.out + "/engine_gpu.csv");
        bench::write_environment(a.out + "/engine_gpu.env.json");
        if (!a.skip_linear) bench_linear(a, csv);
        for (const ModelRun& m : a.models) bench_model(m, csv);
        std::printf("\nresultados: %s\n", csv.path().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
