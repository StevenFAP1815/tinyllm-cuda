// Mide el motor en GPU: kernels naive (4.1, 4.2) frente a optimizados (4.3) (ADR-009, ADR-026, ADR-028).
//
//   bench_engine_gpu --out DIR [--warmup 3] [--runs 10] [--skip-linear 1]
//                    [--rows 1,2,4,...] [--linear naive,warp,tiled,tiled4x4] [--kernels naive,optimized]
//                    [--profile prefill|decode]
//                    [--weights W.bin --name NOMBRE [--prefill 256[,512,...]] [--decode-from 128[,...]] [--decode 32]] ...
//
// 1. La lineal aislada, cada versión de --linear, con las formas de bench_engine_cpu y las filas de
//    --rows (de 1, el decode, a 256, un prefill): solo el kernel, con los datos ya en la GPU. El
//    barrido de filas dice desde cuántas filas conviene cada versión.
// 2. Por cada --weights y cada modo de --kernels: prefill de cada largo de --prefill y decode de
//    --decode tokens tras un prompt de cada largo de --decode-from (el costo por token según crece
//    el contexto), de punta a punta: subir los ids, todos los kernels y bajar los logits (en el
//    decode, también el argmax en el host entre pasos). Los largos que no caben en el contexto
//    del modelo se recortan a lo que cabe.
//
// Tiempos con eventos CUDA (bench/gpu_timer.h): mediana de --runs corridas tras --warmup.
// Escribe DIR/engine_gpu.csv y DIR/engine_gpu.env.json. GFLOP/s cuenta solo las lineales, como
// bench_engine_cpu, para comparar las dos tablas fila por fila.
//
// --profile prefill|decode no mide: para cada modelo y modo hace una corrida de calentamiento y
// después una sola corrida de esa fase entre cudaProfilerStart y cudaProfilerStop, para que
// `ncu --profile-from-start off` perfile solo esos kernels (tiempos por kernel, ADR-027).
// Sin GPU corre emulado: sirve para comprobar que funciona, nunca para medir (ADR-019); con
// --skip-linear 1 se salta la sección 1, que emulada lanzaría cientos de miles de hilos del sistema.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <sstream>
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

#if !TINYLLM_CUDA_EMULATED
#include <cuda_profiler_api.h>
#endif

using namespace tinyllm;
using namespace tinyllm::engine;

namespace {

void profiler_start() {
#if !TINYLLM_CUDA_EMULATED
    TINYLLM_CUDA_CHECK(cudaDeviceSynchronize());
    TINYLLM_CUDA_CHECK(cudaProfilerStart());
#endif
}

void profiler_stop() {
#if !TINYLLM_CUDA_EMULATED
    TINYLLM_CUDA_CHECK(cudaDeviceSynchronize());
    TINYLLM_CUDA_CHECK(cudaProfilerStop());
#endif
}

struct ModelRun {
    std::string weights, name;
    std::vector<int> prefill = {256}, decode_from = {128};
    int decode = 32;
    bench::MeasureConfig cfg;
};

struct Args {
    std::string out, profile;
    bool skip_linear = false;
    std::vector<int> rows = {1, 2, 4, 8, 16, 32, 64, 128, 256};
    std::vector<std::string> linear = {"naive", "warp", "tiled", "tiled4x4"};
    std::vector<GpuKernels> kernels = {GpuKernels::naive, GpuKernels::optimized};
    bench::MeasureConfig cfg;
    std::vector<ModelRun> models;
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr,
                 "error: %s\nuso: bench_engine_gpu --out DIR [--warmup 3] [--runs 10] [--skip-linear 1]\n"
                 "       [--rows 1,2,4,...] [--linear naive,warp,tiled,tiled4x4] [--kernels naive,optimized]"
                 " [--profile prefill|decode]\n"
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

std::vector<std::string> split(const std::string& v) {
    std::vector<std::string> parts;
    std::stringstream ss(v);
    for (std::string p; std::getline(ss, p, ',');) parts.push_back(p);
    return parts;
}

std::vector<int> to_ints(const std::string& k, const std::string& v) {
    std::vector<int> out;
    for (const auto& p : split(v)) out.push_back(to_int(k, p, 1));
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
        else if (k == "--skip-linear") a.skip_linear = to_int(k, v, 0) != 0;
        else if (k == "--rows") {
            a.rows.clear();
            for (const auto& p : split(v)) a.rows.push_back(to_int(k, p, 1));
        } else if (k == "--linear") {
            a.linear = split(v);
            for (const auto& p : a.linear)
                if (p != "naive" && p != "warp" && p != "tiled" && p != "tiled4x4")
                    usage("--linear admite naive, warp, tiled y tiled4x4");
        } else if (k == "--kernels") {
            a.kernels.clear();
            for (const auto& p : split(v)) {
                if (p == "naive") a.kernels.push_back(GpuKernels::naive);
                else if (p == "optimized") a.kernels.push_back(GpuKernels::optimized);
                else usage("--kernels admite naive y optimized");
            }
        } else if (k == "--profile") {
            if (v != "prefill" && v != "decode") usage("--profile admite prefill o decode");
            a.profile = v;
        } else if (k == "--warmup") cfg.warmup = to_int(k, v, 0);
        else if (k == "--runs") cfg.runs = to_int(k, v, 1);
        else if (k == "--weights") a.models.push_back({v, "", {256}, {128}, 32, a.cfg});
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

const char* kernels_name(GpuKernels k) { return k == GpuKernels::naive ? "GPU-naive" : "GPU-opt"; }

void report(bench::CsvWriter& csv, const bench::Record& r) {
    csv.write(r);
    std::printf("%-8s %-9s %-52s mediana %10.3f ms  [p25 %.3f, p75 %.3f]  %8.2f GFLOP/s\n", r.benchmark.c_str(),
                r.impl.c_str(), r.config.c_str(), r.stats.median, r.stats.p25, r.stats.p75, r.gflops);
    std::fflush(stdout);
}

// ---- 1. La lineal aislada ------------------------------------------------------------------------

// Las versiones de la lineal que mide --linear, con su nombre en el CSV.
struct LinearVersion {
    const char* name;
    const char* impl;
    void (*fn)(const float*, const float*, const float*, float*, int, int, int, cudaStream_t);
};
const LinearVersion kLinearVersions[] = {{"naive", "GPU-naive", gpu::linear_naive},
                                         {"warp", "GPU-warp", gpu::linear_warp},
                                         {"tiled", "GPU-tiled", gpu::linear_tiled},
                                         {"tiled4x4", "GPU-tiled4x4", gpu::linear_tiled4x4}};

const LinearVersion& linear_version(const std::string& name) {
    for (const LinearVersion& v : kLinearVersions)
        if (name == v.name) return v;
    throw std::invalid_argument("versión de la lineal desconocida: " + name);  // --linear ya se validó
}

void bench_linear(const Args& a, bench::CsvWriter& csv) {
    struct Shape { const char* what; int in, out; };
    const Shape shapes[] = {{"qkv d256", 256, 768},   {"fc1 d256", 256, 1024},   {"fc2 d256", 1024, 256},
                            {"qkv d1024", 1024, 3072}, {"fc2 d1024", 4096, 1024},
                            {"o d1024", 1024, 1024}};  // W de 4 MB: toda la L2 de la T4 (ADR-028)
    std::mt19937 rng(0);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (const Shape& s : shapes) {
        for (int rows : a.rows) {
            std::vector<float> x(static_cast<std::size_t>(rows) * s.in), W(static_cast<std::size_t>(s.out) * s.in), b(s.out);
            for (auto* v : {&x, &W, &b})
                for (auto& e : *v) e = dist(rng);
            DeviceBuffer<float> dx(x.size()), dW(W.size()), db(b.size()), dy(static_cast<std::size_t>(rows) * s.out);
            dx.upload(x.data(), x.size());
            dW.upload(W.data(), W.size());
            db.upload(b.data(), b.size());
            for (const std::string& name : a.linear) {
                const LinearVersion& version = linear_version(name);
                bench::Record r;
                r.benchmark = "linear";
                r.impl = version.impl;
                r.config = std::string(s.what) + ";rows=" + std::to_string(rows) + ";in=" + std::to_string(s.in) +
                           ";out=" + std::to_string(s.out);
                r.size = rows;
                r.stats = bench::measure_gpu(
                    [&] { version.fn(dx.get(), dW.get(), db.get(), dy.get(), rows, s.in, s.out, nullptr); },
                    a.cfg);
                r.gflops = bench::gflop_per_s(2.0 * rows * s.in * s.out, r.stats.median);
                report(csv, r);
            }
        }
    }
}

// ---- 2. Prefill y decode de punta a punta --------------------------------------------------------

double linear_flops_per_token(const ModelConfig& c) {
    const double d = c.d_model;
    return 2.0 * c.n_layers * (3 * d * d + d * d + 2 * 4 * d * d);
}

struct ModelInputs {
    std::vector<int> prefill, decode_from;  // recortados al contexto, sin repetidos
    std::vector<int> prompt;
};

ModelInputs model_inputs(const ModelRun& m, const ModelConfig& c) {
    ModelInputs in;
    if (c.max_seq_len - m.decode < 1) throw std::runtime_error(m.name + ": el contexto no admite --decode tokens de decode");
    auto add = [](std::vector<int>& list, int v) {
        if (std::find(list.begin(), list.end(), v) == list.end()) list.push_back(v);
    };
    for (int p : m.prefill) add(in.prefill, std::min(p, c.max_seq_len));
    for (int f : m.decode_from) add(in.decode_from, std::min(f, c.max_seq_len - m.decode));
    std::mt19937 rng(1);
    std::uniform_int_distribution<int> tok(0, c.vocab_size - 1);
    in.prompt.resize(static_cast<std::size_t>(c.max_seq_len));
    for (auto& t : in.prompt) t = tok(rng);
    return in;
}

void bench_decode(const ModelRun& m, const ModelConfig& c, GpuEngine& engine, GpuKvCache& cache,
                  const std::vector<int>& prompt, int from, GpuKernels kernels, bench::CsvWriter& csv);

void bench_model(const ModelRun& m, const ModelWeights& w, GpuKernels kernels, bench::CsvWriter& csv) {
    const ModelConfig& c = w.config();
    const ModelInputs in = model_inputs(m, c);
    const double per_token = linear_flops_per_token(c), logits = 2.0 * c.d_model * c.vocab_size;

    GpuEngine engine(w, kernels);
    GpuKvCache cache(c);
    const std::string cfg = "model=" + m.name;

    for (int tokens : in.prefill) {
        bench::Record r;
        r.benchmark = "prefill";
        r.impl = kernels_name(kernels);
        r.config = cfg + ";tokens=" + std::to_string(tokens) + ";runs=" + std::to_string(m.cfg.runs);
        r.size = tokens;
        r.stats = bench::measure_gpu(
            [&] {
                cache.reset();
                engine.prefill(in.prompt.data(), tokens, cache);
            },
            m.cfg);
        r.gflops = bench::gflop_per_s(per_token * tokens + logits, r.stats.median);
        report(csv, r);
    }
    for (int from : in.decode_from) bench_decode(m, c, engine, cache, in.prompt, from, kernels, csv);
}

// Decode: el prefill de `from` tokens va antes de cada medición y queda fuera; se mide el bloque
// de `decode` pasos (con un evento antes y otro después) y se informa por token.
void bench_decode(const ModelRun& m, const ModelConfig& c, GpuEngine& engine, GpuKvCache& cache,
                  const std::vector<int>& prompt, int from, GpuKernels kernels, bench::CsvWriter& csv) {
    const double per_token = linear_flops_per_token(c), logits = 2.0 * c.d_model * c.vocab_size;
    std::vector<double> samples;
    cudaEvent_t start, stop;
    TINYLLM_CUDA_CHECK(cudaEventCreate(&start));
    TINYLLM_CUDA_CHECK(cudaEventCreate(&stop));
    for (int i = 0; i < m.cfg.warmup + m.cfg.runs; ++i) {
        cache.reset();
        int next = argmax(engine.prefill(prompt.data(), from, cache), c.vocab_size);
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
    d.impl = kernels_name(kernels);
    d.config = "model=" + m.name + ";from=" + std::to_string(from) + ";steps=" + std::to_string(m.decode) +
               ";runs=" + std::to_string(m.cfg.runs);
    d.size = 1;
    d.stats = bench::summarize(samples);
    d.gflops = bench::gflop_per_s(per_token + logits, d.stats.median);
    report(csv, d);
}

// Calentamiento (sin perfilar) y una corrida de la fase pedida entre cudaProfilerStart y
// cudaProfilerStop. En el decode, el prefill previo queda fuera de la región perfilada.
// El calentamiento repite la fase durante al menos 0,5 s: la T4 sube el reloj de a poco, y con una
// sola corrida corta (4 ms) la fase perfilada corría todavía a reloj bajo (EXP-020, P-013).
void profile_model(const ModelRun& m, const ModelWeights& w, GpuKernels kernels, const std::string& phase) {
    const ModelConfig& c = w.config();
    const ModelInputs in = model_inputs(m, c);
    GpuEngine engine(w, kernels);
    GpuKvCache cache(c);
    const auto warm_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    for (int run = 0;; ++run) {
        const bool profiled = run > 0 && std::chrono::steady_clock::now() >= warm_until;
        cache.reset();
        if (phase == "prefill") {
            if (profiled) profiler_start();
            engine.prefill(in.prompt.data(), in.prefill.front(), cache);
            if (profiled) profiler_stop();
        } else {
            int next = argmax(engine.prefill(in.prompt.data(), in.decode_from.front(), cache), c.vocab_size);
            if (profiled) profiler_start();
            for (int s = 0; s < m.decode; ++s) next = argmax(engine.decode_step(next, cache), c.vocab_size);
            if (profiled) profiler_stop();
        }
        if (profiled) break;
    }
    std::printf("perfilado: %s, %s, %s (%d %s)\n", m.name.c_str(), kernels_name(kernels), phase.c_str(),
                phase == "prefill" ? in.prefill.front() : m.decode, phase == "prefill" ? "tokens" : "pasos");
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        if (!gpu::available()) throw std::runtime_error("no hay GPU disponible");
        if (TINYLLM_CUDA_EMULATED) std::fprintf(stderr, "aviso: GPU emulada; los tiempos no son mediciones\n");
        if (!a.profile.empty()) {
            for (const ModelRun& m : a.models) {
                const ModelWeights w = ModelWeights::load(m.weights);
                for (GpuKernels k : a.kernels) profile_model(m, w, k, a.profile);
            }
            return 0;
        }
        bench::CsvWriter csv(a.out + "/engine_gpu.csv");
        bench::write_environment(a.out + "/engine_gpu.env.json");
        // gpu::linear elige su versión con este dato (ADR-028): se informa para poder revisarlo.
        std::printf("caché L2: %.1f MB (mosaicos desde %d filas si W no cabe, desde %d si cabe)\n",
                    gpu::l2_cache_bytes() / 1048576.0, gpu::kTiledMinRowsLargeW, gpu::kTiledMinRowsSmallW);
        if (!a.skip_linear) bench_linear(a, csv);
        for (const ModelRun& m : a.models) {
            const ModelWeights w = ModelWeights::load(m.weights);
            for (GpuKernels k : a.kernels) bench_model(m, w, k, csv);
        }
        std::printf("\nresultados: %s\n", csv.path().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
