// Mide el muestreo (etapa 5, escenario S5 del marcador): CPU frente a GPU sobre un lote de filas
// de logits, para greedy, top-p 0,9 y top-k 50 + top-p 0,9 con T = 0,8.
//
//   bench_sampling --out DIR [--warmup 3] [--runs 10] [--rows 1,4,16,64] [--vocab 1024]
//
// Tres implementaciones por caso:
//   CPU-seq    sampling::sample_batch en el host (steady_clock).
//   GPU        solo el kernel, con los logits ya en la GPU (como en el motor): eventos CUDA.
//   GPU+copia  subir los logits, el kernel y bajar los tokens: lo que cuesta si los logits
//              estuvieran en el host. Así se ve dónde cruza la GPU a la CPU con y sin copias.
// Escribe DIR/sampling.csv y DIR/sampling.env.json. Sin GPU corre emulado: solo para comprobar
// que funciona, nunca para medir (ADR-019).

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyllm/bench/measure.h"
#include "tinyllm/bench/results.h"
#include "tinyllm/sampling/sampling.h"

#include "tinyllm/bench/gpu_timer.h"
#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"
#include "tinyllm/sampling/sampling_gpu.h"

using namespace tinyllm;
using namespace tinyllm::sampling;

namespace {

struct Args {
    std::string out;
    std::vector<int> rows = {1, 4, 16, 64};
    int vocab = 1024;
    bench::MeasureConfig cfg;
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "error: %s\nuso: bench_sampling --out DIR [--warmup 3] [--runs 10] [--rows 1,4,16,64] [--vocab 1024]\n",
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
        if (k == "--out") a.out = v;
        else if (k == "--warmup") a.cfg.warmup = to_int(k, v, 0);
        else if (k == "--runs") a.cfg.runs = to_int(k, v, 1);
        else if (k == "--vocab") a.vocab = to_int(k, v, 1);
        else if (k == "--rows") {
            a.rows.clear();
            std::stringstream ss(v);
            for (std::string p; std::getline(ss, p, ',');) a.rows.push_back(to_int(k, p, 1));
        } else usage("opción desconocida: " + k);
    }
    if (a.out.empty()) usage("--out es obligatorio");
    return a;
}

struct Case {
    const char* name;
    SamplingParams params;
};

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        if (!gpu::available()) throw std::runtime_error("no hay GPU disponible");
        if (TINYLLM_CUDA_EMULATED) std::fprintf(stderr, "aviso: GPU emulada; los tiempos no son mediciones\n");
        bench::CsvWriter csv(a.out + "/sampling.csv");
        bench::write_environment(a.out + "/sampling.env.json");

        SamplingParams greedy, top_p, combined;
        top_p.temperature = 1.0f;
        top_p.top_p = 0.9f;
        combined.temperature = 0.8f;
        combined.top_k = 50;
        combined.top_p = 0.9f;
        const Case cases[] = {{"greedy", greedy}, {"top-p 0.9", top_p}, {"top-k 50 + top-p 0.9, T 0.8", combined}};

        for (int rows : a.rows) {
            // Logits con la escala de los del modelo entrenado (desvío ~3).
            std::mt19937 rng(1);
            std::normal_distribution<float> dist(0.0f, 3.0f);
            std::vector<float> logits(static_cast<std::size_t>(rows) * a.vocab);
            for (auto& v : logits) v = dist(rng);
            std::vector<float> u(static_cast<std::size_t>(rows));
            for (int r = 0; r < rows; ++r) u[r] = uniform(1, static_cast<std::uint64_t>(r));
            std::vector<int> tokens(static_cast<std::size_t>(rows));

            DeviceBuffer<float> dl(logits.size()), du(u.size());
            DeviceBuffer<int> dt(tokens.size());
            dl.upload(logits.data(), logits.size());
            du.upload(u.data(), u.size());

            for (const Case& c : cases) {
                const std::string cfg = std::string("case=") + c.name + ";vocab=" + std::to_string(a.vocab) +
                                        ";rows=" + std::to_string(rows) + ";runs=" + std::to_string(a.cfg.runs);
                bench::Record r;
                r.benchmark = "sampling";
                r.config = cfg;
                r.size = rows;

                r.impl = "CPU-seq";
                r.stats = bench::measure_cpu(
                    [&] { sample_batch(logits.data(), rows, a.vocab, c.params, u.data(), tokens.data()); }, a.cfg);
                csv.write(r);
                const std::vector<int> cpu_tokens = tokens;

                r.impl = "GPU";
                r.stats = bench::measure_gpu([&] { gpu::sample_batch(dl.get(), rows, a.vocab, c.params, du.get(), dt.get()); },
                                             a.cfg);
                csv.write(r);
                std::vector<int> gpu_tokens(tokens.size());
                dt.download(gpu_tokens.data(), gpu_tokens.size());

                r.impl = "GPU+copia";
                r.stats = bench::measure_gpu(
                    [&] {
                        dl.upload(logits.data(), logits.size());
                        gpu::sample_batch(dl.get(), rows, a.vocab, c.params, du.get(), dt.get());
                        dt.download(tokens.data(), tokens.size());
                    },
                    a.cfg);
                csv.write(r);

                int same = 0;
                for (int i = 0; i < rows; ++i) same += cpu_tokens[i] == gpu_tokens[i];
                std::printf("%-28s filas=%-3d  tokens iguales CPU/GPU: %d/%d\n", c.name, rows, same, rows);
            }
        }
        std::printf("\nresultados: %s\n", csv.path().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
