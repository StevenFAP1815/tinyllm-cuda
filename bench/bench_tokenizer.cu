// Mide el tokenizer (etapa 7, medición 5 y escenario S6): entrenar el BPE y codificar el corpus en
// CPU-seq, CPU-mt y GPU.
//
//   bench_tokenizer --corpus train.txt --out DIR [--merges 256,512,768] [--threads 2]
//                   [--sizes 16384,131072,1048576,0] [--warmup 2] [--runs 10] [--train-runs 3]
//
// 1. Entrenamiento con cada número de --merges (vocabulario 256 + fusiones) sobre todo el corpus:
//    train_bpe, train_bpe_mt y train_bpe_gpu. CPU-seq tarda segundos: --train-runs corridas tras 1
//    de calentamiento (el número queda en el CSV). Las tres deben dar las mismas fusiones.
// 2. encode con el tokenizer de más fusiones sobre los primeros --sizes bytes del corpus (0 = todo):
//    encode, encode_mt y encode_gpu (de punta a punta: subir el texto, las fusiones y bajar los
//    tokens; también el tiempo de cada fase). Los tres deben dar los mismos tokens.
//
// CPU con steady_clock y GPU con eventos CUDA, mediana tras el calentamiento (ADR-009). Escribe
// DIR/tokenizer.csv y DIR/tokenizer.env.json. Sin GPU corre emulado: solo para comprobar que funciona.

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyllm/bench/measure.h"
#include "tinyllm/bench/results.h"
#include "tinyllm/tokenizer/tokenizer.h"

#include "tinyllm/bench/gpu_timer.h"
#include "tinyllm/common/cuda_compat.h"

using namespace tinyllm;
using namespace tinyllm::tokenizer;

namespace {

struct Args {
    std::string corpus, out;
    std::vector<int> merges = {256, 512, 768};
    std::vector<long> sizes = {16384, 131072, 1048576, 0};
    int threads = 2, train_runs = 3;
    bench::MeasureConfig cfg{2, 10};
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr,
                 "error: %s\nuso: bench_tokenizer --corpus train.txt --out DIR [--merges 256,512,768] [--threads 2]\n"
                 "       [--sizes 16384,131072,1048576,0] [--warmup 2] [--runs 10] [--train-runs 3]\n",
                 why.c_str());
    std::exit(2);
}

long to_long(const std::string& k, const std::string& v, long min) {
    try {
        const long x = std::stol(v);
        if (x >= min) return x;
    } catch (const std::exception&) {
    }
    usage(k + " debe ser un entero >= " + std::to_string(min));
}

std::vector<long> to_list(const std::string& k, const std::string& v, long min) {
    std::vector<long> out;
    std::stringstream ss(v);
    for (std::string p; std::getline(ss, p, ',');) out.push_back(to_long(k, p, min));
    return out;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (i + 1 >= argc) usage("falta el valor de " + k);
        const std::string v = argv[++i];
        if (k == "--corpus") a.corpus = v;
        else if (k == "--out") a.out = v;
        else if (k == "--threads") a.threads = static_cast<int>(to_long(k, v, 1));
        else if (k == "--warmup") a.cfg.warmup = static_cast<int>(to_long(k, v, 0));
        else if (k == "--runs") a.cfg.runs = static_cast<int>(to_long(k, v, 1));
        else if (k == "--train-runs") a.train_runs = static_cast<int>(to_long(k, v, 1));
        else if (k == "--sizes") a.sizes = to_list(k, v, 0);
        else if (k == "--merges") {
            a.merges.clear();
            for (long m : to_list(k, v, 1)) a.merges.push_back(static_cast<int>(m));
        } else usage("opción desconocida: " + k);
    }
    if (a.corpus.empty() || a.out.empty()) usage("--corpus y --out son obligatorios");
    return a;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("no se pudo abrir " + path);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

bool same_merges(const BpeTrainResult& x, const BpeTrainResult& y) {
    if (x.merges.size() != y.merges.size()) return false;
    for (std::size_t k = 0; k < x.merges.size(); ++k)
        if (x.merges[k].left != y.merges[k].left || x.merges[k].right != y.merges[k].right) return false;
    return true;
}

void report(bench::CsvWriter& csv, const bench::Record& r, const char* extra = "") {
    csv.write(r);
    std::printf("%-6s %-9s %-40s mediana %10.3f ms  [p25 %.3f, p75 %.3f]%s\n", r.benchmark.c_str(), r.impl.c_str(),
                r.config.c_str(), r.stats.median, r.stats.p25, r.stats.p75, extra);
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        if (!bpe_gpu_available()) throw std::runtime_error("no hay GPU disponible");
        if (bpe_gpu_emulated()) std::fprintf(stderr, "aviso: GPU emulada; los tiempos no son mediciones\n");
        const std::string text = read_file(a.corpus);
        ThreadPool pool(static_cast<std::size_t>(a.threads));
        bench::CsvWriter csv(a.out + "/tokenizer.csv");
        bench::write_environment(a.out + "/tokenizer.env.json");
        const std::string threads = ";threads=" + std::to_string(a.threads);
        std::printf("corpus: %zu bytes · CPU-mt con %d hilos\n\n== entrenamiento ==\n", text.size(), a.threads);

        // ---- 1. Entrenamiento ----
        Tokenizer tok;
        const bench::MeasureConfig slow{1, a.train_runs};
        for (int m : a.merges) {
            const BpeTrainConfig config{256 + m, 2};
            BpeTrainResult seq, mt, gpu;
            bench::Record r;
            r.benchmark = "train";
            r.size = m;
            r.config = "merges=" + std::to_string(m) + ";bytes=" + std::to_string(text.size());

            r.impl = "CPU-seq";
            r.config += ";runs=" + std::to_string(slow.runs);
            r.stats = bench::measure_cpu([&] { seq = train_bpe(text, config); }, slow);
            report(csv, r);
            r.impl = "CPU-mt";
            r.stats = bench::measure_cpu([&] { mt = train_bpe_mt(text, config, pool); }, slow);
            r.config += threads;
            report(csv, r);
            r.impl = "GPU";
            r.config = "merges=" + std::to_string(m) + ";bytes=" + std::to_string(text.size()) +
                       ";runs=" + std::to_string(a.cfg.runs);
            BpeGpuTimings t;
            r.stats = bench::measure_gpu([&] { gpu = train_bpe_gpu(text, config, &t); }, a.cfg);
            char phases[160];
            std::snprintf(phases, sizeof phases, "  (última: conteo %.1f, máximo %.1f, fusión %.1f ms)", t.count_ms,
                          t.argmax_ms, t.merge_ms);
            report(csv, r, phases);
            std::printf("       fusiones iguales: CPU-mt %s, GPU %s\n", same_merges(seq, mt) ? "sí" : "NO",
                        same_merges(seq, gpu) ? "sí" : "NO");
            if (!same_merges(seq, mt) || !same_merges(seq, gpu)) throw std::runtime_error("las fusiones difieren");
            tok = Tokenizer::from_training(seq);
        }

        // ---- 2. encode ----
        std::printf("\n== encode (vocabulario %zu) ==\n", tok.vocab_size());
        for (long size : a.sizes) {
            const std::string_view part =
                std::string_view(text).substr(0, size == 0 ? text.size() : static_cast<std::size_t>(size));
            const double mb = static_cast<double>(part.size()) / 1e6;
            std::vector<TokenId> seq, mt, gpu;
            bench::Record r;
            r.benchmark = "encode";
            r.size = static_cast<double>(part.size());
            const std::string cfg = "bytes=" + std::to_string(part.size()) + ";runs=" + std::to_string(a.cfg.runs);
            char extra[160];

            r.impl = "CPU-seq";
            r.config = cfg;
            r.stats = bench::measure_cpu([&] { seq = tok.encode(part); }, a.cfg);
            r.gbps = mb / r.stats.median;  // GB/s = MB/ms
            std::snprintf(extra, sizeof extra, "  %.1f MB/s", mb / r.stats.median * 1e3);
            report(csv, r, extra);

            r.impl = "CPU-mt";
            r.config = cfg + threads;
            r.stats = bench::measure_cpu([&] { mt = tok.encode_mt(part, pool); }, a.cfg);
            r.gbps = mb / r.stats.median;
            std::snprintf(extra, sizeof extra, "  %.1f MB/s", mb / r.stats.median * 1e3);
            report(csv, r, extra);

            r.impl = "GPU";
            r.config = cfg;
            EncodeGpuTimings t;
            r.stats = bench::measure_gpu([&] { gpu = encode_gpu(tok, part, &t); }, a.cfg);
            r.gbps = mb / r.stats.median;
            std::snprintf(extra, sizeof extra, "  %.1f MB/s  (subir %.2f, fusiones %.2f, bajar %.2f ms)",
                          mb / r.stats.median * 1e3, t.upload_ms, t.merge_ms, t.download_ms);
            report(csv, r, extra);
            std::printf("       %zu tokens · iguales: CPU-mt %s, GPU %s\n", seq.size(), mt == seq ? "sí" : "NO",
                        gpu == seq ? "sí" : "NO");
            if (mt != seq || gpu != seq) throw std::runtime_error("los tokens difieren");
        }
        std::printf("\nresultados: %s\n", csv.path().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
