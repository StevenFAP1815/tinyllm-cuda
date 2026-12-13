// bench_memory: techos de ancho de banda de la máquina, en GB/s.
//
//   memcpy    CPU-seq y CPU-mt   memoria del host (techo de los kernels CPU)
//   h2d/d2h   pageable y pinned  PCIe (costo de mover pesos, prompts y logits)
//   d2d_copy  GPU-kernel         memoria global de la GPU (techo de memoria del roofline)
//
// Uso: bench_memory [--out-dir DIR] [--runs N] [--warmup N] [--max-mb MB]
// Escribe DIR/bench_memory.csv y DIR/bench_memory.env.json.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "bench_memory.h"
#include "tinyllm/common/tensor.h"
#include "tinyllm/common/thread_pool.h"

using namespace tinyllm;
using namespace tinyllm::bench;

namespace {

struct Options {
    std::string out_dir = "results/raw";
    MeasureConfig cfg;
    double max_mb = -1;  // -1: 256 MB con GPU real, 1 MB emulado
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "falta el valor de %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--out-dir") o.out_dir = next();
        else if (a == "--runs") o.cfg.runs = std::atoi(next());
        else if (a == "--warmup") o.cfg.warmup = std::atoi(next());
        else if (a == "--max-mb") o.max_mb = std::atof(next());
        else {
            std::fprintf(stderr, "uso: bench_memory [--out-dir DIR] [--runs N] [--warmup N] [--max-mb MB]\n");
            std::exit(2);
        }
    }
    return o;
}

void record_cpu(CsvWriter& csv, const char* impl, std::size_t bytes, const Stats& s, int threads) {
    Record r;
    r.benchmark = "memcpy";
    r.impl = impl;
    r.config = "bytes=" + std::to_string(bytes) + ";threads=" + std::to_string(threads);
    r.size = static_cast<double>(bytes);
    r.stats = s;
    r.gbps = gb_per_s(2.0 * static_cast<double>(bytes), s.median);  // lectura + escritura
    csv.write(r);
}

}  // namespace

int main(int argc, char** argv) {
    Options opt = parse(argc, argv);
    if (opt.max_mb < 0) opt.max_mb = gpu_is_emulated() ? 1.0 : 256.0;

    // Tamaños de 4 KiB a max_mb, multiplicando por 4: cubren caché L1/L2/L3 y memoria principal.
    std::vector<std::size_t> sizes;
    for (std::size_t b = 4096; static_cast<double>(b) <= opt.max_mb * 1024 * 1024; b *= 4) sizes.push_back(b);

    const std::string csv_path = opt.out_dir + "/bench_memory.csv";
    write_environment(opt.out_dir + "/bench_memory.env.json");
    CsvWriter csv(csv_path);

    const int hw = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    ThreadPool pool(static_cast<std::size_t>(hw));

    for (std::size_t bytes : sizes) {
        Tensor<unsigned char> src({bytes}, 1), dst({bytes}, 0);
        record_cpu(csv, "CPU-seq", bytes,
                   measure_cpu([&] { std::memcpy(dst.data(), src.data(), bytes); }, opt.cfg), 1);
        record_cpu(csv, "CPU-mt", bytes, measure_cpu([&] {
                       pool.parallel_for(0, bytes, [&](std::size_t lo, std::size_t hi) {
                           std::memcpy(dst.data() + lo, src.data() + lo, hi - lo);
                       }, /*min_chunk=*/64 * 1024);
                   }, opt.cfg), hw);
    }

    run_gpu_memory_benchmarks(sizes, opt.cfg, csv);

    std::printf("Resultados en %s%s\n", csv_path.c_str(),
                gpu_is_emulated() ? " (GPU emulada: los tiempos GPU no son válidos)" : "");
    return 0;
}
