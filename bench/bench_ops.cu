// Mide cada operación del motor por separado (etapa 7, medición 1 y escenario S4), con las formas
// del modelo de escala más grande (d = 1024, 16 cabezas de 64, convolución de ancho 4), para un
// barrido de filas (1 = un paso de decode; 2048 = un prefill de todo el contexto):
//
//   bench_ops --out DIR [--rows 1,16,64,256,512,1024,2048] [--threads 2] [--warmup 3] [--runs 10]
//
// Operaciones: layernorm, gelu (sobre 4d), conv1d, linear qkv (1024 -> 3072), linear fc2
// (4096 -> 1024), atención causal y atención con ventana de 128 (consultas = claves = filas).
// Implementaciones:
//   CPU-seq    la función de ops.h con un hilo (steady_clock).
//   CPU-mt     con --threads hilos (solo la lineal y la atención tienen versión multihilo).
//   GPU        solo el kernel, con los datos ya en la GPU (eventos CUDA): lo que cuesta dentro del motor.
//   GPU+copia  subir las activaciones de entrada, el kernel y bajar la salida (los pesos quedan en
//              la GPU, como en el motor): lo que costaría si los datos vivieran en el host.
// Cada fila del CSV trae los GFLOP/s y el ancho de banda con los bytes mínimos (leer las entradas y
// los pesos una vez, escribir la salida una vez), para el roofline. Además compara la salida de la
// GPU con la de CPU-seq (error máximo relativo al mayor valor). Con 1024 filas o más, la CPU hace
// 3 corridas tras 1 de calentamiento (queda en el CSV). Escribe DIR/ops.csv y DIR/ops.env.json.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tinyllm/bench/measure.h"
#include "tinyllm/bench/results.h"
#include "tinyllm/common/thread_pool.h"
#include "tinyllm/engine/ops.h"

#include "tinyllm/bench/gpu_timer.h"
#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"
#include "tinyllm/engine/ops_gpu.h"

using namespace tinyllm;
using namespace tinyllm::engine;

namespace {

constexpr int kD = 1024, kHeads = 16, kHeadDim = 64, kWidth = 4, kWindow = 128;
constexpr float kEps = 1e-5f;

struct Args {
    std::string out;
    std::vector<int> rows = {1, 16, 64, 256, 512, 1024, 2048};
    int threads = 2;
    bench::MeasureConfig cfg;
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr,
                 "error: %s\nuso: bench_ops --out DIR [--rows 1,16,64,256,512,1024,2048] [--threads 2] [--warmup 3]"
                 " [--runs 10]\n",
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
        else if (k == "--threads") a.threads = to_int(k, v, 1);
        else if (k == "--warmup") a.cfg.warmup = to_int(k, v, 0);
        else if (k == "--runs") a.cfg.runs = to_int(k, v, 1);
        else if (k == "--rows") {
            a.rows.clear();
            std::stringstream ss(v);
            for (std::string p; std::getline(ss, p, ',');) a.rows.push_back(to_int(k, p, 1));
        } else usage("opción desconocida: " + k);
    }
    if (a.out.empty()) usage("--out es obligatorio");
    return a;
}

std::vector<float> random_vector(std::size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

DeviceBuffer<float> to_device(const std::vector<float>& v) {
    DeviceBuffer<float> d(v.size());
    d.upload(v.data(), v.size());
    return d;
}

// Error máximo de la GPU frente a la CPU, relativo al mayor valor absoluto de la CPU.
double relative_error(const std::vector<float>& cpu, const DeviceBuffer<float>& gpu) {
    std::vector<float> g(cpu.size());
    gpu.download(g.data(), g.size());
    double max_err = 0, max_val = 1e-30;
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        max_err = std::max(max_err, static_cast<double>(std::fabs(cpu[i] - g[i])));
        max_val = std::max(max_val, static_cast<double>(std::fabs(cpu[i])));
    }
    return max_err / max_val;
}

// Una operación con un tamaño: qué correr en cada implementación y cuánto trabajo es.
struct Case {
    Case(std::string op_, int rows_, double flops_, double bytes_)
        : op(std::move(op_)), rows(rows_), flops(flops_), bytes(bytes_) {}
    std::string op;
    int rows = 0;
    double flops = 0, bytes = 0;
    std::function<void()> cpu_seq, cpu_mt, gpu, upload, download;
    std::function<double()> error;  // tras una corrida de CPU-seq y una de GPU
};

class Runner {
public:
    Runner(const Args& a, bench::CsvWriter& csv) : a_(a), csv_(csv) {}

    void run(const Case& c) {
        const bench::MeasureConfig cpu_cfg = c.rows >= 1024 ? bench::MeasureConfig{1, 3} : a_.cfg;
        const std::string base = "rows=" + std::to_string(c.rows) + ";d=" + std::to_string(kD);
        auto record = [&](const char* impl, const bench::Stats& s, const std::string& extra) {
            bench::Record r;
            r.benchmark = c.op;
            r.impl = impl;
            r.config = base + extra;
            r.size = c.rows;
            r.stats = s;
            r.gflops = bench::gflop_per_s(c.flops, s.median);
            r.gbps = bench::gb_per_s(c.bytes, s.median);
            csv_.write(r);
            return s.median;
        };
        const std::string cpu_runs = ";runs=" + std::to_string(cpu_cfg.runs);
        const double seq = record("CPU-seq", bench::measure_cpu(c.cpu_seq, cpu_cfg), cpu_runs);
        double mt = 0;
        if (c.cpu_mt)
            mt = record("CPU-mt", bench::measure_cpu(c.cpu_mt, cpu_cfg), cpu_runs + ";threads=" + std::to_string(a_.threads));
        const std::string gpu_runs = ";runs=" + std::to_string(a_.cfg.runs);
        const double gpu = record("GPU", bench::measure_gpu(c.gpu, a_.cfg), gpu_runs);
        const double copy = record("GPU+copia",
                                   bench::measure_gpu(
                                       [&] {
                                           c.upload();
                                           c.gpu();
                                           c.download();
                                       },
                                       a_.cfg),
                                   gpu_runs);
        c.cpu_seq();
        c.gpu();
        const double err = c.error();
        std::printf("%-14s %5d | CPU-seq %10.4f | CPU-mt %10s | GPU %9.4f | GPU+copia %9.4f ms | %7.1f GFLOP/s %6.1f GB/s | err %.1e\n",
                    c.op.c_str(), c.rows, seq, mt > 0 ? std::to_string(mt).substr(0, 10).c_str() : "-", gpu, copy,
                    bench::gflop_per_s(c.flops, gpu), bench::gb_per_s(c.bytes, gpu), err);
        std::fflush(stdout);
    }

private:
    const Args& a_;
    bench::CsvWriter& csv_;
};

// Pares (consulta, clave) visibles: con ventana, cada consulta ve como mucho `window` claves.
double visible_pairs(int n, int window) {
    double pairs = 0;
    for (int p = 0; p < n; ++p) pairs += window > 0 ? std::min(p + 1, window) : p + 1;
    return pairs;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        if (!gpu::available()) throw std::runtime_error("no hay GPU disponible");
        if (TINYLLM_CUDA_EMULATED) std::fprintf(stderr, "aviso: GPU emulada; los tiempos no son mediciones\n");
        bench::CsvWriter csv(a.out + "/ops.csv");
        bench::write_environment(a.out + "/ops.env.json");
        ThreadPool pool(static_cast<std::size_t>(a.threads));
        Runner runner(a, csv);
        std::printf("d = %d, %d cabezas de %d, CPU-mt con %d hilos; tiempos en ms (mediana)\n", kD, kHeads, kHeadDim,
                    a.threads);

        // Pesos (quedan en la GPU durante toda la medición).
        const auto ln_w = random_vector(kD, 1, 0.1f), ln_b = random_vector(kD, 2, 0.1f);
        const auto conv_w = random_vector(static_cast<std::size_t>(kD) * kWidth, 3, 0.5f), conv_b = random_vector(kD, 4, 0.1f);
        const auto qkv_W = random_vector(static_cast<std::size_t>(3 * kD) * kD, 5, 0.03f), qkv_b = random_vector(3 * kD, 6, 0.1f);
        const auto fc2_W = random_vector(static_cast<std::size_t>(kD) * 4 * kD, 7, 0.03f), fc2_b = random_vector(kD, 8, 0.1f);
        auto d_ln_w = to_device(ln_w), d_ln_b = to_device(ln_b), d_conv_w = to_device(conv_w), d_conv_b = to_device(conv_b);
        auto d_qkv_W = to_device(qkv_W), d_qkv_b = to_device(qkv_b), d_fc2_W = to_device(fc2_W), d_fc2_b = to_device(fc2_b);

        for (int rows : a.rows) {
            const std::size_t R = static_cast<std::size_t>(rows);
            std::printf("\n---- %d filas ----\n", rows);
            const auto x = random_vector(R * kD, 10 + rows), x4 = random_vector(R * 4 * kD, 20 + rows);
            const auto qkv = random_vector(R * 3 * kD, 30 + rows);
            std::vector<float> y(R * kD), y3(R * 3 * kD), g(R * 4 * kD);
            auto dx = to_device(x), dx4 = to_device(x4), dqkv = to_device(qkv);
            DeviceBuffer<float> dy(R * kD), dy3(R * 3 * kD), dg(R * 4 * kD);

            {  // LayerNorm: lee x, escribe y; ~8 operaciones por elemento.
                Case c{"layernorm", rows, 8.0 * R * kD, 8.0 * R * kD + 8.0 * kD};
                c.cpu_seq = [&] { cpu::layernorm(x.data(), ln_w.data(), ln_b.data(), y.data(), rows, kD, kEps); };
                c.gpu = [&] { gpu::layernorm(dx.get(), d_ln_w.get(), d_ln_b.get(), dy.get(), rows, kD, kEps); };
                c.upload = [&] { dx.upload(x.data(), x.size()); };
                c.download = [&] { dy.download(y.data(), y.size()); };
                c.error = [&] {
                    cpu::layernorm(x.data(), ln_w.data(), ln_b.data(), y.data(), rows, kD, kEps);
                    return relative_error(y, dy);
                };
                runner.run(c);
            }
            {  // GELU en el sitio sobre [rows, 4d]: se restaura la entrada antes de comparar.
                Case c{"gelu", rows, 20.0 * R * 4 * kD, 8.0 * R * 4 * kD};
                g = x4;  // la CPU aplica GELU una y otra vez sobre g: el tiempo no depende de los valores
                c.cpu_seq = [&] { cpu::gelu(g.data(), g.size()); };
                c.gpu = [&] { gpu::gelu(dg.get(), R * 4 * kD); };
                c.upload = [&] { dg.upload(x4.data(), x4.size()); };
                c.download = [&] { dg.download(g.data(), g.size()); };
                c.error = [&] {
                    dg.upload(x4.data(), x4.size());
                    gpu::gelu(dg.get(), R * 4 * kD);
                    g = x4;
                    cpu::gelu(g.data(), g.size());
                    return relative_error(g, dg);
                };
                runner.run(c);
            }
            {  // Convolución causal depthwise de ancho 4.
                Case c{"conv1d", rows, 2.0 * kWidth * R * kD, 8.0 * R * kD + 4.0 * kD * (kWidth + 1)};
                c.cpu_seq = [&] { cpu::causal_conv1d(x.data(), nullptr, conv_w.data(), conv_b.data(), y.data(), rows, kD, kWidth); };
                c.gpu = [&] { gpu::causal_conv1d(dx.get(), nullptr, d_conv_w.get(), d_conv_b.get(), dy.get(), rows, kD, kWidth); };
                c.upload = [&] { dx.upload(x.data(), x.size()); };
                c.download = [&] { dy.download(y.data(), y.size()); };
                c.error = [&] { return relative_error(y, dy); };
                runner.run(c);
            }
            {  // Lineal qkv: [rows, 1024] -> [rows, 3072]; gpu::linear elige la versión (ADR-028).
                Case c{"linear_qkv", rows, 2.0 * R * kD * 3 * kD, 4.0 * (3.0 * kD * kD + R * kD + R * 3 * kD)};
                c.cpu_seq = [&] { cpu::linear(x.data(), qkv_W.data(), qkv_b.data(), y3.data(), rows, kD, 3 * kD); };
                c.cpu_mt = [&] { cpu::linear(x.data(), qkv_W.data(), qkv_b.data(), y3.data(), rows, kD, 3 * kD, &pool); };
                c.gpu = [&] { gpu::linear(dx.get(), d_qkv_W.get(), d_qkv_b.get(), dy3.get(), rows, kD, 3 * kD); };
                c.upload = [&] { dx.upload(x.data(), x.size()); };
                c.download = [&] { dy3.download(y3.data(), y3.size()); };
                c.error = [&] { return relative_error(y3, dy3); };
                runner.run(c);
            }
            {  // Lineal fc2: [rows, 4096] -> [rows, 1024].
                Case c{"linear_fc2", rows, 2.0 * R * 4 * kD * kD, 4.0 * (4.0 * kD * kD + R * 4 * kD + R * kD)};
                c.cpu_seq = [&] { cpu::linear(x4.data(), fc2_W.data(), fc2_b.data(), y.data(), rows, 4 * kD, kD); };
                c.cpu_mt = [&] { cpu::linear(x4.data(), fc2_W.data(), fc2_b.data(), y.data(), rows, 4 * kD, kD, &pool); };
                c.gpu = [&] { gpu::linear(dx4.get(), d_fc2_W.get(), d_fc2_b.get(), dy.get(), rows, 4 * kD, kD); };
                c.upload = [&] { dx4.upload(x4.data(), x4.size()); };
                c.download = [&] { dy.download(y.data(), y.size()); };
                c.error = [&] { return relative_error(y, dy); };
                runner.run(c);
            }
            for (int window : {0, kWindow}) {  // Atención: q, k, v desde la salida de qkv (paso 3d).
                const cpu::AttentionShape shape{rows, rows, 0, kHeads, kHeadDim, window};
                const std::size_t ws_floats =
                    std::max<std::size_t>(1, gpu::attention_split_workspace_floats(rows, kHeads, kHeadDim, rows));
                auto ws = std::make_shared<DeviceBuffer<float>>(ws_floats);
                const double pairs = visible_pairs(rows, window);
                Case c{window == 0 ? "attention" : "attention_w128", rows, 4.0 * pairs * kD,
                       4.0 * (R * 3 * kD + R * kD)};
                const float* q = qkv.data();
                c.cpu_seq = [&, shape, q] { cpu::attention(q, 3 * kD, q + kD, q + 2 * kD, 3 * kD, y.data(), kD, shape); };
                c.cpu_mt = [&, shape, q] {
                    cpu::attention(q, 3 * kD, q + kD, q + 2 * kD, 3 * kD, y.data(), kD, shape, &pool);
                };
                c.gpu = [&, shape, ws, ws_floats] {
                    const float* dq = dqkv.get();
                    gpu::attention(dq, 3 * kD, dq + kD, dq + 2 * kD, 3 * kD, dy.get(), kD, shape, ws->get(), ws_floats);
                };
                c.upload = [&] { dqkv.upload(qkv.data(), qkv.size()); };
                c.download = [&] { dy.download(y.data(), y.size()); };
                c.error = [&] { return relative_error(y, dy); };
                runner.run(c);
            }
        }
        std::printf("\nresultados: %s\n", csv.path().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
