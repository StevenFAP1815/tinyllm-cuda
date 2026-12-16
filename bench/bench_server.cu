// Mide el servidor (etapa 6, ADR-032) en tres partes:
//
//   1. Decode en lote: B = 1, 4, 16, 64 secuencias avanzan juntas (BatchEngine::decode, muestreo
//      incluido). Tokens por segundo = B / tiempo de un paso, y la memoria de la caché KV de B lugares.
//      Cada corrida: prefill de B prompts (sin medir) y `--steps` pasos de decode (medidos).
//   2. Concurrencia: 1, 4 y 16 clientes contra el servidor (lote máx. 16), cada uno con
//      `--requests` peticiones seguidas (lazo cerrado: envía la siguiente al recibir la anterior).
//      Latencia total y hasta el primer token, p50 y p95, y tokens/s del conjunto.
//   3. Costo de actualizar una métrica: fetch_add en un std::atomic frente a un contador con
//      std::mutex, con 1, 4 y 16 hilos actualizando a la vez.
//
//   bench_server --weights W.bin --out DIR [--device gpu|cpu] [--threads 1] [--warmup 2] [--runs 10]
//                [--batches 1,4,16,64] [--clients 1,4,16] [--requests 10] [--tokens 32] [--steps 16]
//                [--prompt 16] [--sections batch,clients,metrics]
//
// Todo con steady_clock: cada paso de decode termina bajando los tokens de la GPU (una espera), así
// que el reloj del host mide el paso completo. Escribe DIR/server-<dispositivo>.csv,
// DIR/server-<dispositivo>-latency.csv y DIR/server-<dispositivo>.env.json. Sin GPU, --device gpu corre emulado: solo para comprobar que funciona.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "tinyllm/bench/results.h"
#include "tinyllm/bench/stats.h"
#include "tinyllm/engine/weights.h"
#include "tinyllm/server/batch_engine.h"
#include "tinyllm/server/server.h"

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/sampling/sampling_gpu.h"

using namespace tinyllm;
using namespace tinyllm::server;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::string weights, out, device = "gpu";
    int threads = 1, warmup = 2, runs = 10, requests = 10, tokens = 32, steps = 16, prompt = 16;
    std::vector<int> batches = {1, 4, 16, 64}, clients = {1, 4, 16};
    std::string sections = "batch,clients,metrics";
    bool runs_section(const char* s) const { return ("," + sections + ",").find("," + std::string(s) + ",") != std::string::npos; }
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr,
                 "error: %s\nuso: bench_server --weights W.bin --out DIR [--device gpu|cpu] [--threads 1] [--warmup 2]\n"
                 "       [--runs 10] [--batches 1,4,16,64] [--clients 1,4,16] [--requests 10] [--tokens 32]\n"
                 "       [--steps 16] [--prompt 16] [--sections batch,clients,metrics]\n",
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

std::vector<int> to_list(const std::string& k, const std::string& v) {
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
        if (k == "--weights") a.weights = v;
        else if (k == "--out") a.out = v;
        else if (k == "--device") a.device = v;
        else if (k == "--threads") a.threads = to_int(k, v, 1);
        else if (k == "--warmup") a.warmup = to_int(k, v, 0);
        else if (k == "--runs") a.runs = to_int(k, v, 1);
        else if (k == "--requests") a.requests = to_int(k, v, 1);
        else if (k == "--tokens") a.tokens = to_int(k, v, 1);
        else if (k == "--steps") a.steps = to_int(k, v, 1);
        else if (k == "--prompt") a.prompt = to_int(k, v, 1);
        else if (k == "--batches") a.batches = to_list(k, v);
        else if (k == "--clients") a.clients = to_list(k, v);
        else if (k == "--sections") a.sections = v;
        else usage("opción desconocida: " + k);
    }
    if (a.weights.empty() || a.out.empty()) usage("--weights y --out son obligatorios");
    if (a.device != "gpu" && a.device != "cpu") usage("--device debe ser gpu o cpu");
    return a;
}

std::vector<int> random_prompt(int len, int vocab, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, vocab - 1);
    std::vector<int> p(static_cast<std::size_t>(len));
    for (auto& t : p) t = dist(rng);
    return p;
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

sampling::SamplingParams demo_sampling() {
    sampling::SamplingParams p;  // la configuración de la demo: T 0,8, top-k 40, top-p 0,9
    p.temperature = 0.8f;
    p.top_k = 40;
    p.top_p = 0.9f;
    return p;
}

std::unique_ptr<BatchEngine> make_engine(const Args& a, const engine::ModelWeights& w, int slots, ThreadPool* pool) {
    if (a.device == "gpu") return std::make_unique<GpuBatchEngine>(w, slots, demo_sampling());
    return std::make_unique<CpuBatchEngine>(w, slots, demo_sampling(), pool);
}

// ---- 1. Decode en lote ----------------------------------------------------------------------------

void bench_batches(const Args& a, const engine::ModelWeights& w, ThreadPool* pool, bench::CsvWriter& csv) {
    const ModelConfig& c = w.config();
    std::printf("== decode en lote (%s, prompt %d, %d pasos por corrida) ==\n", a.device.c_str(), a.prompt, a.steps);
    std::printf("%6s %14s %14s %16s\n", "lote", "ms por paso", "tokens/s", "caché KV (MB)");
    for (int B : a.batches) {
        if (B > c.max_seq_len || a.prompt + a.steps > c.max_seq_len) {
            std::printf("%6d  (omitido: no cabe en el contexto de %d)\n", B, c.max_seq_len);
            continue;
        }
        auto engine = make_engine(a, w, B, pool);
        std::vector<int> slots(static_cast<std::size_t>(B)), tokens(slots.size()), next;
        std::vector<float> u(slots.size());
        for (int i = 0; i < B; ++i) slots[i] = i;
        std::vector<double> samples;
        // Calentamiento: al menos --warmup corridas y 0,5 s, para que la T4 ya tenga el reloj alto (P-013;
        // en EXP-023 el primer lote medido, sin esto, salía ~1,5x más lento).
        const Clock::time_point warm_until = Clock::now() + std::chrono::milliseconds(500);
        int warm = 0;
        for (int run = 0; static_cast<int>(samples.size()) < a.runs; ++run) {
            const bool measured = warm >= a.warmup && Clock::now() >= warm_until;
            if (!measured) ++warm;
            for (int i = 0; i < B; ++i)
                tokens[i] = engine->prefill(i, random_prompt(a.prompt, c.vocab_size, 1000u * run + i),
                                            sampling::uniform(static_cast<std::uint64_t>(i), 0));
            const Clock::time_point t0 = Clock::now();
            for (int s = 0; s < a.steps; ++s) {
                for (int i = 0; i < B; ++i) u[i] = sampling::uniform(static_cast<std::uint64_t>(i), s + 1);
                engine->decode(slots, tokens, u, next);
                tokens = next;
            }
            if (measured) samples.push_back(ms_since(t0) / a.steps);  // ms por paso
        }
        bench::Record r;
        r.benchmark = "server_batch";
        r.impl = std::string(engine->name()) + (a.device == "cpu" && a.threads > 1 ? "-mt" : "");
        r.config = "batch=" + std::to_string(B) + ";prompt=" + std::to_string(a.prompt) + ";steps=" +
                   std::to_string(a.steps) + ";threads=" + std::to_string(a.threads) + ";kv_bytes=" +
                   std::to_string(engine->kv_bytes_per_slot() * static_cast<std::size_t>(B)) + ";model=" + c.to_string();
        r.size = B;
        r.stats = bench::summarize(samples);
        csv.write(r);
        std::printf("%6d %14.3f %14.0f %16.1f\n", B, r.stats.median, B * 1000.0 / r.stats.median,
                    engine->kv_bytes_per_slot() * static_cast<double>(B) / 1048576.0);
    }
}

// ---- 2. Concurrencia --------------------------------------------------------------------------------

void bench_clients(const Args& a, const engine::ModelWeights& w, ThreadPool* pool, const std::string& path) {
    const ModelConfig& c = w.config();
    const int max_batch = std::min(16, c.max_seq_len);
    std::ofstream out(path);
    out << "impl,clients,requests,tokens,max_batch,total_p50_ms,total_p95_ms,first_p50_ms,first_p95_ms,tokens_per_s,"
           "mean_batch\n";
    std::printf("\n== concurrencia (%s, lote máx. %d, %d peticiones por cliente, %d tokens) ==\n", a.device.c_str(),
                max_batch, a.requests, a.tokens);
    std::printf("%8s %12s %12s %14s %14s %11s %11s\n", "clientes", "total p50", "total p95", "1.er token p50",
                "1.er token p95", "tokens/s", "lote medio");
    auto engine = make_engine(a, w, max_batch, pool);
    for (int C : a.clients) {
        std::vector<double> total, first;
        std::mutex m;
        double elapsed = 0, mean_batch = 0;
        long tokens = 0;
        {
            Server server(*engine, nullptr, max_batch);
            // Calentamiento: una petición por cliente, fuera de la medición.
            std::vector<std::future<Completion>> warm;
            for (int i = 0; i < C; ++i)
                warm.push_back(server.submit_tokens(random_prompt(a.prompt, c.vocab_size, 7u + i), a.tokens, i));
            for (auto& f : warm) f.get();
            const long steps0 = server.metrics().decode_steps.load(), rows0 = server.metrics().batch_rows.load();
            const Clock::time_point t0 = Clock::now();
            std::vector<std::thread> clients;
            for (int i = 0; i < C; ++i) {
                clients.emplace_back([&, i] {
                    for (int r = 0; r < a.requests; ++r) {
                        const unsigned seed = 100000u * C + 1000u * i + r;
                        const Completion done =
                            server.submit_tokens(random_prompt(a.prompt, c.vocab_size, seed), a.tokens, seed).get();
                        std::lock_guard<std::mutex> lock(m);
                        total.push_back(done.total_ms);
                        first.push_back(done.first_token_ms);
                        tokens += static_cast<long>(done.tokens.size());
                    }
                });
            }
            for (auto& t : clients) t.join();
            elapsed = ms_since(t0) / 1000.0;
            const long steps = server.metrics().decode_steps.load() - steps0;
            mean_batch = steps ? static_cast<double>(server.metrics().batch_rows.load() - rows0) / steps : 0.0;
        }
        std::sort(total.begin(), total.end());
        std::sort(first.begin(), first.end());
        const double t50 = bench::percentile(total, 0.5), t95 = bench::percentile(total, 0.95);
        const double f50 = bench::percentile(first, 0.5), f95 = bench::percentile(first, 0.95);
        out << engine->name() << ',' << C << ',' << a.requests << ',' << a.tokens << ',' << max_batch << ',' << t50
            << ',' << t95 << ',' << f50 << ',' << f95 << ',' << tokens / elapsed << ',' << mean_batch << '\n';
        std::printf("%8d %10.1f ms %10.1f ms %11.1f ms %11.1f ms %11.0f %11.2f\n", C, t50, t95, f50, f95,
                    tokens / elapsed, mean_batch);
    }
}

// ---- 3. Métricas: atomic frente a mutex ---------------------------------------------------------------

void bench_metrics(const Args& a, bench::CsvWriter& csv) {
    constexpr long kUpdates = 1'000'000;  // por hilo
    std::printf("\n== costo de actualizar una métrica (%ld actualizaciones por hilo) ==\n", kUpdates);
    std::printf("%6s %16s %16s\n", "hilos", "atomic ns/act.", "mutex ns/act.");
    for (int T : {1, 4, 16}) {
        double ns[2] = {0, 0};
        for (int kind = 0; kind < 2; ++kind) {
            std::vector<double> samples;
            for (int run = 0; run < a.warmup + a.runs; ++run) {
                std::atomic<long> atomic_counter{0};
                long plain_counter = 0;
                std::mutex mutex;
                std::vector<std::thread> threads;
                const Clock::time_point t0 = Clock::now();
                for (int t = 0; t < T; ++t) {
                    threads.emplace_back([&] {
                        for (long i = 0; i < kUpdates; ++i) {
                            if (kind == 0) {
                                atomic_counter.fetch_add(1);
                            } else {
                                std::lock_guard<std::mutex> lock(mutex);
                                ++plain_counter;
                            }
                        }
                    });
                }
                for (auto& th : threads) th.join();
                const double total_ns = ms_since(t0) * 1e6;
                const long expected = kUpdates * T;
                if ((kind == 0 ? atomic_counter.load() : plain_counter) != expected)
                    throw std::logic_error("contador incorrecto: se perdieron actualizaciones");
                // En ms por actualización, como el resto del CSV (la columna es median_ms).
                if (run >= a.warmup) samples.push_back(total_ns / static_cast<double>(expected) / 1e6);
            }
            bench::Record r;
            r.benchmark = "metrics_update";
            r.impl = kind == 0 ? "atomic" : "mutex";
            r.config = "threads=" + std::to_string(T) + ";updates_per_thread=" + std::to_string(kUpdates);
            r.size = T;
            r.stats = bench::summarize(samples);
            csv.write(r);
            ns[kind] = r.stats.median * 1e6;  // ms -> ns
        }
        std::printf("%6d %16.2f %16.2f\n", T, ns[0], ns[1]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        if (a.device == "gpu") {
            if (!sampling::gpu::available()) throw std::runtime_error("no hay GPU disponible");
            if (TINYLLM_CUDA_EMULATED) std::fprintf(stderr, "aviso: GPU emulada; los tiempos no son mediciones\n");
        }
        const engine::ModelWeights w = engine::ModelWeights::load(a.weights);
        ThreadPool pool(static_cast<std::size_t>(a.threads));
        ThreadPool* p = a.device == "cpu" && a.threads > 1 ? &pool : nullptr;
        bench::CsvWriter csv(a.out + "/server-" + a.device + ".csv");
        bench::write_environment(a.out + "/server-" + a.device + ".env.json");
        std::printf("modelo %s · dispositivo %s · hilos CPU %d\n\n", w.config().to_string().c_str(), a.device.c_str(),
                    a.threads);
        if (a.runs_section("batch")) bench_batches(a, w, p, csv);
        if (a.runs_section("clients")) bench_clients(a, w, p, a.out + "/server-" + a.device + "-latency.csv");
        if (a.runs_section("metrics")) bench_metrics(a, csv);
        std::printf("\nresultados: %s\n", csv.path().c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
