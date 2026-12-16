// Demo del servidor (etapa 6): varios clientes envían prompts a la vez, un hilo planificador es
// dueño del motor y los atiende con batching continuo, y otro hilo imprime las métricas en vivo.
//
//   tinyllm_server --weights W.bin --tokenizer T.bpe [--device gpu|cpu] [--clients 4] [--requests 3]
//                  [--max-batch 4] [--tokens 40] [--temperature 0.8] [--top-k 40] [--top-p 0.9]
//                  [--metrics-ms 200] [--threads N]
//
// Al final: una fila por petición (tokens, cola, primer token, total), el lote promedio, los tokens
// por segundo y la comprobación de que cada petición recibió exactamente una respuesta.

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "tinyllm/engine/weights.h"
#include "tinyllm/server/batch_engine.h"
#include "tinyllm/server/server.h"
#include "tinyllm/tokenizer/tokenizer.h"

using namespace tinyllm;
using namespace tinyllm::server;
using Clock = std::chrono::steady_clock;

namespace {

struct Args {
    std::string weights, tokenizer, device = "gpu";
    int clients = 4, requests = 3, max_batch = 4, tokens = 40, metrics_ms = 200, threads = 1;
    sampling::SamplingParams sampling;
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr,
                 "error: %s\nuso: tinyllm_server --weights W.bin --tokenizer T.bpe [--device gpu|cpu] [--clients 4]\n"
                 "       [--requests 3] [--max-batch 4] [--tokens 40] [--temperature 0.8] [--top-k 40] [--top-p 0.9]\n"
                 "       [--metrics-ms 200] [--threads N]\n",
                 why.c_str());
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    a.sampling.temperature = 0.8f;
    a.sampling.top_k = 40;
    a.sampling.top_p = 0.9f;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (i + 1 >= argc) usage("falta el valor de " + k);
        const std::string v = argv[++i];
        try {
            if (k == "--weights") a.weights = v;
            else if (k == "--tokenizer") a.tokenizer = v;
            else if (k == "--device") a.device = v;
            else if (k == "--clients") a.clients = std::stoi(v);
            else if (k == "--requests") a.requests = std::stoi(v);
            else if (k == "--max-batch") a.max_batch = std::stoi(v);
            else if (k == "--tokens") a.tokens = std::stoi(v);
            else if (k == "--metrics-ms") a.metrics_ms = std::stoi(v);
            else if (k == "--threads") a.threads = std::stoi(v);
            else if (k == "--temperature") a.sampling.temperature = std::stof(v);
            else if (k == "--top-k") a.sampling.top_k = std::stoi(v);
            else if (k == "--top-p") a.sampling.top_p = std::stof(v);
            else usage("opción desconocida: " + k);
        } catch (const std::logic_error&) {
            usage(k + ": valor inválido");
        }
    }
    if (a.weights.empty() || a.tokenizer.empty()) usage("--weights y --tokenizer son obligatorios");
    if (a.device != "gpu" && a.device != "cpu") usage("--device debe ser gpu o cpu");
    if (a.clients < 1 || a.requests < 1 || a.max_batch < 1 || a.tokens < 1 || a.metrics_ms < 1 || a.threads < 1)
        usage("los números deben ser >= 1");
    return a;
}

// Imprime las métricas cada `period` con una espera con tiempo sobre una variable de condición: al
// cerrar se despierta enseguida (no duerme ni gira).
class MetricsPrinter {
public:
    MetricsPrinter(const Server& server, int period_ms)
        : server_(server), period_(period_ms), thread_([this] { loop(); }) {}
    ~MetricsPrinter() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }

private:
    void loop() {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!wake_.wait_for(lock, std::chrono::milliseconds(period_), [&] { return stop_; })) {
            const Metrics& m = server_.metrics();
            const long steps = m.decode_steps.load();
            std::printf("[métricas] en cola %zu · en curso %d · hechas %ld · tokens %ld · lote medio %.2f\n",
                        server_.queued(), m.in_flight.load(), m.requests_done.load(), m.tokens_generated.load(),
                        steps ? static_cast<double>(m.batch_rows.load()) / steps : 0.0);
            std::fflush(stdout);
        }
    }

    const Server& server_;
    int period_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stop_ = false;
    std::thread thread_;
};

const char* const kPrompts[] = {"En un lugar de la Mancha", "—Dígame, señor caballero", "Sancho Panza", "Dulcinea del Toboso",
                                "Los molinos de viento", "Rocinante", "Respondió don Quijote", "El cura y el barbero"};

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        const engine::ModelWeights weights = engine::ModelWeights::load(a.weights);
        const auto tok = tokenizer::Tokenizer::load(a.tokenizer);
        ThreadPool pool(static_cast<std::size_t>(a.threads));
        std::unique_ptr<BatchEngine> engine;
        if (a.device == "gpu") engine = std::make_unique<GpuBatchEngine>(weights, a.max_batch, a.sampling);
        else engine = std::make_unique<CpuBatchEngine>(weights, a.max_batch, a.sampling, a.threads > 1 ? &pool : nullptr);
        std::printf("motor %s · %s · lote máx. %d · %d clientes × %d peticiones · %d tokens · caché KV %.1f MB por lugar\n\n",
                    engine->name(), weights.config().to_string().c_str(), a.max_batch, a.clients, a.requests, a.tokens,
                    engine->kv_bytes_per_slot() / 1048576.0);

        std::vector<Completion> results;
        std::mutex print_mutex;
        const Clock::time_point start = Clock::now();
        long decode_steps = 0, batch_rows = 0;
        {
            Server server(*engine, &tok, a.max_batch);
            MetricsPrinter printer(server, a.metrics_ms);
            std::vector<std::thread> clients;
            for (int c = 0; c < a.clients; ++c) {
                clients.emplace_back([&, c] {
                    std::vector<std::future<Completion>> pending;
                    for (int r = 0; r < a.requests; ++r) {
                        const int k = (c * a.requests + r) % static_cast<int>(std::size(kPrompts));
                        pending.push_back(server.submit(kPrompts[k], a.tokens, static_cast<std::uint64_t>(c * 1000 + r)));
                    }
                    for (auto& f : pending) {
                        Completion done = f.get();
                        std::lock_guard<std::mutex> lock(print_mutex);
                        std::printf("cliente %d · petición %2d · %s\n", c, done.id, done.text.c_str());
                        results.push_back(std::move(done));
                    }
                });
            }
            for (auto& t : clients) t.join();
            decode_steps = server.metrics().decode_steps.load();
            batch_rows = server.metrics().batch_rows.load();
        }
        const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();

        std::sort(results.begin(), results.end(), [](const Completion& x, const Completion& y) { return x.id < y.id; });
        long tokens = 0;
        std::printf("\n  id  tokens   cola ms   primer token ms   total ms\n");
        for (const Completion& c : results) {
            tokens += static_cast<long>(c.tokens.size());
            std::printf("%4d  %6zu  %8.1f  %16.1f  %9.1f\n", c.id, c.tokens.size(), c.queue_ms, c.first_token_ms, c.total_ms);
        }
        bool once = static_cast<int>(results.size()) == a.clients * a.requests;
        for (std::size_t i = 0; i < results.size(); ++i) once = once && results[i].id == static_cast<int>(i);
        std::printf("\n%ld tokens en %.2f s: %.0f tokens/s · lote medio %.2f de %d · %ld pasos de decode\n", tokens, elapsed,
                    tokens / elapsed, decode_steps ? static_cast<double>(batch_rows) / decode_steps : 0.0, a.max_batch,
                    decode_steps);
        std::printf("cada petición respondida exactamente una vez: %s\n", once ? "SÍ" : "NO");
        return once ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
