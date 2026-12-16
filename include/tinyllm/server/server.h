#pragma once
// Servidor concurrente con batching continuo (etapa 6, ADR-032). La estructura es la de
// server_example/tiny_server.cpp, con el motor real:
//
//   - submit() (cualquier hilo): crea la petición con su std::promise, la deja en la cola bajo el
//     mutex, avisa a la variable de condición y devuelve el std::future enseguida.
//   - El hilo planificador es el único que usa el motor (y la GPU). En cada vuelta:
//       1. si el lote está vacío, espera en la variable de condición (sin girar ni dormir);
//       2. toma de la cola, sin esperar, tantas peticiones como lugares libres haya, las tokeniza
//          y hace su prefill (que ya sortea el primer token);
//       3. un paso de decode para todo el lote;
//       4. completa las peticiones terminadas (promise.set_value) y libera sus lugares.
//     Las peticiones entran y salen del lote entre pasos: batching continuo.
//   - Una petición termina al generar max_new_tokens o al llenar su caché (el modelo no tiene un
//     token de fin de texto).
//   - Métricas con std::atomic: el hilo que las imprime las lee mientras cambian, sin carreras.
//
// Una petición inválida (prompt vacío o más largo que el contexto) no detiene al servidor: su
// future lanza la excepción en get(). submit() después de shutdown() lanza std::runtime_error.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "tinyllm/server/batch_engine.h"
#include "tinyllm/tokenizer/tokenizer.h"

namespace tinyllm::server {

struct Completion {
    int id = 0;
    std::vector<int> prompt_tokens;
    std::vector<int> tokens;  // generados
    std::string text;         // los generados decodificados (vacío sin tokenizer)
    double queue_ms = 0;        // de submit a la admisión en el lote
    double first_token_ms = 0;  // de submit al primer token (incluye la cola y el prefill)
    double total_ms = 0;        // de submit a la respuesta completa
};

struct Metrics {
    std::atomic<long> tokens_generated{0};
    std::atomic<long> requests_done{0};
    std::atomic<int> in_flight{0};
    std::atomic<long> decode_steps{0};
    std::atomic<long> batch_rows{0};  // suma del tamaño del lote en cada paso (promedio = / pasos)
};

class Server {
public:
    // tokenizer puede ser nullptr: entonces solo se aceptan prompts en ids (submit_tokens).
    // max_batch <= engine.slots(). Arranca el hilo planificador.
    Server(BatchEngine& engine, const tokenizer::Tokenizer* tokenizer, int max_batch);
    ~Server();  // shutdown()
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    std::future<Completion> submit(std::string prompt, int max_new_tokens, std::uint64_t seed);
    std::future<Completion> submit_tokens(std::vector<int> prompt, int max_new_tokens, std::uint64_t seed);

    // Cierra la cola, deja terminar todas las peticiones ya enviadas y espera al planificador.
    void shutdown();

    const Metrics& metrics() const { return metrics_; }
    std::size_t queued() const;
    int max_batch() const { return max_batch_; }

private:
    struct Request;
    struct Sequence;
    std::future<Completion> push(std::unique_ptr<Request> request);
    std::vector<std::unique_ptr<Request>> take(std::size_t max_count, bool wait_for_work);
    bool closed_and_empty() const;
    void scheduler_loop();
    void admit(std::unique_ptr<Request> request, std::vector<Sequence>& active, std::vector<int>& free_slots);
    void finish(std::vector<Sequence>& active, std::vector<int>& free_slots);

    BatchEngine& engine_;
    const tokenizer::Tokenizer* tokenizer_;
    const int max_batch_;
    mutable std::mutex mutex_;  // protege queue_ y closed_
    std::condition_variable ready_;
    std::deque<std::unique_ptr<Request>> queue_;
    bool closed_ = false;
    std::atomic<int> next_id_{0};
    Metrics metrics_;
    std::thread scheduler_;
};

}  // namespace tinyllm::server
