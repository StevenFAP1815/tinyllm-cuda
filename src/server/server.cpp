// Servidor concurrente con batching continuo (etapa 6, ADR-032). Ver server.h.

#include "tinyllm/server/server.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

#include "tinyllm/common/nvtx.h"
#include "tinyllm/sampling/sampling.h"

namespace tinyllm::server {

using Clock = std::chrono::steady_clock;

namespace {
double ms_between(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}
}  // namespace

struct Server::Request {
    int id = 0;
    std::string text;          // prompt en texto (si hay tokenizer)...
    std::vector<int> tokens;   // ...o ya en ids
    bool has_text = false;
    int max_new_tokens = 0;
    std::uint64_t seed = 0;
    Clock::time_point submitted;
    std::promise<Completion> done;
};

// Una petición dentro del lote: su lugar en el motor y lo generado hasta ahora.
struct Server::Sequence {
    std::unique_ptr<Request> request;
    int slot = 0;
    std::vector<int> prompt;
    std::vector<int> generated;
    Clock::time_point admitted, first_token;
};

Server::Server(BatchEngine& engine, const tokenizer::Tokenizer* tokenizer, int max_batch)
    : engine_(engine), tokenizer_(tokenizer), max_batch_(max_batch) {
    if (max_batch < 1 || max_batch > engine.slots()) {
        throw std::invalid_argument("Server: max_batch debe estar en 1.." + std::to_string(engine.slots()));
    }
    scheduler_ = std::thread([this] { scheduler_loop(); });  // al final: todo lo demás ya existe
}

Server::~Server() { shutdown(); }

std::future<Completion> Server::submit(std::string prompt, int max_new_tokens, std::uint64_t seed) {
    if (!tokenizer_) throw std::invalid_argument("submit: el servidor no tiene tokenizer (usar submit_tokens)");
    auto r = std::make_unique<Request>();
    r->text = std::move(prompt);
    r->has_text = true;
    r->max_new_tokens = max_new_tokens;
    r->seed = seed;
    return push(std::move(r));
}

std::future<Completion> Server::submit_tokens(std::vector<int> prompt, int max_new_tokens, std::uint64_t seed) {
    auto r = std::make_unique<Request>();
    r->tokens = std::move(prompt);
    r->max_new_tokens = max_new_tokens;
    r->seed = seed;
    return push(std::move(r));
}

std::future<Completion> Server::push(std::unique_ptr<Request> request) {
    if (request->max_new_tokens < 1) throw std::invalid_argument("submit: max_new_tokens debe ser >= 1");
    request->id = next_id_.fetch_add(1);
    request->submitted = Clock::now();
    std::future<Completion> result = request->done.get_future();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) throw std::runtime_error("submit: el servidor está cerrado");
        queue_.push_back(std::move(request));
    }
    ready_.notify_one();  // fuera del lock: el planificador no despierta para chocar con él
    return result;
}

std::vector<std::unique_ptr<Server::Request>> Server::take(std::size_t max_count, bool wait_for_work) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (wait_for_work) ready_.wait(lock, [&] { return !queue_.empty() || closed_; });
    std::vector<std::unique_ptr<Request>> taken;
    while (!queue_.empty() && taken.size() < max_count) {
        taken.push_back(std::move(queue_.front()));
        queue_.pop_front();
    }
    return taken;
}

bool Server::closed_and_empty() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_ && queue_.empty();
}

std::size_t Server::queued() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
}

void Server::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
    }
    ready_.notify_all();
    if (scheduler_.joinable()) scheduler_.join();
}

void Server::admit(std::unique_ptr<Request> request, std::vector<Sequence>& active, std::vector<int>& free_slots) {
    Sequence s;
    s.admitted = Clock::now();
    try {
        if (request->has_text) {
            TINYLLM_NVTX_RANGE("tokenize");
            const auto ids = tokenizer_->encode(request->text);
            s.prompt.assign(ids.begin(), ids.end());
        } else {
            s.prompt = request->tokens;
        }
        const ModelConfig& c = engine_.config();
        if (s.prompt.empty()) throw std::invalid_argument("el prompt está vacío");
        if (static_cast<int>(s.prompt.size()) > c.max_seq_len) {
            throw std::invalid_argument("el prompt tiene " + std::to_string(s.prompt.size()) +
                                        " tokens y el contexto admite " + std::to_string(c.max_seq_len));
        }
        s.slot = free_slots.back();
        const int first = engine_.prefill(s.slot, s.prompt, sampling::uniform(request->seed, 0));
        free_slots.pop_back();  // solo si el prefill no lanzó
        s.generated.push_back(first);
        s.first_token = Clock::now();
    } catch (...) {
        // Una petición mala no detiene al servidor: el cliente recibe la excepción en future.get().
        // Las métricas, antes de cumplir la promesa (ver finish).
        metrics_.requests_done.fetch_add(1);
        request->done.set_exception(std::current_exception());
        return;
    }
    s.request = std::move(request);
    metrics_.tokens_generated.fetch_add(1);
    metrics_.in_flight.fetch_add(1);
    active.push_back(std::move(s));
}

// Completa las secuencias terminadas, libera sus lugares y las saca del lote.
void Server::finish(std::vector<Sequence>& active, std::vector<int>& free_slots) {
    const auto done = [&](const Sequence& s) {
        return static_cast<int>(s.generated.size()) >= s.request->max_new_tokens || engine_.full(s.slot);
    };
    const auto first_done = std::stable_partition(active.begin(), active.end(), [&](const Sequence& s) { return !done(s); });
    const Clock::time_point now = Clock::now();
    for (auto it = first_done; it != active.end(); ++it) {
        Completion c;
        c.id = it->request->id;
        c.prompt_tokens = it->prompt;
        c.tokens = it->generated;
        if (tokenizer_) {
            const std::vector<tokenizer::TokenId> ids(it->generated.begin(), it->generated.end());
            c.text = tokenizer_->decode(ids);
        }
        c.queue_ms = ms_between(it->request->submitted, it->admitted);
        c.first_token_ms = ms_between(it->request->submitted, it->first_token);
        c.total_ms = ms_between(it->request->submitted, now);
        free_slots.push_back(it->slot);
        // Primero las métricas y después la promesa. set_value despierta al cliente, y todo lo que
        // este hilo escribió antes de set_value es visible para quien vuelve de future.get(). En el
        // orden inverso, un cliente podía recibir su respuesta y leer requests_done sin contarla
        // todavía (EXP-022: falló 1 de 20 repeticiones bajo ThreadSanitizer, que agranda esa ventana).
        metrics_.in_flight.fetch_sub(1);
        metrics_.requests_done.fetch_add(1);
        it->request->done.set_value(std::move(c));
    }
    active.erase(first_done, active.end());
}

void Server::scheduler_loop() {
    std::vector<Sequence> active;
    std::vector<int> free_slots;
    for (int s = max_batch_ - 1; s >= 0; --s) free_slots.push_back(s);
    std::vector<int> slots, tokens, next;
    std::vector<float> u;
    for (;;) {
        // Esperar solo si no hay nada que hacer; si hay lote, tomar lo que haya sin esperar.
        for (auto& r : take(free_slots.size(), active.empty())) admit(std::move(r), active, free_slots);
        finish(active, free_slots);  // las de 1 token, o las que llenaron la caché en el prefill
        if (active.empty()) {
            if (closed_and_empty()) return;
            continue;
        }
        slots.clear();
        tokens.clear();
        u.clear();
        for (const Sequence& s : active) {
            slots.push_back(s.slot);
            tokens.push_back(s.generated.back());
            u.push_back(sampling::uniform(s.request->seed, s.generated.size()));
        }
        try {
            engine_.decode(slots, tokens, u, next);
        } catch (...) {
            // Un error del motor (por ejemplo, de CUDA) termina las peticiones del lote, no el proceso.
            for (Sequence& s : active) {
                free_slots.push_back(s.slot);
                metrics_.in_flight.fetch_sub(1);  // las métricas, antes de cumplir la promesa (ver finish)
                metrics_.requests_done.fetch_add(1);
                s.request->done.set_exception(std::current_exception());
            }
            active.clear();
            continue;
        }
        for (std::size_t i = 0; i < active.size(); ++i) active[i].generated.push_back(next[i]);
        metrics_.tokens_generated.fetch_add(static_cast<long>(active.size()));
        metrics_.decode_steps.fetch_add(1);
        metrics_.batch_rows.fetch_add(static_cast<long>(active.size()));
        finish(active, free_slots);
    }
}

}  // namespace tinyllm::server
