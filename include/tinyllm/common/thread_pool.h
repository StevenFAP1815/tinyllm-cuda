#pragma once
// Pool de hilos fijo con parallel_for: la base del motor CPU-mt y del BPE multihilo.
//
// Diseño (patrones de la primera mitad del curso):
//   - Los trabajadores se crean una vez y esperan en una variable de condición: sin espera activa.
//   - parallel_for divide [begin, end) en bloques contiguos, uno por hilo (reparto estático:
//     los bucles del motor tienen trabajo uniforme por iteración). El hilo que llama también
//     trabaja y luego espera a que terminen los demás.
//   - Si una tarea lanza una excepción, se propaga al hilo que llamó a parallel_for.
//
// Una llamada a parallel_for a la vez por pool; no se debe llamar desde dentro de una tarea.

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace tinyllm {

class ThreadPool {
public:
    // num_threads cuenta también al hilo que llama: con 1 no se crea ningún trabajador.
    explicit ThreadPool(std::size_t num_threads = std::thread::hardware_concurrency());
    ~ThreadPool();

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t num_threads() const { return workers_.size() + 1; }

    // Ejecuta fn(chunk_begin, chunk_end) sobre bloques disjuntos que cubren [begin, end).
    // min_chunk evita repartir rangos tan pequeños que no compensen la sincronización.
    void parallel_for(std::size_t begin, std::size_t end,
                      const std::function<void(std::size_t, std::size_t)>& fn,
                      std::size_t min_chunk = 1);

private:
    void worker_loop();

    std::vector<std::thread> workers_;
    std::deque<std::function<void()>> tasks_;
    std::mutex mutex_;
    std::condition_variable task_cv_;
    bool stopping_ = false;
};

}  // namespace tinyllm
