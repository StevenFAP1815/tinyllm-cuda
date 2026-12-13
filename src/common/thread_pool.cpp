#include "tinyllm/common/thread_pool.h"

#include <algorithm>

namespace tinyllm {

ThreadPool::ThreadPool(std::size_t num_threads) {
    const std::size_t total = std::max<std::size_t>(1, num_threads);
    workers_.reserve(total - 1);
    for (std::size_t i = 0; i + 1 < total; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    task_cv_.notify_all();
    for (auto& w : workers_) w.join();
}

void ThreadPool::worker_loop() {
    for (;;) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            task_cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
            if (stopping_ && tasks_.empty()) return;
            task = std::move(tasks_.front());
            tasks_.pop_front();
        }
        task();
    }
}

void ThreadPool::parallel_for(std::size_t begin, std::size_t end,
                              const std::function<void(std::size_t, std::size_t)>& fn,
                              std::size_t min_chunk) {
    if (begin >= end) return;
    const std::size_t n = end - begin;
    const std::size_t max_chunks = (n + std::max<std::size_t>(1, min_chunk) - 1) /
                                   std::max<std::size_t>(1, min_chunk);
    const std::size_t chunks = std::min(num_threads(), max_chunks);

    if (chunks == 1) {
        fn(begin, end);
        return;
    }

    // Estado compartido de esta llamada: cuántos bloques faltan y la primera excepción.
    std::mutex done_mutex;
    std::condition_variable done_cv;
    std::size_t remaining = chunks - 1;  // el bloque 0 lo hace el hilo que llama
    std::exception_ptr error;

    auto chunk_range = [&](std::size_t c) {
        // Reparto equilibrado: los primeros n % chunks bloques llevan un elemento más.
        const std::size_t base = n / chunks, extra = n % chunks;
        const std::size_t lo = begin + c * base + std::min(c, extra);
        return std::make_pair(lo, lo + base + (c < extra ? 1 : 0));
    };

    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (std::size_t c = 1; c < chunks; ++c) {
            tasks_.emplace_back([&, c] {
                const auto [lo, hi] = chunk_range(c);
                std::exception_ptr local;
                try {
                    fn(lo, hi);
                } catch (...) {
                    local = std::current_exception();
                }
                std::lock_guard<std::mutex> done_lock(done_mutex);
                if (local && !error) error = local;
                if (--remaining == 0) done_cv.notify_one();
            });
        }
    }
    task_cv_.notify_all();

    std::exception_ptr caller_error;
    try {
        const auto [lo, hi] = chunk_range(0);
        fn(lo, hi);
    } catch (...) {
        caller_error = std::current_exception();
    }

    // Siempre se espera a todos los bloques: las tareas referencian variables de este marco.
    std::unique_lock<std::mutex> lock(done_mutex);
    done_cv.wait(lock, [&] { return remaining == 0; });
    if (caller_error) std::rethrow_exception(caller_error);
    if (error) std::rethrow_exception(error);
}

}  // namespace tinyllm
