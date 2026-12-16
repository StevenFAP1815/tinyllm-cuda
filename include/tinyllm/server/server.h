#pragma once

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
    std::vector<int> tokens;
    std::string text;
    double queue_ms = 0;
    double first_token_ms = 0;
    double total_ms = 0;
};

struct Metrics {
    std::atomic<long> tokens_generated{0};
    std::atomic<long> requests_done{0};
    std::atomic<int> in_flight{0};
    std::atomic<long> decode_steps{0};
    std::atomic<long> batch_rows{0};
};

class Server {
public:
    Server(BatchEngine& engine, const tokenizer::Tokenizer* tokenizer, int max_batch);
    ~Server();
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    std::future<Completion> submit(std::string prompt, int max_new_tokens, std::uint64_t seed);
    std::future<Completion> submit_tokens(std::vector<int> prompt, int max_new_tokens, std::uint64_t seed);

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
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::unique_ptr<Request>> queue_;
    bool closed_ = false;
    std::atomic<int> next_id_{0};
    Metrics metrics_;
    std::thread scheduler_;
};

}
