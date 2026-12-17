#pragma once

#include "tinyllm/common/thread_pool.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tinyllm::tokenizer {

using TokenId = std::uint32_t;

inline constexpr int kNumByteTokens = 256;

struct BpeTrainConfig {
    int vocab_size = 1024;
    std::uint64_t min_frequency = 2;

    void validate() const;
};

struct BpeMerge {
    TokenId left = 0;
    TokenId right = 0;
    TokenId id = 0;
    std::uint64_t count = 0;
};

struct BpeTrainResult {
    std::vector<BpeMerge> merges;
    std::vector<std::string> vocab;
    std::vector<TokenId> tokens;
    std::size_t input_bytes = 0;

    std::size_t vocab_size() const { return vocab.size(); }
    double compression_ratio() const;
};

BpeTrainResult train_bpe(std::string_view text, const BpeTrainConfig& config = {});

BpeTrainResult train_bpe_mt(std::string_view text, const BpeTrainConfig& config, ThreadPool& pool);

struct BpeGpuTimings {
    double upload_ms = 0;
    double count_ms = 0;
    double argmax_ms = 0;
    double merge_ms = 0;
    double download_ms = 0;
    int iterations = 0;
};

inline constexpr int kMaxGpuVocabSize = 4096;
BpeTrainResult train_bpe_gpu(std::string_view text, const BpeTrainConfig& config,
                             BpeGpuTimings* timings = nullptr);

bool bpe_gpu_available();
bool bpe_gpu_emulated();

std::string decode_tokens(const std::vector<std::string>& vocab, const std::vector<TokenId>& tokens);

std::string printable_token(std::string_view bytes);

}
