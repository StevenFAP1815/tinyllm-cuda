#pragma once

#include "tinyllm/tokenizer/bpe_trainer.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tinyllm::tokenizer {

class Tokenizer {
public:
    using Pair = std::pair<TokenId, TokenId>;

    Tokenizer();
    explicit Tokenizer(std::vector<Pair> merges);
    static Tokenizer from_training(const BpeTrainResult& result);

    std::vector<TokenId> encode(std::string_view text) const;
    std::vector<TokenId> encode_mt(std::string_view text, ThreadPool& pool) const;
    std::string decode(const std::vector<TokenId>& tokens) const;

    std::size_t vocab_size() const { return vocab_.size(); }
    const std::vector<Pair>& merges() const { return merges_; }
    const std::string& token_bytes(TokenId id) const { return vocab_.at(id); }

    void save(const std::string& path) const;
    static Tokenizer load(const std::string& path);
    std::string serialize() const;
    static Tokenizer deserialize(std::string_view data);

private:
    int rank_of(TokenId a, TokenId b) const { return rank_[static_cast<std::size_t>(a) * vocab_.size() + b]; }

    std::vector<Pair> merges_;
    std::vector<std::string> vocab_;
    std::vector<int> rank_;
    std::vector<char> inner_pair_;
};

struct EncodeGpuTimings {
    double upload_ms = 0;
    double merge_ms = 0;
    double download_ms = 0;
};

std::vector<TokenId> encode_gpu(const Tokenizer& tokenizer, std::string_view text, EncodeGpuTimings* timings = nullptr);

class Utf8StreamDecoder {
public:
    explicit Utf8StreamDecoder(const Tokenizer& tokenizer) : tokenizer_(&tokenizer) {}

    std::string push(TokenId token);
    std::string flush();

private:
    const Tokenizer* tokenizer_;
    std::string pending_;
};

}
