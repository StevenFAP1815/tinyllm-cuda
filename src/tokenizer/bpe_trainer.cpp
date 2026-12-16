#include "tinyllm/tokenizer/bpe_trainer.h"

#include <cstdio>
#include <stdexcept>

namespace tinyllm::tokenizer {

void BpeTrainConfig::validate() const {
    if (vocab_size < kNumByteTokens) {
        throw std::invalid_argument("BpeTrainConfig: vocab_size debe ser >= 256, es " +
                                    std::to_string(vocab_size));
    }
    if (min_frequency == 0) {
        throw std::invalid_argument("BpeTrainConfig: min_frequency debe ser >= 1");
    }
}

double BpeTrainResult::compression_ratio() const {
    if (tokens.empty()) return 1.0;
    return static_cast<double>(input_bytes) / static_cast<double>(tokens.size());
}

BpeTrainResult train_bpe(std::string_view text, const BpeTrainConfig& config) {
    config.validate();
    const auto V = static_cast<std::size_t>(config.vocab_size);

    BpeTrainResult result;
    result.input_bytes = text.size();
    result.vocab.reserve(V);
    for (int b = 0; b < kNumByteTokens; ++b) result.vocab.emplace_back(1, static_cast<char>(b));

    std::vector<TokenId>& seq = result.tokens;
    seq.reserve(text.size());
    for (unsigned char c : text) seq.push_back(c);

    std::vector<std::uint32_t> counts(V * V, 0);

    while (result.vocab.size() < V && seq.size() >= 2) {
        std::uint32_t best_count = 0;
        std::size_t best_index = 0;
        for (std::size_t i = 0; i + 1 < seq.size(); ++i) {
            const std::size_t idx = seq[i] * V + seq[i + 1];
            const std::uint32_t c = ++counts[idx];
            if (c > best_count || (c == best_count && idx < best_index)) {
                best_count = c;
                best_index = idx;
            }
        }
        for (std::size_t i = 0; i + 1 < seq.size(); ++i) counts[seq[i] * V + seq[i + 1]] = 0;

        if (best_count < config.min_frequency) break;

        const auto left = static_cast<TokenId>(best_index / V);
        const auto right = static_cast<TokenId>(best_index % V);
        const auto id = static_cast<TokenId>(result.vocab.size());

        std::size_t w = 0;
        for (std::size_t r = 0; r < seq.size();) {
            if (r + 1 < seq.size() && seq[r] == left && seq[r + 1] == right) {
                seq[w++] = id;
                r += 2;
            } else {
                seq[w++] = seq[r++];
            }
        }
        seq.resize(w);

        result.merges.push_back({left, right, id, best_count});
        result.vocab.push_back(result.vocab[left] + result.vocab[right]);
    }
    return result;
}

std::string decode_tokens(const std::vector<std::string>& vocab, const std::vector<TokenId>& tokens) {
    std::string out;
    for (TokenId t : tokens) {
        if (t >= vocab.size()) {
            throw std::out_of_range("decode_tokens: id " + std::to_string(t) + " fuera del vocabulario");
        }
        out += vocab[t];
    }
    return out;
}

namespace {
int utf8_length(unsigned char lead) {
    if (lead >= 0xC2 && lead <= 0xDF) return 2;
    if (lead >= 0xE0 && lead <= 0xEF) return 3;
    if (lead >= 0xF0 && lead <= 0xF4) return 4;
    return 0;
}
}

std::string printable_token(std::string_view bytes) {
    std::string out;
    for (std::size_t i = 0; i < bytes.size();) {
        const auto c = static_cast<unsigned char>(bytes[i]);
        if (c == ' ') {
            out += "\xC2\xB7";
            ++i;
        } else if (c == '\n') {
            out += "\\n";
            ++i;
        } else if (c >= 0x21 && c < 0x7F) {
            out += static_cast<char>(c);
            ++i;
        } else {
            const int len = utf8_length(c);
            bool valid = len > 0 && i + len <= bytes.size();
            for (int k = 1; valid && k < len; ++k) {
                valid = (static_cast<unsigned char>(bytes[i + k]) & 0xC0) == 0x80;
            }
            if (valid) {
                out.append(bytes.substr(i, len));
                i += len;
            } else {
                char buf[5];
                std::snprintf(buf, sizeof buf, "\\x%02X", c);
                out += buf;
                ++i;
            }
        }
    }
    return out;
}

}
