#include "tinyllm/tokenizer/tokenizer.h"

#include <algorithm>
#include <fstream>
#include <functional>
#include <iterator>
#include <queue>
#include <sstream>
#include <stdexcept>

namespace tinyllm::tokenizer {

Tokenizer::Tokenizer() : Tokenizer(std::vector<Pair>{}) {}

Tokenizer::Tokenizer(std::vector<Pair> merges) : merges_(std::move(merges)) {
    vocab_.reserve(kNumByteTokens + merges_.size());
    for (int b = 0; b < kNumByteTokens; ++b) vocab_.emplace_back(1, static_cast<char>(b));
    for (std::size_t k = 0; k < merges_.size(); ++k) {
        const auto [a, b] = merges_[k];
        if (a >= vocab_.size() || b >= vocab_.size()) {
            throw std::invalid_argument("Tokenizer: la fusión " + std::to_string(k) + " usa un id inexistente (" +
                                        std::to_string(a) + ", " + std::to_string(b) + ")");
        }
        vocab_.push_back(vocab_[a] + vocab_[b]);
    }
    const std::size_t V = vocab_.size();
    rank_.assign(V * V, -1);
    for (std::size_t k = 0; k < merges_.size(); ++k) {
        int& r = rank_[merges_[k].first * V + merges_[k].second];
        if (r != -1) throw std::invalid_argument("Tokenizer: la fusión " + std::to_string(k) + " está repetida");
        r = static_cast<int>(k);
    }
    inner_pair_.assign(256 * 256, 0);
    for (const std::string& t : vocab_)
        for (std::size_t i = 0; i + 1 < t.size(); ++i)
            inner_pair_[static_cast<unsigned char>(t[i]) * 256 + static_cast<unsigned char>(t[i + 1])] = 1;
}

Tokenizer Tokenizer::from_training(const BpeTrainResult& result) {
    std::vector<Pair> merges;
    merges.reserve(result.merges.size());
    for (const auto& m : result.merges) merges.emplace_back(m.left, m.right);
    return Tokenizer(std::move(merges));
}

std::vector<TokenId> Tokenizer::encode(std::string_view text) const {
    const std::size_t n = text.size();
    std::vector<TokenId> tok(n);
    for (std::size_t i = 0; i < n; ++i) tok[i] = static_cast<unsigned char>(text[i]);
    if (n < 2 || merges_.empty()) return tok;

    // Lista doblemente enlazada sobre las posiciones originales.
    constexpr std::size_t kNone = static_cast<std::size_t>(-1);
    std::vector<std::size_t> next(n), prev(n);
    std::vector<char> alive(n, 1);
    for (std::size_t i = 0; i < n; ++i) {
        next[i] = i + 1 < n ? i + 1 : kNone;
        prev[i] = i > 0 ? i - 1 : kNone;
    }

    // Candidatos (rango, posición): sale primero el menor rango y, a igual rango, la posición
    // más a la izquierda. Así se reproduce "fusión por fusión, de izquierda a derecha".
    using Cand = std::pair<int, std::size_t>;
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> heap;
    auto push = [&](std::size_t i) {
        if (i == kNone || next[i] == kNone) return;
        const int r = rank_of(tok[i], tok[next[i]]);
        if (r >= 0) heap.emplace(r, i);
    };
    for (std::size_t i = 0; i + 1 < n; ++i) push(i);

    while (!heap.empty()) {
        const auto [r, i] = heap.top();
        heap.pop();
        // Candidato obsoleto: la posición ya fue absorbida o su vecino cambió.
        if (!alive[i] || next[i] == kNone || rank_of(tok[i], tok[next[i]]) != r) continue;

        const std::size_t j = next[i];
        tok[i] = static_cast<TokenId>(kNumByteTokens + r);
        alive[j] = 0;
        next[i] = next[j];
        if (next[j] != kNone) prev[next[j]] = i;

        push(prev[i]);  // (anterior, nuevo)
        push(i);        // (nuevo, siguiente)
    }

    std::vector<TokenId> out;
    for (std::size_t i = 0; i != kNone; i = next[i]) out.push_back(tok[i]);
    return out;
}

std::vector<TokenId> Tokenizer::encode_mt(std::string_view text, ThreadPool& pool) const {
    const std::size_t n = text.size(), T = pool.num_threads();
    if (T <= 1 || n < 2 * T) return encode(text);

    // Bordes: desde el corte n·k/T, la primera posición i cuyo par (text[i-1], text[i]) no
    // aparece dentro de ningún token. Ahí ninguna fusión puede unir los dos lados.
    std::vector<std::size_t> cuts = {0};
    for (std::size_t k = 1; k < T; ++k) {
        std::size_t i = std::max(n * k / T, cuts.back() + 1);
        while (i < n && inner_pair_[static_cast<unsigned char>(text[i - 1]) * 256 + static_cast<unsigned char>(text[i])])
            ++i;
        if (i >= n) break;
        cuts.push_back(i);
    }
    cuts.push_back(n);

    const std::size_t chunks = cuts.size() - 1;
    std::vector<std::vector<TokenId>> parts(chunks);
    pool.parallel_for(0, chunks, [&](std::size_t b, std::size_t e) {
        for (std::size_t k = b; k < e; ++k) parts[k] = encode(text.substr(cuts[k], cuts[k + 1] - cuts[k]));
    });
    std::size_t total = 0;
    for (const auto& p : parts) total += p.size();
    std::vector<TokenId> out;
    out.reserve(total);
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

std::string Tokenizer::decode(const std::vector<TokenId>& tokens) const {
    return decode_tokens(vocab_, tokens);
}

// ------------------------------------------------------------------ serialización
namespace {
constexpr const char* kMagic = "tinyllm-bpe";
constexpr int kVersion = 1;
}  // namespace

std::string Tokenizer::serialize() const {
    std::ostringstream out;
    out << kMagic << ' ' << kVersion << '\n' << "merges " << merges_.size() << '\n';
    for (const auto& [a, b] : merges_) out << a << ' ' << b << '\n';
    return out.str();
}

Tokenizer Tokenizer::deserialize(std::string_view data) {
    std::istringstream in{std::string(data)};
    auto fail = [](const std::string& why) -> Tokenizer {
        throw std::runtime_error("Tokenizer: formato inválido: " + why);
    };
    std::string magic, key;
    int version = 0;
    long long count = -1;
    if (!(in >> magic >> version) || magic != kMagic) return fail("falta la cabecera 'tinyllm-bpe'");
    if (version != kVersion) return fail("versión " + std::to_string(version) + " no soportada");
    if (!(in >> key >> count) || key != "merges" || count < 0) return fail("falta 'merges <M>'");

    std::vector<Pair> merges;
    merges.reserve(static_cast<std::size_t>(count));
    for (long long k = 0; k < count; ++k) {
        long long a = -1, b = -1;
        if (!(in >> a >> b)) return fail("se esperaban " + std::to_string(count) + " fusiones y hay " + std::to_string(k));
        if (a < 0 || b < 0) return fail("id negativo en la fusión " + std::to_string(k));
        merges.emplace_back(static_cast<TokenId>(a), static_cast<TokenId>(b));
    }
    std::string extra;
    if (in >> extra) return fail("datos sobrantes después de las fusiones");
    try {
        return Tokenizer(std::move(merges));
    } catch (const std::invalid_argument& e) {
        return fail(e.what());
    }
}

void Tokenizer::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Tokenizer: no se pudo escribir " + path);
    f << serialize();
    if (!f) throw std::runtime_error("Tokenizer: error al escribir " + path);
}

Tokenizer Tokenizer::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Tokenizer: no se pudo abrir " + path);
    const std::string data{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    return deserialize(data);
}

// ------------------------------------------------------------------ streaming
namespace {
// Longitud esperada de la secuencia UTF-8 que empieza con `lead`; 0 si no es byte inicial.
int utf8_seq_len(unsigned char lead) {
    if (lead < 0x80) return 1;
    if (lead >= 0xC2 && lead <= 0xDF) return 2;
    if (lead >= 0xE0 && lead <= 0xEF) return 3;
    if (lead >= 0xF0 && lead <= 0xF4) return 4;
    return 0;
}
const std::string kReplacement = "\xEF\xBF\xBD";  // U+FFFD
}  // namespace

std::string Utf8StreamDecoder::push(TokenId token) {
    pending_ += tokenizer_->token_bytes(token);
    std::string out;
    std::size_t i = 0;
    while (i < pending_.size()) {
        const int len = utf8_seq_len(static_cast<unsigned char>(pending_[i]));
        if (len == 0) {  // byte que no puede iniciar un carácter
            out += kReplacement;
            ++i;
            continue;
        }
        if (i + len > pending_.size()) {
            // Quizá llega el resto en el próximo token, salvo que ya se vea un byte inválido.
            bool ok = true;
            for (std::size_t k = i + 1; k < pending_.size(); ++k) {
                ok = ok && (static_cast<unsigned char>(pending_[k]) & 0xC0) == 0x80;
            }
            if (ok) break;
            out += kReplacement;
            ++i;
            continue;
        }
        bool ok = true;
        for (int k = 1; k < len; ++k) ok = ok && (static_cast<unsigned char>(pending_[i + k]) & 0xC0) == 0x80;
        if (ok) {
            out.append(pending_, i, len);
            i += len;
        } else {
            out += kReplacement;
            ++i;
        }
    }
    pending_.erase(0, i);
    return out;
}

std::string Utf8StreamDecoder::flush() {
    std::string out;
    for (std::size_t k = 0; k < pending_.size(); ++k) out += kReplacement;
    pending_.clear();
    return out;
}

}  // namespace tinyllm::tokenizer
