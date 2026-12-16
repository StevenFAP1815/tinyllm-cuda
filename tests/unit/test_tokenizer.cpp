#include "tinyllm/tokenizer/tokenizer.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace tinyllm::tokenizer;

namespace {

std::string random_text(std::mt19937& rng, std::size_t n, const std::string& alphabet) {
    std::uniform_int_distribution<std::size_t> pick(0, alphabet.size() - 1);
    std::string s(n, ' ');
    for (auto& c : s) c = alphabet[pick(rng)];
    return s;
}

// Oráculo directo: aplica cada fusión en orden de rango sobre toda la secuencia.
std::vector<TokenId> reference_encode(const Tokenizer& tok, const std::string& text) {
    std::vector<TokenId> seq;
    for (unsigned char c : text) seq.push_back(c);
    for (std::size_t k = 0; k < tok.merges().size(); ++k) {
        const auto [a, b] = tok.merges()[k];
        std::vector<TokenId> next;
        for (std::size_t i = 0; i < seq.size();) {
            if (i + 1 < seq.size() && seq[i] == a && seq[i + 1] == b) {
                next.push_back(static_cast<TokenId>(kNumByteTokens + k));
                i += 2;
            } else {
                next.push_back(seq[i++]);
            }
        }
        seq = std::move(next);
    }
    return seq;
}

const std::string kAlphabet = "el quijote, dijo sancho. ñáé—¿?\n";

}  // namespace

TEST(Tokenizer, ByteOnlyTokenizerIsIdentity) {
    const Tokenizer tok;
    EXPECT_EQ(tok.vocab_size(), 256u);
    EXPECT_EQ(tok.encode("ab"), (std::vector<TokenId>{'a', 'b'}));
    EXPECT_TRUE(tok.encode("").empty());
    EXPECT_EQ(tok.decode({0xC3, 0xB1}), "ñ");
}

// encode sobre el texto de entrenamiento reproduce exactamente la tokenización del entrenamiento.
TEST(Tokenizer, EncodeMatchesTrainingTokens) {
    std::mt19937 rng(11);
    for (int trial = 0; trial < 4; ++trial) {
        const auto text = random_text(rng, 6000, kAlphabet);
        const auto trained = train_bpe(text, {256 + 150, 2});
        const auto tok = Tokenizer::from_training(trained);
        EXPECT_EQ(tok.encode(text), trained.tokens);
    }
}

// Sobre texto nuevo, encode coincide con el oráculo de "una fusión a la vez".
TEST(Tokenizer, EncodeMatchesReferenceOnUnseenText) {
    std::mt19937 rng(12);
    const auto tok = Tokenizer::from_training(train_bpe(random_text(rng, 8000, kAlphabet), {256 + 200, 2}));
    for (std::size_t n : {0u, 1u, 2u, 3u, 50u, 3000u}) {
        const auto text = random_text(rng, n, kAlphabet + "xyz");  // incluye bytes no vistos
        EXPECT_EQ(tok.encode(text), reference_encode(tok, text)) << "n=" << n;
    }
}

// encode_mt da lo mismo que encode con cualquier número de hilos, también cuando un borde cae
// dentro de una racha o cerca del final.
TEST(Tokenizer, EncodeMtMatchesEncode) {
    std::mt19937 rng(13);
    const auto tok = Tokenizer::from_training(train_bpe(random_text(rng, 8000, kAlphabet), {256 + 200, 2}));
    for (std::size_t threads : {1u, 2u, 3u, 7u}) {
        tinyllm::ThreadPool pool(threads);
        for (std::size_t n : {0u, 1u, 5u, 13u, 4000u}) {
            const auto text = random_text(rng, n, kAlphabet + "xyz");
            EXPECT_EQ(tok.encode_mt(text, pool), tok.encode(text)) << "hilos=" << threads << " n=" << n;
        }
    }
}

// Sin ningún borde seguro (todo el texto es una racha que el vocabulario puede fusionar), encode_mt
// no parte el texto y sigue dando lo mismo.
TEST(Tokenizer, EncodeMtWithoutSafeBoundaries) {
    const std::string text(1000, 'a');
    const auto tok = Tokenizer::from_training(train_bpe(text, {256 + 6, 2}));
    tinyllm::ThreadPool pool(4);
    EXPECT_EQ(tok.encode_mt(text, pool), tok.encode(text));
}

// encode_gpu (emulado sin nvcc) da lo mismo que encode, con rachas y bytes no vistos.
TEST(Tokenizer, EncodeGpuMatchesEncode) {
    if (!bpe_gpu_available()) GTEST_SKIP() << "sin GPU";
    std::mt19937 rng(14);
    const auto tok = Tokenizer::from_training(train_bpe(random_text(rng, 3000, kAlphabet), {256 + 60, 2}));
    for (std::size_t n : {0u, 1u, 2u, 700u}) {
        const auto text = random_text(rng, n, kAlphabet + "xyz");
        EncodeGpuTimings t;
        EXPECT_EQ(encode_gpu(tok, text, &t), tok.encode(text)) << "n=" << n;
    }
    const std::string runs = "aaaaaaa baaab aa";
    const auto run_tok = Tokenizer::from_training(train_bpe(runs + runs, {256 + 4, 2}));
    EXPECT_EQ(encode_gpu(run_tok, runs), run_tok.encode(runs));
}

TEST(Tokenizer, OverlappingRunsMergeLeftToRight) {
    const Tokenizer tok({{'a', 'a'}});
    EXPECT_EQ(tok.encode("aaa"), (std::vector<TokenId>{256, 'a'}));
    EXPECT_EQ(tok.encode("aaaa"), (std::vector<TokenId>{256, 256}));
    EXPECT_EQ(tok.encode("aaaaa"), (std::vector<TokenId>{256, 256, 'a'}));
}

TEST(Tokenizer, LowerRankWinsOverLeftmost) {
    // (b, c) tiene rango 0 y (a, b) rango 1: en "abc" se fusiona primero "bc".
    const Tokenizer tok({{'b', 'c'}, {'a', 'b'}});
    EXPECT_EQ(tok.encode("abc"), (std::vector<TokenId>{'a', 256}));
}

TEST(Tokenizer, RoundTripArbitraryBytes) {
    std::mt19937 rng(13);
    const auto tok = Tokenizer::from_training(train_bpe(random_text(rng, 5000, kAlphabet), {256 + 100, 2}));
    std::string bytes(2000, '\0');
    std::uniform_int_distribution<int> any(0, 255);
    for (auto& c : bytes) c = static_cast<char>(any(rng));
    EXPECT_EQ(tok.decode(tok.encode(bytes)), bytes);
    const auto text = random_text(rng, 2000, kAlphabet);
    EXPECT_EQ(tok.decode(tok.encode(text)), text);
}

TEST(Tokenizer, RejectsInvalidMerges) {
    EXPECT_THROW(Tokenizer({{300, 'a'}}), std::invalid_argument);           // id futuro
    EXPECT_THROW(Tokenizer({{'a', 'b'}, {'a', 'b'}}), std::invalid_argument);  // repetida
    EXPECT_NO_THROW(Tokenizer({{'a', 'b'}, {256, 'c'}}));
}

TEST(Tokenizer, SerializeRoundTrip) {
    std::mt19937 rng(14);
    const auto tok = Tokenizer::from_training(train_bpe(random_text(rng, 5000, kAlphabet), {256 + 80, 2}));
    const auto text = tok.serialize();
    EXPECT_EQ(text.rfind("tinyllm-bpe 1\nmerges ", 0), 0u);
    const auto back = Tokenizer::deserialize(text);
    EXPECT_EQ(back.merges(), tok.merges());
    EXPECT_EQ(back.serialize(), text);
}

TEST(Tokenizer, SaveAndLoadFile) {
    const Tokenizer tok({{'a', 'b'}, {256, 'c'}});
    const std::string path = ::testing::TempDir() + "tok_test.bpe";
    tok.save(path);
    const auto back = Tokenizer::load(path);
    EXPECT_EQ(back.merges(), tok.merges());
    EXPECT_EQ(back.token_bytes(257), "abc");
    std::remove(path.c_str());
    EXPECT_THROW(Tokenizer::load(path), std::runtime_error);
}

TEST(Tokenizer, DeserializeRejectsBadFiles) {
    const std::vector<std::string> bad = {
        "",                                       // vacío
        "otro-formato 1\nmerges 0\n",             // cabecera
        "tinyllm-bpe 2\nmerges 0\n",              // versión
        "tinyllm-bpe 1\nfusiones 0\n",            // clave
        "tinyllm-bpe 1\nmerges 2\n97 98\n",       // faltan fusiones
        "tinyllm-bpe 1\nmerges 1\n97 98\n1 2\n",  // sobran datos
        "tinyllm-bpe 1\nmerges 1\n97 -1\n",       // id negativo
        "tinyllm-bpe 1\nmerges 1\n999 98\n",      // id inexistente
    };
    for (const auto& data : bad) {
        EXPECT_THROW(Tokenizer::deserialize(data), std::runtime_error) << data;
    }
}

TEST(Utf8StreamDecoder, HoldsSplitCharactersUntilComplete) {
    const Tokenizer tok;  // solo bytes: "ñ" llega como C3 y luego B1
    Utf8StreamDecoder dec(tok);
    EXPECT_EQ(dec.push('a'), "a");
    EXPECT_EQ(dec.push(0xC3), "");
    EXPECT_EQ(dec.push(0xB1), "ñ");
    EXPECT_EQ(dec.push(0xE2), "");
    EXPECT_EQ(dec.push(0x80), "");
    EXPECT_EQ(dec.push(0x94), "—");
    EXPECT_EQ(dec.flush(), "");
}

TEST(Utf8StreamDecoder, InvalidBytesBecomeReplacementCharacter) {
    const Tokenizer tok;
    Utf8StreamDecoder dec(tok);
    EXPECT_EQ(dec.push(0xFF), "\xEF\xBF\xBD");
    EXPECT_EQ(dec.push(0xC3), "");
    EXPECT_EQ(dec.push('x'), "\xEF\xBF\xBDx");  // el carácter partido nunca se completó
    EXPECT_EQ(dec.push(0xC3), "");
    EXPECT_EQ(dec.flush(), "\xEF\xBF\xBD");
}

TEST(Utf8StreamDecoder, StreamingEqualsDecodeForValidText) {
    // Texto UTF-8 válido: se eligen caracteres completos, no bytes sueltos.
    const std::vector<std::string> chars = {"e", "a", " ", "ñ", "á", "é", "—", "¿", "q", "u", ",", "\n"};
    std::mt19937 rng(15);
    std::uniform_int_distribution<std::size_t> pick(0, chars.size() - 1);
    auto utf8_text = [&](std::size_t n) {
        std::string s;
        for (std::size_t i = 0; i < n; ++i) s += chars[pick(rng)];
        return s;
    };
    const auto tok = Tokenizer::from_training(train_bpe(utf8_text(5000), {256 + 120, 2}));
    const auto text = utf8_text(3000);
    Utf8StreamDecoder dec(tok);
    std::string streamed;
    for (TokenId t : tok.encode(text)) streamed += dec.push(t);
    streamed += dec.flush();
    EXPECT_EQ(streamed, text);
}
