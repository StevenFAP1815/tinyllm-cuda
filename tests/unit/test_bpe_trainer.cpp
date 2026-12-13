#include "tinyllm/tokenizer/bpe_trainer.h"

#include <gtest/gtest.h>

#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace tinyllm::tokenizer;

namespace {

// Oráculo independiente: la definición del BPE escrita de la forma más directa posible
// (std::map para contar, vector nuevo en cada fusión). Lento, pero sin trucos.
std::vector<BpeMerge> reference_merges(const std::string& text, int vocab_size, std::uint64_t min_freq) {
    std::vector<TokenId> seq(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) seq[i] = static_cast<unsigned char>(text[i]);
    std::vector<BpeMerge> merges;
    for (TokenId id = kNumByteTokens; static_cast<int>(id) < vocab_size; ++id) {
        std::map<std::pair<TokenId, TokenId>, std::uint64_t> counts;
        for (std::size_t i = 0; i + 1 < seq.size(); ++i) ++counts[{seq[i], seq[i + 1]}];
        std::pair<TokenId, TokenId> best{};
        std::uint64_t best_count = 0;
        for (const auto& [pair, c] : counts) {  // el map recorre en orden: gana el primero
            if (c > best_count) {
                best_count = c;
                best = pair;
            }
        }
        if (best_count < min_freq || best_count == 0) break;
        std::vector<TokenId> next;
        for (std::size_t i = 0; i < seq.size();) {
            if (i + 1 < seq.size() && seq[i] == best.first && seq[i + 1] == best.second) {
                next.push_back(id);
                i += 2;
            } else {
                next.push_back(seq[i++]);
            }
        }
        seq = std::move(next);
        merges.push_back({best.first, best.second, id, best_count});
    }
    return merges;
}

void expect_same_merges(const std::vector<BpeMerge>& got, const std::vector<BpeMerge>& want) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t k = 0; k < got.size(); ++k) {
        EXPECT_EQ(got[k].left, want[k].left) << "fusión " << k;
        EXPECT_EQ(got[k].right, want[k].right) << "fusión " << k;
        EXPECT_EQ(got[k].id, want[k].id) << "fusión " << k;
        EXPECT_EQ(got[k].count, want[k].count) << "fusión " << k;
    }
}

std::string random_text(std::mt19937& rng, std::size_t n, const std::string& alphabet) {
    std::uniform_int_distribution<std::size_t> pick(0, alphabet.size() - 1);
    std::string s(n, ' ');
    for (auto& c : s) c = alphabet[pick(rng)];
    return s;
}

}  // namespace

TEST(BpeTrainer, ConfigValidation) {
    EXPECT_THROW(train_bpe("abc", {255, 2}), std::invalid_argument);
    EXPECT_THROW(train_bpe("abc", {300, 0}), std::invalid_argument);
    EXPECT_NO_THROW(train_bpe("abc", {256, 1}));
}

TEST(BpeTrainer, EmptyAndSingleByteInputLearnNothing) {
    for (const std::string text : {"", "x"}) {
        const auto r = train_bpe(text, {300, 1});
        EXPECT_TRUE(r.merges.empty());
        EXPECT_EQ(r.vocab_size(), 256u);
        EXPECT_EQ(decode_tokens(r.vocab, r.tokens), text);
    }
}

// Ejemplo clásico (Gage, 1994): "aaabdaaabac".
TEST(BpeTrainer, ClassicExample) {
    const auto r = train_bpe("aaabdaaabac", {1024, 2});
    ASSERT_EQ(r.merges.size(), 3u);
    // aa (4 apariciones) -> 256
    EXPECT_EQ(r.merges[0].left, TokenId('a'));
    EXPECT_EQ(r.merges[0].right, TokenId('a'));
    EXPECT_EQ(r.merges[0].count, 4u);
    // Empate entre (a, b) y (256, a) con 2: gana el de menor id izquierdo.
    EXPECT_EQ(r.merges[1].left, TokenId('a'));
    EXPECT_EQ(r.merges[1].right, TokenId('b'));
    EXPECT_EQ(r.merges[1].count, 2u);
    EXPECT_EQ(r.merges[2].left, 256u);
    EXPECT_EQ(r.merges[2].right, 257u);
    EXPECT_EQ(r.vocab[258], "aaab");
    EXPECT_EQ(r.tokens, (std::vector<TokenId>{258, 'd', 258, 'a', 'c'}));
}

TEST(BpeTrainer, OverlappingPairsCountAllButMergeLeftToRight) {
    const auto r3 = train_bpe("aaa", {257, 1});
    ASSERT_EQ(r3.merges.size(), 1u);
    EXPECT_EQ(r3.merges[0].count, 2u);  // posiciones 0 y 1
    EXPECT_EQ(r3.tokens, (std::vector<TokenId>{256, 'a'}));

    const auto r4 = train_bpe("aaaa", {257, 1});
    EXPECT_EQ(r4.tokens, (std::vector<TokenId>{256, 256}));
}

TEST(BpeTrainer, TieBreaksBySmallestLeftThenRight) {
    // (b,a), (a,c) y (a,b) aparecen una vez cada uno: gana (a, b).
    const auto r = train_bpe("bacab", {257, 1});
    ASSERT_EQ(r.merges.size(), 1u);
    EXPECT_EQ(r.merges[0].left, TokenId('a'));
    EXPECT_EQ(r.merges[0].right, TokenId('b'));
}

TEST(BpeTrainer, StopsAtMinFrequency) {
    const auto r = train_bpe("abcdefg", {1024, 2});
    EXPECT_TRUE(r.merges.empty());
    EXPECT_EQ(r.tokens.size(), 7u);
}

TEST(BpeTrainer, StopsAtVocabSize) {
    std::mt19937 rng(1);
    const auto text = random_text(rng, 5000, "abcdef ");
    const auto r = train_bpe(text, {256 + 10, 2});
    EXPECT_EQ(r.merges.size(), 10u);
    EXPECT_EQ(r.vocab_size(), 266u);
}

TEST(BpeTrainer, Utf8AccentedLetterIsTheFirstMerge) {
    // "ñ" = C3 B1 en UTF-8: es el par más frecuente.
    const auto r = train_bpe("año niño baño ñu", {257, 2});
    ASSERT_EQ(r.merges.size(), 1u);
    EXPECT_EQ(r.merges[0].left, 0xC3u);
    EXPECT_EQ(r.merges[0].right, 0xB1u);
    EXPECT_EQ(r.vocab[256], "ñ");
}

TEST(BpeTrainer, CountsAreNonIncreasingAndMatchTheVocab) {
    std::mt19937 rng(7);
    const auto text = random_text(rng, 20000, "el quijote de la mancha ");
    const auto r = train_bpe(text, {256 + 200, 2});
    for (std::size_t k = 0; k < r.merges.size(); ++k) {
        const auto& m = r.merges[k];
        EXPECT_EQ(m.id, 256u + k);
        EXPECT_LT(m.left, m.id);
        EXPECT_LT(m.right, m.id);
        EXPECT_EQ(r.vocab[m.id], r.vocab[m.left] + r.vocab[m.right]);
        if (k > 0) {
            EXPECT_LE(m.count, r.merges[k - 1].count) << "fusión " << k;
        }
    }
}

// Propiedad central: tokenizar no pierde información.
TEST(BpeTrainer, TokensDecodeToTheTrainingText) {
    std::mt19937 rng(42);
    for (int trial = 0; trial < 5; ++trial) {
        std::string text = random_text(rng, 3000, "aábcñ —.\n");
        text += std::string("\x00\xFF\x80", 3);  // bytes no imprimibles y UTF-8 inválido
        const auto r = train_bpe(text, {256 + 100, 2});
        EXPECT_EQ(decode_tokens(r.vocab, r.tokens), text);
        EXPECT_GE(r.compression_ratio(), 1.0);
    }
}

// La implementación eficiente coincide fusión por fusión con el oráculo directo.
TEST(BpeTrainer, MatchesReferenceImplementation) {
    std::mt19937 rng(2026);
    const std::vector<std::string> alphabets = {"ab", "aaab", "abc ", "la mancha, don quijote.\n", "ñáé "};
    for (const auto& alphabet : alphabets) {
        for (std::size_t n : {2u, 17u, 500u, 4000u}) {
            const auto text = random_text(rng, n, alphabet);
            for (std::uint64_t min_freq : {1u, 2u}) {
                SCOPED_TRACE("alfabeto='" + alphabet + "' n=" + std::to_string(n) +
                             " min_freq=" + std::to_string(min_freq));
                const auto got = train_bpe(text, {256 + 64, min_freq});
                expect_same_merges(got.merges, reference_merges(text, 256 + 64, min_freq));
            }
        }
    }
}

TEST(BpeTrainer, IsDeterministic) {
    std::mt19937 rng(3);
    const auto text = random_text(rng, 10000, "abcdefgh ");
    const auto a = train_bpe(text, {512, 2});
    const auto b = train_bpe(text, {512, 2});
    expect_same_merges(a.merges, b.merges);
    EXPECT_EQ(a.tokens, b.tokens);
}

TEST(BpeTrainer, DecodeRejectsUnknownIds) {
    const auto r = train_bpe("abab", {257, 1});
    EXPECT_THROW(decode_tokens(r.vocab, {999}), std::out_of_range);
}

TEST(BpeTrainer, PrintableToken) {
    EXPECT_EQ(printable_token("de "), "de\xC2\xB7");
    EXPECT_EQ(printable_token("ñ"), "ñ");
    EXPECT_EQ(printable_token("\n"), "\\n");
    EXPECT_EQ(printable_token(std::string("\xC3", 1)), "\\xC3");  // UTF-8 incompleto
    EXPECT_EQ(printable_token("\xE2\x80\x94"), "—");
}

// ---------------------------------------------------------------- CPU-mt (1.4)

namespace {
void expect_mt_equals_seq(const std::string& text, int vocab_size, std::uint64_t min_freq, std::size_t threads) {
    tinyllm::ThreadPool pool(threads);
    const auto seq = train_bpe(text, {vocab_size, min_freq});
    const auto mt = train_bpe_mt(text, {vocab_size, min_freq}, pool);
    expect_same_merges(mt.merges, seq.merges);
    EXPECT_EQ(mt.tokens, seq.tokens);
    EXPECT_EQ(mt.vocab, seq.vocab);
    EXPECT_EQ(mt.input_bytes, seq.input_bytes);
}
}  // namespace

TEST(BpeTrainerMt, MatchesSequentialForAnyThreadCount) {
    std::mt19937 rng(77);
    const auto text = random_text(rng, 20000, "el quijote de la mancha, dijo sancho.\n");
    for (std::size_t t : {1u, 2u, 3u, 4u, 7u, 8u}) {
        SCOPED_TRACE("hilos=" + std::to_string(t));
        expect_mt_equals_seq(text, 256 + 200, 2, t);
    }
}

// Rachas del mismo byte que cruzan los bordes entre hilos: el caso delicado de la fusión.
TEST(BpeTrainerMt, RunsAcrossChunkBordersMergeLikeSequential) {
    std::mt19937 rng(78);
    for (std::size_t n : {2u, 3u, 5u, 9u, 64u, 1001u}) {
        for (const std::string alphabet : {"a", "aab", "aaaab "}) {
            const auto text = random_text(rng, n, alphabet);
            for (std::size_t t : {2u, 3u, 4u, 8u}) {
                SCOPED_TRACE("n=" + std::to_string(n) + " alfabeto='" + alphabet + "' hilos=" + std::to_string(t));
                expect_mt_equals_seq(text, 256 + 40, 1, t);
            }
        }
    }
}

TEST(BpeTrainerMt, TinyInputsAndMoreThreadsThanTokens) {
    for (const std::string text : {"", "x", "xy", "xyx"}) {
        expect_mt_equals_seq(text, 300, 1, 8);
    }
}

TEST(BpeTrainerMt, Utf8TextMatchesSequential) {
    const std::vector<std::string> chars = {"e", "a", " ", "ñ", "á", "é", "—", "¿", "q", "u", ",", "\n"};
    std::mt19937 rng(79);
    std::uniform_int_distribution<std::size_t> pick(0, chars.size() - 1);
    std::string text;
    for (int i = 0; i < 15000; ++i) text += chars[pick(rng)];
    expect_mt_equals_seq(text, 512, 2, 4);
}

// ---------------------------------------------------------------- GPU (1.5)
// Sin nvcc los kernels corren emulados (un hilo de sistema por hilo CUDA), así que los textos y
// los vocabularios son chicos: la reducción recorre V x V celdas en cada iteración. Aun así los
// textos cruzan varios bloques de 256 posiciones, que es donde puede fallar el scan.

namespace {
void expect_gpu_equals_seq(const std::string& text, int vocab_size, std::uint64_t min_freq) {
    const auto seq = train_bpe(text, {vocab_size, min_freq});
    BpeGpuTimings timings;
    const auto gpu = train_bpe_gpu(text, {vocab_size, min_freq}, &timings);
    expect_same_merges(gpu.merges, seq.merges);
    EXPECT_EQ(gpu.tokens, seq.tokens);
    EXPECT_EQ(gpu.vocab, seq.vocab);
    EXPECT_EQ(gpu.input_bytes, seq.input_bytes);
    EXPECT_EQ(timings.iterations, static_cast<int>(gpu.merges.size()));
}
}  // namespace

#define SKIP_WITHOUT_GPU() \
    if (!bpe_gpu_available()) GTEST_SKIP() << "no hay GPU disponible"

TEST(BpeTrainerGpu, ClassicExampleAndTieBreaks) {
    SKIP_WITHOUT_GPU();
    expect_gpu_equals_seq("aaabdaaabac", 300, 2);
    expect_gpu_equals_seq("bacab", 257, 1);  // empate: gana el menor id izquierdo y luego derecho
    expect_gpu_equals_seq("aaa", 257, 1);
    expect_gpu_equals_seq("aaaa", 257, 1);
}

TEST(BpeTrainerGpu, TinyInputs) {
    SKIP_WITHOUT_GPU();
    for (const std::string text : {"", "x", "xy", "xyx", "abcdefg"}) {
        SCOPED_TRACE("texto='" + text + "'");
        expect_gpu_equals_seq(text, 300, 1);
    }
    expect_gpu_equals_seq("abc", 256, 1);  // vocab_size = 256: ninguna fusión
}

// Rachas del mismo byte que cruzan los bordes entre bloques: la paridad decide la fusión.
TEST(BpeTrainerGpu, RunsAcrossBlockBordersMergeLikeSequential) {
    SKIP_WITHOUT_GPU();
    std::mt19937 rng(91);
    for (std::size_t n : {255u, 257u, 700u}) {
        for (const std::string alphabet : {"a", "aaaab "}) {
            SCOPED_TRACE("n=" + std::to_string(n) + " alfabeto='" + alphabet + "'");
            expect_gpu_equals_seq(random_text(rng, n, alphabet), 256 + 8, 1);
        }
    }
}

TEST(BpeTrainerGpu, MatchesSequentialOnTextAcrossManyBlocks) {
    SKIP_WITHOUT_GPU();
    std::mt19937 rng(92);
    expect_gpu_equals_seq(random_text(rng, 2000, "el quijote de la mancha, dijo sancho.\n"), 256 + 12, 2);
}

TEST(BpeTrainerGpu, Utf8TextMatchesSequential) {
    SKIP_WITHOUT_GPU();
    const std::vector<std::string> chars = {"e", "a", " ", "ñ", "á", "—", "¿", "q", "u", "\n"};
    std::mt19937 rng(93);
    std::uniform_int_distribution<std::size_t> pick(0, chars.size() - 1);
    std::string text;
    for (int i = 0; i < 1000; ++i) text += chars[pick(rng)];
    expect_gpu_equals_seq(text, 256 + 10, 2);
}

TEST(BpeTrainerGpu, RejectsTooLargeVocabulary) {
    EXPECT_THROW(train_bpe_gpu("abab", {kMaxGpuVocabSize + 1, 1}), std::invalid_argument);
    EXPECT_THROW(train_bpe_gpu("abab", {255, 1}), std::invalid_argument);
}
