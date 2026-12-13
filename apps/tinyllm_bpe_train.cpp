// Entrena el BPE secuencial de CPU sobre un archivo y muestra un informe de las fusiones.
//
//   tinyllm_bpe_train --input data/corpus/train.txt [--vocab-size 1024] [--min-frequency 2]
//                     [--repeat 1] [--top 30] [--merges-tsv merges.tsv] [--save tokenizer.bpe]
//                     [--threads N] [--compare]
//
// --threads 0 (por defecto) usa CPU-seq; N >= 1 usa CPU-mt con N hilos. --compare corre también
// CPU-seq en la misma sesión, verifica que las fusiones sean idénticas e informa la aceleración.
//
// --repeat N entrena N veces y reporta la mediana del tiempo (steady_clock). La medición
// formal, con calentamiento y CSV, se hace en la etapa 7 con el harness de bench/.
// --merges-tsv escribe una fusión por línea para analizarla; --save guarda el tokenizer en el
// formato de ADR-014, el que leen tinyllm_encode y el motor.

#include "tinyllm/common/stopwatch.h"
#include "tinyllm/tokenizer/bpe_trainer.h"
#include "tinyllm/tokenizer/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace tinyllm;
using namespace tinyllm::tokenizer;

namespace {

struct Args {
    std::string input;
    std::string merges_tsv;
    std::string save;
    int vocab_size = 1024;
    std::uint64_t min_frequency = 2;
    int repeat = 1;
    int top = 30;
    int threads = 0;
    bool compare = false;
};

[[noreturn]] void usage(const char* msg) {
    std::cerr << "error: " << msg << "\n"
              << "uso: tinyllm_bpe_train --input <archivo> [--vocab-size N] [--min-frequency N]\n"
              << "                        [--repeat N] [--top N] [--merges-tsv <archivo>] [--save <archivo>]\n"
              << "                        [--threads N] [--compare]\n";
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage(("falta el valor de " + k).c_str());
            return argv[++i];
        };
        if (k == "--input") a.input = value();
        else if (k == "--merges-tsv") a.merges_tsv = value();
        else if (k == "--save") a.save = value();
        else if (k == "--vocab-size") a.vocab_size = std::stoi(value());
        else if (k == "--min-frequency") a.min_frequency = std::stoull(value());
        else if (k == "--repeat") a.repeat = std::max(1, std::stoi(value()));
        else if (k == "--top") a.top = std::max(0, std::stoi(value()));
        else if (k == "--threads") a.threads = std::max(0, std::stoi(value()));
        else if (k == "--compare") a.compare = true;
        else usage(("opción desconocida: " + k).c_str());
    }
    if (a.input.empty()) usage("--input es obligatorio");
    return a;
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) usage(("no se pudo abrir " + path).c_str());
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

// Rellena con espacios hasta `width` columnas contando caracteres UTF-8, no bytes.
std::string pad(const std::string& s, std::size_t width) {
    std::size_t cols = 0;
    for (unsigned char c : s) cols += (c & 0xC0) != 0x80;
    return cols >= width ? s : s + std::string(width - cols, ' ');
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse(argc, argv);
    const std::string text = read_file(args.input);

    const BpeTrainConfig config{args.vocab_size, args.min_frequency};
    // Mediana de --repeat corridas de fn; deja el último resultado en `out`.
    auto measure = [&](auto&& fn, BpeTrainResult& out) {
        std::vector<double> t;
        for (int r = 0; r < args.repeat; ++r) {
            Stopwatch sw;
            out = fn();
            t.push_back(sw.elapsed_ms());
        }
        std::sort(t.begin(), t.end());
        return std::vector<double>{t[t.size() / 2], t.front(), t.back()};
    };

    BpeTrainResult result;
    std::vector<double> times;
    std::string impl = "CPU-seq";
    std::unique_ptr<ThreadPool> pool;
    if (args.threads >= 1) {
        pool = std::make_unique<ThreadPool>(static_cast<std::size_t>(args.threads));
        impl = "CPU-mt (" + std::to_string(args.threads) + " hilos)";
        times = measure([&] { return train_bpe_mt(text, config, *pool); }, result);
    } else {
        times = measure([&] { return train_bpe(text, config); }, result);
    }

    std::printf("Entrada            : %s (%zu bytes)\n", args.input.c_str(), text.size());
    std::printf("Fusiones aprendidas: %zu (vocabulario %zu)\n", result.merges.size(), result.vocab_size());
    std::printf("Tokens finales     : %zu (%.3f bytes/token)\n", result.tokens.size(),
                result.compression_ratio());
    std::printf("Tiempo %-12s: mediana %.1f ms (mín %.1f, máx %.1f, %d corridas)\n", impl.c_str(), times[0],
                times[1], times[2], args.repeat);

    if (args.compare && args.threads >= 1) {
        BpeTrainResult reference;
        const auto seq_times = measure([&] { return train_bpe(text, config); }, reference);
        bool same = reference.merges.size() == result.merges.size() && reference.tokens == result.tokens;
        for (std::size_t k = 0; same && k < result.merges.size(); ++k) {
            same = reference.merges[k].left == result.merges[k].left &&
                   reference.merges[k].right == result.merges[k].right &&
                   reference.merges[k].count == result.merges[k].count;
        }
        std::printf("Tiempo CPU-seq     : mediana %.1f ms (mín %.1f, máx %.1f, %d corridas)\n", seq_times[0],
                    seq_times[1], seq_times[2], args.repeat);
        std::printf("Aceleración        : %.2fx con %d hilos\n", seq_times[0] / times[0], args.threads);
        std::printf("Fusiones idénticas : %s\n", same ? "sí" : "NO");
        if (!same) return 1;
    }

    std::printf("\nPrimeras %d fusiones:\n  rango    id  conteo  izquierda + derecha -> token\n", args.top);
    for (int k = 0; k < args.top && k < static_cast<int>(result.merges.size()); ++k) {
        const auto& m = result.merges[k];
        std::printf("  %5d  %4u  %6llu  %s + %s -> %s\n", k, m.id,
                    static_cast<unsigned long long>(m.count),
                    pad(printable_token(result.vocab[m.left]), 10).c_str(),
                    pad(printable_token(result.vocab[m.right]), 10).c_str(),
                    printable_token(result.vocab[m.id]).c_str());
    }

    // Los tokens más largos delatan si el BPE memorizó frases completas (p. ej. títulos).
    std::vector<TokenId> ids(result.vocab_size() - kNumByteTokens);
    std::iota(ids.begin(), ids.end(), static_cast<TokenId>(kNumByteTokens));
    std::stable_sort(ids.begin(), ids.end(), [&](TokenId a, TokenId b) {
        return result.vocab[a].size() > result.vocab[b].size();
    });
    std::printf("\nTokens más largos:\n");
    for (int k = 0; k < args.top && k < static_cast<int>(ids.size()); ++k) {
        const auto& m = result.merges[ids[k] - kNumByteTokens];
        std::printf("  id %4u  %2zu bytes  conteo %5llu  %s\n", ids[k], result.vocab[ids[k]].size(),
                    static_cast<unsigned long long>(m.count), printable_token(result.vocab[ids[k]]).c_str());
    }

    if (!args.merges_tsv.empty()) {
        std::ofstream out(args.merges_tsv);
        out << "rank\tid\tleft\tright\tcount\tbytes\ttoken\n";
        for (std::size_t k = 0; k < result.merges.size(); ++k) {
            const auto& m = result.merges[k];
            out << k << '\t' << m.id << '\t' << m.left << '\t' << m.right << '\t' << m.count << '\t'
                << result.vocab[m.id].size() << '\t' << printable_token(result.vocab[m.id]) << '\n';
        }
        std::printf("\nFusiones escritas en %s\n", args.merges_tsv.c_str());
    }
    if (!args.save.empty()) {
        Tokenizer::from_training(result).save(args.save);
        std::printf("Tokenizer guardado en %s\n", args.save.c_str());
    }
    return 0;
}
