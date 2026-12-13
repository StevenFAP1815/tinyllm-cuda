// Codifica un texto con un tokenizer guardado y, opcionalmente, escribe los ids en binario.
//
//   tinyllm_encode --tokenizer quijote-1024.bpe --input data/corpus/val.txt
//                  [--output val.bin] [--repeat 1]
//
// El binario es una secuencia de uint16 little-endian sin cabecera (ADR-014): en Python se lee
// con numpy.fromfile(ruta, dtype="<u2"). El programa verifica que decode(encode(x)) == x.

#include "tinyllm/common/stopwatch.h"
#include "tinyllm/tokenizer/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

using namespace tinyllm;
using namespace tinyllm::tokenizer;

namespace {

struct Args {
    std::string tokenizer, input, output;
    int repeat = 1;
};

[[noreturn]] void usage(const std::string& msg) {
    std::cerr << "error: " << msg << "\n"
              << "uso: tinyllm_encode --tokenizer <archivo> --input <archivo> [--output <ids.bin>] [--repeat N]\n";
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) usage("falta el valor de " + k);
            return argv[++i];
        };
        if (k == "--tokenizer") a.tokenizer = value();
        else if (k == "--input") a.input = value();
        else if (k == "--output") a.output = value();
        else if (k == "--repeat") a.repeat = std::max(1, std::stoi(value()));
        else usage("opción desconocida: " + k);
    }
    if (a.tokenizer.empty() || a.input.empty()) usage("--tokenizer e --input son obligatorios");
    return a;
}

}  // namespace

int main(int argc, char** argv) {
    const Args args = parse(argc, argv);
    const Tokenizer tok = Tokenizer::load(args.tokenizer);
    std::ifstream f(args.input, std::ios::binary);
    if (!f) usage("no se pudo abrir " + args.input);
    const std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};

    std::vector<TokenId> ids;
    std::vector<double> times_ms;
    for (int r = 0; r < args.repeat; ++r) {
        Stopwatch sw;
        ids = tok.encode(text);
        times_ms.push_back(sw.elapsed_ms());
    }
    std::sort(times_ms.begin(), times_ms.end());
    const double median_ms = times_ms[times_ms.size() / 2];

    const bool round_trip = tok.decode(ids) == text;
    std::vector<char> used(tok.vocab_size(), 0);
    for (TokenId id : ids) used[id] = 1;
    const auto distinct = std::count(used.begin(), used.end(), 1);

    std::printf("Tokenizer       : %s (vocabulario %zu)\n", args.tokenizer.c_str(), tok.vocab_size());
    std::printf("Entrada         : %s (%zu bytes)\n", args.input.c_str(), text.size());
    std::printf("Tokens          : %zu (%.3f bytes/token)\n", ids.size(),
                ids.empty() ? 0.0 : static_cast<double>(text.size()) / static_cast<double>(ids.size()));
    std::printf("Tokens distintos: %ld de %zu\n", static_cast<long>(distinct), tok.vocab_size());
    std::printf("Ida y vuelta    : %s\n", round_trip ? "OK (decode(encode(x)) == x)" : "FALLA");
    std::printf("Tiempo encode   : mediana %.1f ms (%.1f MB/s, %d corridas)\n", median_ms,
                static_cast<double>(text.size()) / 1e6 / (median_ms / 1e3), args.repeat);

    if (!args.output.empty()) {
        if (tok.vocab_size() > 65536) usage("el vocabulario no cabe en uint16");
        std::vector<unsigned char> bytes;
        bytes.reserve(ids.size() * 2);
        for (TokenId id : ids) {  // little-endian explícito, independiente de la máquina
            bytes.push_back(static_cast<unsigned char>(id & 0xFF));
            bytes.push_back(static_cast<unsigned char>(id >> 8));
        }
        std::ofstream out(args.output, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!out) usage("no se pudo escribir " + args.output);
        std::printf("Ids escritos en : %s (uint16 little-endian, %zu bytes)\n", args.output.c_str(), bytes.size());
    }
    return round_trip ? 0 : 1;
}
