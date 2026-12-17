#include "tinyllm/common/stopwatch.h"
#include "tinyllm/engine/weights.h"

#include <cstdio>
#include <exception>
#include <string>

using namespace tinyllm;
using namespace tinyllm::engine;

namespace {

std::string shape_string(const std::vector<std::size_t>& shape) {
    std::string s;
    for (std::size_t i = 0; i < shape.size(); ++i) s += (i ? "x" : "") + std::to_string(shape[i]);
    return s;
}

}

int main(int argc, char** argv) {
    std::string path;
    bool tsv = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tsv") tsv = true;
        else if (path.empty() && a.rfind("--", 0) != 0) path = a;
        else {
            std::fprintf(stderr, "uso: tinyllm_weights <weights.bin> [--tsv]\n");
            return 2;
        }
    }
    if (path.empty()) {
        std::fprintf(stderr, "uso: tinyllm_weights <weights.bin> [--tsv]\n");
        return 2;
    }

    Stopwatch sw;
    try {
        const ModelWeights w = ModelWeights::load(path);
        const double load_ms = sw.elapsed_ms();

        if (!tsv) {
            std::printf("Archivo      : %s\n", path.c_str());
            std::printf("Configuración: %s\n", w.config().to_string().c_str());
            std::printf("Tensores     : %zu (%zu floats, %.1f MB)\n", w.layout().tensors().size(), w.num_floats(),
                        static_cast<double>(w.bytes()) / 1e6);
            std::printf("Carga        : %.1f ms, una corrida (lectura, validación y búsqueda de NaN/Inf)\n\n",
                        load_ms);
        }
        std::printf("%s\t%s\t%s\t%s\t%s\t%s\n", "name", "shape", "numel", "sum", "first", "last");
        for (const TensorSlot& t : w.layout().tensors()) {
            const float* p = w.data() + t.offset;
            double sum = 0.0;
            for (std::size_t i = 0; i < t.numel; ++i) sum += p[i];
            std::printf("%s\t%s\t%zu\t%.17g\t%.9g\t%.9g\n", t.name.c_str(), shape_string(t.shape).c_str(), t.numel,
                        sum, static_cast<double>(p[0]), static_cast<double>(p[t.numel - 1]));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
