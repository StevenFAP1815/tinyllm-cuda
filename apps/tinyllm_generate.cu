// Genera con el motor en CPU o en GPU: valida contra PyTorch y sirve de demo.
//
//   tinyllm_generate --weights W.bin --prompts prompts.txt --out out.txt [--tokens 50]
//   tinyllm_generate --weights W.bin --tokenizer T.bpe --text "En un lugar" [--tokens 50]
//   --threads N reparte las lineales y la atención entre N hilos (CPU-mt); el resultado no cambia.
//   --device gpu usa GpuEngine (4.2); la salida tiene el mismo formato (por defecto, cpu).
//   --temperature T [--top-k K] [--top-p P] [--seed S] muestrea en lugar de greedy (etapa 5):
//   en la CPU con --device cpu y con el kernel de muestreo con --device gpu. La misma semilla da
//   el mismo texto (salvo un sorteo justo en un límite, ADR-031). Sin --temperature: greedy.
//
// Modo validación (--prompts): un prompt por línea, ids separados por espacios. Para cada uno
// escribe en --out cuatro líneas:
//   prompt <índice> <tokens del prompt>
//   logits <vocab_size valores %.9g>     logits de la última posición del prompt (prefill)
//   greedy <ids>                         hasta --tokens, parando al llenarse el contexto
//   time <prefill ms> <decode ms por token>   una sola corrida: orientativo, no una medición
// %.9g basta para recuperar exactamente cada float32 al leerlo de nuevo.
//
// Modo demo (--text): codifica el texto con el tokenizer, genera y muestra el texto decodificado.
// Errores: mensaje en stderr y código 1; uso incorrecto, código 2.

// La biblioteca estándar y las cabeceras sin CUDA van antes que cuda_compat.h (ADR-019).
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "tinyllm/common/stopwatch.h"
#include "tinyllm/engine/engine.h"
#include "tinyllm/engine/engine_gpu.h"
#include "tinyllm/engine/weights.h"
#include "tinyllm/sampling/sampling.h"
#include "tinyllm/tokenizer/tokenizer.h"

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/common/device_buffer.h"
#include "tinyllm/sampling/sampling_gpu.h"

using namespace tinyllm;
using namespace tinyllm::engine;

namespace {

struct Args {
    std::string weights, prompts, out, tokenizer, text;
    std::string device = "cpu";
    int tokens = 50;
    int threads = 1;  // 1 = CPU-seq; más = CPU-mt (mismo resultado, ADR-023)
    sampling::SamplingParams sampling;  // temperatura 0 = greedy
    std::uint64_t seed = 0;
};

[[noreturn]] void usage(const char* why) {
    std::fprintf(stderr,
                 "error: %s\nuso: tinyllm_generate --weights W.bin --prompts prompts.txt --out out.txt [--tokens N] [--threads N] [--device cpu|gpu]\n"
                 "     (y en los dos: [--temperature T] [--top-k K] [--top-p P] [--seed S])\n"
                 "     tinyllm_generate --weights W.bin --tokenizer T.bpe --text \"...\" [--tokens N] [--threads N] [--device cpu|gpu]\n",
                 why);
    std::exit(2);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (i + 1 >= argc) usage(("falta el valor de " + k).c_str());
        const std::string v = argv[++i];
        if (k == "--weights") a.weights = v;
        else if (k == "--prompts") a.prompts = v;
        else if (k == "--out") a.out = v;
        else if (k == "--tokenizer") a.tokenizer = v;
        else if (k == "--text") a.text = v;
        else if (k == "--device") {
            if (v != "cpu" && v != "gpu") usage("--device debe ser cpu o gpu");
            a.device = v;
        }
        else if (k == "--tokens") {
            try {
                a.tokens = std::stoi(v);
            } catch (const std::exception&) {
                usage("--tokens debe ser un entero");
            }
            if (a.tokens < 0) usage("--tokens debe ser >= 0");
        } else if (k == "--threads") {
            try {
                a.threads = std::stoi(v);
            } catch (const std::exception&) {
                usage("--threads debe ser un entero");
            }
            if (a.threads < 1) usage("--threads debe ser >= 1");
        } else if (k == "--temperature" || k == "--top-p") {
            float x = 0;
            try {
                x = std::stof(v);
            } catch (const std::exception&) {
                usage((k + " debe ser un número").c_str());
            }
            (k == "--temperature" ? a.sampling.temperature : a.sampling.top_p) = x;
        } else if (k == "--top-k" || k == "--seed") {
            long long x = 0;
            try {
                x = std::stoll(v);
            } catch (const std::exception&) {
                usage((k + " debe ser un entero").c_str());
            }
            if (k == "--top-k") a.sampling.top_k = static_cast<int>(x);
            else a.seed = static_cast<std::uint64_t>(x);
        } else usage(("opción desconocida: " + k).c_str());
    }
    if (a.weights.empty()) usage("--weights es obligatorio");
    const bool validation = !a.prompts.empty(), demo = !a.text.empty();
    if (validation == demo) usage("usar --prompts (validación) o --text (demo), uno de los dos");
    if (validation && a.out.empty()) usage("--prompts necesita --out");
    if (demo && a.tokenizer.empty()) usage("--text necesita --tokenizer");
    if (a.device == "gpu" && a.threads > 1) usage("--threads solo vale con --device cpu");
    try {
        a.sampling.validate();
    } catch (const std::exception& e) {
        usage(e.what());
    }
    return a;
}

std::vector<std::vector<int>> read_prompts(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("no se pudo abrir " + path);
    std::vector<std::vector<int>> prompts;
    std::string line;
    while (std::getline(in, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::istringstream ss(line);
        std::vector<int> ids;
        long long id;
        while (ss >> id) ids.push_back(static_cast<int>(id));
        if (!ss.eof()) throw std::runtime_error(path + ": línea " + std::to_string(prompts.size() + 1) + " con un valor que no es un id");
        prompts.push_back(std::move(ids));
    }
    return prompts;
}

struct Generation {
    std::vector<float> logits;  // de la última posición del prompt
    std::vector<int> greedy;  // los tokens generados (greedy o muestreados)
    double prefill_ms = 0, decode_ms_per_token = 0;
};

// El token del paso step con muestreo: en la CPU sobre los logits del host, o con el kernel sobre
// los logits que GpuEngine deja en la GPU (solo baja un entero).
template <typename Engine>
int sample_token(Engine& engine, const float* host_logits, const Args& a, int step) {
    const int vocab = engine.config().vocab_size;
    const float u = sampling::uniform(a.seed, static_cast<std::uint64_t>(step));
    if constexpr (std::is_same_v<Engine, GpuEngine>) {
        DeviceBuffer<float> du(1);
        DeviceBuffer<int> dt(1);
        du.upload(&u, 1);
        sampling::gpu::sample_batch(engine.device_logits(), 1, vocab, a.sampling, du.get(), dt.get());
        int token = 0;
        dt.download(&token, 1);
        return token;
    } else {
        return sampling::sample(host_logits, vocab, a.sampling, u);
    }
}

// Engine: CpuEngine o GpuEngine (misma interfaz). Con GpuEngine los tiempos incluyen la copia de
// los logits al host, que espera a la GPU: el reloj del host mide el trabajo terminado.
template <typename Engine>
Generation generate(Engine& engine, const std::vector<int>& prompt, int n_new, const Args& a) {
    const ModelConfig& c = engine.config();
    typename Engine::Cache cache(c);
    Generation g;
    Stopwatch sw;
    const float* logits = engine.prefill(prompt.data(), static_cast<int>(prompt.size()), cache);
    g.prefill_ms = sw.elapsed_ms();
    g.logits.assign(logits, logits + c.vocab_size);
    sw.restart();
    if (a.sampling.greedy()) {
        g.greedy = engine.continue_greedy(cache, logits, n_new);
    } else {
        for (int i = 0; i < n_new; ++i) {
            g.greedy.push_back(sample_token(engine, logits, a, i));
            if (cache.full()) break;
            logits = engine.decode_step(g.greedy.back(), cache);
        }
    }
    // Pasos de decode = tokens generados menos el último, que no se vuelve a procesar
    // (o que ya no cabe en la caché).
    const int steps = static_cast<int>(g.greedy.size()) - 1;
    g.decode_ms_per_token = steps > 0 ? sw.elapsed_ms() / steps : 0.0;
    return g;
}

template <typename Engine>
int run_validation(const Args& a, Engine& engine) {
    const auto prompts = read_prompts(a.prompts);
    std::FILE* out = std::fopen(a.out.c_str(), "w");
    if (!out) throw std::runtime_error("no se pudo escribir " + a.out);
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const Generation g = generate(engine, prompts[i], a.tokens, a);
        std::fprintf(out, "prompt %zu %zu\nlogits", i, prompts[i].size());
        for (float v : g.logits) std::fprintf(out, " %.9g", v);
        std::fprintf(out, "\ngreedy");
        for (int t : g.greedy) std::fprintf(out, " %d", t);
        std::fprintf(out, "\ntime %.3f %.3f\n", g.prefill_ms, g.decode_ms_per_token);
        std::fflush(out);
        std::fprintf(stderr, "prompt %zu (%zu tokens): prefill %.1f ms, decode %.2f ms/token\n", i,
                     prompts[i].size(), g.prefill_ms, g.decode_ms_per_token);
    }
    std::fclose(out);
    return 0;
}

template <typename Engine>
int run_demo(const Args& a, Engine& engine) {
    const auto tok = tokenizer::Tokenizer::load(a.tokenizer);
    if (tok.vocab_size() != static_cast<std::size_t>(engine.config().vocab_size)) {
        throw std::runtime_error("el tokenizer tiene " + std::to_string(tok.vocab_size()) + " tokens y el modelo " +
                                 std::to_string(engine.config().vocab_size));
    }
    const auto ids = tok.encode(a.text);
    const std::vector<int> prompt(ids.begin(), ids.end());
    const Generation g = generate(engine, prompt, a.tokens, a);
    const std::vector<tokenizer::TokenId> out(g.greedy.begin(), g.greedy.end());
    std::printf("prompt   : %s\ngenerado : %s\n\n", a.text.c_str(), tok.decode(out).c_str());
    std::printf("prompt %zu tokens · prefill %.1f ms · %zu tokens generados · decode %.2f ms/token\n", prompt.size(),
                g.prefill_ms, g.greedy.size(), g.decode_ms_per_token);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        const ModelWeights weights = ModelWeights::load(a.weights);
        if (a.device == "gpu") {
            GpuEngine engine(weights);
            return a.prompts.empty() ? run_demo(a, engine) : run_validation(a, engine);
        }
        ThreadPool pool(static_cast<std::size_t>(a.threads));
        CpuEngine engine(weights, a.threads > 1 ? &pool : nullptr);
        return a.prompts.empty() ? run_demo(a, engine) : run_validation(a, engine);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
