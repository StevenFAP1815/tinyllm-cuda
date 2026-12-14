#include "tinyllm/engine/weights.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace tinyllm::engine {

// --- Disposición ------------------------------------------------------------------------------

std::size_t WeightsLayout::add(std::string name, std::vector<std::size_t> shape) {
    TensorSlot slot;
    slot.name = std::move(name);
    slot.numel = 1;
    for (std::size_t s : shape) slot.numel *= s;
    slot.shape = std::move(shape);
    slot.offset = total_;
    total_ += slot.numel;
    tensors_.push_back(std::move(slot));
    return tensors_.back().offset;
}

WeightsLayout::WeightsLayout(const ModelConfig& c) {
    c.validate();
    const std::size_t V = static_cast<std::size_t>(c.vocab_size);
    const std::size_t d = static_cast<std::size_t>(c.d_model);
    const std::size_t ff = static_cast<std::size_t>(c.d_ff());
    const std::size_t N = static_cast<std::size_t>(c.max_seq_len);
    const std::size_t width = static_cast<std::size_t>(c.conv_width);

    // Mismo orden que reference/model.py:ordered_tensors().
    tok_emb_ = add("tok_emb", {V, d});
    pos_emb_ = add("pos_emb", {N, d});
    for (int l = 0; l < c.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        LayerOffsets o{};
        o.ln1_w = add(p + "ln1.w", {d});
        o.ln1_b = add(p + "ln1.b", {d});
        o.conv_w = add(p + "conv.w", {d, width});
        o.conv_b = add(p + "conv.b", {d});
        o.ln2_w = add(p + "ln2.w", {d});
        o.ln2_b = add(p + "ln2.b", {d});
        o.qkv_w = add(p + "qkv.w", {3 * d, d});
        o.qkv_b = add(p + "qkv.b", {3 * d});
        o.proj_w = add(p + "proj.w", {d, d});
        o.proj_b = add(p + "proj.b", {d});
        o.ln3_w = add(p + "ln3.w", {d});
        o.ln3_b = add(p + "ln3.b", {d});
        o.fc1_w = add(p + "fc1.w", {ff, d});
        o.fc1_b = add(p + "fc1.b", {ff});
        o.fc2_w = add(p + "fc2.w", {d, ff});
        o.fc2_b = add(p + "fc2.b", {d});
        layers_.push_back(o);
    }
    ln_f_w_ = add("ln_f.w", {d});
    ln_f_b_ = add("ln_f.b", {d});

    // La misma cuenta, hecha de dos formas independientes, tiene que coincidir.
    if (static_cast<std::int64_t>(total_) != c.num_parameters()) {
        throw std::logic_error("WeightsLayout: la disposición suma " + std::to_string(total_) +
                               " floats y ModelConfig::num_parameters() da " +
                               std::to_string(c.num_parameters()));
    }
}

LayerWeights layer_weights(const WeightsLayout& layout, const float* base, int l) {
    const LayerOffsets& o = layout.layer(l);
    return LayerWeights{base + o.ln1_w,  base + o.ln1_b,  base + o.conv_w, base + o.conv_b,
                        base + o.ln2_w,  base + o.ln2_b,  base + o.qkv_w,  base + o.qkv_b,
                        base + o.proj_w, base + o.proj_b, base + o.ln3_w,  base + o.ln3_b,
                        base + o.fc1_w,  base + o.fc1_b,  base + o.fc2_w,  base + o.fc2_b};
}

// --- Carga -------------------------------------------------------------------------------------

namespace {

[[noreturn]] void fail(const std::string& path, const std::string& why) {
    throw std::runtime_error("weights.bin '" + path + "': " + why);
}

// Los enteros de la cabecera se decodifican byte a byte: no dependen del orden del host.
std::uint32_t read_u32_le(const unsigned char* p) {
    return std::uint32_t{p[0]} | (std::uint32_t{p[1]} << 8) | (std::uint32_t{p[2]} << 16) |
           (std::uint32_t{p[3]} << 24);
}

bool host_is_little_endian() {
    const std::uint32_t one = 1;
    unsigned char first = 0;
    std::memcpy(&first, &one, 1);
    return first == 1;
}

// Límite de cordura para cada dimensión: evita desbordes al calcular el tamaño esperado con
// un archivo corrupto (con dimensiones de hasta 2^24, d_ff · d_model sigue lejos de 2^63).
constexpr std::int32_t kMaxDim = 1 << 24;

ModelConfig config_from_header(const std::string& path, const unsigned char* h) {
    if (std::memcmp(h, kWeightsMagic, 4) != 0) fail(path, "la firma no es 'TLLM'");
    const std::uint32_t version = read_u32_le(h + 4);
    if (version != kWeightsVersion) {
        fail(path, "versión " + std::to_string(version) + " no soportada (se espera " +
                       std::to_string(kWeightsVersion) + ")");
    }
    std::int32_t v[7];
    for (int i = 0; i < 7; ++i) v[i] = static_cast<std::int32_t>(read_u32_le(h + 8 + 4 * i));
    const char* names[7] = {"vocab", "d_model", "capas", "cabezas", "contexto", "ancho de la convolución",
                            "ventana"};
    for (int i = 0; i < 7; ++i) {
        const std::int32_t min = (i == 6) ? 0 : 1;  // la ventana puede ser 0 (apagada)
        if (v[i] < min || v[i] > kMaxDim) {
            fail(path, std::string(names[i]) + " = " + std::to_string(v[i]) + " fuera de rango");
        }
    }

    ModelConfig c;
    c.vocab_size = v[0];
    c.d_model = v[1];
    c.n_layers = v[2];
    c.n_heads = v[3];
    c.max_seq_len = v[4];
    c.conv_width = v[5];
    c.window = v[6];
    if (c.d_model % c.n_heads != 0) {
        fail(path, "d_model = " + std::to_string(c.d_model) + " no es divisible entre " +
                       std::to_string(c.n_heads) + " cabezas");
    }
    c.head_dim = c.d_model / c.n_heads;
    try {
        c.validate();
    } catch (const std::invalid_argument& e) {
        fail(path, e.what());
    }
    return c;
}

}  // namespace

ModelWeights::ModelWeights(ModelConfig config, Tensor<float> storage)
    : config_(config), layout_(config), storage_(std::move(storage)) {}

ModelWeights ModelWeights::load(const std::string& path) {
    if (!host_is_little_endian()) fail(path, "el host no es little-endian; los floats se leen tal cual");

    std::ifstream in(path, std::ios::binary);
    if (!in) fail(path, "no se pudo abrir");

    unsigned char header[kWeightsHeaderBytes];
    if (!in.read(reinterpret_cast<char*>(header), sizeof(header))) {
        fail(path, "el archivo es más corto que la cabecera (" + std::to_string(kWeightsHeaderBytes) + " bytes)");
    }
    const ModelConfig config = config_from_header(path, header);

    // Tamaño exacto: detecta un archivo truncado, con bytes de sobra o de otra configuración.
    const std::uintmax_t actual = std::filesystem::file_size(path);
    const std::uintmax_t expected =
        kWeightsHeaderBytes + sizeof(float) * static_cast<std::uintmax_t>(config.num_parameters());
    if (actual != expected) {
        fail(path, "mide " + std::to_string(actual) + " bytes y la configuración (" + config.to_string() +
                       ") pide " + std::to_string(expected) +
                       (actual < expected ? ": está truncado" : ": sobran bytes"));
    }

    Tensor<float> storage({static_cast<std::size_t>(config.num_parameters())});
    if (!in.read(reinterpret_cast<char*>(storage.data()), static_cast<std::streamsize>(storage.bytes()))) {
        fail(path, "error de lectura en los tensores");
    }

    ModelWeights weights(config, std::move(storage));
    const std::string bad = first_non_finite(weights);
    if (!bad.empty()) fail(path, bad);
    return weights;
}

ModelWeights ModelWeights::from_data(const ModelConfig& config, const std::vector<float>& data) {
    const auto reject = [](const std::string& why) -> void {
        throw std::runtime_error("pesos en memoria: " + why);
    };
    try {
        config.validate();
    } catch (const std::exception& e) {
        reject(e.what());
    }
    const auto expected = static_cast<std::size_t>(config.num_parameters());
    if (data.size() != expected) {
        reject(std::to_string(data.size()) + " floats y la configuración (" + config.to_string() + ") pide " +
               std::to_string(expected));
    }
    Tensor<float> storage({expected});
    std::copy(data.begin(), data.end(), storage.data());
    ModelWeights weights(config, std::move(storage));
    const std::string bad = first_non_finite(weights);
    if (!bad.empty()) reject(bad);
    return weights;
}

// Un NaN o Inf en los pesos indica una exportación corrupta: mejor fallar al cargar que en los logits.
std::string ModelWeights::first_non_finite(const ModelWeights& w) {
    for (const TensorSlot& t : w.layout().tensors()) {
        const float* p = w.data() + t.offset;
        for (std::size_t i = 0; i < t.numel; ++i) {
            if (!std::isfinite(p[i])) {
                return "el tensor " + t.name + " tiene un valor no finito en la posición " + std::to_string(i);
            }
        }
    }
    return {};
}

}  // namespace tinyllm::engine
