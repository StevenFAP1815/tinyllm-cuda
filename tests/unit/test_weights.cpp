// Pruebas del cargador de pesos (3.1). Cada prueba escribe su propio weights.bin con un modelo
// diminuto en el que cada peso vale su índice global: así cualquier desplazamiento equivocado se
// ve como un valor equivocado.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinyllm/engine/weights.h"

namespace fs = std::filesystem;
using tinyllm::ModelConfig;
using tinyllm::engine::ModelWeights;
using tinyllm::engine::WeightsLayout;

namespace {

ModelConfig tiny_config() {
    ModelConfig c;
    c.vocab_size = 8;
    c.d_model = 16;
    c.n_layers = 2;
    c.n_heads = 2;
    c.head_dim = 8;
    c.max_seq_len = 4;
    c.conv_width = 4;
    c.window = 0;
    return c;
}

// Contenido de un weights.bin: cabecera + floats. Las pruebas de errores lo alteran antes de escribir.
struct WeightsFile {
    std::string magic = "TLLM";
    std::uint32_t version = 1;
    std::int32_t header[7];
    std::vector<float> values;

    explicit WeightsFile(const ModelConfig& c) {
        const std::int32_t h[7] = {c.vocab_size, c.d_model, c.n_layers, c.n_heads,
                                   c.max_seq_len, c.conv_width, c.window};
        std::memcpy(header, h, sizeof(header));
        values.resize(static_cast<std::size_t>(c.num_parameters()));
        for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(i);
    }

    // Little-endian explícito, como export.py ("<I", "<7i", "<f4").
    void write(const fs::path& path) const {
        std::ofstream out(path, std::ios::binary);
        auto put_u32 = [&](std::uint32_t v) {
            const unsigned char b[4] = {static_cast<unsigned char>(v), static_cast<unsigned char>(v >> 8),
                                        static_cast<unsigned char>(v >> 16), static_cast<unsigned char>(v >> 24)};
            out.write(reinterpret_cast<const char*>(b), 4);
        };
        out.write(magic.data(), 4);
        put_u32(version);
        for (std::int32_t v : header) put_u32(static_cast<std::uint32_t>(v));
        for (float f : values) {
            std::uint32_t bits;
            std::memcpy(&bits, &f, 4);
            put_u32(bits);
        }
    }
};

class Weights : public ::testing::Test {
protected:
    // Una carpeta por prueba: CTest corre cada prueba en su propio proceso y, con -j, en paralelo.
    // Con una carpeta común, el TearDown de una prueba borraba el archivo que otra estaba leyendo
    // (P-012).
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir_ = fs::temp_directory_path() /
               (std::string("tinyllm_test_weights_") + info->test_suite_name() + "_" + info->name());
        fs::create_directories(dir_);
        path_ = (dir_ / "weights.bin").string();
    }
    void TearDown() override { fs::remove_all(dir_); }

    // Comprueba que cargar falla y que el mensaje dice por qué.
    void expect_load_error(const WeightsFile& file, const std::string& expected) {
        file.write(path_);
        try {
            ModelWeights::load(path_);
            ADD_FAILURE() << "se esperaba un error que mencione: " << expected;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find(expected), std::string::npos) << e.what();
        }
    }

    fs::path dir_;
    std::string path_;
};

}  // namespace

// --- Disposición ------------------------------------------------------------------------------

TEST(WeightsLayout, MatchesExportedConfigurations) {
    // Las 5 exportaciones de EXP-009: 100 tensores con 6 capas, 196 con 12 (2 + 16 por capa + 2).
    const struct {
        ModelConfig config;
        std::size_t tensors;
    } cases[] = {{ModelConfig::trained(), 100},
                 {ModelConfig::scale(512, 6, 512), 100},
                 {ModelConfig::scale(512, 6, 512, 128), 100},
                 {ModelConfig::scale(768, 12, 1024), 196},
                 {ModelConfig::scale(1024, 12, 2048), 196}};
    for (const auto& c : cases) {
        const WeightsLayout layout(c.config);
        EXPECT_EQ(layout.tensors().size(), c.tensors) << c.config.to_string();
        EXPECT_EQ(static_cast<std::int64_t>(layout.total_floats()), c.config.num_parameters());
        std::size_t next = 0;
        for (const auto& t : layout.tensors()) {
            EXPECT_EQ(t.offset, next) << t.name;  // contiguos, sin huecos
            EXPECT_EQ(t.offset % 16, 0u) << t.name;  // cada tensor empieza alineado a 64 bytes
            next += t.numel;
        }
    }
}

TEST(WeightsLayout, FollowsTheExportOrderAndShapes) {
    const ModelConfig c = tiny_config();
    const WeightsLayout layout(c);
    const auto& t = layout.tensors();
    const std::vector<std::string> first = {"tok_emb", "pos_emb", "layers.0.ln1.w", "layers.0.ln1.b",
                                            "layers.0.conv.w", "layers.0.conv.b", "layers.0.ln2.w",
                                            "layers.0.ln2.b", "layers.0.qkv.w", "layers.0.qkv.b",
                                            "layers.0.proj.w", "layers.0.proj.b", "layers.0.ln3.w",
                                            "layers.0.ln3.b", "layers.0.fc1.w", "layers.0.fc1.b",
                                            "layers.0.fc2.w", "layers.0.fc2.b", "layers.1.ln1.w"};
    for (std::size_t i = 0; i < first.size(); ++i) EXPECT_EQ(t[i].name, first[i]);
    EXPECT_EQ(t[t.size() - 2].name, "ln_f.w");
    EXPECT_EQ(t.back().name, "ln_f.b");

    using Shape = std::vector<std::size_t>;
    EXPECT_EQ(t[0].shape, (Shape{8, 16}));    // tok_emb [V, d]
    EXPECT_EQ(t[1].shape, (Shape{4, 16}));    // pos_emb [N_max, d]
    EXPECT_EQ(t[4].shape, (Shape{16, 4}));    // conv.w [d, ancho]
    EXPECT_EQ(t[8].shape, (Shape{48, 16}));   // qkv.w [3d, d]
    EXPECT_EQ(t[14].shape, (Shape{64, 16}));  // fc1.w [4d, d]
    EXPECT_EQ(t[16].shape, (Shape{16, 64}));  // fc2.w [d, 4d]
}

// --- Carga --------------------------------------------------------------------------------------

TEST_F(Weights, LoadsConfigAndPlacesEveryTensorAtItsOffset) {
    const ModelConfig c = tiny_config();
    WeightsFile(c).write(path_);
    const ModelWeights w = ModelWeights::load(path_);

    EXPECT_EQ(w.config().vocab_size, 8);
    EXPECT_EQ(w.config().d_model, 16);
    EXPECT_EQ(w.config().n_layers, 2);
    EXPECT_EQ(w.config().n_heads, 2);
    EXPECT_EQ(w.config().head_dim, 8);  // derivado: d_model / n_heads
    EXPECT_EQ(w.config().max_seq_len, 4);
    EXPECT_EQ(w.num_floats(), static_cast<std::size_t>(c.num_parameters()));
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(w.data()) % 64, 0u);

    // Cada peso vale su índice global: el primero y el último de cada tensor lo delatan.
    for (const auto& t : w.layout().tensors()) {
        EXPECT_EQ(w.data()[t.offset], static_cast<float>(t.offset)) << t.name;
        EXPECT_EQ(w.data()[t.offset + t.numel - 1], static_cast<float>(t.offset + t.numel - 1)) << t.name;
    }
    // Los accesos con nombre apuntan al mismo lugar que la disposición.
    const auto& o = w.layout().layer(1);
    EXPECT_EQ(w.layer(1).qkv_w[0], static_cast<float>(o.qkv_w));
    EXPECT_EQ(w.layer(1).fc2_b[15], static_cast<float>(o.fc2_b + 15));
    EXPECT_EQ(w.tok_emb()[0], 0.0f);
    EXPECT_EQ(w.ln_f_b()[15], static_cast<float>(w.num_floats() - 1));
}

TEST_F(Weights, ReadsTheSlidingWindow) {
    ModelConfig c = tiny_config();
    c.window = 2;
    WeightsFile(c).write(path_);
    EXPECT_EQ(ModelWeights::load(path_).config().window, 2);
}

TEST_F(Weights, RejectsWrongMagic) {
    WeightsFile f(tiny_config());
    f.magic = "TLLX";
    expect_load_error(f, "firma");
}

TEST_F(Weights, RejectsUnknownVersion) {
    WeightsFile f(tiny_config());
    f.version = 2;
    expect_load_error(f, "versión 2");
}

TEST_F(Weights, RejectsTruncatedFile) {
    WeightsFile f(tiny_config());
    f.values.pop_back();
    expect_load_error(f, "truncado");
}

TEST_F(Weights, RejectsExtraBytes) {
    WeightsFile f(tiny_config());
    f.values.push_back(0.0f);
    expect_load_error(f, "sobran bytes");
}

TEST_F(Weights, RejectsHeadsThatDoNotDivideDModel) {
    WeightsFile f(tiny_config());
    f.header[3] = 3;  // 16 / 3 no es exacto
    expect_load_error(f, "no es divisible");
}

TEST_F(Weights, RejectsOutOfRangeDimensions) {
    WeightsFile f(tiny_config());
    f.header[2] = 0;  // cero capas
    expect_load_error(f, "capas = 0");
}

TEST_F(Weights, RejectsNonFiniteWeights) {
    const ModelConfig c = tiny_config();
    WeightsFile f(c);
    const WeightsLayout layout(c);
    f.values[layout.layer(1).proj_w + 3] = std::numeric_limits<float>::quiet_NaN();
    expect_load_error(f, "layers.1.proj.w");
}

TEST_F(Weights, RejectsFileShorterThanHeader) {
    std::ofstream(path_, std::ios::binary).write("TLLM", 4);
    EXPECT_THROW(ModelWeights::load(path_), std::runtime_error);
}

TEST_F(Weights, RejectsMissingFile) {
    EXPECT_THROW(ModelWeights::load((dir_ / "no_existe.bin").string()), std::runtime_error);
}

// ---- from_data: pesos en memoria con las mismas validaciones ---------------------------------

TEST(WeightsFromData, PlacesEveryValueAtItsIndex) {
    const ModelConfig c = tiny_config();
    std::vector<float> data(static_cast<std::size_t>(c.num_parameters()));
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(i);
    const ModelWeights w = ModelWeights::from_data(c, data);
    EXPECT_EQ(w.num_floats(), data.size());
    EXPECT_EQ(w.layer(1).fc2_b[0], static_cast<float>(w.layout().layer(1).fc2_b));
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(w.data()) % 64, 0u);
}

TEST(WeightsFromData, RejectsWrongSizeAndNonFiniteValues) {
    const ModelConfig c = tiny_config();
    std::vector<float> data(static_cast<std::size_t>(c.num_parameters()) - 1, 0.0f);
    EXPECT_THROW(ModelWeights::from_data(c, data), std::runtime_error);
    data.push_back(0.0f);
    data[WeightsLayout(c).layer(1).proj_w + 3] = std::numeric_limits<float>::quiet_NaN();
    try {
        ModelWeights::from_data(c, data);
        FAIL() << "se esperaba un error";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("layers.1.proj.w"), std::string::npos) << e.what();
    }
}
