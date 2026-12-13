#include <gtest/gtest.h>

#include <stdexcept>

#include "tinyllm/common/model_config.h"

using tinyllm::ModelConfig;

TEST(ModelConfig, TrainedConfigMatchesBrief) {
    const ModelConfig c = ModelConfig::trained();
    EXPECT_NO_THROW(c.validate());
    EXPECT_EQ(c.vocab_size, 1024);
    EXPECT_EQ(c.d_model, 256);
    EXPECT_EQ(c.n_layers, 6);
    EXPECT_EQ(c.n_heads * c.head_dim, c.d_model);
    EXPECT_EQ(c.max_seq_len, 256);
    EXPECT_EQ(c.d_ff(), 1024);
    EXPECT_FALSE(c.sliding_window());
}

TEST(ModelConfig, TrainedParameterCountIsAboutFiveMillion) {
    // Desglose a mano para d=256, V=1024, N=256, 6 capas:
    //   embeddings 327 680 + 6 x 791 552 por capa + LN final 512 = 5 077 504
    EXPECT_EQ(ModelConfig::trained().num_parameters(), 5'077'504);
}

TEST(ModelConfig, LargestScaleConfigIsAbout150M) {
    // El brief: d_model 1024, 12 capas, contexto 2048 -> "unos 150 M de parámetros, 0,6 GB en FP32".
    const ModelConfig c = ModelConfig::scale(1024, 12, 2048);
    EXPECT_EQ(c.n_heads, 16);
    const double params = static_cast<double>(c.num_parameters());
    EXPECT_GT(params, 145e6);
    EXPECT_LT(params, 160e6);
    EXPECT_NEAR(params * 4 / 1e9, 0.6, 0.05);
}

TEST(ModelConfig, ParameterCountsMatchExportedModels) {
    // Suma de numel() de cada modelo de PyTorch exportado en notebooks/07_export.ipynb. Si el
    // conteo de C++ se desalinea, el cargador de pesos leería tensores corridos.
    struct Case {
        ModelConfig config;
        long long pytorch_params;
    };
    const Case cases[] = {
        {ModelConfig::trained(), 5'077'504},
        {ModelConfig::scale(512, 6, 512), 19'723'264},
        {ModelConfig::scale(512, 6, 512, 128), 19'723'264},  // la ventana no agrega parámetros
        {ModelConfig::scale(768, 12, 1024), 86'693'376},
        {ModelConfig::scale(1024, 12, 2048), 154'388'480},
    };
    for (const Case& c : cases) {
        EXPECT_EQ(static_cast<long long>(c.config.num_parameters()), c.pytorch_params) << c.config.to_string();
    }
}

TEST(ModelConfig, KvCacheBytes) {
    const ModelConfig c = ModelConfig::trained();
    // 2 (K y V) x 6 capas x 1 petición x 256 posiciones x 256 canales x 4 bytes = 3 MiB
    EXPECT_EQ(c.kv_cache_bytes(1, 256), 3u * 1024 * 1024);
    EXPECT_EQ(c.kv_cache_bytes(64, 256), 64u * c.kv_cache_bytes(1, 256));
}

TEST(ModelConfig, ValidateRejectsInconsistentHeads) {
    ModelConfig c;
    c.n_heads = 3;  // 3 x 64 != 256
    EXPECT_THROW(c.validate(), std::invalid_argument);
}

TEST(ModelConfig, ValidateRejectsNegativeWindow) {
    ModelConfig c;
    c.window = -1;
    EXPECT_THROW(c.validate(), std::invalid_argument);
}

TEST(ModelConfig, ScaleWithWindow) {
    const ModelConfig c = ModelConfig::scale(512, 6, 1024, 128);
    EXPECT_TRUE(c.sliding_window());
    EXPECT_EQ(c.window, 128);
    EXPECT_EQ(c.n_heads, 8);
}
