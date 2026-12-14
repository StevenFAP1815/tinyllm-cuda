#pragma once
// Hiperparámetros del transformer solo-decoder (reference/model.py).
//
// Cada capa:  h = X + CausalConv1d(LN(X));  h = h + Attn(LN(h));  X = h + MLP(LN(h))
// Entrada: embedding de token + embedding de posición aprendido.
// Salida:  LN final y logits = X · W_embᵀ (pesos atados al embedding).
// Todas las capas lineales llevan sesgo (bias).

#include <cstddef>
#include <cstdint>
#include <string>

namespace tinyllm {

struct ModelConfig {
    int vocab_size = 1024;   // V: tamaño del vocabulario BPE
    int d_model = 256;       // ancho del flujo residual
    int n_layers = 6;        // l
    int n_heads = 4;         // h_q
    int head_dim = 64;       // d; se exige n_heads * head_dim == d_model
    int max_seq_len = 256;   // N_max: contexto y tamaño del embedding de posición
    int conv_width = 4;      // ancho de la convolución causal depthwise
    int window = 0;          // ventana deslizante w; 0 = atención causal completa
    float layernorm_eps = 1e-5f;

    int d_ff() const { return 4 * d_model; }  // capa oculta del MLP
    bool sliding_window() const { return window > 0; }

    // Lanza std::invalid_argument con un mensaje claro si la configuración es incoherente.
    void validate() const;

    // Número de parámetros entrenables (el embedding cuenta una sola vez: está atado).
    std::int64_t num_parameters() const;

    // Bytes de la caché KV en FP32: K y V para cada capa, petición y posición.
    std::size_t kv_cache_bytes(int batch, int seq_len) const;

    std::string to_string() const;

    // Configuración del modelo entrenado (~5 M de parámetros).
    static ModelConfig trained();
    // Configuraciones de escala para medir rendimiento (pesos aleatorios).
    static ModelConfig scale(int d_model, int n_layers, int max_seq_len, int window = 0);
};

}  // namespace tinyllm
