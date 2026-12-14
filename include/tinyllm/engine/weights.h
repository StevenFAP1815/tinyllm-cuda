#pragma once
// Pesos del modelo para el motor de inferencia (subetapa 3.1, ADR-020).
//
// weights.bin (escrito por reference/export.py), todo en little-endian:
//   "TLLM" · versión uint32 = 1 · 7 × int32 (vocab, d_model, capas, cabezas, contexto,
//   ancho de la convolución, ventana) · todos los tensores en float32, fila mayor.
// El archivo no guarda nombres ni formas: se deducen de la configuración y del orden de
// reference/model.py:ordered_tensors(). Por eso el tamaño exacto (36 + 4 × parámetros) es la
// comprobación principal de que archivo y motor están de acuerdo.
//
// En memoria, los pesos viven en un único búfer contiguo con el orden del archivo, y
// WeightsLayout dice dónde empieza cada tensor. Así se leen de una vez y, en la GPU, se copian
// de una vez: los mismos desplazamientos valen sobre el puntero del dispositivo.

#include <cstddef>
#include <string>
#include <vector>

#include "tinyllm/common/model_config.h"
#include "tinyllm/common/tensor.h"

namespace tinyllm::engine {

// Un tensor dentro del búfer: desplazamiento y tamaño en floats, forma y nombre (para mensajes
// de error y para tinyllm_weights).
struct TensorSlot {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t offset = 0;
    std::size_t numel = 0;
};

// Desplazamientos (en floats) de los 16 tensores de una capa, en el orden del archivo.
struct LayerOffsets {
    std::size_t ln1_w, ln1_b;    // [d], [d]
    std::size_t conv_w, conv_b;  // [d, ancho], [d]   (depthwise causal)
    std::size_t ln2_w, ln2_b;    // [d], [d]
    std::size_t qkv_w, qkv_b;    // [3d, d], [3d]     (filas: todas las q, luego k, luego v)
    std::size_t proj_w, proj_b;  // [d, d], [d]
    std::size_t ln3_w, ln3_b;    // [d], [d]
    std::size_t fc1_w, fc1_b;    // [4d, d], [4d]
    std::size_t fc2_w, fc2_b;    // [d, 4d], [d]
};

// Dónde está cada tensor, calculado solo a partir de la configuración (no toca memoria).
class WeightsLayout {
public:
    explicit WeightsLayout(const ModelConfig& config);

    const std::vector<TensorSlot>& tensors() const { return tensors_; }  // en el orden del archivo
    std::size_t total_floats() const { return total_; }

    std::size_t tok_emb() const { return tok_emb_; }  // [V, d]; también la proyección de salida
    std::size_t pos_emb() const { return pos_emb_; }  // [N_max, d]
    const LayerOffsets& layer(int l) const { return layers_.at(static_cast<std::size_t>(l)); }
    std::size_t ln_f_w() const { return ln_f_w_; }  // [d]
    std::size_t ln_f_b() const { return ln_f_b_; }  // [d]

private:
    std::size_t add(std::string name, std::vector<std::size_t> shape);

    std::vector<TensorSlot> tensors_;
    std::vector<LayerOffsets> layers_;
    std::size_t total_ = 0;
    std::size_t tok_emb_ = 0, pos_emb_ = 0, ln_f_w_ = 0, ln_f_b_ = 0;
};

// Punteros a los pesos de una capa. Los kernels reciben punteros crudos (ADR-007).
struct LayerWeights {
    const float *ln1_w, *ln1_b, *conv_w, *conv_b, *ln2_w, *ln2_b;
    const float *qkv_w, *qkv_b, *proj_w, *proj_b, *ln3_w, *ln3_b;
    const float *fc1_w, *fc1_b, *fc2_w, *fc2_b;
};

// Punteros de la capa l sobre cualquier copia del búfer: la del host o, en la etapa 4, la de la GPU.
LayerWeights layer_weights(const WeightsLayout& layout, const float* base, int l);

// Cabecera de weights.bin.
constexpr char kWeightsMagic[4] = {'T', 'L', 'L', 'M'};
constexpr unsigned kWeightsVersion = 1;
constexpr std::size_t kWeightsHeaderBytes = 4 + 4 + 7 * 4;

class ModelWeights {
public:
    // Lee y valida weights.bin. Lanza std::runtime_error con el archivo y el motivo si:
    // la firma o la versión no coinciden, la configuración es incoherente, el tamaño no es
    // exactamente 36 + 4 × parámetros (truncado o con bytes de sobra) o algún peso es NaN o Inf.
    static ModelWeights load(const std::string& path);

    // Pesos ya en memoria (pruebas y modelos sintéticos), con las mismas validaciones que load:
    // configuración coherente, exactamente num_parameters() floats y ningún NaN o Inf.
    // Lanza std::runtime_error si algo no cuadra.
    static ModelWeights from_data(const ModelConfig& config, const std::vector<float>& data);

    const ModelConfig& config() const { return config_; }
    const WeightsLayout& layout() const { return layout_; }

    const float* data() const { return storage_.data(); }  // todo el búfer, en el orden del archivo
    std::size_t num_floats() const { return storage_.numel(); }
    std::size_t bytes() const { return storage_.bytes(); }

    const float* tok_emb() const { return data() + layout_.tok_emb(); }
    const float* pos_emb() const { return data() + layout_.pos_emb(); }
    const float* ln_f_w() const { return data() + layout_.ln_f_w(); }
    const float* ln_f_b() const { return data() + layout_.ln_f_b(); }
    LayerWeights layer(int l) const { return layer_weights(layout_, data(), l); }

private:
    ModelWeights(ModelConfig config, Tensor<float> storage);
    // Mensaje con el primer peso NaN o Inf, o vacío si no hay ninguno.
    static std::string first_non_finite(const ModelWeights& w);

    ModelConfig config_;
    WeightsLayout layout_;
    Tensor<float> storage_;
};

}  // namespace tinyllm::engine
