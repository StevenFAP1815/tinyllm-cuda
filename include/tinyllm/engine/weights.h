#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "tinyllm/common/model_config.h"
#include "tinyllm/common/tensor.h"

namespace tinyllm::engine {

struct TensorSlot {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t offset = 0;
    std::size_t numel = 0;
};

struct LayerOffsets {
    std::size_t ln1_w, ln1_b;
    std::size_t conv_w, conv_b;
    std::size_t ln2_w, ln2_b;
    std::size_t qkv_w, qkv_b;
    std::size_t proj_w, proj_b;
    std::size_t ln3_w, ln3_b;
    std::size_t fc1_w, fc1_b;
    std::size_t fc2_w, fc2_b;
};

class WeightsLayout {
public:
    explicit WeightsLayout(const ModelConfig& config);

    const std::vector<TensorSlot>& tensors() const { return tensors_; }
    std::size_t total_floats() const { return total_; }

    std::size_t tok_emb() const { return tok_emb_; }
    std::size_t pos_emb() const { return pos_emb_; }
    const LayerOffsets& layer(int l) const { return layers_.at(static_cast<std::size_t>(l)); }
    std::size_t ln_f_w() const { return ln_f_w_; }
    std::size_t ln_f_b() const { return ln_f_b_; }

private:
    std::size_t add(std::string name, std::vector<std::size_t> shape);

    std::vector<TensorSlot> tensors_;
    std::vector<LayerOffsets> layers_;
    std::size_t total_ = 0;
    std::size_t tok_emb_ = 0, pos_emb_ = 0, ln_f_w_ = 0, ln_f_b_ = 0;
};

struct LayerWeights {
    const float *ln1_w, *ln1_b, *conv_w, *conv_b, *ln2_w, *ln2_b;
    const float *qkv_w, *qkv_b, *proj_w, *proj_b, *ln3_w, *ln3_b;
    const float *fc1_w, *fc1_b, *fc2_w, *fc2_b;
};

LayerWeights layer_weights(const WeightsLayout& layout, const float* base, int l);

constexpr char kWeightsMagic[4] = {'T', 'L', 'L', 'M'};
constexpr unsigned kWeightsVersion = 1;
constexpr std::size_t kWeightsHeaderBytes = 4 + 4 + 7 * 4;

class ModelWeights {
public:
    static ModelWeights load(const std::string& path);

    static ModelWeights from_data(const ModelConfig& config, const std::vector<float>& data);

    const ModelConfig& config() const { return config_; }
    const WeightsLayout& layout() const { return layout_; }

    const float* data() const { return storage_.data(); }
    std::size_t num_floats() const { return storage_.numel(); }
    std::size_t bytes() const { return storage_.bytes(); }

    const float* tok_emb() const { return data() + layout_.tok_emb(); }
    const float* pos_emb() const { return data() + layout_.pos_emb(); }
    const float* ln_f_w() const { return data() + layout_.ln_f_w(); }
    const float* ln_f_b() const { return data() + layout_.ln_f_b(); }
    LayerWeights layer(int l) const { return layer_weights(layout_, data(), l); }

private:
    ModelWeights(ModelConfig config, Tensor<float> storage);
    static std::string first_non_finite(const ModelWeights& w);

    ModelConfig config_;
    WeightsLayout layout_;
    Tensor<float> storage_;
};

}
