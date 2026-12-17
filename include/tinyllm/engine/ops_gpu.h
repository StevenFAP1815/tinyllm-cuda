#pragma once

#include <cstddef>

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/engine/ops.h"

namespace tinyllm::engine::gpu {

using cpu::AttentionShape;

void embed(const int* tokens, int n, int first_pos, const float* tok_emb, int vocab_size, const float* pos_emb,
           int max_positions, int d, float* x, cudaStream_t stream = nullptr);

void layernorm(const float* x, const float* w, const float* b, float* y, int rows, int d, float eps,
               cudaStream_t stream = nullptr);

void linear(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
            cudaStream_t stream = nullptr);
void linear_naive(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                  cudaStream_t stream = nullptr);
void linear_warp(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                 cudaStream_t stream = nullptr);
void linear_tiled(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                  cudaStream_t stream = nullptr);
void linear_tiled4x4(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                     cudaStream_t stream = nullptr);
constexpr int kTiledMinRowsLargeW = 32;
constexpr int kTiledMinRowsSmallW = 128;
bool linear_uses_tiles(int rows, int in, int out);
constexpr std::size_t kT4L2CacheBytes = 4u << 20;
std::size_t l2_cache_bytes();

void gelu(float* x, std::size_t n, cudaStream_t stream = nullptr);

void add(float* x, const float* y, std::size_t n, cudaStream_t stream = nullptr);

void causal_conv1d(const float* x, const float* history, const float* w, const float* b, float* y, int rows, int d,
                   int width, cudaStream_t stream = nullptr);

void update_conv_history(float* history, const float* x, int rows, int d, int width, cudaStream_t stream = nullptr);

void store_kv(const float* qkv, int rows, int d, float* k_cache, float* v_cache, int first_pos,
              cudaStream_t stream = nullptr);

constexpr int kMaxAttentionKeys = 8192;
constexpr int kAttentionSplitKeys = 32;
constexpr int kAttentionSplitMaxQueries = 8;
inline bool attention_uses_split(const AttentionShape& s) { return s.n_queries <= kAttentionSplitMaxQueries; }
std::size_t attention_split_workspace_floats(int n_queries, int n_heads, int head_dim, int max_visible_keys);

void attention(const float* q, int q_stride, const float* k, const float* v, int kv_stride, float* out,
               int out_stride, const AttentionShape& shape, float* workspace, std::size_t workspace_floats,
               cudaStream_t stream = nullptr);
void attention_naive(const float* q, int q_stride, const float* k, const float* v, int kv_stride, float* out,
                     int out_stride, const AttentionShape& shape, cudaStream_t stream = nullptr);
void attention_split(const float* q, int q_stride, const float* k, const float* v, int kv_stride, float* out,
                     int out_stride, const AttentionShape& shape, float* workspace, std::size_t workspace_floats,
                     cudaStream_t stream = nullptr);

void embed_rows(const int* tokens, const int* pos, int rows, const float* tok_emb, int vocab_size, const float* pos_emb,
                int d, float* x, cudaStream_t stream = nullptr);
void causal_conv1d_rows(const float* x, const float* const* history, const float* w, const float* b, float* y, int rows,
                        int d, int width, cudaStream_t stream = nullptr);
void update_conv_history_rows(float* const* history, const float* x, int rows, int d, int width,
                              cudaStream_t stream = nullptr);
void store_kv_rows(const float* qkv, int rows, int d, float* const* k_cache, float* const* v_cache, const int* pos,
                   cudaStream_t stream = nullptr);
void attention_rows(const float* q, int q_stride, const float* const* k, const float* const* v, int kv_stride,
                    float* out, int out_stride, const int* pos, int rows, int n_heads, int head_dim, int window,
                    int max_pos, float* workspace, std::size_t workspace_floats, cudaStream_t stream = nullptr);

bool available();

}
