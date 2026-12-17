#pragma once

#include <cstddef>

namespace tinyllm {
class ThreadPool;
}

namespace tinyllm::engine::cpu {

void embed(const int* tokens, int n, int first_pos, const float* tok_emb, int vocab_size,
           const float* pos_emb, int max_positions, int d, float* x);

void layernorm(const float* x, const float* w, const float* b, float* y, int rows, int d, float eps);

void linear(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
            ThreadPool* pool = nullptr);

void linear_reference(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out);

void gelu(float* x, std::size_t n);

void add(float* x, const float* y, std::size_t n);

void causal_conv1d(const float* x, const float* history, const float* w, const float* b, float* y,
                   int rows, int d, int width);

void update_conv_history(float* history, const float* x, int rows, int d, int width);

void store_kv(const float* qkv, int rows, int d, float* k_cache, float* v_cache, int first_pos);

struct AttentionShape {
    int n_queries;
    int n_keys;
    int first_query_pos;
    int n_heads;
    int head_dim;
    int window;
};
void attention(const float* q, int q_stride, const float* k, const float* v, int kv_stride,
               float* out, int out_stride, const AttentionShape& shape, ThreadPool* pool = nullptr);

void embed_rows(const int* tokens, const int* pos, int rows, const float* tok_emb, int vocab_size,
                const float* pos_emb, int max_positions, int d, float* x);
void causal_conv1d_rows(const float* x, const float* const* history, const float* w, const float* b, float* y,
                        int rows, int d, int width);
void update_conv_history_rows(float* const* history, const float* x, int rows, int d, int width);
void store_kv_rows(const float* qkv, int rows, int d, float* const* k_cache, float* const* v_cache, const int* pos);
void attention_rows(const float* q, int q_stride, const float* const* k, const float* const* v, int kv_stride,
                    float* out, int out_stride, const int* pos, int rows, int n_heads, int head_dim, int window);

}
