#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/engine/ops_gpu.h"

namespace tinyllm::engine::gpu {

namespace {

constexpr unsigned int kBlock = 256;
constexpr unsigned int kAttentionBlock = 128;

void require(bool ok, const char* op, const std::string& what) {
    if (!ok) throw std::invalid_argument(std::string(op) + " (GPU): " + what);
}

void check_launch(const char* op) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(op) + " (GPU): " + cuda_compat::error_string(err));
    }
}

unsigned int blocks_for(std::size_t n, unsigned int block) {
    return static_cast<unsigned int>((n + block - 1) / block);
}

__device__ float block_reduce_sum(float value, float* buffer) {
    buffer[threadIdx.x] = value;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) buffer[threadIdx.x] += buffer[threadIdx.x + stride];
        __syncthreads();
    }
    const float total = buffer[0];
    __syncthreads();
    return total;
}

__device__ float block_reduce_max(float value, float* buffer) {
    buffer[threadIdx.x] = value;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) buffer[threadIdx.x] = fmaxf(buffer[threadIdx.x], buffer[threadIdx.x + stride]);
        __syncthreads();
    }
    const float result = buffer[0];
    __syncthreads();
    return result;
}

__global__ void embed_kernel(const int* tokens, int n, int first_pos, const float* tok_emb, int vocab_size,
                             const float* pos_emb, int d, float* x) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(n) * d) {
        const int i = static_cast<int>(idx / d);
        const int c = static_cast<int>(idx % d);
        const int t = tokens[i];
        if (t >= 0 && t < vocab_size) {
            x[idx] = tok_emb[static_cast<std::size_t>(t) * d + c] + pos_emb[static_cast<std::size_t>(first_pos + i) * d + c];
        } else {
            x[idx] = NAN;
        }
    }
}

__global__ void gelu_kernel(float* x, std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float kInvSqrt2 = 0.70710678118654752f;
        const float v = x[idx];
        x[idx] = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    }
}

__global__ void add_kernel(float* x, const float* y, std::size_t n) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] += y[idx];
}

__global__ void causal_conv1d_kernel(const float* x, const float* history, const float* w, const float* b, float* y,
                                     int rows, int d, int width) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(rows) * d) {
        const int t = static_cast<int>(idx / d);
        const int c = static_cast<int>(idx % d);
        const int past = width - 1;
        float acc = b[c];
        for (int j = 0; j < width; ++j) {
            const int src = t - past + j;
            float v = 0.0f;
            if (src >= 0) {
                v = x[static_cast<std::size_t>(src) * d + c];
            } else if (history != nullptr) {
                v = history[static_cast<std::size_t>(past + src) * d + c];
            }
            acc += w[static_cast<std::size_t>(c) * width + j] * v;
        }
        y[idx] = acc;
    }
}

__global__ void layernorm_kernel(const float* x, const float* w, const float* b, float* y, int d, float eps) {
    __shared__ float buffer[kBlock];
    const std::size_t row = blockIdx.x;
    const float* xr = x + row * d;
    float* yr = y + row * d;

    float partial = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) partial += xr[c];
    const float mean = block_reduce_sum(partial, buffer) / static_cast<float>(d);

    partial = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        const float dx = xr[c] - mean;
        partial += dx * dx;
    }
    const float var = block_reduce_sum(partial, buffer) / static_cast<float>(d);
    const float inv_std = 1.0f / sqrtf(var + eps);

    for (int c = threadIdx.x; c < d; c += blockDim.x) yr[c] = (xr[c] - mean) * inv_std * w[c] + b[c];
}

__global__ void linear_naive_kernel(const float* x, const float* W, const float* bias, float* y, int rows, int in,
                                    int out) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(rows) * out) {
        const std::size_t r = idx / out;
        const std::size_t o = idx % out;
        const float* xr = x + r * in;
        const float* wo = W + o * in;
        float acc = 0.0f;
        for (int k = 0; k < in; ++k) acc += xr[k] * wo[k];
        y[idx] = bias != nullptr ? acc + bias[o] : acc;
    }
}

constexpr unsigned int kWarpsPerBlock = kBlock / 32;
__global__ void linear_warp_kernel(const float* x, const float* W, const float* bias, float* y, int rows, int in,
                                   int out) {
    const unsigned int lane = threadIdx.x % 32;
    const std::size_t warp = static_cast<std::size_t>(blockIdx.x) * kWarpsPerBlock + threadIdx.x / 32;
    const bool valid = warp < static_cast<std::size_t>(rows) * out;
    const std::size_t r = valid ? warp % rows : 0;
    const std::size_t o = valid ? warp / rows : 0;
    float acc = 0.0f;
    if (valid) {
        const float* xr = x + r * in;
        const float* wo = W + o * in;
        for (int k = static_cast<int>(lane); k < in; k += 32) acc += xr[k] * wo[k];
    }
    for (int offset = 16; offset > 0; offset /= 2) acc += __shfl_down_sync(0xffffffffu, acc, offset);
    if (valid && lane == 0) y[r * out + o] = bias != nullptr ? acc + bias[o] : acc;
}

constexpr int kTile = 32;
__global__ void linear_tiled_kernel(const float* x, const float* W, const float* bias, float* y, int rows, int in,
                                    int out) {
    __shared__ float xs[kTile][kTile + 1];
    __shared__ float ws[kTile][kTile + 1];

    const int tiles_n = (out + kTile - 1) / kTile;
    const int row0 = static_cast<int>(blockIdx.x) / tiles_n * kTile;
    const int col0 = static_cast<int>(blockIdx.x) % tiles_n * kTile;
    const int tx = static_cast<int>(threadIdx.x) % kTile;
    const int ty = static_cast<int>(threadIdx.x) / kTile;
    const int r = row0 + ty;
    const int o = col0 + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < in; k0 += kTile) {
        const int k = k0 + tx;
        const int wr = col0 + ty;
        xs[ty][tx] = (r < rows && k < in) ? x[static_cast<std::size_t>(r) * in + k] : 0.0f;
        ws[ty][tx] = (wr < out && k < in) ? W[static_cast<std::size_t>(wr) * in + k] : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < kTile; ++kk) acc += xs[ty][kk] * ws[tx][kk];
        __syncthreads();
    }
    if (r < rows && o < out) y[static_cast<std::size_t>(r) * out + o] = bias != nullptr ? acc + bias[o] : acc;
}

constexpr int kTile4 = 64;
constexpr int kTileK4 = 16;
constexpr int kThreads4 = 256;
__global__ void linear_tiled4x4_kernel(const float* x, const float* W, const float* bias, float* y, int rows, int in,
                                       int out) {
    __shared__ float xs[kTileK4][kTile4 + 1];
    __shared__ float ws[kTileK4][kTile4 + 1];

    const int tiles_n = (out + kTile4 - 1) / kTile4;
    const int row0 = static_cast<int>(blockIdx.x) / tiles_n * kTile4;
    const int col0 = static_cast<int>(blockIdx.x) % tiles_n * kTile4;
    const int t = static_cast<int>(threadIdx.x);
    const int tx = t % 16;
    const int ty = t / 16;

    float acc[4][4] = {};
    for (int k0 = 0; k0 < in; k0 += kTileK4) {
        for (int l = 0; l < 4; ++l) {
            const int e = t + kThreads4 * l;
            const int m = e / kTileK4;
            const int kk = e % kTileK4;
            const int k = k0 + kk;
            const int xr = row0 + m;
            const int wr = col0 + m;
            xs[kk][m] = (xr < rows && k < in) ? x[static_cast<std::size_t>(xr) * in + k] : 0.0f;
            ws[kk][m] = (wr < out && k < in) ? W[static_cast<std::size_t>(wr) * in + k] : 0.0f;
        }
        __syncthreads();
        for (int kk = 0; kk < kTileK4; ++kk) {
            float a[4], b[4];
            for (int i = 0; i < 4; ++i) a[i] = xs[kk][ty + 16 * i];
            for (int j = 0; j < 4; ++j) b[j] = ws[kk][tx + 16 * j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        const int r = row0 + ty + 16 * i;
        for (int j = 0; j < 4; ++j) {
            const int o = col0 + tx + 16 * j;
            if (r < rows && o < out)
                y[static_cast<std::size_t>(r) * out + o] = bias != nullptr ? acc[i][j] + bias[o] : acc[i][j];
        }
    }
}

__global__ void update_conv_history_kernel(float* history, const float* x, int rows, int d, int past) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c < d) {
        for (int r = 0; r < past; ++r) {
            const int s = rows + r;
            const float v = s < past ? history[static_cast<std::size_t>(s) * d + c] : x[static_cast<std::size_t>(s - past) * d + c];
            history[static_cast<std::size_t>(r) * d + c] = v;
        }
    }
}

__global__ void store_kv_kernel(const float* qkv, int rows, int d, float* k_cache, float* v_cache, int first_pos) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(rows) * d) {
        const std::size_t i = idx / d, c = idx % d;
        const float* row = qkv + i * 3 * d;
        const std::size_t dst = (static_cast<std::size_t>(first_pos) + i) * d + c;
        k_cache[dst] = row[d + c];
        v_cache[dst] = row[2 * d + c];
    }
}

__global__ void attention_kernel(const float* q, int q_stride, const float* k, const float* v, int kv_stride,
                                 float* out, int out_stride, int n_heads, int head_dim, int first_query_pos,
                                 int window, float scale) {
    TINYLLM_DYNAMIC_SHARED(float, scores);
    __shared__ float buffer[kAttentionBlock];

    const int i = static_cast<int>(blockIdx.x) / n_heads;
    const int h = static_cast<int>(blockIdx.x) % n_heads;
    const int pos = first_query_pos + i;
    const int first_key = window > 0 ? max(0, pos - window + 1) : 0;
    const int n_visible = pos - first_key + 1;
    const float* qi = q + static_cast<std::size_t>(i) * q_stride + h * head_dim;

    float local_max = -INFINITY;
    for (int s = threadIdx.x; s < n_visible; s += blockDim.x) {
        const float* kj = k + static_cast<std::size_t>(first_key + s) * kv_stride + h * head_dim;
        float dot = 0.0f;
        for (int e = 0; e < head_dim; ++e) dot += qi[e] * kj[e];
        scores[s] = dot * scale;
        local_max = fmaxf(local_max, scores[s]);
    }
    const float max_score = block_reduce_max(local_max, buffer);

    float local_sum = 0.0f;
    for (int s = threadIdx.x; s < n_visible; s += blockDim.x) {
        scores[s] = expf(scores[s] - max_score);
        local_sum += scores[s];
    }
    const float total = block_reduce_sum(local_sum, buffer);

    for (int e = threadIdx.x; e < head_dim; e += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_visible; ++s) {
            const float p = scores[s] / total;
            acc += p * v[static_cast<std::size_t>(first_key + s) * kv_stride + h * head_dim + e];
        }
        out[static_cast<std::size_t>(i) * out_stride + h * head_dim + e] = acc;
    }
}

constexpr int kMaxColsPerLane = 4;

__device__ void attention_split_chunk(const float* qi, const float* k, const float* v, int kv_stride, int h,
                                      int head_dim, int first_key, int n_visible, int split, float scale, float* out) {
    const int lane = static_cast<int>(threadIdx.x);
    const int begin = split * kAttentionSplitKeys;
    const int end = min(begin + kAttentionSplitKeys, n_visible);
    float qr[kMaxColsPerLane], o[kMaxColsPerLane];
    for (int c = 0; c < kMaxColsPerLane; ++c) {
        const int e = lane + 32 * c;
        qr[c] = e < head_dim ? qi[h * head_dim + e] : 0.0f;
        o[c] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int s = begin; s < end; ++s) {
        const std::size_t row = static_cast<std::size_t>(first_key + s) * kv_stride + h * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < kMaxColsPerLane; ++c) {
            const int e = lane + 32 * c;
            if (e < head_dim) dot += qr[c] * k[row + e];
        }
        for (int offset = 16; offset > 0; offset /= 2) dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        const float score = dot * scale;
        const float m_new = fmaxf(m, score);
        const float corr = expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * corr + p;
        for (int c = 0; c < kMaxColsPerLane; ++c) {
            const int e = lane + 32 * c;
            if (e < head_dim) o[c] = o[c] * corr + p * v[row + e];
        }
        m = m_new;
    }
    for (int c = 0; c < kMaxColsPerLane; ++c) {
        const int e = lane + 32 * c;
        if (e < head_dim) out[e] = o[c];
    }
    if (lane == 0) {
        out[head_dim] = m;
        out[head_dim + 1] = l;
    }
}

__global__ void attention_split_kernel(const float* q, int q_stride, const float* k, const float* v, int kv_stride,
                                       float* partial, int n_heads, int head_dim, int first_query_pos, int window,
                                       float scale, int n_splits) {
    const int split = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int i = qh / n_heads, h = qh % n_heads;
    const int pos = first_query_pos + i;
    const int first_key = window > 0 ? max(0, pos - window + 1) : 0;
    attention_split_chunk(q + static_cast<std::size_t>(i) * q_stride, k, v, kv_stride, h, head_dim, first_key,
                          pos - first_key + 1, split, scale,
                          partial + (static_cast<std::size_t>(qh) * n_splits + split) * (head_dim + 2));
}

__global__ void attention_rows_split_kernel(const float* q, int q_stride, const float* const* k,
                                            const float* const* v, int kv_stride, const int* pos, float* partial,
                                            int n_heads, int head_dim, int window, float scale, int n_splits) {
    const int split = static_cast<int>(blockIdx.x);
    const int qh = static_cast<int>(blockIdx.y);
    const int i = qh / n_heads, h = qh % n_heads;
    const int p = pos[i];
    const int first_key = window > 0 ? max(0, p - window + 1) : 0;
    attention_split_chunk(q + static_cast<std::size_t>(i) * q_stride, k[i], v[i], kv_stride, h, head_dim, first_key,
                          p - first_key + 1, split, scale,
                          partial + (static_cast<std::size_t>(qh) * n_splits + split) * (head_dim + 2));
}

__global__ void embed_rows_kernel(const int* tokens, const int* pos, int rows, const float* tok_emb, int vocab_size,
                                  const float* pos_emb, int d, float* x) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(rows) * d) {
        const std::size_t i = idx / d, c = idx % d;
        const int t = tokens[i];
        x[idx] = (t >= 0 && t < vocab_size) ? tok_emb[static_cast<std::size_t>(t) * d + c] +
                                                   pos_emb[static_cast<std::size_t>(pos[i]) * d + c]
                                             : NAN;
    }
}

__global__ void conv_rows_kernel(const float* x, const float* const* history, const float* w, const float* b,
                                 float* y, int rows, int d, int width) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(rows) * d) {
        const std::size_t i = idx / d;
        const int c = static_cast<int>(idx % d);
        float acc = b[c];
        for (int j = 0; j < width; ++j) {
            const float val = j < width - 1 ? history[i][static_cast<std::size_t>(j) * d + c] : x[idx];
            acc += w[static_cast<std::size_t>(c) * width + j] * val;
        }
        y[idx] = acc;
    }
}

__global__ void update_history_rows_kernel(float* const* history, const float* x, int rows, int d, int width) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(rows) * d && width > 1) {
        const std::size_t i = idx / d, c = idx % d;
        float* h = history[i];
        for (int r = 0; r + 1 < width - 1; ++r) h[static_cast<std::size_t>(r) * d + c] = h[static_cast<std::size_t>(r + 1) * d + c];
        h[static_cast<std::size_t>(width - 2) * d + c] = x[idx];
    }
}

__global__ void store_kv_rows_kernel(const float* qkv, int rows, int d, float* const* k_cache, float* const* v_cache,
                                     const int* pos) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(rows) * d) {
        const std::size_t i = idx / d, c = idx % d;
        const float* row = qkv + i * 3 * d;
        const std::size_t dst = static_cast<std::size_t>(pos[i]) * d + c;
        k_cache[i][dst] = row[d + c];
        v_cache[i][dst] = row[2 * d + c];
    }
}
__global__ void attention_combine_kernel(const float* partial, float* out, int out_stride, int n_heads, int head_dim,
                                         int n_splits) {
    const int qh = static_cast<int>(blockIdx.x);
    const int i = qh / n_heads, h = qh % n_heads;
    const float* base = partial + static_cast<std::size_t>(qh) * n_splits * (head_dim + 2);
    float M = -INFINITY;
    for (int s = 0; s < n_splits; ++s) M = fmaxf(M, base[s * (head_dim + 2) + head_dim]);
    for (int e = static_cast<int>(threadIdx.x); e < head_dim; e += static_cast<int>(blockDim.x)) {
        float L = 0.0f, acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float* ps = base + s * (head_dim + 2);
            const float w = expf(ps[head_dim] - M);
            L += w * ps[head_dim + 1];
            acc += w * ps[e];
        }
        out[static_cast<std::size_t>(i) * out_stride + h * head_dim + e] = acc / L;
    }
}

}

void embed(const int* tokens, int n, int first_pos, const float* tok_emb, int vocab_size, const float* pos_emb,
           int max_positions, int d, float* x, cudaStream_t stream) {
    require(n >= 0 && d > 0 && first_pos >= 0 && vocab_size > 0, "embed", "dimensiones inválidas");
    require(first_pos + n <= max_positions, "embed",
            "la posición " + std::to_string(first_pos + n - 1) + " supera el contexto " +
                std::to_string(max_positions));
    const std::size_t total = static_cast<std::size_t>(n) * d;
    if (total == 0) return;
    TINYLLM_LAUNCH(embed_kernel, dim3(blocks_for(total, kBlock)), dim3(kBlock), 0, stream, tokens, n, first_pos,
                   tok_emb, vocab_size, pos_emb, d, x);
    check_launch("embed");
}

void layernorm(const float* x, const float* w, const float* b, float* y, int rows, int d, float eps,
               cudaStream_t stream) {
    require(rows >= 0 && d > 0, "layernorm", "dimensiones inválidas");
    if (rows == 0) return;
    TINYLLM_LAUNCH(layernorm_kernel, dim3(static_cast<unsigned int>(rows)), dim3(kBlock), 0, stream, x, w, b, y, d,
                   eps);
    check_launch("layernorm");
}

void linear_naive(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                  cudaStream_t stream) {
    require(rows >= 0 && in > 0 && out > 0, "linear_naive", "dimensiones inválidas");
    const std::size_t total = static_cast<std::size_t>(rows) * out;
    if (total == 0) return;
    TINYLLM_LAUNCH(linear_naive_kernel, dim3(blocks_for(total, kBlock)), dim3(kBlock), 0, stream, x, W, bias, y,
                   rows, in, out);
    check_launch("linear_naive");
}

void linear_warp(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                 cudaStream_t stream) {
    require(rows >= 0 && in > 0 && out > 0, "linear_warp", "dimensiones inválidas");
    const std::size_t total = static_cast<std::size_t>(rows) * out;
    if (total == 0) return;
    TINYLLM_LAUNCH(linear_warp_kernel, dim3(blocks_for(total, kWarpsPerBlock)), dim3(kBlock), 0, stream, x, W, bias,
                   y, rows, in, out);
    check_launch("linear_warp");
}

unsigned int tiles_for(int rows, int out, int tile) {
    return static_cast<unsigned int>((rows + tile - 1) / tile) * static_cast<unsigned int>((out + tile - 1) / tile);
}

void linear_tiled(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                  cudaStream_t stream) {
    require(rows >= 0 && in > 0 && out > 0, "linear_tiled", "dimensiones inválidas");
    if (rows == 0) return;
    TINYLLM_LAUNCH(linear_tiled_kernel, dim3(tiles_for(rows, out, kTile)), dim3(kTile * kTile), 0, stream, x, W,
                   bias, y, rows, in, out);
    check_launch("linear_tiled");
}

void linear_tiled4x4(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                     cudaStream_t stream) {
    require(rows >= 0 && in > 0 && out > 0, "linear_tiled4x4", "dimensiones inválidas");
    if (rows == 0) return;
    TINYLLM_LAUNCH(linear_tiled4x4_kernel, dim3(tiles_for(rows, out, kTile4)), dim3(kThreads4), 0, stream, x, W,
                   bias, y, rows, in, out);
    check_launch("linear_tiled4x4");
}

std::size_t l2_cache_bytes() {
#if TINYLLM_CUDA_EMULATED
    return kT4L2CacheBytes;
#else
    static const std::size_t bytes = [] {
        int device = 0, value = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&value, cudaDevAttrL2CacheSize, device) != cudaSuccess || value <= 0) {
            cudaGetLastError();
            return kT4L2CacheBytes;
        }
        return static_cast<std::size_t>(value);
    }();
    return bytes;
#endif
}

bool linear_uses_tiles(int rows, int in, int out) {
    const std::size_t w_bytes = static_cast<std::size_t>(in) * static_cast<std::size_t>(out) * sizeof(float);
    const int min_rows = w_bytes > l2_cache_bytes() / 2 ? kTiledMinRowsLargeW : kTiledMinRowsSmallW;
    return rows >= min_rows;
}

void linear(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
            cudaStream_t stream) {
    if (linear_uses_tiles(rows, in, out))
        linear_tiled4x4(x, W, bias, y, rows, in, out, stream);
    else
        linear_warp(x, W, bias, y, rows, in, out, stream);
}

void gelu(float* x, std::size_t n, cudaStream_t stream) {
    if (n == 0) return;
    TINYLLM_LAUNCH(gelu_kernel, dim3(blocks_for(n, kBlock)), dim3(kBlock), 0, stream, x, n);
    check_launch("gelu");
}

void add(float* x, const float* y, std::size_t n, cudaStream_t stream) {
    if (n == 0) return;
    TINYLLM_LAUNCH(add_kernel, dim3(blocks_for(n, kBlock)), dim3(kBlock), 0, stream, x, y, n);
    check_launch("add");
}

void causal_conv1d(const float* x, const float* history, const float* w, const float* b, float* y, int rows, int d,
                   int width, cudaStream_t stream) {
    require(rows >= 0 && d > 0 && width > 0, "causal_conv1d", "dimensiones inválidas");
    const std::size_t total = static_cast<std::size_t>(rows) * d;
    if (total == 0) return;
    TINYLLM_LAUNCH(causal_conv1d_kernel, dim3(blocks_for(total, kBlock)), dim3(kBlock), 0, stream, x, history, w, b,
                   y, rows, d, width);
    check_launch("causal_conv1d");
}

void update_conv_history(float* history, const float* x, int rows, int d, int width, cudaStream_t stream) {
    require(rows >= 1 && d > 0 && width > 0, "update_conv_history", "dimensiones inválidas");
    if (width == 1) return;
    TINYLLM_LAUNCH(update_conv_history_kernel, dim3(blocks_for(static_cast<std::size_t>(d), kBlock)), dim3(kBlock), 0,
                   stream, history, x, rows, d, width - 1);
    check_launch("update_conv_history");
}

void store_kv(const float* qkv, int rows, int d, float* k_cache, float* v_cache, int first_pos, cudaStream_t stream) {
    require(rows >= 0 && d > 0 && first_pos >= 0, "store_kv", "dimensiones inválidas");
    const std::size_t total = static_cast<std::size_t>(rows) * d;
    if (total == 0) return;
    TINYLLM_LAUNCH(store_kv_kernel, dim3(blocks_for(total, kBlock)), dim3(kBlock), 0, stream, qkv, rows, d, k_cache,
                   v_cache, first_pos);
    check_launch("store_kv");
}

namespace {

int validate_attention(const AttentionShape& s, int q_stride, int kv_stride, int out_stride) {
    require(s.n_queries >= 0 && s.n_heads > 0 && s.head_dim > 0 && s.first_query_pos >= 0 && s.window >= 0,
            "attention", "dimensiones inválidas");
    require(s.first_query_pos + s.n_queries <= s.n_keys, "attention",
            "las consultas llegan a la posición " + std::to_string(s.first_query_pos + s.n_queries - 1) +
                " pero solo hay " + std::to_string(s.n_keys) + " claves");
    const int width = s.n_heads * s.head_dim;
    require(q_stride >= width && kv_stride >= width && out_stride >= width, "attention",
            "un paso entre filas es menor que n_heads · head_dim");
    return s.window > 0 ? std::min(s.window, s.n_keys) : s.n_keys;
}

int split_count(int max_visible) { return (max_visible + kAttentionSplitKeys - 1) / kAttentionSplitKeys; }

}

std::size_t attention_split_workspace_floats(int n_queries, int n_heads, int head_dim, int max_visible_keys) {
    return static_cast<std::size_t>(n_queries) * n_heads * split_count(max_visible_keys) * (head_dim + 2);
}

void attention_split(const float* q, int q_stride, const float* k, const float* v, int kv_stride, float* out,
                     int out_stride, const AttentionShape& s, float* workspace, std::size_t workspace_floats,
                     cudaStream_t stream) {
    const int max_visible = validate_attention(s, q_stride, kv_stride, out_stride);
    require(s.head_dim <= 32 * kMaxColsPerLane, "attention_split",
            "head_dim " + std::to_string(s.head_dim) + " supera " + std::to_string(32 * kMaxColsPerLane));
    const std::size_t needed = attention_split_workspace_floats(s.n_queries, s.n_heads, s.head_dim, max_visible);
    require(workspace != nullptr && workspace_floats >= needed, "attention_split",
            "el búfer de trabajo tiene " + std::to_string(workspace_floats) + " floats y hacen falta " +
                std::to_string(needed));
    if (s.n_queries == 0) return;

    const float scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
    const int n_splits = split_count(max_visible);
    const unsigned int pairs = static_cast<unsigned int>(s.n_queries) * static_cast<unsigned int>(s.n_heads);
    TINYLLM_LAUNCH(attention_split_kernel, dim3(static_cast<unsigned int>(n_splits), pairs), dim3(32), 0, stream, q,
                   q_stride, k, v, kv_stride, workspace, s.n_heads, s.head_dim, s.first_query_pos, s.window, scale,
                   n_splits);
    check_launch("attention_split");
    const unsigned int combine_threads = static_cast<unsigned int>(std::min(128, (s.head_dim + 31) / 32 * 32));
    TINYLLM_LAUNCH(attention_combine_kernel, dim3(pairs), dim3(combine_threads), 0, stream, workspace, out,
                   out_stride, s.n_heads, s.head_dim, n_splits);
    check_launch("attention_combine");
}

void attention(const float* q, int q_stride, const float* k, const float* v, int kv_stride, float* out,
               int out_stride, const AttentionShape& s, float* workspace, std::size_t workspace_floats,
               cudaStream_t stream) {
    if (attention_uses_split(s)) {
        attention_split(q, q_stride, k, v, kv_stride, out, out_stride, s, workspace, workspace_floats, stream);
    } else {
        attention_naive(q, q_stride, k, v, kv_stride, out, out_stride, s, stream);
    }
}

void attention_naive(const float* q, int q_stride, const float* k, const float* v, int kv_stride, float* out,
                     int out_stride, const AttentionShape& s, cudaStream_t stream) {
    const int max_visible = validate_attention(s, q_stride, kv_stride, out_stride);
    require(max_visible <= kMaxAttentionKeys, "attention",
            std::to_string(max_visible) + " claves visibles no caben en memoria compartida (máximo " +
                std::to_string(kMaxAttentionKeys) + ")");
    if (s.n_queries == 0) return;

    const float scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
    const std::size_t shared_bytes = static_cast<std::size_t>(max_visible) * sizeof(float);
    const unsigned int blocks = static_cast<unsigned int>(s.n_queries) * static_cast<unsigned int>(s.n_heads);
    TINYLLM_LAUNCH(attention_kernel, dim3(blocks), dim3(kAttentionBlock), shared_bytes, stream, q, q_stride, k, v,
                   kv_stride, out, out_stride, s.n_heads, s.head_dim, s.first_query_pos, s.window, scale);
    check_launch("attention");
}

void embed_rows(const int* tokens, const int* pos, int rows, const float* tok_emb, int vocab_size, const float* pos_emb,
                int d, float* x, cudaStream_t stream) {
    require(rows >= 0 && d > 0 && vocab_size > 0, "embed_rows", "dimensiones inválidas");
    const std::size_t total = static_cast<std::size_t>(rows) * d;
    if (total == 0) return;
    TINYLLM_LAUNCH(embed_rows_kernel, dim3(blocks_for(total, kBlock)), dim3(kBlock), 0, stream, tokens, pos, rows,
                   tok_emb, vocab_size, pos_emb, d, x);
    check_launch("embed_rows");
}

void causal_conv1d_rows(const float* x, const float* const* history, const float* w, const float* b, float* y, int rows,
                        int d, int width, cudaStream_t stream) {
    require(rows >= 0 && d > 0 && width > 0, "causal_conv1d_rows", "dimensiones inválidas");
    const std::size_t total = static_cast<std::size_t>(rows) * d;
    if (total == 0) return;
    TINYLLM_LAUNCH(conv_rows_kernel, dim3(blocks_for(total, kBlock)), dim3(kBlock), 0, stream, x, history, w, b, y,
                   rows, d, width);
    check_launch("causal_conv1d_rows");
}

void update_conv_history_rows(float* const* history, const float* x, int rows, int d, int width, cudaStream_t stream) {
    require(rows >= 0 && d > 0 && width > 0, "update_conv_history_rows", "dimensiones inválidas");
    const std::size_t total = static_cast<std::size_t>(rows) * d;
    if (total == 0 || width == 1) return;
    TINYLLM_LAUNCH(update_history_rows_kernel, dim3(blocks_for(total, kBlock)), dim3(kBlock), 0, stream, history, x,
                   rows, d, width);
    check_launch("update_conv_history_rows");
}

void store_kv_rows(const float* qkv, int rows, int d, float* const* k_cache, float* const* v_cache, const int* pos,
                   cudaStream_t stream) {
    require(rows >= 0 && d > 0, "store_kv_rows", "dimensiones inválidas");
    const std::size_t total = static_cast<std::size_t>(rows) * d;
    if (total == 0) return;
    TINYLLM_LAUNCH(store_kv_rows_kernel, dim3(blocks_for(total, kBlock)), dim3(kBlock), 0, stream, qkv, rows, d,
                   k_cache, v_cache, pos);
    check_launch("store_kv_rows");
}

void attention_rows(const float* q, int q_stride, const float* const* k, const float* const* v, int kv_stride,
                    float* out, int out_stride, const int* pos, int rows, int n_heads, int head_dim, int window,
                    int max_pos, float* workspace, std::size_t workspace_floats, cudaStream_t stream) {
    require(rows >= 0 && n_heads > 0 && head_dim > 0 && window >= 0 && max_pos >= 0, "attention_rows",
            "dimensiones inválidas");
    require(head_dim <= 32 * kMaxColsPerLane, "attention_rows", "head_dim supera " + std::to_string(32 * kMaxColsPerLane));
    const int width = n_heads * head_dim;
    require(q_stride >= width && kv_stride >= width && out_stride >= width, "attention_rows",
            "un paso entre filas es menor que n_heads · head_dim");
    const int max_visible = window > 0 ? std::min(window, max_pos + 1) : max_pos + 1;
    const std::size_t needed = attention_split_workspace_floats(rows, n_heads, head_dim, max_visible);
    require(workspace != nullptr && workspace_floats >= needed, "attention_rows",
            "el búfer de trabajo tiene " + std::to_string(workspace_floats) + " floats y hacen falta " +
                std::to_string(needed));
    if (rows == 0) return;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int n_splits = split_count(max_visible);
    const unsigned int pairs = static_cast<unsigned int>(rows) * static_cast<unsigned int>(n_heads);
    TINYLLM_LAUNCH(attention_rows_split_kernel, dim3(static_cast<unsigned int>(n_splits), pairs), dim3(32), 0, stream,
                   q, q_stride, k, v, kv_stride, pos, workspace, n_heads, head_dim, window, scale, n_splits);
    check_launch("attention_rows");
    const unsigned int combine_threads = static_cast<unsigned int>(std::min(128, (head_dim + 31) / 32 * 32));
    TINYLLM_LAUNCH(attention_combine_kernel, dim3(pairs), dim3(combine_threads), 0, stream, workspace, out, out_stride,
                   n_heads, head_dim, n_splits);
    check_launch("attention_combine");
}

bool available() { return cuda_compat::device_available(); }

}
