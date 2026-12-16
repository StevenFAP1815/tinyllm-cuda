#pragma once
// Operaciones del transformer en GPU (4.1, ADR-024; optimizaciones de la 4.3, ADR-026 y ADR-028).
//
// Mismas firmas y mismo significado que tinyllm::engine::cpu (ops.h), con dos diferencias:
//   - Todos los punteros a datos son de la GPU (DeviceBuffer::get()).
//   - Cada función lanza su kernel en `stream` y vuelve sin esperar: el resultado está listo
//     después de sincronizar (cudaStreamSynchronize o la siguiente copia al host).
// Así, el motor GPU de la 4.2 llama a las mismas funciones que CpuEngine, en el mismo orden.
//
// "Naive" quiere decir la versión correcta más directa, la base con la que se miden las
// optimizaciones de la 4.3; el reparto de cada kernel está explicado en ops_gpu.cu. La lineal
// tiene varias versiones (las naive se conservan para medir contra ellas, ADR-026).
// Argumentos fuera de rango: std::invalid_argument (antes de lanzar). Un lanzamiento fallido:
// std::runtime_error con el texto de CUDA.

#include <cstddef>

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/engine/ops.h"  // AttentionShape

namespace tinyllm::engine::gpu {

using cpu::AttentionShape;

// x[i] = tok_emb[tokens[i]] + pos_emb[first_pos + i]. tokens vive en la GPU, así que sus valores
// no se validan aquí (habría que copiarlos al host): un token fuera de [0, vocab_size) produce una
// fila de NaN en lugar de leer fuera del arreglo. El motor valida los tokens antes de subirlos.
void embed(const int* tokens, int n, int first_pos, const float* tok_emb, int vocab_size, const float* pos_emb,
           int max_positions, int d, float* x, cudaStream_t stream = nullptr);

// y = LayerNorm(x) · w + b por filas; x e y pueden ser el mismo búfer.
void layernorm(const float* x, const float* w, const float* b, float* y, int rows, int d, float eps,
               cudaStream_t stream = nullptr);

// y = x · Wᵀ + bias; bias puede ser nullptr; y no puede solapar a x. Elige la versión según la
// forma (linear_uses_tiles): el warp por salida con pocas filas y los mosaicos de 64 × 64 con
// muchas (ADR-026, ADR-028). Las de abajo son las versiones concretas, con el mismo resultado salvo el
// orden de las sumas y la FMA.
void linear(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
            cudaStream_t stream = nullptr);
// Naive (4.1): un hilo por salida; lee W sin coalescencia.
void linear_naive(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                  cudaStream_t stream = nullptr);
// Un warp por salida (4.3a): lectura coalescente y suma del warp con shuffles.
void linear_warp(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                 cudaStream_t stream = nullptr);
// Mosaicos de 32 × 32 en memoria compartida, una salida por hilo (4.3b).
void linear_tiled(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                  cudaStream_t stream = nullptr);
// Mosaicos de 64 × 64, 4 × 4 salidas por hilo con bloqueo en registros (4.3b).
void linear_tiled4x4(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
                     cudaStream_t stream = nullptr);
// ¿linear() usa los mosaicos con esta forma? Desde kTiledMinRowsSmallW filas si W (in · out floats)
// ocupa como mucho la mitad de la caché L2, y desde kTiledMinRowsLargeW si ocupa más. Umbrales del
// barrido de EXP-019; el de W grande, recalibrado en EXP-023 (32 en lugar de 16) después de que
// el warp por salida pasó a leer W una sola vez para todas las filas.
constexpr int kTiledMinRowsLargeW = 32;
constexpr int kTiledMinRowsSmallW = 128;
bool linear_uses_tiles(int rows, int in, int out);
// Tamaño de la caché L2 de la GPU actual (en la emulación, o si CUDA no lo informa: el de la T4).
constexpr std::size_t kT4L2CacheBytes = 4u << 20;  // 4 MB
std::size_t l2_cache_bytes();

// GELU exacta, en el sitio.
void gelu(float* x, std::size_t n, cudaStream_t stream = nullptr);

// x += y.
void add(float* x, const float* y, std::size_t n, cudaStream_t stream = nullptr);

// Convolución causal depthwise; history puede ser nullptr (ceros).
void causal_conv1d(const float* x, const float* history, const float* w, const float* b, float* y, int rows, int d,
                   int width, cudaStream_t stream = nullptr);

// Nueva historia de la convolución (las últimas width − 1 filas de [history; x]); rows >= 1.
void update_conv_history(float* history, const float* x, int rows, int d, int width, cudaStream_t stream = nullptr);

// K y V de `rows` filas de qkv ([rows, 3d]) a las posiciones first_pos .. de la caché ([cap, d]).
void store_kv(const float* qkv, int rows, int d, float* k_cache, float* v_cache, int first_pos,
              cudaStream_t stream = nullptr);

// Atención multicabeza causal, con ventana opcional. Dos versiones (ADR-029):
//   - naive (4.1): un bloque por (consulta, cabeza); las puntuaciones viven en memoria compartida,
//     así que las claves visibles por consulta (n_keys, o window si es menor) deben ser a lo sumo
//     kMaxAttentionKeys (si no, std::invalid_argument).
//   - split (4.3c): las claves se reparten en trozos de kAttentionSplitKeys, un warp por trozo con
//     softmax en línea, y un segundo kernel une los trozos. Sin límite de claves; necesita un búfer
//     de trabajo de la GPU de attention_split_workspace_floats(...) floats (head_dim <= 128).
// attention() usa split con pocas consultas (el decode) y naive en el prefill.
constexpr int kMaxAttentionKeys = 8192;  // 32 KB de floats, por debajo de los 48 KB por bloque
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

// ---- Decode en lote (etapa 6, ADR-032): gemelos de las funciones *_rows de ops.h -----------------
// tokens, pos y las tablas de punteros (history, k_cache, v_cache, k, v) viven en la GPU: la fila i
// usa history[i], k[i], ... de su propia caché. max_pos (en el host) es el mayor de pos: fija
// cuántos trozos de claves lanza la atención; las filas con menos claves dejan trozos vacíos.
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

// ¿Hay una GPU (o la emulación) para ejecutar estas funciones?
bool available();

}  // namespace tinyllm::engine::gpu
