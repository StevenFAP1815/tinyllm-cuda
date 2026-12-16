// Operaciones del transformer en GPU: versiones naive (4.1, ADR-024) y optimizadas (4.3, ADR-026, ADR-028).
//
// Cada kernel es el gemelo de una función de ops_cpu.cpp. El reparto del trabajo:
//
//   embed, add, gelu, causal_conv1d   un hilo por elemento de la salida. Cada salida es
//                                     independiente y hilos vecinos tocan direcciones vecinas:
//                                     el acceso es coalescente (un warp, una transacción).
//   layernorm                         un bloque por fila. La media y la varianza son sumas sobre
//                                     toda la fila: cada hilo suma una parte y el bloque combina
//                                     las partes en memoria compartida (reducción en árbol).
//                                     Con un hilo por fila, el decode (1 fila) usaría 1 hilo.
//   linear                            un hilo por salida (fila, o) con su producto punto completo.
//                                     W es [out, in]: hilos vecinos (o, o + 1) leen W a `in`
//                                     floats de distancia, así que el acceso a W NO es
//                                     coalescente. Es a propósito: es la línea base que la 4.3
//                                     mejora (linear_naive).
//   linear (warp por salida, 4.3a)    un warp por salida: los 32 carriles se reparten k = carril,
//                                     carril + 32, … y suman sus parciales con shuffles. Lee W y
//                                     x de forma coalescente y lanza 32 veces más hilos, que es lo
//                                     que le falta al decode (EXP-016: con 1 fila, la versión
//                                     naive deja la latencia de memoria sin ocultar).
//   linear (mosaicos, 4.3b)           un bloque por mosaico de la salida, con trozos de x y de W
//                                     en memoria compartida: cada valor leído sirve a muchas
//                                     salidas. Es lo que le falta al prefill (EXP-017: con muchas
//                                     filas el warp por salida relee W desde la DRAM).
//   attention                         un bloque por par (consulta, cabeza), con las tres fases de
//                                     la CPU: puntuaciones (los hilos se reparten las claves),
//                                     softmax (reducciones del máximo y de la suma) y suma
//                                     ponderada de V (los hilos se reparten las columnas). Las
//                                     puntuaciones viven en memoria compartida: la matriz N × N
//                                     no se guarda en memoria global. Es la versión del prefill.
//   attention (split-K, 4.3c)         para el decode: un warp por trozo de 32 claves con softmax en
//                                     línea, y un kernel que une los trozos (ADR-029).
//
// Diferencias numéricas con la CPU (por eso las pruebas usan la cota de ADR-024, no igualdad):
// las reducciones suman en otro orden, y nvcc fusiona `acc += a * b` en una FMA (un solo
// redondeo), que g++ en x86-64 genérico no usa. Las funciones matemáticas son las de precisión
// completa (expf, erff), no las intrínsecas rápidas (__expf), para no sumar otra diferencia.
//
// Reglas de cuda_compat.h: lanzar con TINYLLM_LAUNCH y ningún `return` antes de un __syncthreads
// (los kernels con barreras usan guardas `if`).

// La biblioteca estándar va antes que ops_gpu.h: en modo emulado, cuda_compat.h define macros
// (__shared__, __device__, ...) que no deben alcanzar a otras cabeceras (ADR-019).
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include "tinyllm/common/cuda_compat.h"
#include "tinyllm/engine/ops_gpu.h"

namespace tinyllm::engine::gpu {

namespace {

// Hilos por bloque. 256 (8 warps) es un punto de partida habitual: bloques bastante grandes para
// esconder la latencia de memoria y bastante pequeños para que quepan varios por SM. Las
// reducciones en árbol necesitan una potencia de 2.
constexpr unsigned int kBlock = 256;
// Atención: 128 hilos (4 warps). Al menos head_dim (64) para que la fase 3 sea una sola vuelta,
// y no más, porque en decode cada bloque recorre pocas claves.
constexpr unsigned int kAttentionBlock = 128;

void require(bool ok, const char* op, const std::string& what) {
    if (!ok) throw std::invalid_argument(std::string(op) + " (GPU): " + what);
}

// Los errores de configuración (por ejemplo, demasiados hilos) aparecen al lanzar; los de
// ejecución, al sincronizar. Aquí se revisan los primeros sin esperar a la GPU.
void check_launch(const char* op) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(op) + " (GPU): " + cuda_compat::error_string(err));
    }
}

unsigned int blocks_for(std::size_t n, unsigned int block) {
    return static_cast<unsigned int>((n + block - 1) / block);
}

// --- Reducciones de bloque ------------------------------------------------------------------------
// Todos los hilos del bloque llaman con su valor parcial y reciben el total. `buffer` es memoria
// compartida de blockDim.x floats (potencia de 2). En cada paso la mitad de los hilos activos
// suma el valor de su pareja: log₂(blockDim) pasos. La barrera final evita que un hilo vuelva a
// escribir en `buffer` (en la siguiente reducción) antes de que todos hayan leído el resultado.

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

// --- Kernels elemento a elemento ------------------------------------------------------------------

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
            x[idx] = NAN;  // token inválido: se ve en la salida en lugar de leer fuera del arreglo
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

// Un hilo por (t, c). Los hilos vecinos son canales vecinos de la misma fila: leen x, history y
// escriben y de forma coalescente. Los pesos w[c][j] son width floats por canal.
__global__ void causal_conv1d_kernel(const float* x, const float* history, const float* w, const float* b, float* y,
                                     int rows, int d, int width) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < static_cast<std::size_t>(rows) * d) {
        const int t = static_cast<int>(idx / d);
        const int c = static_cast<int>(idx % d);
        const int past = width - 1;
        float acc = b[c];
        for (int j = 0; j < width; ++j) {
            const int src = t - past + j;  // negativa = antes de la fila 0: sale de la historia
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

// --- LayerNorm: un bloque por fila ------------------------------------------------------------------
// Dos pasadas como en la CPU (media y luego Σ(x − media)²): E[x²] − E[x]² perdería precisión
// cuando la media es grande frente a la desviación. Cada hilo recorre las columnas c = tid,
// tid + 256, ...: en cada vuelta el warp lee 32 floats seguidos (coalescente).
// x == y está permitido: cada hilo escribe solo las columnas que él mismo leyó, y las escrituras
// ocurren después de la última reducción (todas las lecturas de las pasadas anteriores terminaron).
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

// --- Lineal: un hilo por salida ------------------------------------------------------------------
// idx = r · out + o: los hilos de un warp comparten r (leen la misma fila de x, una dirección por
// k para todo el warp) y tienen o consecutivos (escriben y de forma coalescente). Cada uno lee su
// propia fila de W: 32 filas distintas por k, 32 transacciones donde una bastaría.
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

// Un warp por salida (4.3a, ADR-026). El warp w calcula la salida (r, o) = (w / out, w % out): el
// carril l suma x[r][k]·W[o][k] para k = l, l + 32, …, así que en cada vuelta los 32 carriles leen
// 32 floats seguidos de la fila de W (128 B, 4 sectores) y de la fila de x. Después, 5 pasos de
// __shfl_down_sync dejan la suma del warp en el carril 0: los carriles se pasan valores por
// registros, sin memoria compartida ni barreras de bloque. Un warp sin salida (el último bloque)
// suma 0 y también hace los shuffles, porque los 32 carriles deben participar (regla 5 de
// cuda_compat.h).
//
// Orden de los warps (etapa 6, EXP-022): los warps consecutivos son las filas de una misma salida
// (o = warp / rows, r = warp % rows), no las salidas de una misma fila. Así, en el decode en lote,
// los warps que leen la fila o de W corren a la vez en el mismo bloque y W baja de la DRAM una vez
// por paso; con el orden anterior, cada fila del lote recorría W entera y, si W no cabe en L2,
// la releía de la DRAM: con 4 filas el paso del 154 M costaba 3× el de 1 fila. La suma de cada
// salida no cambia (mismo resultado bit a bit).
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

// --- Lineal con mosaicos en memoria compartida (4.3b, ADR-028) -----------------------------------
// Con muchas filas, el warp por salida relee la fila de W una vez por cada fila de x: con d = 1024
// y 256 filas lee W 295 veces desde la DRAM (EXP-017), porque W no cabe en L2. Un bloque calcula
// en cambio un mosaico de la salida (BM filas × BN salidas): copia a memoria compartida un trozo
// de x (BM × BK) y uno de W (BN × BK), y cada valor copiado sirve a BN (o BM) salidas del mosaico.
// W se lee rows / BM veces en lugar de rows veces.
//
// Cada salida suma k en orden creciente (0, 1, …, in − 1), como cpu::linear: la única diferencia
// con la CPU es la FMA. Los bordes (filas, salidas o k fuera de rango) se cargan como ceros, y
// todos los hilos recorren los mismos trozos de k y llegan a cada barrera (regla 4 de
// cuda_compat.h). Los mosaicos se numeran con un índice lineal (blockIdx.x) para no depender de
// grillas 2D.

// Versión 1: mosaico de 32 × 32, k de a 32, 1024 hilos y una salida por hilo. El hilo (ty, tx)
// calcula y[fila ty][salida tx] del mosaico.
constexpr int kTile = 32;
__global__ void linear_tiled_kernel(const float* x, const float* W, const float* bias, float* y, int rows, int in,
                                    int out) {
    // +1 de relleno: sin él, ws[tx][kk] con tx = 0..31 caería 32 veces en el mismo banco (la fila
    // mide 32 floats = 32 bancos) y las 32 lecturas del warp irían en serie. Con filas de 33, la
    // dirección tx·33 + kk cae en el banco (tx + kk) mod 32: uno distinto por carril.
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
        // Carga coalescente: los 32 carriles de un warp (mismo ty, tx consecutivos) leen 32 floats
        // seguidos de una fila de x y de una fila de W.
        const int k = k0 + tx;
        const int wr = col0 + ty;  // la fila ty del trozo de W es la salida col0 + ty
        xs[ty][tx] = (r < rows && k < in) ? x[static_cast<std::size_t>(r) * in + k] : 0.0f;
        ws[ty][tx] = (wr < out && k < in) ? W[static_cast<std::size_t>(wr) * in + k] : 0.0f;
        __syncthreads();  // el trozo completo antes de usarlo
        // xs[ty][kk] es la misma dirección para todo el warp (se difunde en una lectura).
        for (int kk = 0; kk < kTile; ++kk) acc += xs[ty][kk] * ws[tx][kk];
        __syncthreads();  // nadie sobrescribe el trozo mientras otro hilo todavía lo lee
    }
    if (r < rows && o < out) y[static_cast<std::size_t>(r) * out + o] = bias != nullptr ? acc + bias[o] : acc;
}

// Versión 2: mosaico de 64 × 64, k de a 16, 256 hilos y 4 × 4 salidas por hilo (bloqueo en
// registros). El hilo (ty, tx), con tx = t mod 16 y ty = t / 16, calcula las filas ty + 16·i y las
// salidas tx + 16·j (i, j = 0..3). En cada kk carga 4 valores de x y 4 de W en registros y hace
// 16 FMA con ellos: 8 lecturas de memoria compartida por 16 FMA, contra 2 por 1 en la versión 1.
constexpr int kTile4 = 64;
constexpr int kTileK4 = 16;
constexpr int kThreads4 = 256;
__global__ void linear_tiled4x4_kernel(const float* x, const float* W, const float* bias, float* y, int rows, int in,
                                       int out) {
    // Guardados traspuestos ([k][fila]) para que el bucle interno lea filas contiguas, con una
    // columna de relleno: la carga escribe xs[k][m] con k = 0..15 y dos m vecinos por warp, y con
    // filas de 65 esas 32 escrituras caen en bancos (k + m) mod 32, a lo sumo 2 por banco.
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
        // Cada trozo tiene 64 × 16 = 1024 floats: 4 por hilo. El elemento e va a la fila e / 16 y
        // a k = e mod 16, así 16 carriles seguidos leen 16 floats seguidos (64 B) de una fila.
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
    // Escritura: 16 carriles seguidos escriben 16 salidas seguidas de una fila.
    for (int i = 0; i < 4; ++i) {
        const int r = row0 + ty + 16 * i;
        for (int j = 0; j < 4; ++j) {
            const int o = col0 + tx + 16 * j;
            if (r < rows && o < out)
                y[static_cast<std::size_t>(r) * out + o] = bias != nullptr ? acc[i][j] + bias[o] : acc[i][j];
        }
    }
}

// --- Caché: historia de la convolución y K/V ---------------------------------------------------
// Historia: un hilo por columna c recorre las filas r = 0 .. past − 1 en orden, como el bucle de
// la CPU. La fila r se lee de la posición rows + r > r de [history; x], así que un hilo nunca lee
// algo que él mismo ya sobrescribió, y ningún otro hilo toca su columna: sin carreras y sin
// barreras. Hilos vecinos leen y escriben columnas vecinas (coalescente).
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

// K y V: un hilo por (fila, columna) de K; el mismo hilo copia la columna de V. qkv tiene paso 3d.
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

// --- Atención: un bloque por (consulta, cabeza) ---------------------------------------------------
// blockIdx.x = i · n_heads + h. `scores` (memoria compartida dinámica) guarda una puntuación por
// clave visible: la clave j va en scores[j − first_key].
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

    // Fase 1: puntuaciones. Cada hilo calcula las de las claves j = first_key + tid, + 128, ...
    float local_max = -INFINITY;
    for (int s = threadIdx.x; s < n_visible; s += blockDim.x) {
        const float* kj = k + static_cast<std::size_t>(first_key + s) * kv_stride + h * head_dim;
        float dot = 0.0f;
        for (int e = 0; e < head_dim; ++e) dot += qi[e] * kj[e];
        scores[s] = dot * scale;
        local_max = fmaxf(local_max, scores[s]);
    }
    const float max_score = block_reduce_max(local_max, buffer);

    // Fase 2: softmax restando el máximo (exp nunca desborda). Cada hilo exponencia sus propias
    // claves, así que no hace falta barrera entre la fase 1 y esta escritura.
    float local_sum = 0.0f;
    for (int s = threadIdx.x; s < n_visible; s += blockDim.x) {
        scores[s] = expf(scores[s] - max_score);
        local_sum += scores[s];
    }
    const float total = block_reduce_sum(local_sum, buffer);  // su barrera publica todos los scores

    // Fase 3: cada hilo calcula columnas e = tid, tid + 128, ... de la salida, recorriendo todas
    // las claves. Hilos vecinos leen columnas vecinas de V (coalescente).
    for (int e = threadIdx.x; e < head_dim; e += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < n_visible; ++s) {
            const float p = scores[s] / total;
            acc += p * v[static_cast<std::size_t>(first_key + s) * kv_stride + h * head_dim + e];
        }
        out[static_cast<std::size_t>(i) * out_stride + h * head_dim + e] = acc;
    }
}

// --- Atención con las claves repartidas (split-K, 4.3c, ADR-029) ----------------------------------
// Un warp (bloque de 32 hilos) por (trozo de kAttentionSplitKeys claves, consulta, cabeza):
// blockIdx.x = trozo, blockIdx.y = i · n_heads + h. En el decode hay 1 consulta, así que el kernel
// naive lanza solo n_heads bloques; repartir las claves multiplica los bloques por el número de
// trozos (hasta 64 con 2048 claves).
//
// Softmax en línea: el warp recorre sus claves una a una llevando m (máximo visto), l (Σ exp(s − m))
// y o (Σ exp(s − m) · v, sin normalizar). Si llega un máximo nuevo, lo acumulado se reescala por
// exp(m_viejo − m_nuevo). Así no hace falta guardar las puntuaciones (no hay límite de claves).
// Cada clave: los 32 carriles se reparten las columnas de q·k (lectura coalescente de la fila de K)
// y la suman con shuffles en mariposa (__shfl_xor_sync deja la suma en todos los carriles).
// Salida: un parcial (o[head_dim], m, l) por trozo en `partial`; attention_combine_kernel los une.
constexpr int kMaxColsPerLane = 4;  // head_dim <= 128

// El trabajo de un warp: el trozo `split` de las claves visibles de la consulta qi y la cabeza h,
// sobre k y v (paso kv_stride); escribe (o[head_dim], m, l) en out. Lo usan la atención de una
// secuencia y la del decode en lote.
__device__ void attention_split_chunk(const float* qi, const float* k, const float* v, int kv_stride, int h,
                                      int head_dim, int first_key, int n_visible, int split, float scale, float* out) {
    const int lane = static_cast<int>(threadIdx.x);
    const int begin = split * kAttentionSplitKeys;
    const int end = min(begin + kAttentionSplitKeys, n_visible);  // trozo vacío si begin >= n_visible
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
        const float corr = expf(m - m_new);  // la primera vez exp(−inf) = 0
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

// Decode en lote (etapa 6): la fila i tiene su propia caché (k[i], v[i]) y su posición pos[i].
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

// ---- Decode en lote: un hilo por elemento (fila i, columna c) -----------------------------------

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

// Mismo orden de suma que cpu::causal_conv1d con rows = 1: sesgo, historia (de la más antigua a
// la más reciente) y la fila actual.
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

// Corre la historia una fila y agrega x al final; un hilo por columna recorre las filas en orden.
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
// Une los trozos de cada (consulta, cabeza): con M = max m_s, cada trozo pesa w_s = exp(m_s − M);
// salida = Σ w_s · o_s / Σ w_s · l_s. Un bloque por (consulta, cabeza), un hilo por columna. Los
// trozos vacíos (m = −inf, l = 0) pesan 0.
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

}  // namespace

// --- Lanzadores: validan como la versión CPU y lanzan sin esperar ---------------------------------

void embed(const int* tokens, int n, int first_pos, const float* tok_emb, int vocab_size, const float* pos_emb,
           int max_positions, int d, float* x, cudaStream_t stream) {
    require(n >= 0 && d > 0 && first_pos >= 0 && vocab_size > 0, "embed", "dimensiones inválidas");
    require(first_pos + n <= max_positions, "embed",
            "la posición " + std::to_string(first_pos + n - 1) + " supera el contexto " +
                std::to_string(max_positions));
    const std::size_t total = static_cast<std::size_t>(n) * d;
    if (total == 0) return;  // una grilla de 0 bloques es una configuración inválida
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
    const std::size_t total = static_cast<std::size_t>(rows) * out;  // un warp por salida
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
    // La emulación no tiene caché L2 ni la informa: se usa la de la T4, así gpu::linear elige el
    // mismo camino que en Colab y las pruebas recorren lo mismo en los dos modos.
    return kT4L2CacheBytes;
#else
    static const std::size_t bytes = [] {
        int device = 0, value = 0;
        if (cudaGetDevice(&device) != cudaSuccess ||
            cudaDeviceGetAttribute(&value, cudaDevAttrL2CacheSize, device) != cudaSuccess || value <= 0) {
            cudaGetLastError();  // sin el dato, el de la T4 (la GPU de las mediciones)
            return kT4L2CacheBytes;
        }
        return static_cast<std::size_t>(value);
    }();
    return bytes;
#endif
}

bool linear_uses_tiles(int rows, int in, int out) {
    // El warp por salida solo sufre cuando relee W desde la DRAM, y eso pasa cuando W no cabe en
    // L2 (EXP-017). Si cabe, aguanta muchas más filas antes de que los mosaicos ganen (EXP-019:
    // 8–16 filas con W de 12–17 MB, 32–256 con W de ~1 MB). "Cabe" es ocupar como mucho la mitad
    // de la L2: la L2 también guarda x, y y lo que dejaron los otros kernels, y una W del tamaño
    // exacto de la L2 (la proyección de salida de d = 1024, 4 MB) se comportó como si no cupiera.
    const std::size_t w_bytes = static_cast<std::size_t>(in) * static_cast<std::size_t>(out) * sizeof(float);
    const int min_rows = w_bytes > l2_cache_bytes() / 2 ? kTiledMinRowsLargeW : kTiledMinRowsSmallW;
    return rows >= min_rows;
}

void linear(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
            cudaStream_t stream) {
    // Pocas filas (el decode): el warp por salida, que lee W a ~240 GB/s (EXP-018). Muchas (el
    // prefill): los mosaicos, que leen W rows / 64 veces en lugar de rows (ADR-028).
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
    if (width == 1) return;  // sin historia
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

// Validación común de las versiones de la atención; devuelve las claves visibles de la última
// consulta (la que más ve: todo el prefijo, o `window` claves).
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

}  // namespace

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

// ---- Decode en lote (etapa 6, ADR-032) ------------------------------------------------------------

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

}  // namespace tinyllm::engine::gpu
