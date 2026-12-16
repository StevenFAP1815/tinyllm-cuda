#pragma once
// Operaciones del transformer en CPU, una función por operación (ADR-021).
//
// Cada una es la referencia de un kernel de la etapa 4: reciben punteros crudos a matrices fila
// por fila (row-major) y no reservan memoria salvo la atención (un búfer de puntuaciones), así
// que el kernel tendrá la misma firma. `rows` es el número de posiciones: N en prefill, 1 en
// decode. Las definiciones siguen reference/model.py:
//   - LayerNorm con varianza sesgada (divide entre d) y eps de la configuración.
//   - Lineal: y = x · Wᵀ + b, con W de forma [out, in] como nn.Linear.
//   - GELU exacta: 0,5 · x · (1 + erf(x / √2)).
//   - Convolución causal depthwise: y[t][c] = b[c] + Σ_j w[c][j] · x[t − (width−1) + j][c].
//   - Atención causal con escala 1/√head_dim y ventana opcional.
// Todo se acumula en float, como en la GPU. Argumentos fuera de rango: std::invalid_argument.

#include <cstddef>

namespace tinyllm {
class ThreadPool;
}

namespace tinyllm::engine::cpu {

// x[i] = tok_emb[tokens[i]] + pos_emb[first_pos + i], para i en [0, n). x: [n, d].
void embed(const int* tokens, int n, int first_pos, const float* tok_emb, int vocab_size,
           const float* pos_emb, int max_positions, int d, float* x);

// y = LayerNorm(x) · w + b por filas. x, y: [rows, d] (pueden ser el mismo búfer).
void layernorm(const float* x, const float* w, const float* b, float* y, int rows, int d, float eps);

// y = x · Wᵀ + bias. x: [rows, in], W: [out, in], bias: [out] o nullptr, y: [rows, out].
// y no puede solapar a x. Los logits son linear(x, tok_emb, nullptr, ..., d, vocab_size).
// Bloques de 4 filas × 4 salidas en registros (ADR-023). Con pool, los hilos se reparten las
// salidas. En los dos casos cada salida suma en el mismo orden que linear_reference: el resultado
// es idéntico bit a bit, con cualquier número de hilos.
void linear(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out,
            ThreadPool* pool = nullptr);

// La versión directa (un producto punto por salida), para las pruebas y para medir el efecto del
// tiling.
void linear_reference(const float* x, const float* W, const float* bias, float* y, int rows, int in, int out);

// GELU exacta sobre n valores, en el sitio.
void gelu(float* x, std::size_t n);

// Conexión residual: x += y sobre n valores.
void add(float* x, const float* y, std::size_t n);

// Convolución causal depthwise sobre las filas [0, rows) de x: [rows, d]; w: [d, width], b: [d].
// history: las width − 1 filas anteriores a la fila 0, de la más antigua a la más reciente
// ([width − 1, d]); nullptr equivale a ceros (inicio de la secuencia). y: [rows, d], sin solapar x.
void causal_conv1d(const float* x, const float* history, const float* w, const float* b, float* y,
                   int rows, int d, int width);

// Nueva historia de la convolución tras procesar `rows` filas: las últimas width − 1 filas de la
// concatenación [history; x], de la más antigua a la más reciente. history: [width − 1, d], se
// sobrescribe; x: [rows, d] (la salida de LN1 de esas filas). rows >= 1.
// La fila r sale de la posición rows + r de la concatenación; como rows + r > r, recorrer r hacia
// adelante nunca lee una fila ya sobrescrita (por eso la GPU usa un hilo por columna).
void update_conv_history(float* history, const float* x, int rows, int d, int width);

// Copia K y V de `rows` posiciones nuevas a la caché. qkv: [rows, 3d] (q, k, v en cada fila, la
// salida de la lineal qkv); k_cache, v_cache: [capacidad, d]. La fila i va a la posición
// first_pos + i.
void store_kv(const float* qkv, int rows, int d, float* k_cache, float* v_cache, int first_pos);

// Atención multicabeza. La consulta i está en la posición first_query_pos + i; la clave j, en la
// posición j. Una consulta en p ve las claves j <= p y, si window > 0, solo las que cumplen
// p − j < window. Q, K, V y out guardan las cabezas una tras otra en cada fila
// (cabeza h = columnas h·head_dim .. +head_dim) y cada uno tiene su paso entre filas (stride),
// para leer directamente la salida de qkv (paso 3·d) o una caché (paso d).
// Requiere first_query_pos + n_queries <= n_keys. out no puede solapar q, k ni v.
// Con pool, los hilos se reparten los pares (consulta, cabeza); el resultado no cambia.
struct AttentionShape {
    int n_queries;
    int n_keys;
    int first_query_pos;
    int n_heads;
    int head_dim;
    int window;  // 0 = causal completa
};
void attention(const float* q, int q_stride, const float* k, const float* v, int kv_stride,
               float* out, int out_stride, const AttentionShape& shape, ThreadPool* pool = nullptr);

// ---- Decode en lote (etapa 6, ADR-032) ----------------------------------------------------------
// Cada fila i es el token nuevo de una secuencia distinta, con su propia caché: pos[i] es su
// posición (las posiciones que ya tiene en la caché) y k[i], v[i], conv[i] apuntan a la capa en
// curso de su caché. Cada función es la de arriba aplicada fila por fila con rows = 1; las
// lineales, LayerNorm, GELU y la suma residual no cambian (ya trabajan por filas).
void embed_rows(const int* tokens, const int* pos, int rows, const float* tok_emb, int vocab_size,
                const float* pos_emb, int max_positions, int d, float* x);
void causal_conv1d_rows(const float* x, const float* const* history, const float* w, const float* b, float* y,
                        int rows, int d, int width);
void update_conv_history_rows(float* const* history, const float* x, int rows, int d, int width);
void store_kv_rows(const float* qkv, int rows, int d, float* const* k_cache, float* const* v_cache, const int* pos);
// Consulta i (fila i de q) contra las claves 0..pos[i] (o la ventana) de k[i], v[i].
void attention_rows(const float* q, int q_stride, const float* const* k, const float* const* v, int kv_stride,
                    float* out, int out_stride, const int* pos, int rows, int n_heads, int head_dim, int window);

}  // namespace tinyllm::engine::cpu
