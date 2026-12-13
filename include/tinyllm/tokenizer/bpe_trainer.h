#pragma once
// Entrenamiento de BPE a nivel de bytes, versión secuencial de CPU (subetapa 1.2).
//
// Es la implementación de referencia: CPU-mt (1.4) y GPU (1.5) deben producir exactamente
// las mismas fusiones. Por eso las reglas están fijadas aquí y no dependen de la estructura
// de datos:
//
//   1. Vocabulario inicial: los 256 bytes (id = valor del byte).
//   2. Conteo: count(a, b) = número de posiciones i con (t[i], t[i+1]) == (a, b).
//      Las apariciones solapadas cuentan todas: "aaa" aporta 2 al par (a, a).
//   3. Elección: el par con mayor conteo; empate -> menor id izquierdo y luego menor id
//      derecho. Equivale al primer máximo de la tabla aplanada a * V + b.
//   4. Fusión: recorrido de izquierda a derecha sin solapamiento: "aaa" -> [ab, a].
//   5. El nuevo token recibe el id 256 + k (k = número de fusión, desde 0).
//   6. Se detiene al llegar a vocab_size o cuando el mejor conteo es menor que min_frequency.
//
// No hay pretokenización: el texto entero es una sola secuencia de bytes.

#include "tinyllm/common/thread_pool.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tinyllm::tokenizer {

using TokenId = std::uint32_t;

inline constexpr int kNumByteTokens = 256;

struct BpeTrainConfig {
    int vocab_size = 1024;             // 256 bytes + (vocab_size - 256) fusiones
    std::uint64_t min_frequency = 2;   // un par que aparece menos veces no se fusiona

    // Lanza std::invalid_argument si vocab_size < 256 o min_frequency == 0.
    void validate() const;
};

struct BpeMerge {
    TokenId left = 0;
    TokenId right = 0;
    TokenId id = 0;             // 256 + rango
    std::uint64_t count = 0;    // conteo del par en el momento de fusionarlo
};

struct BpeTrainResult {
    std::vector<BpeMerge> merges;        // en orden de aprendizaje
    std::vector<std::string> vocab;      // vocab[id] = bytes que representa el token
    std::vector<TokenId> tokens;         // el texto de entrenamiento ya tokenizado
    std::size_t input_bytes = 0;

    std::size_t vocab_size() const { return vocab.size(); }
    // Bytes por token sobre el texto de entrenamiento (1,0 sin fusiones).
    double compression_ratio() const;
};

// Entrena el BPE sobre `text` (bytes arbitrarios; no se exige UTF-8 válido).
BpeTrainResult train_bpe(std::string_view text, const BpeTrainConfig& config = {});

// Versión multihilo (subetapa 1.4, ADR-015): mismas reglas y mismo resultado que train_bpe
// para cualquier número de hilos. Cada iteración:
//   1. conteo en histogramas locales por hilo (sin atómicas) y reducción de las celdas tocadas;
//   2. fusión en paralelo: cada hilo cuenta cuántos tokens produce su tramo, un prefijo
//      exclusivo da los desplazamientos y cada hilo escribe su tramo en el búfer de salida.
// Las rachas del mismo token (a == b) se resuelven por paridad dentro de la racha, así que
// el resultado no depende de dónde caen los bordes entre hilos.
BpeTrainResult train_bpe_mt(std::string_view text, const BpeTrainConfig& config, ThreadPool& pool);

// Tiempos del BPE en GPU por fase, medidos con eventos CUDA y sumados en todas las iteraciones.
struct BpeGpuTimings {
    double upload_ms = 0;    // copia del texto a la GPU (H2D)
    double count_ms = 0;     // limpiar la tabla V x V y contar los pares con atomicAdd
    double argmax_ms = 0;    // reducción del mejor par y su copia al host (D2H, 8 bytes)
    double merge_ms = 0;     // fusión: contar por bloque -> prefijo -> escribir, y la nueva longitud
    double download_ms = 0;  // copia de los tokens finales al host (D2H)
    int iterations = 0;      // fusiones aprendidas
};

// Versión GPU (subetapa 1.5, ADR-017): mismas reglas y mismo resultado que train_bpe. Por
// iteración: histograma de pares con atomicAdd, reducción del máximo y fusión con
// contar -> prefijo exclusivo -> escribir (compactación con scan). Sin CUB ni Thrust.
// Sin nvcc corre emulada en CPU con cuda_compat.h: sirve para probar, nunca para medir.
// Lanza std::invalid_argument si vocab_size > kMaxGpuVocabSize (la tabla V x V vive en la GPU).
inline constexpr int kMaxGpuVocabSize = 4096;  // tabla de 64 MiB
BpeTrainResult train_bpe_gpu(std::string_view text, const BpeTrainConfig& config,
                             BpeGpuTimings* timings = nullptr);

// ¿Hay dónde ejecutar train_bpe_gpu? Con nvcc, si hay GPU y driver; emulado, siempre.
bool bpe_gpu_available();
// true si los kernels corren emulados en CPU (compilación sin nvcc).
bool bpe_gpu_emulated();

// Une los bytes de cada token. decode(result.tokens) reproduce el texto de entrenamiento.
std::string decode_tokens(const std::vector<std::string>& vocab, const std::vector<TokenId>& tokens);

// Representación legible de los bytes de un token para informes: ASCII imprimible tal cual,
// UTF-8 válido tal cual, espacio como '·', salto de línea como '\n' y el resto como \xHH.
std::string printable_token(std::string_view bytes);

}  // namespace tinyllm::tokenizer
