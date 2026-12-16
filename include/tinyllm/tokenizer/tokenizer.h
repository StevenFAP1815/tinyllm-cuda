#pragma once
// Tokenizer BPE a nivel de bytes: codificar, decodificar y serializar (subetapa 1.3).
//
// encode aplica las fusiones en orden de rango, cada una de izquierda a derecha, igual que el
// entrenamiento (ADR-013). Por eso encode(texto de entrenamiento) == train_bpe(...).tokens.
// La implementación usa una lista enlazada y un montículo de candidatos (rango, posición):
// O(n log n) en lugar de O(n · fusiones).
//
// Formato de archivo (texto, ADR-014):
//   tinyllm-bpe 1
//   merges <M>
//   <izquierda> <derecha>     <- M líneas, en orden de rango; la fusión k crea el id 256 + k

#include "tinyllm/tokenizer/bpe_trainer.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tinyllm::tokenizer {

class Tokenizer {
public:
    using Pair = std::pair<TokenId, TokenId>;

    // Solo bytes (256 tokens, sin fusiones).
    Tokenizer();
    // Lanza std::invalid_argument si una fusión usa un id que todavía no existe en su rango.
    explicit Tokenizer(std::vector<Pair> merges);
    static Tokenizer from_training(const BpeTrainResult& result);

    std::vector<TokenId> encode(std::string_view text) const;
    // encode multihilo (etapa 7, ADR-033), con el mismo resultado: parte el texto entre dos bytes
    // (x, y) que no aparecen juntos dentro de ningún token del vocabulario. Ninguna fusión puede
    // cruzar ese borde (crearía un token que contiene x·y), así que cada tramo se codifica por su
    // cuenta y se concatenan. Si no hay un borde así cerca del corte, ese tramo queda más largo.
    std::vector<TokenId> encode_mt(std::string_view text, ThreadPool& pool) const;
    // Lanza std::out_of_range ante un id desconocido.
    std::string decode(const std::vector<TokenId>& tokens) const;

    std::size_t vocab_size() const { return vocab_.size(); }
    const std::vector<Pair>& merges() const { return merges_; }
    const std::string& token_bytes(TokenId id) const { return vocab_.at(id); }

    // Lanzan std::runtime_error si el archivo no se puede abrir o el formato es inválido.
    void save(const std::string& path) const;
    static Tokenizer load(const std::string& path);
    std::string serialize() const;
    static Tokenizer deserialize(std::string_view data);

private:
    // rango de la fusión (a, b), o -1 si el par no se fusiona.
    int rank_of(TokenId a, TokenId b) const { return rank_[static_cast<std::size_t>(a) * vocab_.size() + b]; }

    std::vector<Pair> merges_;
    std::vector<std::string> vocab_;
    std::vector<int> rank_;  // tabla V x V aplanada
    std::vector<char> inner_pair_;  // 256 x 256: ¿el par de bytes (x, y) aparece dentro de algún token?
};

// Tiempos de encode_gpu por fase, con eventos CUDA.
struct EncodeGpuTimings {
    double upload_ms = 0;    // el texto a la GPU
    double merge_ms = 0;     // las fusiones, incluida la lectura de la nueva longitud tras cada una
    double download_ms = 0;  // los tokens al host
};

// encode en la GPU (etapa 7, ADR-033), con el mismo resultado que encode: aplica las fusiones en
// orden de rango, cada una sobre toda la secuencia con los kernels de fusión del entrenamiento
// (contar -> prefijo -> escribir). Es lo mismo que el montículo de encode porque una fusión solo
// crea pares que contienen el token nuevo, y esos tienen un rango mayor. Cuesta O(fusiones · n)
// en paralelo, frente a O(n log n) en serie. Sin nvcc corre emulado: sirve para probar, no para medir.
std::vector<TokenId> encode_gpu(const Tokenizer& tokenizer, std::string_view text, EncodeGpuTimings* timings = nullptr);

// Decodificador para respuestas en streaming: recibe tokens de a uno y devuelve solo texto
// UTF-8 completo. Los bytes de un carácter partido entre dos tokens (p. ej. C3 | B1) se
// guardan hasta que llega el resto.
class Utf8StreamDecoder {
public:
    explicit Utf8StreamDecoder(const Tokenizer& tokenizer) : tokenizer_(&tokenizer) {}

    std::string push(TokenId token);
    // Devuelve lo pendiente al terminar; los bytes que no forman UTF-8 válido salen como U+FFFD.
    std::string flush();

private:
    const Tokenizer* tokenizer_;
    std::string pending_;
};

}  // namespace tinyllm::tokenizer
