#include "tinyllm/tokenizer/bpe_trainer.h"

#include <algorithm>
#include <vector>

namespace tinyllm::tokenizer {

namespace {

// Tramo k de T sobre [0, n): bordes deterministas, independientes del planificador.
std::size_t chunk_begin(std::size_t n, std::size_t k, std::size_t T) { return n * k / T; }

// Ejecuta fn(k) para k = 0..T-1, cada uno en su hilo del pool.
template <typename Fn>
void for_each_chunk(ThreadPool& pool, std::size_t T, Fn&& fn) {
    pool.parallel_for(0, T, [&](std::size_t b, std::size_t e) {
        for (std::size_t k = b; k < e; ++k) fn(k);
    });
}

// Decide si en la posición i empieza una fusión del par (a, b), con la regla de izquierda a
// derecha. Si a != b, toda aparición se fusiona (no pueden solaparse). Si a == b, en una racha
// de a's que empieza en r se fusionan las posiciones r, r+2, r+4... siempre que i+1 siga en la
// racha. `run_start` es el inicio de la racha que contiene a i (solo se usa si a == b).
inline bool starts_merge(const std::vector<TokenId>& seq, std::size_t i, TokenId a, TokenId b,
                         std::size_t run_start) {
    if (i + 1 >= seq.size() || seq[i] != a || seq[i + 1] != b) return false;
    return a != b || (i - run_start) % 2 == 0;
}

// Inicio de la racha de `a` que contiene a la posición i (seq[i] == a).
inline std::size_t find_run_start(const std::vector<TokenId>& seq, std::size_t i, TokenId a) {
    while (i > 0 && seq[i - 1] == a) --i;
    return i;
}

// Recorre el tramo [s, e) aplicando la fusión. Si `out` es nulo solo cuenta los tokens que
// produce; si no, los escribe a partir de out. Devuelve la cantidad.
std::size_t merge_chunk(const std::vector<TokenId>& seq, std::size_t s, std::size_t e, TokenId a,
                        TokenId b, TokenId id, TokenId* out) {
    if (s >= e) return 0;
    // Estado al borde izquierdo: ¿la posición s - 1 empezó una fusión que se come a s?
    std::size_t run_start = 0;
    bool prev_started = false;
    if (s > 0 && seq[s - 1] == a) {
        run_start = find_run_start(seq, s - 1, a);
        prev_started = starts_merge(seq, s - 1, a, b, run_start);
    }
    std::size_t count = 0;
    for (std::size_t i = s; i < e; ++i) {
        if (seq[i] == a && (i == 0 || seq[i - 1] != a)) run_start = i;
        if (prev_started) {  // i es la mitad derecha de la fusión anterior
            prev_started = false;
            continue;
        }
        const bool started = starts_merge(seq, i, a, b, run_start);
        if (out) out[count] = started ? id : seq[i];
        ++count;
        prev_started = started;
    }
    return count;
}

}  // namespace

BpeTrainResult train_bpe_mt(std::string_view text, const BpeTrainConfig& config, ThreadPool& pool) {
    config.validate();
    const auto V = static_cast<std::size_t>(config.vocab_size);
    const std::size_t T = pool.num_threads();

    BpeTrainResult result;
    result.input_bytes = text.size();
    result.vocab.reserve(V);
    for (int byte = 0; byte < kNumByteTokens; ++byte) result.vocab.emplace_back(1, static_cast<char>(byte));

    std::vector<TokenId> seq(text.size()), next;
    for (std::size_t i = 0; i < text.size(); ++i) seq[i] = static_cast<unsigned char>(text[i]);
    next.reserve(seq.size());

    // Histograma local V x V por hilo y lista de celdas que tocó (para no recorrer V^2).
    std::vector<std::vector<std::uint32_t>> local(T, std::vector<std::uint32_t>(V * V, 0));
    std::vector<std::vector<std::uint32_t>> touched(T);
    std::vector<std::uint64_t> global(V * V, 0);
    std::vector<std::uint32_t> global_touched;
    std::vector<std::size_t> sizes(T), offsets(T);

    while (result.vocab.size() < V && seq.size() >= 2) {
        // 1. Conteo local por tramos de posiciones de pares [0, n - 1).
        const std::size_t pairs = seq.size() - 1;
        for_each_chunk(pool, T, [&](std::size_t k) {
            // La lista se saca del arreglo compartido mientras se llena: las cabeceras de los
            // std::vector de `touched` están contiguas y escribirlas desde varios hilos en cada
            // push_back provocaría *false sharing* (P-007).
            std::vector<std::uint32_t> tch = std::move(touched[k]);
            tch.clear();
            std::uint32_t* cnt = local[k].data();
            const std::size_t e = chunk_begin(pairs, k + 1, T);
            for (std::size_t i = chunk_begin(pairs, k, T); i < e; ++i) {
                const std::size_t idx = seq[i] * V + seq[i + 1];
                if (cnt[idx]++ == 0) tch.push_back(static_cast<std::uint32_t>(idx));
            }
            touched[k] = std::move(tch);
        });

        // 2. Reducción secuencial de las celdas tocadas y elección del mejor par: mayor conteo
        //    y, a igual conteo, menor índice a * V + b (ADR-013). Cuesta O(T · celdas distintas);
        //    una versión paralela por filas resultó más lenta (ADR-015).
        global_touched.clear();
        for (std::size_t k = 0; k < T; ++k) {
            for (std::uint32_t idx : touched[k]) {
                if (global[idx] == 0) global_touched.push_back(idx);
                global[idx] += local[k][idx];
                local[k][idx] = 0;
            }
        }
        std::uint64_t best_count = 0;
        std::size_t best_index = 0;
        for (std::uint32_t idx : global_touched) {
            const std::uint64_t c = global[idx];
            if (c > best_count || (c == best_count && idx < best_index)) {
                best_count = c;
                best_index = idx;
            }
            global[idx] = 0;
        }
        if (best_count < config.min_frequency) break;

        const auto a = static_cast<TokenId>(best_index / V);
        const auto b = static_cast<TokenId>(best_index % V);
        const auto id = static_cast<TokenId>(result.vocab.size());

        // 3. Fusión en dos pasadas: contar por tramo, prefijo exclusivo, escribir.
        const std::size_t n = seq.size();
        for_each_chunk(pool, T, [&](std::size_t k) {
            sizes[k] = merge_chunk(seq, chunk_begin(n, k, T), chunk_begin(n, k + 1, T), a, b, id, nullptr);
        });
        std::size_t total = 0;
        for (std::size_t k = 0; k < T; ++k) {
            offsets[k] = total;
            total += sizes[k];
        }
        next.resize(total);
        for_each_chunk(pool, T, [&](std::size_t k) {
            merge_chunk(seq, chunk_begin(n, k, T), chunk_begin(n, k + 1, T), a, b, id, next.data() + offsets[k]);
        });
        seq.swap(next);

        result.merges.push_back({a, b, id, best_count});
        result.vocab.push_back(result.vocab[a] + result.vocab[b]);
    }
    result.tokens = std::move(seq);
    return result;
}

}  // namespace tinyllm::tokenizer
