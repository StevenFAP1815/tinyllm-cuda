"""Mutantes del motor: errores típicos que las pruebas deben detectar.

Cada objetivo dice qué archivo se muta, qué prueba de GoogleTest se compila y ejecuta, y la lista
de mutantes (nombre, texto original, texto mutado). El texto original debe aparecer exactamente
una vez en el archivo: si el código cambia, run.py lo informa y hay que actualizar el mutante.

Un mutante que las pruebas no detectan es un hueco en las pruebas, salvo que sea equivalente
(cambia el código pero no el comportamiento; por ejemplo, recorrer los mismos pares en otro
orden). Los equivalentes no se agregan a esta lista.
"""

TARGETS = {
    "ops": {
        "source": "src/engine/ops_cpu.cpp",
        "test": "test_ops",
        "mutants": [
            ("varianza sin sesgo (d - 1)",
             "sq / static_cast<float>(d) + eps", "sq / static_cast<float>(d - 1) + eps"),
            ("filtro de la convolución invertido",
             "w[static_cast<std::size_t>(c) * width + j]", "w[static_cast<std::size_t>(c) * width + (width - 1 - j)]"),
            ("ventana con un error de uno", "pos - s.window + 1", "pos - s.window"),
            ("sin escala 1/sqrt(head_dim)", "scores[j] = dot * scale;", "scores[j] = dot;"),
            ("GELU con tanh", "0.5f * x[i] * (1.0f + std::erf(x[i] * kInvSqrt2))",
             "0.5f * x[i] * (1.0f + std::tanh(0.7978845608f * (x[i] + 0.044715f * x[i] * x[i] * x[i])))"),
            ("la consulta no se ve a sí misma",
             "for (int j = first_key; j <= pos; ++j) {\n        const float* kj",
             "for (int j = first_key; j < pos; ++j) {\n        const float* kj"),
            ("tiling: suma en otro orden (k al revés)",
             "for (int k = 0; k < in; ++k) {\n        float xv[R];", "for (int k = in - 1; k >= 0; --k) {\n        float xv[R];"),
            ("tiling: W traspuesta", "wo[j] = W + static_cast<std::size_t>(o + j) * in;",
             "wo[j] = W + static_cast<std::size_t>(o + j);"),
            ("tiling: la última fila sobrante no se calcula",
             "for (; r < rows; ++r) linear_row_block<1>", "for (; r + 1 < rows; ++r) linear_row_block<1>"),
            ("multihilo: la última salida no se calcula",
             "std::min(out, static_cast<int>(b1) * kChunk));", "std::min(out - 1, static_cast<int>(b1) * kChunk));"),
            ("multihilo: cada hilo salta su primer par de la atención",
             "for (std::size_t p = p0; p < p1; ++p) {", "for (std::size_t p = p0 + (p0 > 0); p < p1; ++p) {"),
        ],
    },
    "engine": {
        "source": "src/engine/engine_cpu.cpp",
        "test": "test_engine",
        "mutants": [
            ("no actualizar la historia de la convolución",
             "for (int r = 0; r < past; ++r) {", "for (int r = 0; r < 0; ++r) {"),
            ("convolución sin historia (ceros siempre)",
             "ops::causal_conv1d(normed, history,", "ops::causal_conv1d(normed, nullptr,"),
            ("K escrita una posición más adelante",
             "std::memcpy(cache.k(l) + rows_of(pos + i, d)", "std::memcpy(cache.k(l) + rows_of(pos + i + 1, d)"),
            ("V no se guarda en la caché",
             "std::memcpy(cache.v(l) + rows_of(pos + i, d), row + 2 * d, sizeof(float) * d);", ""),
            ("embedding de posición desde 0 en el decode", "ops::embed(tokens, n, pos,", "ops::embed(tokens, n, 0,"),
            ("logits de la primera fila", "const float* last = x + rows_of(n - 1, d);", "const float* last = x;"),
            ("argmax con empate al último", "if (values[i] > values[best])", "if (values[i] >= values[best])"),
            ("greedy sin parar en el contexto", "if (cache.full()) break;", "if (cache.full()) continue;"),
            ("la caché no avanza", "cache.advance(n);", ""),
        ],
    },
}
