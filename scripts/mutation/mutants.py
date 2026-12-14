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
            ("historia: se queda con las primeras filas",
             "const int s = rows + r;  // posición en [history; x]", "const int s = r;  // posición en [history; x]"),
            ("store_kv: K y V intercambiadas", "std::copy(row + d, row + 2 * d, k_cache + dst);",
             "std::copy(row + 2 * d, row + 3 * d, k_cache + dst);"),
        ],
    },
    # Kernels naive (4.1): la cota de ADR-024 debe dejar pasar el redondeo pero no estos errores.
    "ops_gpu": {
        "source": "src/engine/ops_gpu.cu",
        "test": "test_ops_gpu",
        "mutants": [
            ("embed: posición desde 0",
             "pos_emb[static_cast<std::size_t>(first_pos + i) * d + c]", "pos_emb[static_cast<std::size_t>(i) * d + c]"),
            ("add: asigna en vez de sumar", "if (idx < n) x[idx] += y[idx];", "if (idx < n) x[idx] = y[idx];"),
            ("GELU con tanh", "erff(v * kInvSqrt2)", "tanhf(0.7978845608f * (v + 0.044715f * v * v * v))"),
            ("conv: filtro invertido", "acc += w[static_cast<std::size_t>(c) * width + j] * v;",
             "acc += w[static_cast<std::size_t>(c) * width + (width - 1 - j)] * v;"),
            ("conv: ignora la historia", "} else if (history != nullptr) {", "} else if (false && history != nullptr) {"),
            ("reducción de bloque: falta el último paso",
             "stride > 0; stride /= 2) {\n        if (threadIdx.x < stride) buffer[threadIdx.x] +=",
             "stride > 1; stride /= 2) {\n        if (threadIdx.x < stride) buffer[threadIdx.x] +="),
            ("layernorm: varianza sin sesgo (d - 1)",
             "const float var = block_reduce_sum(partial, buffer) / static_cast<float>(d);",
             "const float var = block_reduce_sum(partial, buffer) / static_cast<float>(d - 1);"),
            ("linear: W traspuesta", "const float* wo = W + o * in;", "const float* wo = W + o;"),
            ("linear: la última salida no se calcula", "if (idx < static_cast<std::size_t>(rows) * out) {",
             "if (idx + 1 < static_cast<std::size_t>(rows) * out) {"),
            ("attention: ventana con un error de uno", "max(0, pos - window + 1)", "max(0, pos - window)"),
            ("attention: la consulta no se ve a sí misma", "const int n_visible = pos - first_key + 1;",
             "const int n_visible = pos - first_key;"),
            ("attention: sin dividir por la suma", "const float p = scores[s] / total;", "const float p = scores[s];"),
            ("attention: sin escala 1/sqrt(head_dim)", "scores[s] = dot * scale;", "scores[s] = dot;"),
            ("historia: se queda con las primeras filas", "const int s = rows + r;\n", "const int s = r;\n"),
            ("store_kv: sin el desplazamiento first_pos",
             "const std::size_t dst = (static_cast<std::size_t>(first_pos) + i) * d + c;",
             "const std::size_t dst = i * d + c;"),
        ],
    },
    # Motor GPU (4.2): errores de encadenamiento que los kernels por separado no muestran.
    "engine_gpu": {
        "source": "src/engine/engine_gpu.cu",
        "test": "test_engine_gpu",
        "mutants": [
            ("historia actualizada antes de la convolución",
             "gpu::causal_conv1d(normed, history, w.conv_w, w.conv_b, tmp, n, d, c.conv_width);\n        gpu::update_conv_history(history, normed, n, d, c.conv_width);",
             "gpu::update_conv_history(history, normed, n, d, c.conv_width);\n        gpu::causal_conv1d(normed, history, w.conv_w, w.conv_b, tmp, n, d, c.conv_width);"),
            ("K y V escritas en la posición 0", "gpu::store_kv(qkv, n, d, cache.k(l), cache.v(l), pos);",
             "gpu::store_kv(qkv, n, d, cache.k(l), cache.v(l), 0);"),
            ("pesos de la capa 0 en todas", "const LayerWeights w = layer_weights(layout_, W, l);",
             "const LayerWeights w = layer_weights(layout_, W, 0);"),
            ("residual de la MLP olvidado", "gpu::linear(hidden, w.fc2_w, w.fc2_b, tmp, n, c.d_ff(), d);\n        gpu::add(x, tmp, nd);",
             "gpu::linear(hidden, w.fc2_w, w.fc2_b, tmp, n, c.d_ff(), d);"),
            ("la historia no vuelve a ceros al reiniciar",
             "if (buffers_->conv.bytes() > 0) TINYLLM_CUDA_CHECK(cudaMemset(buffers_->conv.get(), 0, buffers_->conv.bytes()));",
             "if (false) TINYLLM_CUDA_CHECK(cudaMemset(buffers_->conv.get(), 0, buffers_->conv.bytes()));"),
            ("logits de la primera fila", "const float* last = x + rows_of(n - 1, d);", "const float* last = x;"),
        ],
    },
    "engine": {
        "source": "src/engine/engine_cpu.cpp",
        "test": "test_engine",
        "mutants": [
            ("no actualizar la historia de la convolución",
             "ops::update_conv_history(history, normed, n, d, c.conv_width);", ""),
            ("convolución sin historia (ceros siempre)",
             "ops::causal_conv1d(normed, history,", "ops::causal_conv1d(normed, nullptr,"),
            ("K y V escritas una posición más adelante",
             "ops::store_kv(qkv, n, d, cache.k(l), cache.v(l), pos);", "ops::store_kv(qkv, n, d, cache.k(l), cache.v(l), pos + 1);"),
            ("K y V no se guardan en la caché", "ops::store_kv(qkv, n, d, cache.k(l), cache.v(l), pos);", ""),
            ("embedding de posición desde 0 en el decode", "ops::embed(tokens, n, pos,", "ops::embed(tokens, n, 0,"),
            ("logits de la primera fila", "const float* last = x + rows_of(n - 1, d);", "const float* last = x;"),
            ("argmax con empate al último", "if (values[i] > values[best])", "if (values[i] >= values[best])"),
            ("greedy sin parar en el contexto", "if (cache.full()) break;", "if (cache.full()) continue;"),
            ("la caché no avanza", "cache.advance(n);", ""),
        ],
    },
}
