# Arquitectura

Visión de conjunto del sistema: qué partes tiene, cómo fluye una petición y cómo está organizado
el código. Se actualiza al cerrar cada subetapa; las partes aún no construidas se marcan *(pendiente)*.

## 1. Flujo de una petición

```mermaid
flowchart LR
    C1[Cliente 1] -->|submit prompt| Q
    C2[Cliente 2] -->|submit prompt| Q
    Cn[Cliente N] -->|submit prompt| Q
    Q[(Cola de peticiones<br/>mutex + variable de condición)] --> S
    subgraph S[Hilo planificador: único dueño de la GPU]
        T[Tokenizer BPE] --> P[Prefill<br/>llena la caché KV]
        P --> D[Decode en lote<br/>un token por petición]
        D --> M[Muestreo<br/>greedy / temp / top-k / top-p]
        M -->|¿max_new_tokens o caché llena?| D
    end
    M -->|promise.set_value| F[future.get en el cliente]
```

- Los clientes nunca llaman a CUDA: solo insertan en la cola y esperan su `std::future`.
- El planificador hace *batching continuo*: las peticiones entran y salen del lote entre pasos de decode.

## 2. El modelo

Transformer solo-decoder; cada una de las `l` capas calcula, para `X` de `N × d_model`:

```
h = X + CausalConv1d(LayerNorm(X))      depthwise, ancho 4, un filtro por canal
h = h + Attention(LayerNorm(h))         h_q cabezas de tamaño d, máscara causal, ventana opcional w
X = h + MLP(LayerNorm(h))               d_model -> 4·d_model -> d_model, GELU
```

Entrada: embedding de token + embedding de posición. Salida: LayerNorm final y
`logits = X · W_embᵀ` (pesos atados). Todas las lineales con sesgo ([ADR-006](design-decisions.md#adr-006-capas-lineales-con-sesgo-y-proyección-de-salida-atada)).

| Configuración | V | d_model | Capas | Cabezas × d | N_max | Ventana | Parámetros |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Entrenada (`trained`, 1000 pasos, [ADR-018](design-decisions.md#adr-018-modelo-exportado-1000-pasos-detención-por-duración-del-calendario)) | 1024 | 256 | 6 | 4 × 64 | 256 | apagada | 5 077 504 |
| `scale_512x6_c512` (y `_w128`, mismos pesos) | 1024 | 512 | 6 | 8 × 64 | 512 | apagada / 128 | 19 723 264 |
| `scale_768x12_c1024` | 1024 | 768 | 12 | 12 × 64 | 1024 | apagada | 86 693 376 |
| `scale_1024x12_c2048` | 1024 | 1024 | 12 | 16 × 64 | 2048 | apagada (128 y 512 al cargar) | 154 388 480 |

Las configuraciones de escala tienen pesos aleatorios (semilla 0 de `export.py`): sirven para medir
rendimiento, que no depende de que los pesos estén entrenados.

## 3. Flujo de datos

```mermaid
flowchart LR
    G[Gutenberg #2000] -->|prepare_corpus.py| C[data/corpus<br/>train.txt · val.txt · corpus_stats.json]
    C -->|tinyllm_bpe_train --save| V[data/tokenizer<br/>quijote-1024.bpe]
    C -->|tinyllm_encode| I[data/tokens<br/>train.bin · val.bin, uint16]
    V --> I
    I -->|train.py en la T4| W[runs/steps-1000<br/>checkpoint elegido]
    W -->|export.py| B[export/trained<br/>weights.bin · reference.json]
    R[export.py --random] --> S[export/scale_*<br/>weights.bin · reference.json]
    B --> E[motor C++/CUDA]
    S --> E
```

Todo lo que está en `data/` se regenera con scripts y se guarda en Drive, nunca en Git ([ADR-010](design-decisions.md#adr-010-persistencia-en-drive-con-un-sello-por-sesión)).

## 4. Módulos del código

```mermaid
flowchart TB
    subgraph common[tinyllm_common]
        BI[build_info / device_info]
        MC[ModelConfig]
        TE[Tensor + compare]
        TP[ThreadPool + Stopwatch]
    end
    CC[tinyllm_cuda_compat<br/>cuda_compat.h: capa fina]
    EMU[external/course<br/>cuda_compat.h provisto: emulación]
    subgraph bench[tinyllm_bench]
        ST[stats + measure + gpu_timer]
        RS[CSV + entorno JSON]
    end
    TOK[tinyllm_tokenizer<br/>entrenamiento CPU-seq y CPU-mt · encode/decode · .bpe]
    ENG[tinyllm_engine<br/>pesos · operaciones CPU y GPU · motor CPU · motor GPU]
    SMP[tinyllm_sampling<br/>greedy · temperatura · top-k · top-p, CPU y GPU]
    SRV[tinyllm_serving<br/>cola · planificador · BatchEngine CPU y GPU · métricas]
    bench --> common
    bench --> CC
    TOK --> common
    TOK --> CC
    CC --> EMU
    ENG --> common
    ENG --> CC
    SMP --> common
    SMP --> CC
    SRV --> ENG
    SRV --> TOK
    SRV --> SMP
```

| Carpeta | Contenido | Estado |
| --- | --- | --- |
| `include/tinyllm/common`, `src/common` | build_info, device_info, ModelConfig, Tensor, compare (también con cota de redondeo por elemento), Stopwatch, ThreadPool, cuda_compat.h (capa sobre la cabecera provista, [ADR-019](design-decisions.md#adr-019-emulación-de-cuda-con-la-cabecera-provista-y-una-capa-fina-propia)), DeviceBuffer (memoria de la GPU con RAII) | Hecho (0.1, 0.2, 0.5, 2.1b, 4.1) |
| `include/tinyllm/bench`, `bench/` | estadísticas, medición CPU/GPU, CSV, `bench_memory` | Hecho (0.3) |
| `apps/` | `tinyllm_info`, `tinyllm_bpe_train`, `tinyllm_encode`, `tinyllm_weights` (pesos por tensor), `tinyllm_generate` (validación contra PyTorch y demo, greedy o con muestreo), `tinyllm_server` (demo del servidor con métricas en vivo) | Creciendo (0.1, 1.2, 1.3, 3.1, 3.4, 5, 6) |
| `tests/unit` | una prueba por componente | Creciendo |
| `include/tinyllm/tokenizer`, `src/tokenizer` | BPE a nivel de bytes: entrenamiento CPU-seq, CPU-mt y GPU ([ADR-013](design-decisions.md#adr-013-reglas-del-bpe-compartidas-por-cpu-y-gpu), [ADR-015](design-decisions.md#adr-015-bpe-multihilo-histogramas-locales-y-fusión-con-prefijo), [ADR-017](design-decisions.md#adr-017-bpe-en-gpu-histograma-con-atómicas-reducción-con-clave-de-64-bits-y-compactación-con-scan)), encode/decode, streaming UTF-8 y formato `.bpe` ([ADR-014](design-decisions.md#adr-014-encode-por-rango-y-formatos-del-tokenizer-y-de-los-ids)) | En curso (1.2 a 1.5) |
| `include/tinyllm/engine`, `src/engine` | motor de inferencia: pesos (`WeightsLayout`, `ModelWeights`, [ADR-020](design-decisions.md#adr-020-pesos-del-motor-en-un-único-búfer-con-disposición-calculada)); operaciones en CPU (`ops.h`, [ADR-021](design-decisions.md#adr-021-operaciones-del-motor-como-funciones-sobre-punteros-con-stride)); `KvCache` y `CpuEngine` con prefill, decode y greedy ([ADR-022](design-decisions.md#adr-022-caché-kv-por-secuencia-fuera-del-motor)); CPU-mt con un `ThreadPool` ([ADR-023](design-decisions.md#adr-023-cpu-seq-con-bloques-en-registros-y-cpu-mt-por-salidas-idénticos-bit-a-bit)); operaciones en GPU, versión naive (`ops_gpu.h`, [ADR-024](design-decisions.md#adr-024-kernels-naive-y-tolerancia-gpu-frente-a-cpu-por-elemento)); `GpuKvCache` y `GpuEngine`, con la interfaz de la CPU ([ADR-025](design-decisions.md#adr-025-motor-gpu-con-interfaz-espejo-de-la-cpu)) y kernels naive u optimizados ([ADR-026](design-decisions.md#adr-026-versiones-de-la-lineal-según-las-filas-conservando-la-naive), [ADR-028](design-decisions.md#adr-028-lineal-con-mosaicos-en-memoria-compartida-para-el-prefill)) | Hecho en CPU (3.1–3.5) y GPU naive (4.1, 4.2); optimizaciones en curso |
| `include/tinyllm/sampling`, `src/sampling` | muestreo con una definición común ([ADR-031](design-decisions.md#adr-031-muestreo-con-un-sorteo-dado-por-el-host-y-orden-bitónico-en-la-gpu)): en CPU, orden completo e inversa de la acumulada; en GPU, un bloque por fila con orden bitónico y scan en memoria compartida; el uniforme lo da el host (`uniform(seed, step)`) | Hecho (5) |
| `include/tinyllm/server`, `src/server` | servidor con batching continuo ([ADR-032](design-decisions.md#adr-032-servidor-con-un-planificador-dueño-del-motor-y-decode-en-lote-real-en-la-gpu)): `Server` (cola con mutex y variable de condición, `std::future` por petición, un hilo planificador dueño del motor, métricas atómicas) y `BatchEngine` (`CpuBatchEngine`, `GpuBatchEngine` con `GpuEngine::decode_batch` y muestreo en la GPU) | Hecho (6) |
| `scripts/` | `prepare_corpus.py` | Hecho (1.1) |
| `tests/python` | pruebas de los scripts y de la integridad de los materiales de referencia (unittest, registradas en CTest) | Creciendo |
| `reference/` | modelo (especificación del forward), entrenamiento, exportación y medición en PyTorch; copia sin modificar con `SOURCE.md` y `SHA256SUMS` ([ADR-001](design-decisions.md#adr-001-materiales-de-referencia-provistos-y-su-integración)) | Integrado (2.1a) |
| `server_example/` | servidor de ejemplo con modelo de juguete, base del servidor de la etapa 6; copia sin modificar | Integrado (2.1a) |
| `external/course/ec2/common/` | `cuda_compat.h` provisto; copia sin modificar que hace toda la emulación de CUDA en CPU | Integrado (2.1b) |
| `notebooks/` | `00_setup_colab.ipynb` (entorno y pruebas), `01_corpus.ipynb` (corpus a Drive), `02_bpe_cpu.ipynb` (BPE sobre el corpus), `03_tokenizer.ipynb` (tokenizer e ids a Drive), `04_bpe_cpu_mt.ipynb` (seq contra mt), `05_bpe_gpu.ipynb` (GPU contra seq y mt, compute-sanitizer), `06_train.ipynb` (entrenamiento del modelo a Drive), `07_export.ipynb` (exportaciones para el motor), `08_engine_cpu.ipynb` (motor en CPU contra PyTorch), `09_engine_gpu.ipynb` (kernels y motor GPU contra la CPU y PyTorch, compute-sanitizer, bench, nsys), `10_sampling.ipynb` (muestreo: pruebas, sanitizer, CPU frente a GPU y PyTorch S5), `11_server.ipynb` (servidor: pruebas en la T4, sanitizers, ThreadSanitizer, demo, `bench_server`, nsys), `12_benchmarks.ipynb` (todas las mediciones del informe y el marcador S1–S7 en una sesión) | Hecho (0.4, 1.1 a 1.5, 2.1a, 2.3, 3.1–3.5, 4, 5, 6, 7) |
| `docs/` | arquitectura, ADR, herramientas, `journal.md` (problemas) y `experiments.md` | Vivo |

### Entrenamiento del BPE (CPU-seq)

```mermaid
flowchart LR
    T[train.txt<br/>bytes] --> S[secuencia de ids<br/>uint32]
    S --> C[1. contar pares<br/>tabla V×V + máximo]
    C --> Z[2. limpiar celdas tocadas]
    Z --> M[3. fusionar y compactar]
    M -->|768 veces| C
    M --> R[merges · vocab · tokens]
```

Cada paso es O(n) sobre la secuencia, que se acorta con cada fusión. Los mismos tres pasos son
los kernels de la 1.5: histograma con `atomicAdd`, reducción del máximo y compactación con *scan*.

### Entrenamiento del BPE (CPU-mt)

```mermaid
flowchart LR
    S[secuencia] --> P{{T tramos fijos}}
    P --> H1[hilo 0: histograma local]
    P --> H2[hilo T-1: histograma local]
    H1 --> R[reducción de celdas tocadas<br/>y mejor par]
    H2 --> R
    R --> C1[hilo 0: contar su salida]
    R --> C2[hilo T-1: contar su salida]
    C1 --> X[prefijo exclusivo]
    C2 --> X
    X --> W1[hilo 0: escribir]
    X --> W2[hilo T-1: escribir]
    W1 --> S
    W2 --> S
```

Las rachas `aaaa` que cruzan un borde se resuelven por paridad dentro de la racha
([ADR-015](design-decisions.md#adr-015-bpe-multihilo-histogramas-locales-y-fusión-con-prefijo)).

### Entrenamiento del BPE (GPU)

```mermaid
flowchart LR
    H[texto en el host] -->|H2D una vez| S[secuencia en la GPU<br/>uint32, dos búferes]
    S --> K1[memset tabla V×V<br/>+ conteo con atomicAdd]
    K1 --> K2[máximo de la clave<br/>conteo·2³² + ~índice<br/>warp → bloque → atomicMax]
    K2 -->|8 B| D{host: ¿conteo ≥ mínimo?}
    D -->|sí| K3[contar por bloque<br/>scan por bloque]
    K3 --> K4[prefijo exclusivo<br/>de los bloques]
    K4 --> K5[escribir en<br/>desplazamiento + prefijo]
    K5 -->|4 B: nueva longitud| S
    D -->|no| R[D2H tokens<br/>merges · vocab · tokens]
```

Por iteración solo cruzan PCIe 12 bytes; la secuencia y la tabla nunca salen de la GPU
([ADR-017](design-decisions.md#adr-017-bpe-en-gpu-histograma-con-atómicas-reducción-con-clave-de-64-bits-y-compactación-con-scan)).

### Codificación (encode)

```mermaid
flowchart LR
    X[texto] --> B[bytes como ids 0-255<br/>en lista enlazada]
    B --> H[montículo de candidatos<br/>rango, posición]
    H -->|sale el menor rango,<br/>el más a la izquierda| F[fusionar y empujar<br/>los dos pares vecinos nuevos]
    F --> H
    H -->|vacío| O[ids]
```

`decode` concatena los bytes de cada id. En streaming, `Utf8StreamDecoder` solo entrega
caracteres UTF-8 completos.

### Generación en el motor (prefill y decode)

```mermaid
flowchart LR
    P[prompt: N ids] --> PF[prefill<br/>N filas a la vez]
    PF -->|K, V e historia de la conv<br/>de las N posiciones| C[(KvCache<br/>de la secuencia)]
    PF --> L[logits de la<br/>última posición]
    L --> A[argmax]
    A -->|token| D[decode_step<br/>1 fila]
    C --> D
    D -->|K, V en pos;<br/>historia desplazada| C
    D --> L
```

Cada capa hace, sobre las filas nuevas: LN1 → convolución con la historia de la caché → residual;
LN2 → `qkv` → K y V a la caché → atención sobre todas las posiciones guardadas → `proj` → residual;
LN3 → `fc1` → GELU → `fc2` → residual. Al final, LN y logits solo de la última fila
([ADR-022](design-decisions.md#adr-022-caché-kv-por-secuencia-fuera-del-motor)).

### Operaciones en GPU (kernels naive)

`tinyllm::engine::gpu` (`ops_gpu.h`) tiene las mismas funciones que `cpu::`, sobre punteros de la
GPU y con un `cudaStream_t`. Cómo reparte cada kernel el trabajo
([ADR-024](design-decisions.md#adr-024-kernels-naive-y-tolerancia-gpu-frente-a-cpu-por-elemento)):

| Kernel | Grilla × bloque | Cada hilo | Memoria compartida |
| --- | --- | --- | --- |
| `embed`, `add`, `gelu`, `causal_conv1d` | ⌈elementos / 256⌉ × 256 | un elemento de la salida | — |
| `layernorm` | filas × 256 | columnas c = tid, tid + 256, …; reducción en árbol de la media y de la varianza | 256 floats |
| `linear_naive` | ⌈filas · out / 256⌉ × 256 | una salida (fila, o): producto punto completo; lee W con paso `in` entre hilos vecinos (no coalescente) | — |
| `linear_warp` (4.3a) | ⌈filas · out / 8⌉ × 256 | un warp por salida: el carril l suma k = l, l + 32, …; lee W y x coalescente; suma del warp con `__shfl_down_sync` | — |
| `linear_tiled` (4.3b) | ⌈filas / 32⌉ · ⌈out / 32⌉ × 1024 | un bloque por mosaico de 32 × 32 de la salida; trozos de x y W de 32 × 32 en memoria compartida (filas de 33 por los bancos); una salida por hilo | 2 × 32 × 33 floats (8,4 KB) |
| `linear_tiled4x4` (4.3b) | ⌈filas / 64⌉ · ⌈out / 64⌉ × 256 | un bloque por mosaico de 64 × 64; trozos de k de 16 guardados traspuestos; 4 × 4 salidas por hilo con x y W en registros. `gpu::linear` la usa desde 16 filas si W no cabe en L2 y desde 128 si cabe (`linear_uses_tiles`) | 2 × 16 × 65 floats (8,3 KB) |
| `attention_naive` (prefill) | consultas · cabezas × 128 | claves j = tid, tid + 128, … (puntuaciones), y columnas e = tid (salida) | claves visibles + 128 floats |
| `attention_split` (4.3c, decode) | ⌈visibles / 32⌉ × (consultas · cabezas), × 32 | un warp por trozo de 32 claves: q·k repartido en los carriles y sumado con `__shfl_xor_sync`; softmax en línea (m, l, o); escribe un parcial por trozo ([ADR-029](design-decisions.md#adr-029-atención-del-decode-con-las-claves-repartidas-split-k)) | — |
| `attention_combine` (4.3c) | consultas · cabezas × ≤ 128 | una columna: une los parciales con pesos exp(m_s − M) | — |
| `embed_rows`, `causal_conv1d_rows`, `update_conv_history_rows`, `store_kv_rows` (6) | filas · d / 256 × 256 | un hilo por (fila, columna); cada fila con su posición y su caché, por tablas de punteros ([ADR-032](design-decisions.md#adr-032-servidor-con-un-planificador-dueño-del-motor-y-decode-en-lote-real-en-la-gpu)) | — |
| `attention_rows` (6) | ⌈visibles máx. / 32⌉ × (filas · cabezas), × 32 | el trozo split-K de `attention_split` (función de dispositivo común) sobre la caché y la posición de cada fila; luego `attention_combine` | — |

El motor marca con NVTX (`prefill`, `decode`, `capa`, `logits`; `sample` el muestreo y `tokenize` el servidor) las fases que nsys dibuja en la
línea de tiempo (ADR-030); en la emulación las marcas no hacen nada.

```mermaid
flowchart LR
    Q[bloque = consulta i, cabeza h] --> F1[1. puntuaciones q·k·escala<br/>hilos sobre las claves]
    F1 --> R1[máximo del bloque<br/>reducción en árbol]
    R1 --> F2[2. exp de cada puntuación<br/>menos el máximo]
    F2 --> R2[suma del bloque]
    R2 --> F3[3. salida = Σ p·V<br/>hilos sobre head_dim]
```

Las pruebas comparan cada kernel con su gemelo CPU con una cota por elemento,
c · √k · ε · magnitud (`compare_with_bounds`), en lugar de igualdad: la GPU suma en otro orden y usa
FMA.

### Motor en GPU

`GpuEngine` repite el forward de la CPU con `gpu::` y punteros de la GPU
([ADR-025](design-decisions.md#adr-025-motor-gpu-con-interfaz-espejo-de-la-cpu)). Los pesos se suben
una sola vez; por cada llamada solo cruzan PCIe los ids de entrada (hacia la GPU) y los logits de la
última fila (hacia el host). Copiar los logits es la única espera: todos los kernels van al stream por
defecto, que los ejecuta en orden.

```mermaid
sequenceDiagram
    participant H as Host (CPU)
    participant G as GPU (stream por defecto)
    H->>G: pesos (una vez, en el constructor)
    loop prefill y cada paso de decode
        H->>G: ids de los tokens nuevos
        H-)G: embed, y por capa: LN, conv, historia, LN, qkv, store_kv, atención, proj, LN, fc1, GELU, fc2 (+ residuales)
        H-)G: LN final y logits de la última fila
        G->>H: logits (V floats): la copia espera a todos los kernels
        Note over H: argmax en el host y siguiente token
    end
```

`GpuKvCache` guarda K, V y la historia de la convolución en la GPU. `update_conv_history` y `store_kv`
son operaciones de `ops.h`, con gemelo CPU, que también usa `CpuEngine`.

## 5. Modos de compilación

| Modo | Comando | Kernels `.cu` | Uso |
| --- | --- | --- | --- |
| CPU (por defecto) | `cmake -S . -B build` | g++ + emulación en CPU (cabecera provista) | desarrollo y pruebas sin GPU |
| CUDA | `cmake -S . -B build-cuda -DUSE_CUDA=ON` | nvcc, `sm_75` | validación y mediciones en la T4 |
| Sanitizers | `-DTINYLLM_SANITIZER=thread` o `address` | igual que CPU | carreras y accesos inválidos |

Detalle en [ADR-003](design-decisions.md#adr-003-tres-modos-de-compilación-cpu-emulado-y-cuda) y [ADR-019](design-decisions.md#adr-019-emulación-de-cuda-con-la-cabecera-provista-y-una-capa-fina-propia).

## 6. Disposiciones de datos

| Dato | Formato | Dónde |
| --- | --- | --- |
| Tokenizer | texto: `tinyllm-bpe 1`, `merges M`, M líneas `a b` | `data/tokenizer/*.bpe` |
| Ids de entrenamiento | `uint16` little-endian, sin cabecera | `data/tokens/{train,val}.bin` |
| Pesos del motor | little-endian: `TLLM`, versión `uint32` = 1, 7 × `int32` (vocab, d_model, capas, cabezas, contexto, ancho de la convolución, ventana) y después todos los tensores en `float32`, fila mayor, en el orden de `export.py --format` | `export/<nombre>/weights.bin` |
| Salidas de referencia | JSON: `config` y, por prompt (1, 8, 32, 128 tokens y el contexto completo), sus ids, los logits de la última posición y hasta 50 tokens greedy con caché KV | `export/<nombre>/reference.json` |

Orden de los tensores en `weights.bin`:

```
tok_emb [V, d] · pos_emb [N_max, d]
por capa: ln1.w, ln1.b [d] · conv.w [d, ancho], conv.b [d] · ln2.w, ln2.b [d]
          qkv.w [3d, d], qkv.b [3d]   (filas: todas las q, luego k, luego v; cabeza h = filas h·64 … +64)
          proj.w [d, d], proj.b [d] · ln3.w, ln3.b [d]
          fc1.w [4d, d], fc1.b [4d] · fc2.w [d, 4d], fc2.b [d]
ln_f.w, ln_f.b [d]
```

Convenciones que el motor debe respetar: lineal `y = x · Wᵀ + b`; LayerNorm con ε = 1e-5 y varianza
sesgada; GELU exacta `0,5·x·(1 + erf(x/√2))`; atención escalada por `1/√64`; la convolución en la
posición `t` es `b[c] + Σ_j w[c][j] · x[t − (ancho−1) + j][c]`, con ceros antes de la posición 0;
logits = `x · tok_embᵀ`.

**Pesos en memoria (3.1).** Un único búfer de `float32` alineado a 64 bytes con el contenido de
`weights.bin` tras la cabecera, en el mismo orden. `WeightsLayout` da el desplazamiento de cada
tensor y `layer_weights(layout, base, l)` los punteros de una capa sobre cualquier copia del
búfer (en la etapa 4, la de la GPU). Detalle en [ADR-020](design-decisions.md#adr-020-pesos-del-motor-en-un-único-búfer-con-disposición-calculada).

**Caché KV (3.3).** Una `KvCache` por secuencia: por capa, K y V `[max_seq_len, d_model]` (fila =
posición, cabezas una tras otra) y la historia de la convolución `[conv_width − 1, d_model]`.
Ocupa 2 × capas × contexto × d × 4 B: 3,1 MB en el modelo entrenado y 201 MB en el de 154 M
([ADR-022](design-decisions.md#adr-022-caché-kv-por-secuencia-fuera-del-motor)).

*(Se completa en las etapas 4 y 6: la caché en la GPU y por lote.)*
