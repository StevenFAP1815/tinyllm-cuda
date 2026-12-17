# tinyllm-cuda

Motor de inferencia de un modelo de lenguaje pequeño escrito en C++ y CUDA: tokenizer BPE
entrenado en GPU, forward pass de un transformer solo-decoder con caché KV, muestreo y un
servidor concurrente con batching continuo, medido contra CPU y PyTorch en una Tesla T4.

> Proyecto final académico. Estado: **Etapa 8** (informe y notebook maestro): tokenizer BPE completo
> (entrenar y codificar en CPU-seq, CPU-mt y GPU, formato `.bpe`); materiales de referencia
> integrados, modelo entrenado (1000 pasos, perplejidad de validación 38,2) y exportado para el
> motor junto con 4 configuraciones de escala (hasta 154 M de parámetros); motor en CPU con
> caché KV (prefill, decode y greedy), validado contra PyTorch, en uno o varios hilos; kernels
> GPU naive de cada operación, comparados con sus gemelos CPU, y el motor completo en GPU con la
> misma interfaz que el de CPU; sus optimizaciones (lineal con un warp por salida y con mosaicos,
> atención del decode con las claves repartidas) y la línea de tiempo con nsys y NVTX; muestreo del
> siguiente token (greedy, temperatura, top-k y top-p) en CPU y GPU, reproducible con una semilla;
> servidor concurrente con batching continuo: un hilo planificador dueño de la GPU y un paso de
> decode en lote para todas las peticiones activas; mediciones del informe y marcador S1–S7 contra
> PyTorch en una sola sesión (notebook `12_benchmarks`, EXP-023); informe y notebook maestro.

| Qué | Dónde |
| --- | --- |
| Informe, con las gráficas y el resumen de todos los experimentos | [`report/report.pdf`](report/report.pdf) |
| Pruebas: build CPU y build CUDA, todo CTest | `./run_all_tests.sh` |
| Notebook que clona, compila, prueba y reproduce cada tabla y figura del informe | [`notebooks/master.ipynb`](notebooks/master.ipynb) |
| Demo: el servidor atiende a varios clientes a la vez, con métricas en vivo | [`notebooks/13_demo.ipynb`](notebooks/13_demo.ipynb) |
| Pesos entrenados y tokenizer | se reproducen con los notebooks `01`, `03`, `06` y `07` (sección [Colab](#colab)); el corpus, el tokenizer y los pesos quedan en `MyDrive/tinyllm/` |
| Registro completo de experimentos, problemas y decisiones | `docs/experiments.md`, `docs/journal.md`, `docs/design-decisions.md` |

| Marcador en la T4 (EXP-024) | Nuestro | PyTorch GPU (eager) | Torch / nuestro |
| --- | --- | --- | --- |
| S1 decode del entrenado, contexto 256 | 0,54 ms | 4,81 ms | 8,9× |
| S2 decode del 154 M, lote 16, contexto 2048 | 28,4 ms | 44,5 ms | 1,6× |
| S3 prefill del 154 M, 2048 tokens | 1 805 ms | 269 ms | 0,15× |
| S4 atención causal, N = 2048 | 111 ms | 3,22 ms | 0,029× |
| S5 top-p 0,9, lote 64 | 0,066 ms | 0,40 ms | 6,0× |
| S6 entrenar 768 fusiones (frente a Hugging Face en CPU) | 146 ms | 1 449 ms | 9,9× |
| S7 servidor, 16 clientes (tokens/s) | 10 410 | 2 391 | 4,4× |

## Requisitos

| Herramienta | Versión mínima | Para qué |
| --- | --- | --- |
| g++ o clang | C++17 | todo el proyecto |
| CMake | 3.18 | sistema de build |
| CUDA Toolkit (nvcc) | 12.x | solo con `-DUSE_CUDA=ON` |
| Git | cualquiera | descargar GoogleTest (pruebas) |

## Compilar y probar

```bash
# Solo CPU (funciona en cualquier máquina)
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure

# Con el motor GPU (Colab con T4)
cmake -S . -B build-cuda -DUSE_CUDA=ON
cmake --build build-cuda -j
./build-cuda/apps/tinyllm_info

# Todo de una vez: CPU siempre, GPU si hay nvcc
./run_all_tests.sh
```

Una vez por copia del repositorio, `git config core.hooksPath .githooks` activa un hook de
pre-commit: si el commit toca algún `.cu`, comprueba que ningún kernel retorne antes de una barrera
de bloque (`tests/python/test_cuda_barriers.py`).

Al cambiar el motor, `python scripts/mutation/run.py --build-dir build` introduce uno a uno los
errores típicos de `scripts/mutation/mutants.py` (varianza sin sesgo, K en otra posición, una
salida sin calcular en el reparto entre hilos, una reducción de bloque incompleta en un kernel…) y
comprueba que alguna prueba falla con cada uno;
restaura el código al terminar. Tarda unos minutos, por eso no forma parte de CTest.

Opciones de CMake:

| Opción | Valor por defecto | Efecto |
| --- | --- | --- |
| `USE_CUDA` | `OFF` | agrega el motor GPU (arquitectura `75`, la T4) |
| `TINYLLM_BUILD_TESTS` | `ON` | compila las pruebas con GoogleTest y las registra en CTest |
| `TINYLLM_SANITIZER` | vacío | `address` o `thread` (ThreadSanitizer para el servidor) |
| `TINYLLM_WARNINGS_AS_ERRORS` | `OFF` | `-Werror` |

## Colab

Las tablas del informe se miden en Colab, con CPU y GPU en la misma sesión; la laptop solo
aporta una tabla aparte y opcional (ADR-016). Cada notebook es autocontenido (monta Drive y
clona la rama indicada en `BRANCH`):

| Notebook | Qué hace | Deja en `MyDrive/tinyllm/` |
| --- | --- | --- |
| `00_setup_colab.ipynb` | compila, corre todas las pruebas y `bench_memory` en la T4 | `results/raw/<sello>/` |
| `01_corpus.ipynb` | descarga y limpia el Quijote, divide 90/10 | `data/corpus/` |
| `02_bpe_cpu.ipynb` | entrena el BPE y analiza las fusiones | `results/raw/<sello>/bpe_cpu_seq/` |
| `03_tokenizer.ipynb` | guarda el tokenizer y codifica train/val a ids | `data/tokenizer/`, `data/tokens/` |
| `04_bpe_cpu_mt.ipynb` | compara BPE secuencial y multihilo en la misma sesión | `results/raw/<sello>/bpe_cpu_mt/` |
| `05_bpe_gpu.ipynb` | BPE en la T4 contra CPU-seq y CPU-mt (256, 512 y 768 fusiones), compute-sanitizer | `results/raw/<sello>/bpe_gpu/` |
| `06_train.ipynb` | entrena el modelo con `reference/train.py` sobre los ids del tokenizer; curvas de pérdida y muestra greedy | `runs/<RUN>/` |
| `07_export.ipynb` | exporta con `reference/export.py` el modelo entrenado y 4 configuraciones de escala; comprueba el formato de `weights.bin` tensor por tensor | `export/<nombre>/` |
| `08_engine_cpu.ipynb` | valida el motor en CPU contra PyTorch en las 5 exportaciones: el cargador contra `model.pt`, y los logits y los 50 tokens greedy contra `reference.json` | `results/raw/<sello>/engine_cpu/` |
| `09_engine_gpu.ipynb` (se genera con `scripts/notebooks/make_nb09.py`) | cada kernel GPU del motor contra su gemelo CPU en la T4, con la cota por elemento de ADR-024, también en los tamaños del modelo más grande; compute-sanitizer; el motor GPU contra la CPU y contra PyTorch (5 exportaciones); kernels naive frente a optimizados; ncu (contadores de la lineal y tiempo por kernel) | `results/raw/<sello>/{ops_gpu,engine_gpu,engine_gpu_bench,ncu}/` |
| `10_sampling.ipynb` (`make_nb10.py`) | muestreo en GPU contra la CPU (mismo token con la misma semilla) y su medición frente a PyTorch | `results/raw/<sello>/sampling/` |
| `11_server.ipynb` (`make_nb11.py`) | servidor con batching continuo: pruebas, ThreadSanitizer, compute-sanitizer, demo, lotes, latencia y nsys | `results/raw/<sello>/server/` |
| `12_benchmarks.ipynb` (`make_nb12.py`) | todas las mediciones de la etapa 7 y el marcador S1–S7 contra PyTorch | `results/raw/<sello>/bench/` |
| **`master.ipynb`** (`make_master.py`) | **notebook maestro:** `run_all_tests.sh`, corrección contra PyTorch y todas las tablas y figuras del informe, con un resumen final | `results/raw/<sello>/bench/` |
| `13_demo.ipynb` (`make_nb13.py`) | demo: 8 clientes con 4 prompts cada uno (20–200 tokens), servidor con lote máximo 4 y métricas en vivo; la misma carga en GPU y en CPU | (solo salida en pantalla) |

## Modelo de referencia

`reference/` (PyTorch), `server_example/` y `external/course/ec2/common/cuda_compat.h` son
materiales de referencia copiados sin modificar ([ADR-001](docs/design-decisions.md#adr-001-materiales-de-referencia-provistos-y-su-integración));
cada carpeta tiene un `SOURCE.md` y un `SHA256SUMS`. Entrenamiento con los ids del tokenizer:

```bash
python reference/train.py --data <MyDrive>/tinyllm/data/tokens --out <MyDrive>/tinyllm/runs/steps-1000 --vocab-size 1024 --steps 1000 --eval-every 125
```

El modelo que usa el motor es el de **1000 pasos** (validación 3,642 nats/token, perplejidad 38,2):
con 3000 pasos el modelo memoriza el corpus ([EXP-007 y EXP-008](docs/experiments.md),
[ADR-018](docs/design-decisions.md#adr-018-modelo-exportado-1000-pasos-detención-por-duración-del-calendario)).
Las curvas de pérdida están en `results/figures/`.

Exportaciones para el motor (`notebooks/07_export.ipynb`, [EXP-009](docs/experiments.md)), en
`MyDrive/tinyllm/export/<nombre>/`: `weights.bin`, `model.pt` y `reference.json` (logits de la
última posición y hasta 50 tokens greedy por prompt). Formato en
[docs/architecture.md](docs/architecture.md).

| Nombre | Configuración | Parámetros | `weights.bin` |
| --- | --- | --- | --- |
| `trained` | d 256, 6 capas, contexto 256 (entrenado) | 5,08 M | 20,3 MB |
| `scale_512x6_c512` | d 512, 6 capas, contexto 512 | 19,7 M | 78,9 MB |
| `scale_512x6_c512_w128` | igual, con ventana deslizante de 128 | 19,7 M | 78,9 MB |
| `scale_768x12_c1024` | d 768, 12 capas, contexto 1024 | 86,7 M | 346,8 MB |
| `scale_1024x12_c2048` | d 1024, 12 capas, contexto 2048 | 154,4 M | 617,6 MB |

El motor los lee con `ModelWeights::load` (valida firma, versión, configuración, tamaño exacto y
que no haya `NaN`/`Inf`). Para inspeccionar un archivo:

```bash
./build/apps/tinyllm_weights export/trained/weights.bin          # configuración y tabla por tensor
./build/apps/tinyllm_weights export/trained/weights.bin --tsv    # solo la tabla, para comparar en Python
```

Para generar con el motor en CPU o en GPU:

```bash
# demo: texto -> tokenizer -> greedy -> texto
./build/apps/tinyllm_generate --weights export/trained/weights.bin --tokenizer quijote-1024.bpe \
    --text "En un lugar de la Mancha" --tokens 50
# validación: un prompt de ids por línea; escribe logits, greedy y tiempos por prompt
./build/apps/tinyllm_generate --weights export/trained/weights.bin --prompts prompts.txt --out out.txt
# --threads N reparte las lineales y la atención entre N hilos; el resultado es el mismo bit a bit
# --device gpu usa el motor en GPU (build con -DUSE_CUDA=ON); misma salida, logits dentro de 1e-3
# muestreo en lugar de greedy (en la GPU con --device gpu); la misma semilla repite el texto
./build/apps/tinyllm_generate --weights export/trained/weights.bin --tokenizer quijote-1024.bpe \
    --text "En un lugar de la Mancha" --temperature 0.8 --top-k 40 --top-p 0.9 --seed 1
# muestreo CPU frente a GPU, con y sin copias (escenario S5)
./build/bench/bench_sampling --out results/sampling --rows 1,4,16,64
# servidor: 4 clientes × 3 peticiones, batching continuo y métricas en vivo (--device cpu|gpu)
./build-cuda/apps/tinyllm_server --weights export/trained/weights.bin --tokenizer quijote-1024.bpe --clients 4 --requests 3
# servidor medido: decode en lote 1/4/16/64, latencia p50/p95 con 1/4/16 clientes, atomic frente a mutex
./build-cuda/bench/bench_server --weights export/trained/weights.bin --out results/server --device gpu
# medición de la lineal y del prefill/decode, CPU-seq frente a CPU-mt
./build/bench/bench_engine_cpu --out results/engine --threads 1,2 --weights export/trained/weights.bin --name trained
# lo mismo en GPU (eventos CUDA): kernels naive frente a optimizados, 4 versiones de la lineal de 1 a 256 filas
./build-cuda/bench/bench_engine_gpu --out results/engine --weights export/trained/weights.bin --name trained
# una sola corrida del decode entre cudaProfilerStart/Stop, para ncu --profile-from-start off
./build-cuda/bench/bench_engine_gpu --out /tmp/p --profile decode --weights export/trained/weights.bin
```

Motor GPU en la T4, kernels naive (4.2) frente a optimizados (4.3), mediana de 10 corridas con
eventos CUDA ([EXP-016, EXP-019 y EXP-020](docs/experiments.md)). La CPU-seq es de otra sesión de
Colab ([EXP-012](docs/experiments.md)), solo como referencia:

| Caso | CPU-seq | GPU-naive | GPU optimizado |
| --- | --- | --- | --- |
| `trained`, prefill de 256 tokens | 520 ms | 43,9 ms | 4,16 ms |
| `trained`, decode tras 128 tokens | 5,11 ms/token | 2,62 ms/token | 0,431 ms/token |
| `scale_1024x12_c2048`, prefill de 64 tokens | 4,32 s | 338 ms | 17,1 ms |
| `scale_1024x12_c2048`, decode tras 128 tokens | 85,4 ms/token | 17,6 ms/token | 3,20 ms/token |
| `scale_1024x12_c2048`, decode tras 1900 tokens | — | 26,4 ms/token | 4,23 ms/token |

Optimizaciones: la lineal con un warp por salida en el decode ([ADR-026](docs/design-decisions.md#adr-026-versiones-de-la-lineal-según-las-filas-conservando-la-naive)) y con mosaicos en memoria compartida en el prefill ([ADR-028](docs/design-decisions.md#adr-028-lineal-con-mosaicos-en-memoria-compartida-para-el-prefill)); la atención del decode con las claves repartidas entre warps ([ADR-029](docs/design-decisions.md#adr-029-atención-del-decode-con-las-claves-repartidas-split-k)).
En una laptop con Windows y núcleos reales (tabla aparte de las de Colab, ADR-016), el mismo
benchmark con 1, 2, 4 y 8 hilos y el entorno de la máquina (CPU, energía, plan de energía,
compilador y commit) en `results/raw/<sello>/engine_cpu_laptop/`. Se niega a medir con batería:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\bench_engine_cpu_laptop.ps1 `
    -Trained <ruta>\trained\weights.bin -Large <ruta>\scale_1024x12_c2048\weights.bin
```

## Tokenizer

```bash
# Entrenar 768 fusiones y guardar el tokenizer
./build/apps/tinyllm_bpe_train --input data/corpus/train.txt --vocab-size 1024 --save quijote-1024.bpe
# Lo mismo con 2 hilos, verificando que las fusiones coinciden con la versión secuencial
./build/apps/tinyllm_bpe_train --input data/corpus/train.txt --threads 2 --compare
# En la GPU (build-cuda), con calentamiento y desglose por fase; --compare verifica contra CPU-seq
./build-cuda/apps/tinyllm_bpe_train --input data/corpus/train.txt --gpu --warmup 1 --repeat 10 --compare
# Codificar un texto a ids uint16 (y verificar la ida y vuelta)
./build/apps/tinyllm_encode --tokenizer quijote-1024.bpe --input data/corpus/val.txt --output val.bin
```

## Código CUDA sin GPU

Los `.cu` compilan en dos modos con `include/tinyllm/common/cuda_compat.h`:
con nvcc corren en la GPU; sin nvcc se compilan con g++ y los kernels se ejecutan en CPU.
La emulación (bloques, hilos, `__syncthreads`, memoria compartida, shuffles de warp y atómicas) es
la de la cabecera provista `external/course/ec2/common/cuda_compat.h`, sin modificar; la cabecera
del proyecto es una capa fina que agrega lo que falta: lanzamiento con memoria compartida dinámica,
eventos, streams, memoria fijada y algunas atómicas e intrínsecas
([ADR-019](docs/design-decisions.md#adr-019-emulación-de-cuda-con-la-cabecera-provista-y-una-capa-fina-propia)).
La emulación sirve para probar corrección, nunca para medir tiempos. Para que un kernel sea portable:

- Lanzar con `TINYLLM_LAUNCH(kernel, grid, block, smem, stream, args...)` en lugar de `<<< >>>`.
- Declarar memoria compartida dinámica con `TINYLLM_DYNAMIC_SHARED(tipo, nombre)`.
- No depender del orden ni del paralelismo entre bloques.
- No retornar antes de un `__syncthreads`: usar guardas (`if (i < n) {...}`) para que todos los
  hilos lleguen a cada barrera. Los shuffles los llaman todos los carriles del warp.

En CMake, `tinyllm_target_cuda_sources(objetivo archivos.cu...)` elige el modo según `USE_CUDA`.

## Estructura

```
include/tinyllm/   interfaces públicas de cada módulo (common, tokenizer, engine, sampling, server)
src/               implementación; cada módulo es una biblioteca estática
apps/              ejecutables (tinyllm_info, tinyllm_bpe_train, tinyllm_encode, tinyllm_weights, tinyllm_generate; luego servidor)
tests/unit/        una prueba por componente; cada kernel GPU contra su gemelo CPU
tests/integration/ motor completo contra las salidas de referencia de PyTorch
bench/             harness de benchmarks (mediana, dispersión, CSV)
reference/         modelo, entrenamiento, exportación y medición en PyTorch (referencia, sin modificar)
server_example/    servidor de ejemplo con modelo de juguete (referencia, sin modificar)
external/          cabecera de emulación de CUDA provista (referencia, sin modificar)
scripts/           corpus, mediciones, generadores de notebooks (notebooks/) y mutación (mutation/)
notebooks/         notebooks de Colab (sin salidas guardadas)
results/           CSV crudos y figuras del informe
docs/              architecture.md, design-decisions.md (ADR), tools-analysis.md, registros e informe
data/              (no versionado) corpus, IDs y pesos; viven en Google Drive
```

## Flujo de trabajo en Git

Una rama y un PR pequeño por subetapa (`etapa-N/N.M-descripcion`), commits con
[Conventional Commits](https://www.conventionalcommits.org/es/v1.0.0/) y squash merge a `main`.
