# tinyllm-cuda

Motor de inferencia de un modelo de lenguaje pequeño escrito en C++ y CUDA: tokenizer BPE
entrenado en GPU, forward pass de un transformer solo-decoder con caché KV, muestreo y un
servidor concurrente con batching continuo, medido contra CPU y PyTorch en una Tesla T4.

> Proyecto final académico. Estado: **Etapa 0** (fundaciones).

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

Opciones de CMake:

| Opción | Valor por defecto | Efecto |
| --- | --- | --- |
| `USE_CUDA` | `OFF` | agrega el motor GPU (arquitectura `75`, la T4) |
| `TINYLLM_BUILD_TESTS` | `ON` | compila las pruebas con GoogleTest y las registra en CTest |
| `TINYLLM_SANITIZER` | vacío | `address` o `thread` (ThreadSanitizer para el servidor) |
| `TINYLLM_WARNINGS_AS_ERRORS` | `OFF` | `-Werror` |

## Colab

`notebooks/00_setup_colab.ipynb` prepara una sesión con T4: monta Drive, clona la rama indicada,
compila, ejecuta todas las pruebas y guarda el entorno y `bench_memory` en `MyDrive/tinyllm/`.

## Código CUDA sin GPU

Los `.cu` compilan en dos modos con `include/tinyllm/common/cuda_compat.h`:
con nvcc corren en la GPU; sin nvcc se compilan con g++ y los kernels se ejecutan en CPU
(bloques, hilos, `__syncthreads`, memoria compartida, shuffles de warp, atómicas y eventos emulados).
La emulación sirve para probar corrección, nunca para medir tiempos. Para que un kernel sea portable:

- Lanzar con `TINYLLM_LAUNCH(kernel, grid, block, smem, stream, args...)` en lugar de `<<< >>>`.
- Declarar memoria compartida dinámica con `TINYLLM_DYNAMIC_SHARED(tipo, nombre)`.
- No depender del orden ni del paralelismo entre bloques.

En CMake, `tinyllm_target_cuda_sources(objetivo archivos.cu...)` elige el modo según `USE_CUDA`.

## Estructura

```
include/tinyllm/   interfaces públicas de cada módulo (common, tokenizer, engine, sampling, server)
src/               implementación; cada módulo es una biblioteca estática
apps/              ejecutables (tinyllm_info, y luego cli, servidor y benchmarks)
tests/unit/        una prueba por componente; cada kernel GPU contra su gemelo CPU
tests/integration/ motor completo contra las salidas de referencia de PyTorch
bench/             harness de benchmarks (mediana, dispersión, CSV)
reference/         modelo, entrenamiento y exportación en PyTorch
scripts/           corpus, gráficas y utilidades
notebooks/         notebooks de Colab (sin salidas guardadas)
results/           CSV crudos y figuras del informe
docs/              architecture.md, design-decisions.md (ADR), tools-analysis.md, registros e informe
data/              (no versionado) corpus, IDs y pesos; viven en Google Drive
```

## Flujo de trabajo en Git

Una rama y un PR pequeño por subetapa (`etapa-N/N.M-descripcion`), commits con
[Conventional Commits](https://www.conventionalcommits.org/es/v1.0.0/) y squash merge a `main`.
