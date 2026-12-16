# Análisis de herramientas

Qué herramientas usa el proyecto, para qué, por qué se eligieron frente a otras y en qué
subetapa entran. Se actualiza cuando se incorpora una herramienta nueva.

## Resumen

| Herramienta | Versión | Para qué | Dónde se usa | Desde |
| --- | --- | --- | --- | --- |
| C++ | C++17 | todo el motor, tokenizer, muestreo y servidor | `src/`, `bench/`, `tests/` | 0.1 |
| CUDA (nvcc) | 12.x, `sm_75` | kernels GPU | `.cu` con `USE_CUDA=ON` | 0.1 |
| CMake + CTest | ≥ 3.18 | build multiplataforma y registro de pruebas | raíz y cada carpeta | 0.1 |
| GoogleTest | 1.15.2 | pruebas unitarias e integración; oráculos independientes (BPE) | `tests/` | 0.1 |
| Python 3 (biblioteca estándar) + `unittest` | ≥ 3.8 | preparación de datos y sus pruebas | `scripts/`, `tests/python` | 1.1 |
| NumPy | la de Colab | leer los ids `uint16` en los notebooks y en `train.py` | `notebooks/`, `reference/` | 1.3 |
| Proyecto Gutenberg | ebook #2000 | corpus en español de dominio público | `prepare_corpus.py` | 1.1 |
| ThreadSanitizer / AddressSanitizer | gcc 13 | carreras de datos y accesos inválidos (TSan sobre el BPE multihilo desde la 1.4 y sobre el motor CPU-mt desde la 3.5, notebook 08) | `-DTINYLLM_SANITIZER=` | 0.5 |
| `cuda_compat.h` (provisto) | sin versión; SHA-256 en `SHA256SUMS` | correr kernels CUDA sin GPU: emulación con un hilo de sistema por hilo CUDA | todos los `.cu`, a través de la capa propia `include/tinyllm/common/cuda_compat.h` (ADR-019) | 0.5 (propio), 2.1b (provisto) |
| Google Colab (Tesla T4) | — | entrenar, validar y medir en GPU | `notebooks/` | 0.4 |
| Google Drive | — | pesos, checkpoints y resultados persistentes | notebooks | 0.4 |
| PyTorch | la de Colab | modelo de referencia, entrenamiento, comparación | `reference/`, `06_train.ipynb` | 2.1a |
| Matplotlib | la de Colab | curvas de pérdida y gráficas del informe | notebooks | 2.1a |
| Hugging Face `tokenizers` | la de pip | punto de comparación del BPE | benchmarks del tokenizer | 7.1 |
| compute-sanitizer | CUDA 12 | errores de memoria (`memcheck`) y carreras en memoria compartida (`racecheck`) en kernels reales | pruebas GPU en Colab (BPE desde la 1.5; kernels del motor desde la 4.1, también con `synccheck`, barreras en código divergente, e `initcheck`, lecturas sin inicializar; el motor GPU completo desde la 4.2, con `memcheck` e `initcheck`) | 1.5 |
| Nsight Systems (nsys) | CUDA 12 (o `nsight-systems-cli` del repositorio de NVIDIA) | línea de tiempo y tiempo por kernel sin detener la GPU (cierra P-013, ADR-030); rangos NVTX del motor (`common/nvtx.h`, NVTX3 solo cabeceras) | perfilado | 4.4 / 7.3 |
| Nsight Compute (ncu) | CUDA 12 | contadores por kernel (sectores por pedido, ocupación, DRAM, esperas) y tiempo por kernel de una región marcada con `cudaProfilerStart`/`Stop`, con `--clock-control none` | por qué un kernel tarda lo que tarda; qué kernel pesa en el prefill y el decode (ADR-027) | 4.3a / 7.3 |
| Git + GitHub | — | control de versiones, PRs por subetapa | todo | 0.1 |

## Detalle

### C++17
- **Por qué:** es estándar y portable entre g++ y nvcc; `std::thread`, `std::future`, `std::condition_variable` y `std::filesystem` cubren el servidor y el harness sin dependencias.
- **Por qué no C++20:** nvcc de Colab soporta C++17 de forma estable en código de host y dispositivo; `std::barrier` o `std::atomic_ref` no son imprescindibles.

### CUDA y la Tesla T4
- Turing, compute capability 7.5, 40 SM, 16 GB GDDR6, ~320 GB/s pico, 48 KiB de memoria compartida por bloque por defecto.
- Prohibido en el motor, el tokenizer y el muestreo: cuBLAS, CUB, Thrust y cuDNN (solo como comparación en benchmarks).
- Se compila con `-lineinfo` para que compute-sanitizer y ncu muestren líneas de código.

### CMake + CTest
- **Por qué:** un mismo `cmake .. && make` compila con y sin GPU (`-DUSE_CUDA=ON`), y CMake soporta CUDA como lenguaje nativo.
- Funciones propias: `tinyllm_configure_target` (advertencias, sanitizers), `tinyllm_target_cuda_sources` (modo CUDA o emulado) y `tinyllm_add_test`.

### GoogleTest
- **Por qué:** pruebas parametrizadas (barrido de tamaños e hilos), `GTEST_SKIP` para máquinas sin GPU y descubrimiento automático en CTest.
- **Alternativas:** Catch2 o un framework propio ([ADR-004](design-decisions.md#adr-004-googletest-descargado-por-git-con-versión-fijada)).

### Sanitizers
- **ThreadSanitizer:** obligatorio sobre el servidor; también se usa sobre la emulación de CUDA y el ThreadPool. En la 0.5 detectó una carrera real en `atomicAdd(float)` emulado.
- **AddressSanitizer:** desbordes y usos después de liberar; sobre kernels emulados detecta accesos fuera de rango que en GPU pasarían desapercibidos.
- **compute-sanitizer:** el equivalente en GPU real; obligatorio sobre las pruebas GPU.

### Google Colab
- **Limitaciones que condicionan el diseño:** las sesiones mueren y borran el disco (todo persistente va a Drive y Git), la CPU tiene 2 núcleos virtuales (CPU-mt se barre de 1 a 2 hilos) y ncu puede fallar por permisos.

### Entorno de desarrollo sin GPU
- nvcc 12.6 instalado con micromamba (conda-forge) para comprobar que el código compila con nvcc sin advertencias. Las pruebas de kernels reales se omiten sin GPU y se validan en Colab.

### Python para preparar datos
- **Por qué solo la biblioteca estándar:** los scripts corren igual en Colab, en una laptop o en CI sin instalar nada; `unicodedata` cubre la normalización NFC y `hashlib` la huella del corpus.
- **Pruebas:** `unittest` (incluido en Python), registradas en CTest como `python.prepare_corpus`, así `run_all_tests.sh` las ejecuta junto a las de C++.
- **Notebooks como banco de análisis:** desde la 1.2 los notebooks también analizan salidas del C++ (por ejemplo `merges.tsv`) con `csv` y `str.count`, sin pandas, para que la lógica se pueda probar fuera de Colab.
- **Entrenamiento (2.1a):** `reference/train.py` se ejecuta sin modificar; el notebook lo lanza como proceso aparte (`python -u`) y copia su salida en vivo a `train.log` en Drive, para que un error quede registrado aunque la sesión muera. PyTorch y Matplotlib son los que trae Colab: no se instala nada. `torch.load` con `weights_only=True` (lo predeterminado desde PyTorch 2.6) lee los checkpoints de `train.py` porque solo contienen tensores, números y diccionarios.
- **Descarga:** el corpus se descarga en Colab; en el entorno de desarrollo `gutenberg.org` no es accesible, por eso el script acepta `--input` con un archivo local.
