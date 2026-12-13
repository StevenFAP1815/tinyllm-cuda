# Decisiones de diseño (ADR)

Registro de decisiones de arquitectura (*Architecture Decision Records*). Cada ADR responde: qué
problema había, qué se decidió, qué alternativas se descartaron y qué consecuencias trae.
Un ADR no se borra: si una decisión cambia, se marca como **Reemplazado por ADR-XXX** y se escribe uno nuevo.

| ADR | Título | Estado | Subetapa |
| --- | --- | --- | --- |
| [001](#adr-001-implementación-propia-de-los-archivos-de-referencia) | Implementación propia de los archivos de referencia | Aceptado | Plan |
| [002](#adr-002-una-rama-y-un-pr-pequeño-por-subetapa) | Una rama y un PR pequeño por subetapa | Aceptado | Plan |
| [003](#adr-003-tres-modos-de-compilación-cpu-emulado-y-cuda) | Tres modos de compilación: CPU, emulado y CUDA | Aceptado | 0.1 / 0.5 |
| [004](#adr-004-googletest-descargado-por-git-con-versión-fijada) | GoogleTest descargado por git con versión fijada | Aceptado | 0.1 |
| [005](#adr-005-emulación-de-cuda-con-un-hilo-de-sistema-por-hilo-cuda) | Emulación de CUDA con un hilo de sistema por hilo CUDA | Aceptado | 0.5 |
| [006](#adr-006-capas-lineales-con-sesgo-y-proyección-de-salida-atada) | Capas lineales con sesgo y proyección de salida atada | Aceptado | 0.2 |
| [007](#adr-007-tensor-simple-y-kernels-con-punteros-crudos) | Tensor simple y kernels con punteros crudos | Aceptado | 0.2 |
| [008](#adr-008-threadpool-con-reparto-estático) | ThreadPool con reparto estático | Aceptado | 0.2 |
| [009](#adr-009-protocolo-de-medición-y-formato-de-resultados) | Protocolo de medición y formato de resultados | Aceptado | 0.3 |
| [010](#adr-010-persistencia-en-drive-con-un-sello-por-sesión) | Persistencia en Drive con un sello por sesión | Aceptado | 0.4 |
| [011](#adr-011-preparación-del-corpus-nfc-un-párrafo-por-línea-y-división-contigua) | Preparación del corpus: NFC, un párrafo por línea y división contigua | Aceptado | 1.1 |

---

## ADR-001: Implementación propia de los archivos de referencia

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el brief da por provistos `reference/model.py`, `train.py`, `export.py`,
  `bench_torch.py`, `server_example/` y `cuda_compat.h`, pero el curso no los entregó.
- **Decisión:** escribirlos desde cero siguiendo al pie de la letra la especificación de la
  sección 2 del brief, cada uno en la subetapa donde se usa por primera vez.
- **Alternativas:** pedirlos al docente (bloquea el plazo de 7 días); usar una implementación
  externa como nanoGPT (no coincide con la arquitectura: falta la convolución causal y la ventana).
- **Consecuencias:** más trabajo, pero control total de la especificación. Se declara en el informe.

## ADR-002: Una rama y un PR pequeño por subetapa

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el proyecto se valida subetapa por subetapa y debe quedar trazable.
- **Decisión:** rama `etapa-N/N.M-descripcion`, commits pequeños con Conventional Commits y
  *squash merge* a `main`: un commit por subetapa en `main`, el detalle queda en el PR.
  Una sola rama abierta a la vez para evitar conflictos.
- **Alternativas:** commits directos a `main` (sin punto de revisión); un PR por etapa (PRs grandes, difíciles de revisar).
- **Consecuencias:** historia lineal y legible; cada validación queda registrada en un PR.

## ADR-003: Tres modos de compilación: CPU, emulado y CUDA

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el brief exige que `cmake .. && make` compile sin CUDA, que `-DUSE_CUDA=ON`
  agregue la GPU y que el código CUDA "compile y pase sus pruebas" sin GPU. No hay GPU local.
- **Decisión:** `USE_CUDA=OFF` (por defecto) compila los `.cu` como C++ con g++ a través de
  `cuda_compat.h` (los kernels corren emulados); `USE_CUDA=ON` los compila con nvcc para `sm_75` (T4).
  La función CMake `tinyllm_target_cuda_sources` elige el modo. Las interfaces con dos
  implementaciones (por ejemplo `device_info`) tienen un `.cpp` y un `.cu`, y CMake elige cuál.
- **Alternativas:** `#ifdef` en cada archivo (código ilegible); compilar los kernels solo con nvcc (incumple el brief).
- **Consecuencias:** todos los kernels se prueban en cualquier máquina; los tiempos emulados no sirven para medir.

## ADR-004: GoogleTest descargado por git con versión fijada

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** se necesita un framework de pruebas integrado con CTest, reproducible en Colab.
  La descarga del `.tar.gz` por `FetchContent` falló con HTTP 403 en el entorno de desarrollo.
- **Decisión:** GoogleTest v1.15.2 por `FetchContent` con `GIT_REPOSITORY` y `GIT_TAG` fijo.
- **Alternativas:** framework propio de aserciones (menos funciones, más mantenimiento); Catch2 (equivalente, menos usado con CUDA).
- **Consecuencias:** pruebas parametrizadas y `GTEST_SKIP` disponibles; requiere red la primera vez.

## ADR-005: Emulación de CUDA con un hilo de sistema por hilo CUDA

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** `cuda_compat.h` debe ejecutar kernels con `__syncthreads`, memoria compartida y shuffles de warp sin GPU.
- **Decisión:** cada lanzamiento crea `blockDim` hilos reales; los bloques se ejecutan en
  secuencia; `__syncthreads` es una barrera con "abandono" (un hilo que retorna deja de contar);
  `__shared__` se define como `static`; los shuffles usan un búfer por warp; las atómicas usan `__atomic` de GCC.
  Los lanzamientos se serializan con un mutex global.
- **Alternativas:** ejecutar los hilos de un bloque en un bucle (rompe con cualquier `__syncthreads`);
  corrutinas o `ucontext` (más rápido, mucho más complejo).
- **Consecuencias:** semántica fiel y compatible con TSan y ASan; lento, solo para pruebas.
  Los kernels deben lanzarse con `TINYLLM_LAUNCH` y la memoria dinámica con `TINYLLM_DYNAMIC_SHARED`.

## ADR-006: Capas lineales con sesgo y proyección de salida atada

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el brief no dice si las capas lineales llevan sesgo; sí dice que la proyección de salida está atada al embedding.
- **Decisión:** todas las lineales (Q, K, V, O y las dos del MLP) y la convolución llevan sesgo, como GPT-2.
  `logits = X · W_embᵀ` sin sesgo. Con esto el modelo entrenado tiene 5 077 504 parámetros.
- **Alternativas:** sin sesgos (como LLaMA): 0,1 % menos parámetros, sin diferencia relevante.
- **Consecuencias:** `model.py`, el exportador y el motor deben seguir esta convención; `ModelConfig::num_parameters` es la fuente de verdad.

## ADR-007: Tensor simple y kernels con punteros crudos

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el motor tiene versiones CPU y GPU de cada operación y debe ser fácil de comparar.
- **Decisión:** `Tensor<T>` solo administra memoria (fila mayor, alineada a 64 bytes) y forma;
  los kernels reciben punteros y dimensiones. Sin vistas, broadcasting ni autograd.
- **Alternativas:** una clase tensor con operaciones (oculta los accesos a memoria que el informe debe analizar).
- **Consecuencias:** firmas idénticas en CPU y GPU; el patrón de acceso a memoria queda explícito en cada kernel.

## ADR-008: ThreadPool con reparto estático

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** CPU-mt necesita paralelizar miles de bucles cortos (uno por operación) sin crear hilos cada vez.
- **Decisión:** pool fijo; `parallel_for` divide el rango en un bloque contiguo por hilo; los
  trabajadores esperan en una variable de condición; el hilo que llama también trabaja.
- **Alternativas:** reparto dinámico o robo de trabajo (útil con carga irregular, no es el caso del motor); OpenMP (oculta el patrón que el curso pide reconocer).
- **Consecuencias:** sin espera activa y con sobrecarga baja; en Colab el barrido es de 1 a 2 hilos.

## ADR-009: Protocolo de medición y formato de resultados

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el brief exige medianas de al menos 10 corridas tras calentamiento, con dispersión, eventos CUDA en GPU y `steady_clock` en CPU, y declarar el entorno de cada tabla.
- **Decisión:** 3 corridas de calentamiento y 10 medidas por defecto; se reportan mediana,
  percentiles 25/75, media, desviación estándar, mínimo y máximo. Una fila CSV por medición,
  escrita en disco de inmediato, y el entorno en un JSON aparte.
- **Alternativas:** solo media y desviación (sensibles a valores atípicos); entorno dentro del CSV (repite columnas en cada fila).
- **Consecuencias:** todas las gráficas se generan desde el mismo formato; una sesión de Colab que muere no pierde lo medido.

## ADR-010: Persistencia en Drive con un sello por sesión

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** las sesiones de Colab se desconectan y borran el disco; el entrenamiento y las corridas largas no pueden perderse, y el informe debe poder rastrear cada número hasta su corrida.
- **Decisión:** el código vive en Git; los datos, pesos, checkpoints y resultados viven en `MyDrive/tinyllm/`.
  Cada sesión genera un sello `AAAAMMDD-HHMMSS`: los resultados van a `results/raw/<sello>/` junto con el entorno (`tinyllm_info`, `nvidia-smi`).
  Cada notebook es **autocontenido**: monta Drive y clona la rama configurable (`BRANCH`) por su cuenta, porque en Colab cada notebook corre en su propia máquina y solo Drive es compartido.
- **Alternativas:** subir resultados a Git (archivos pesados y binarios en el historial); un solo archivo de resultados que se sobrescribe (pierde la trazabilidad).
- **Consecuencias:** cada tabla del informe apunta a un sello concreto; los notebooks no guardan salidas en Git.

## ADR-011: Preparación del corpus: NFC, un párrafo por línea y división contigua

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el corpus es el Quijote de Gutenberg (#2000, dominio público, ~2 MB). El archivo trae licencia, BOM, finales CRLF y líneas cortadas a ~70 columnas. El tokenizer es BPE a nivel de bytes, así que cada byte del texto influye en las fusiones.
- **Decisión:**
  - Quitar todo lo que está fuera de las marcas `*** START OF` / `*** END OF`.
  - Normalizar a Unicode **NFC** (cada vocal acentuada es un solo código, 2 bytes en UTF-8), BOM fuera, finales LF.
  - **Un párrafo por línea:** se unen las líneas cortadas y se colapsan los espacios; se conservan mayúsculas, acentos y puntuación (¿, ¡, —, «»).
  - **División contigua 90/10** por bytes, en un límite de párrafo: validación es el final del libro.
  - Se registran tamaños y SHA-256 de `train.txt` y `val.txt` en `corpus_stats.json`.
- **Alternativas:** conservar los saltos de línea originales (el modelo aprendería saltos que solo existen por el ancho de la página); división aleatoria por párrafos (filtra contexto entre entrenamiento y validación y subestima la pérdida); pasar todo a minúsculas (pierde información y no lo pide el brief).
- **Consecuencias:** el corpus es reproducible byte a byte (la huella SHA-256 lo prueba); validación tiene un pequeño desplazamiento de distribución (final de la segunda parte), que se declara al analizar la pérdida.
