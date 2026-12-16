# Decisiones de diseño (ADR)

Registro de decisiones de arquitectura (*Architecture Decision Records*). Cada ADR responde: qué
problema había, qué se decidió, qué alternativas se descartaron y qué consecuencias trae.
Un ADR no se borra: si una decisión cambia, se marca como **Reemplazado por ADR-XXX** y se escribe uno nuevo.

| ADR | Título | Estado | Subetapa |
| --- | --- | --- | --- |
| [001](#adr-001-materiales-de-referencia-provistos-y-su-integración) | Materiales de referencia provistos y su integración | Aceptado | Plan / 2.1a |
| [002](#adr-002-una-rama-y-un-pr-pequeño-por-subetapa) | Una rama y un PR pequeño por subetapa | Aceptado | Plan |
| [003](#adr-003-tres-modos-de-compilación-cpu-emulado-y-cuda) | Tres modos de compilación: CPU, emulado y CUDA | Aceptado | 0.1 / 0.5 |
| [004](#adr-004-googletest-descargado-por-git-con-versión-fijada) | GoogleTest descargado por git con versión fijada | Aceptado | 0.1 |
| [005](#adr-005-emulación-de-cuda-con-un-hilo-de-sistema-por-hilo-cuda) | Emulación de CUDA con un hilo de sistema por hilo CUDA | Reemplazado por ADR-019 | 0.5 |
| [006](#adr-006-capas-lineales-con-sesgo-y-proyección-de-salida-atada) | Capas lineales con sesgo y proyección de salida atada | Aceptado | 0.2 |
| [007](#adr-007-tensor-simple-y-kernels-con-punteros-crudos) | Tensor simple y kernels con punteros crudos | Aceptado | 0.2 |
| [008](#adr-008-threadpool-con-reparto-estático) | ThreadPool con reparto estático | Aceptado | 0.2 |
| [009](#adr-009-protocolo-de-medición-y-formato-de-resultados) | Protocolo de medición y formato de resultados | Aceptado | 0.3 |
| [010](#adr-010-persistencia-en-drive-con-un-sello-por-sesión) | Persistencia en Drive con un sello por sesión | Aceptado | 0.4 |
| [011](#adr-011-preparación-del-corpus-nfc-un-párrafo-por-línea-y-división-contigua) | Preparación del corpus: NFC, un párrafo por línea y división contigua | Aceptado | 1.1 |
| [012](#adr-012-se-conserva-el-índice-del-libro-en-el-corpus) | Se conserva el índice del libro en el corpus | Aceptado (hipótesis comprobada) | 1.1 / 1.2 |
| [013](#adr-013-reglas-del-bpe-compartidas-por-cpu-y-gpu) | Reglas del BPE compartidas por CPU y GPU | Aceptado | 1.2 |
| [014](#adr-014-encode-por-rango-y-formatos-del-tokenizer-y-de-los-ids) | Encode por rango y formatos del tokenizer y de los ids | Aceptado | 1.3 |
| [015](#adr-015-bpe-multihilo-histogramas-locales-y-fusión-con-prefijo) | BPE multihilo: histogramas locales y fusión con prefijo | Aceptado | 1.4 |
| [016](#adr-016-colab-como-máquina-de-medición-la-laptop-solo-si-alcanza-el-tiempo) | Colab como máquina de medición; la laptop solo si alcanza el tiempo | Aceptado | 1.4 |
| [017](#adr-017-bpe-en-gpu-histograma-con-atómicas-reducción-con-clave-de-64-bits-y-compactación-con-scan) | BPE en GPU: histograma con atómicas, reducción con clave de 64 bits y compactación con scan | Aceptado | 1.5 |
| [018](#adr-018-modelo-exportado-1000-pasos-detención-por-duración-del-calendario) | Modelo exportado: 1000 pasos (detención por duración del calendario) | Aceptado | 2.2 |
| [019](#adr-019-emulación-de-cuda-con-la-cabecera-provista-y-una-capa-fina-propia) | Emulación de CUDA con la cabecera provista y una capa fina propia | Aceptado | 2.1b |
| [020](#adr-020-pesos-del-motor-en-un-único-búfer-con-disposición-calculada) | Pesos del motor en un único búfer con disposición calculada | Aceptado | 3.1 |
| [021](#adr-021-operaciones-del-motor-como-funciones-sobre-punteros-con-stride) | Operaciones del motor como funciones sobre punteros con stride | Aceptado | 3.2 |
| [022](#adr-022-caché-kv-por-secuencia-fuera-del-motor) | Caché KV por secuencia, fuera del motor | Aceptado | 3.3 |
| [023](#adr-023-cpu-seq-con-bloques-en-registros-y-cpu-mt-por-salidas-idénticos-bit-a-bit) | CPU-seq con bloques en registros y CPU-mt por salidas, idénticos bit a bit | Aceptado | 3.5 |
| [024](#adr-024-kernels-naive-y-tolerancia-gpu-frente-a-cpu-por-elemento) | Kernels naive y tolerancia GPU frente a CPU por elemento | Aceptado | 4.1 |
| [025](#adr-025-motor-gpu-con-interfaz-espejo-de-la-cpu) | Motor GPU con interfaz espejo de la CPU | Aceptado | 4.2 |
| [026](#adr-026-versiones-de-la-lineal-según-las-filas-conservando-la-naive) | Versiones de la lineal según las filas, conservando la naive | Aceptado | 4.3a |
| [027](#adr-027-cómo-se-perfila-un-kernel-ncu-con-región-marcada) | Cómo se perfila un kernel: ncu con región marcada | Aceptado | 4.3a |
| [028](#adr-028-lineal-con-mosaicos-en-memoria-compartida-para-el-prefill) | Lineal con mosaicos en memoria compartida para el prefill | Aceptado | 4.3b |

---

## ADR-001: Materiales de referencia provistos y su integración

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el proyecto parte de materiales de referencia provistos:
  - `reference/`: el modelo en PyTorch (`model.py`, la especificación del forward que reproducen
    los motores en C++ y CUDA) y sus scripts de entrenamiento (`train.py`), exportación
    (`export.py`) y medición (`bench_torch.py`).
  - `server_example/tiny_server.cpp`: un servidor completo con un modelo de juguete, que muestra
    la organización de la cola, el planificador y las métricas.
  - `ec2/common/cuda_compat.h`: una cabecera de emulación de CUDA en CPU.
- **Decisión:** copiar cada material **sin modificarlo**, en la subetapa donde se usa por primera vez:
  - `reference/` y `server_example/` en la 2.1a; `cuda_compat.h` en `external/course/ec2/common/`,
    y su integración con el código CUDA del proyecto en la 2.1b.
  - Cada carpeta lleva un `SOURCE.md` (origen y uso) y un `SHA256SUMS`; `.gitattributes` las
    guarda byte a byte, sin normalizar finales de línea.
  - Lo propio (notebooks, pruebas, adaptaciones) vive fuera de esas carpetas; las rutas del proyecto
    se pasan por argumentos (`--data`, `--out`, `--ckpt`), sin tocar los scripts.
- **Alternativas:**
  - Reescribir los scripts: riesgo de divergir de la especificación sin ganar nada a cambio.
  - Adaptarlos en el lugar (rutas, opciones): se pierde la comparación directa con el original y
    cualquier diferencia de resultados obligaría a revisar dos versiones.
  - Una implementación externa como nanoGPT: otra arquitectura (sin la convolución causal ni la ventana).
- **Consecuencias:**
  - La prueba `python.reference_integrity` (CTest) recalcula los hashes en cada corrida de
    `run_all_tests.sh` y falla si un archivo cambió o si aparece uno no listado; a mano,
    `sha256sum -c SHA256SUMS` hace la misma comprobación.
  - Los motores se validan contra `reference.json`, que genera `export.py` con el mismo `model.py`.
  - `train.py` lee `train.bin` y `val.bin` de `--data`; los ids del tokenizer propio (ADR-014)
    ya tienen ese formato (`uint16` little-endian, sin cabecera) y se usan sin conversión.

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
- **Contexto:** no hay GPU local: el desarrollo diario ocurre en una laptop y la GPU solo está en
  Colab. Para no depender de la GPU en cada cambio, `cmake .. && make` debe compilar sin CUDA,
  `-DUSE_CUDA=ON` debe agregar la GPU, y el código CUDA debe compilar y pasar sus pruebas sin GPU.
- **Decisión:** `USE_CUDA=OFF` (por defecto) compila los `.cu` como C++ con g++ a través de
  `cuda_compat.h` (los kernels corren emulados); `USE_CUDA=ON` los compila con nvcc para `sm_75` (T4).
  La función CMake `tinyllm_target_cuda_sources` elige el modo. Las interfaces con dos
  implementaciones (por ejemplo `device_info`) tienen un `.cpp` y un `.cu`, y CMake elige cuál.
- **Alternativas:** `#ifdef` en cada archivo (código ilegible); compilar los kernels solo con nvcc (sin GPU no se podrían compilar ni probar).
- **Consecuencias:** todos los kernels se prueban en cualquier máquina; los tiempos emulados no sirven para medir.

## ADR-004: GoogleTest descargado por git con versión fijada

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** se necesita un framework de pruebas integrado con CTest, reproducible en Colab.
  La descarga del `.tar.gz` por `FetchContent` falló con HTTP 403 en el entorno de desarrollo.
- **Decisión:** GoogleTest v1.15.2 por `FetchContent` con `GIT_REPOSITORY` y `GIT_TAG` fijo.
- **Alternativas:** framework propio de aserciones (menos funciones, más mantenimiento); Catch2 (equivalente, menos usado con CUDA).
- **Consecuencias:** pruebas parametrizadas y `GTEST_SKIP` disponibles; requiere red la primera vez.

## ADR-005: Emulación de CUDA con un hilo de sistema por hilo CUDA

- **Fecha:** 13 dic 2026 · **Estado:** Reemplazado por [ADR-019](#adr-019-emulación-de-cuda-con-la-cabecera-provista-y-una-capa-fina-propia)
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
- **Contexto:** la descripción del modelo fija que la proyección de salida está atada al embedding, pero no dice si las capas lineales llevan sesgo.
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
- **Alternativas:** reparto dinámico o robo de trabajo (útil con carga irregular, no es el caso del motor); OpenMP (oculta el reparto del trabajo y la sincronización, que son justo lo que se quiere estudiar y medir).
- **Consecuencias:** sin espera activa y con sobrecarga baja; en Colab el barrido es de 1 a 2 hilos.

## ADR-009: Protocolo de medición y formato de resultados

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** un tiempo aislado no sirve para comparar: la primera corrida paga cachés frías y la inicialización de CUDA, y el resto varía con la carga del sistema. Para que las comparaciones sean justas y reproducibles hacen falta medianas de al menos 10 corridas tras calentamiento, con dispersión, eventos CUDA en GPU (miden en el propio stream) y `steady_clock` en CPU (monótono), y el entorno declarado en cada tabla.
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
- **Alternativas:** conservar los saltos de línea originales (el modelo aprendería saltos que solo existen por el ancho de la página); división aleatoria por párrafos (filtra contexto entre entrenamiento y validación y subestima la pérdida); pasar todo a minúsculas (pierde información: nombres propios, inicio de oración).
- **Consecuencias:** el corpus es reproducible byte a byte (la huella SHA-256 lo prueba); validación tiene un pequeño desplazamiento de distribución (final de la segunda parte), que se declara al analizar la pérdida.

## ADR-012: Se conserva el índice del libro en el corpus

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado; hipótesis comprobada en la 1.2 (EXP-003)
- **Contexto:** `train.txt` empieza con el índice del libro: ~126 títulos de capítulo que luego se repiten en el cuerpo. Son texto duplicado, estimado en menos del 1 % del corpus (EXP-002). El BPE cuenta pares de bytes, así que un texto repetido empuja sus pares hacia arriba.
- **Decisión:** dejar el índice tal como está.
  - A favor: quitarlo exige una regla específica de este archivo (dónde empieza y dónde acaba el índice), frágil si cambia la edición de Gutenberg; su peso en los conteos es despreciable; los títulos también aparecen en el cuerpo, así que no introduce vocabulario nuevo.
  - En contra: duplica algunos pares y el modelo verá esos títulos dos veces al entrenar.
- **Hipótesis comprobable:** si el índice influyera, el BPE aprendería tokens largos (títulos o trozos de título) cuyas apariciones caen mayormente en la región del índice. El notebook `02_bpe_cpu.ipynb` lo mide: para cada token de 6 bytes o más calcula qué fracción de sus apariciones está en el índice.
- **Criterio de revisión:** si aparecen tokens de título que viven sobre todo en el índice, se quita el índice en `prepare_corpus.py` y este ADR se marca como reemplazado.
- **Resultado (EXP-003):** la región preliminar (portada + índice, hasta la «Tasa») ocupa 143 párrafos y 12 746 caracteres, el **0,67 %** de train. De los 140 tokens de 6 bytes o más, **ninguno** tiene la mitad de sus apariciones en esa región, y los más largos son fórmulas de diálogo (`—respondió Sancho`), no títulos. Se mantiene la decisión.
- **Alternativas:** quitar el índice con una regla ad hoc (frágil); quitar todas las líneas duplicadas (también borraría diálogos y fórmulas repetidas legítimas del libro).
- **Consecuencias:** el corpus queda igual que en EXP-002 (mismo SHA-256); la decisión tiene una prueba objetiva en lugar de quedar como opinión.

## ADR-013: Reglas del BPE compartidas por CPU y GPU

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el BPE entrenado en GPU debe aprender exactamente las mismas fusiones que el de CPU: así el tokenizer es uno solo, se entrene donde se entrene, y la GPU se valida comparando contra la CPU. Eso solo es posible si las reglas están definidas sin ambigüedad, incluidos los empates y los pares solapados (`aaa`), que son justo los casos donde dos implementaciones razonables divergen.
- **Decisión:** las reglas viven en `bpe_trainer.h` y las tres versiones (CPU-seq, CPU-mt, GPU) las cumplen:
  1. Vocabulario inicial de 256 bytes; el token nuevo `k` recibe el id `256 + k`.
  2. **Conteo con solapamiento:** cada posición `i` aporta 1 al par `(t[i], t[i+1])`; `aaa` aporta 2 a `(a, a)`.
  3. **Desempate:** mayor conteo; a igual conteo, menor id izquierdo y luego menor id derecho (primer máximo de la tabla aplanada `a·V + b`). En GPU es una reducción de `(conteo, −índice)`.
  4. **Fusión de izquierda a derecha sin solapamiento:** `aaa → [aa, a]`.
  5. Se detiene en `vocab_size` o si el mejor conteo es menor que `min_frequency` (2).
  6. **Sin pretokenización:** el texto entero es una secuencia de bytes; los tokens pueden cruzar espacios.
- **Algoritmo de CPU-seq:** cada iteración recorre la secuencia tres veces: cuenta pares en una tabla `V×V` (4 MB) llevando el máximo sobre la marcha, pone a cero solo las celdas tocadas y fusiona compactando en el mismo arreglo. Cuesta O(n) por fusión y O(n · fusiones) en total. Es el mismo esquema que se paraleliza en la 1.4 (conteo por hilos) y la 1.5 (histograma, reducción y compactación con *scan*), así que la comparación CPU contra GPU es del mismo algoritmo.
- **Alternativas:**
  - Pretokenizar por palabras (como GPT-2): más rápido en CPU y evita tokens que cruzan espacios, pero convierte el problema en conteos sobre un diccionario de palabras y deja poco trabajo paralelo para la GPU.
  - Algoritmo incremental (lista enlazada + cola de prioridad, solo actualiza los pares vecinos de cada fusión): mucho más rápido en CPU, pero es otro algoritmo y la comparación con la GPU dejaría de ser justa. Se menciona en el informe como optimización conocida.
  - Contar sin solapamiento: complica el conteo paralelo (hay que resolver las rachas antes de contar).
- **Consecuencias:** las pruebas comparan fusión por fusión contra un oráculo directo (`std::map` + vector nuevo en cada paso); la 1.4 y la 1.5 se validan con ese mismo criterio. En GPU, la fusión de rachas (`aaaa`) necesita saber la paridad de cada posición dentro de su racha: es el punto delicado de la 1.5.

## ADR-014: Encode por rango y formatos del tokenizer y de los ids

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el tokenizer entrenado tiene que poder guardarse, cargarse en el motor y en el servidor, y producir los ids con los que PyTorch entrena el modelo (etapa 2). Codificar un texto debe dar exactamente la misma segmentación que vio el entrenamiento; si no, el modelo recibiría en inferencia secuencias de ids que nunca vio.
- **Decisión:**
  - **Encode = aplicar las fusiones por rango**, cada una de izquierda a derecha (las reglas de ADR-013). Se implementa con una lista doblemente enlazada y un montículo de candidatos `(rango, posición)`: sale el menor rango y, a igual rango, el de más a la izquierda. Los candidatos obsoletos se descartan al salir. Es O(n log n). Es equivalente a la pasada fusión por fusión porque un par de rango `r` solo puede crearse fusionando pares de rango menor.
  - **Formato del tokenizer** (`.bpe`, texto ASCII): `tinyllm-bpe 1`, `merges <M>` y `M` líneas `izquierda derecha`. El vocabulario no se guarda, se reconstruye (los 256 bytes más una concatenación por fusión). La carga valida la cabecera, la versión, la cantidad, los ids (cada fusión solo puede usar ids anteriores), los duplicados y los datos sobrantes.
  - **Formato de los ids** (`.bin`): `uint16` *little-endian* sin cabecera. En Python se lee con `numpy.fromfile(ruta, dtype="<u2")`.
  - **Streaming:** `Utf8StreamDecoder` retiene los bytes de un carácter partido entre dos tokens hasta que llega el resto; los bytes inválidos salen como U+FFFD. Es lo que usará el servidor (etapa 6) para enviar texto token a token.
- **Alternativas:**
  - Encode con una pasada completa por fusión: correcto, pero O(n · fusiones). Queda en las pruebas como oráculo.
  - Encode con «el par de menor rango presente, todas sus apariciones» (como minbpe): da el mismo resultado, pero recorre la secuencia en cada paso.
  - Guardar el tokenizer en JSON o con el vocabulario explícito: más difícil de validar y con dos fuentes de verdad (fusiones y vocabulario) que podrían contradecirse.
  - Ids en `int32` o con cabecera: el doble de espacio, o un formato propio que habría que parsear en Python; con V = 1024, `uint16` sobra.
- **Consecuencias:** `encode(train.txt)` reproduce exactamente los tokens del entrenamiento (lo verifican las pruebas y el contador de tokens). El archivo `.bpe` se puede leer en Python con 10 líneas, sin depender del C++. Si V supera 65 536, `tinyllm_encode` lo rechaza.

## ADR-015: BPE multihilo: histogramas locales y fusión con prefijo

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el entrenamiento del BPE en CPU se reparte entre los hilos del `ThreadPool` (sin espera activa), y debe dar **exactamente** las mismas fusiones que CPU-seq (ADR-013) con cualquier número de hilos: así CPU-seq sirve de oráculo y las tres versiones son comparables en tiempo. Cada iteración tiene tres fases: contar pares, elegir el mejor y fusionar.
- **Decisión:**
  - **Conteo map-reduce:** cada hilo cuenta su tramo de posiciones en su propio histograma `V×V` y anota las celdas que tocó; no hay atómicas ni bloqueos. La reducción suma solo las celdas tocadas (unas 40 000 por iteración, no V² = 1 M) y elige el mejor par con la regla de desempate de siempre.
  - **Fusión en dos pasadas:** cada hilo cuenta cuántos tokens produce su tramo, un prefijo exclusivo (secuencial, T valores) da el desplazamiento de cada tramo, y cada hilo escribe el suyo en un búfer nuevo. Es el mismo esquema *contar → scan → escribir* de la compactación en GPU (1.5).
  - **Rachas (`a == b`) por paridad:** en una racha de `a` que empieza en `r`, la fusión de izquierda a derecha ocurre en `r, r+2, r+4…`. Un hilo que empieza en medio de una racha busca hacia atrás su inicio y decide con la paridad; así el resultado no depende de dónde caen los bordes.
  - **Tramos deterministas:** el tramo `k` de `T` es `[n·k/T, n·(k+1)/T)`, calculado por el propio código, no por el planificador.
- **Alternativas:**
  - Tabla global con `fetch_add` atómico: sin reducción, pero los pares calientes (`e·` aparece 63 000 veces) generan contención en la misma línea de caché.
  - **Reducción paralela por filas** (el hilo `r` suma las filas `a % T == r`): se implementó y se midió; resultó **más lenta** (de 281 a 454–890 ms en total) porque cada hilo recorre las listas de todos los hilos y la división por `V` en cada celda pesa más que lo que se reparte. Se descartó.
  - Repartir el conteo por filas (cada hilo lee toda la secuencia y solo cuenta sus filas): elimina la reducción, pero cada hilo lee la secuencia completa y el ancho de banda limita.
- **Consecuencias:**
  - Pruebas: CPU-mt coincide con CPU-seq en fusiones, conteos y tokens con 1, 2, 3, 4, 7 y 8 hilos, con rachas que cruzan los bordes, con más hilos que tokens y con texto UTF-8. Pasan limpias con TSan.
  - Escala poco: en el contenedor de desarrollo (4 vCPU) da ~1,35× con 2 hilos y ~1,5× con 4. La reducción es secuencial y crece con T (ley de Amdahl), y el conteo es de acceso aleatorio limitado por memoria, como predijo EXP-001. En Colab (1 núcleo físico con 2 hilos SMT) es **más lento** que CPU-seq: 0,78× con 1 hilo y 0,74× con 2 (EXP-005); sin núcleos reales no hay paralelismo que pague el costo de la formulación paralela.
  - Las cabeceras de `std::vector` contiguas compartidas entre hilos causaron *false sharing* (P-007): cada hilo llena su lista en una variable local.

## ADR-016: Colab como máquina de medición; la laptop solo si alcanza el tiempo

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** CPU-mt da 0,74× en Colab (1 núcleo físico con SMT, EXP-005) y se planeaba repetir la medición en la laptop (i5-1135G7, 4 núcleos físicos) antes de cerrar la 1.4. Hay que decidir en qué máquina se mide CPU-seq, CPU-mt, GPU y PyTorch, con el cierre del proyecto el 19 de diciembre.
- **Decisión:**
  - Todas las tablas del informe se miden en **Colab**, con CPU y GPU en la **misma sesión**: CPU-seq, CPU-mt (barrido de 1 a 2 hilos), GPU, Torch-CPU con los mismos hilos y Torch-GPU.
  - La laptop queda como **experimento opcional, solo si alcanza el tiempo**, en una tabla aparte con su topología (`lscpu`), para mostrar el escalado de CPU-mt con núcleos reales. No bloquea ninguna subetapa.
- **Por qué:**
  - Todo debe reproducirse desde un notebook de Colab, y ese notebook reproduce cada tabla del informe; una cifra de la laptop no se puede reproducir así.
  - El marcador compara el motor y PyTorch en la misma T4, y el punto de cruce CPU contra GPU de extremo a extremo (con copias PCIe) solo tiene sentido si la CPU y la GPU son las de la misma máquina.
  - Medir en otra máquina está permitido si se informa por separado: es un añadido, no la base.
- **Alternativas:**
  - Laptop como CPU principal y T4 como GPU: máquinas distintas, sin PCIe común ni Torch-CPU comparable; el cruce no sería real.
  - Medir siempre en las dos: duplica las corridas largas de CPU-seq y exige compilar en Windows (`cuda_compat.h` usa `__atomic` de GCC: WSL o MinGW).
- **Consecuencias:** las aceleraciones de CPU-mt en Colab serán bajas o menores que 1; el informe las explica con la topología (1 núcleo físico, SMT, ancho de banda) en lugar de esconderlas. `scripts/bench_bpe_cpu.sh` queda listo para la medición opcional en la laptop.

## ADR-017: BPE en GPU: histograma con atómicas, reducción con clave de 64 bits y compactación con scan

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el BPE se entrena también en la GPU, con **exactamente** las mismas fusiones que en CPU (ADR-013) para que las tres versiones sean comparables, y sin CUB ni Thrust: los kernels de conteo, reducción y compactación son propios y se pueden medir y explicar uno por uno. Cada iteración repite tres preguntas sobre todo el corpus: cuántas veces aparece cada par, cuál es el mayor (con desempate) y cómo queda la secuencia sin huecos tras fusionar.
- **Decisión:** la secuencia vive en la GPU toda la vida del entrenamiento (`uint32`, dos búferes que se alternan); por iteración, cinco kernels de 256 hilos por bloque:
  - **Conteo:** `cudaMemset` de la tabla `V×V` (4 MiB) y un hilo por par adyacente con `atomicAdd` en memoria global (bucle *grid-stride*).
  - **Mejor par:** reducción del máximo sobre la tabla con la clave `(conteo << 32) | (0xFFFFFFFF − índice)`: su máximo es el par de mayor conteo y, a igual conteo, el de menor `a·V + b`, así que la regla de desempate no necesita un segundo paso. Warp con `__shfl_down_sync`, bloque con memoria compartida y un `atomicMax` de 64 bits por bloque. Al host bajan 8 bytes.
  - **Fusión (contar → prefijo → escribir):** cada bloque cuenta con un *scan* por bloque cuántas posiciones sobreviven; un solo bloque calcula el prefijo exclusivo de esos conteos (avanza de 256 en 256 arrastrando el acumulado) y deja la nueva longitud; cada bloque vuelve a hacer su *scan* y escribe en `desplazamiento del bloque + prefijo propio`. Al host bajan 4 bytes.
  - **Rachas `a == b`:** cada hilo busca hacia atrás el inicio de su racha y decide por paridad, igual que CPU-mt (ADR-015).
  - **Scan por bloque:** dos niveles, `__shfl_up_sync` dentro del warp y los 8 totales de warp en el warp 0.
- **Alternativas:**
  - Histograma privado por bloque en memoria compartida: la tabla de 4 MiB no cabe en 48 KiB; habría que repartir la tabla por bloques y leer la secuencia varias veces.
  - Reducir solo las celdas tocadas (como CPU-mt): exige construir la lista en la GPU (otra compactación); recorrer las 1 M celdas cuesta ~4 MiB de lectura por iteración, unos 20 µs a 230 GB/s (EXP-001).
  - Copiar la tabla al host y buscar el máximo en CPU: 4 MiB por PCIe (≈ 0,3 ms a 12 GB/s) en cada una de las 768 iteraciones.
  - Guardar el prefijo por posición entre "contar" y "escribir": un arreglo de `n` enteros más de tráfico; repetir el *scan* en el kernel de escritura es más barato que leerlo de memoria global.
  - Resolver las rachas con un *scan* segmentado: correcto en el peor caso, pero un kernel más; en el texto las rachas son cortas.
- **Consecuencias:**
  - Pruebas: la GPU coincide con CPU-seq en fusiones, conteos, tokens y vocabulario (ejemplo clásico, empates, rachas en los bordes de bloque, UTF-8, entradas diminutas). Corren emuladas en cualquier máquina y en la T4.
  - Dos sincronizaciones por iteración (8 B y 4 B al host); con 768 iteraciones son ~1 500 viajes cortos por PCIe. En la T4 el entrenamiento completo tarda 147,6 ms (36× CPU-seq) y el costo por fusión es casi constante (~0,19 ms), señal de que domina el trabajo fijo por iteración y no el tamaño del texto (EXP-006).
  - `compute-sanitizer` limpio en la T4: `memcheck` sin errores y `racecheck` sin carreras en la memoria compartida del scan.
  - Límite `V ≤ 4096` (tabla de 64 MiB) e índices de 32 bits (texto < 4 GiB).
  - Una racha de `L` tokens iguales cuesta O(L²) en la búsqueda hacia atrás; un texto patológico (un solo byte repetido millones de veces) sería lento, aunque correcto.
  - La emulación crea 256 hilos de sistema por lanzamiento: las pruebas usan textos y vocabularios chicos (la reducción recorre `V×V` celdas por iteración).

## ADR-018: Modelo exportado: 1000 pasos (detención por duración del calendario)

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** con la configuración de partida (3000 pasos) el modelo memoriza el corpus: la validación toca fondo en el paso 750 (3,698) y termina en 6,82 (EXP-007). El corpus tiene 629 855 tokens de entrenamiento para 5,08 M de parámetros. La arquitectura, `model.py` y `train.py` no se modifican (ADR-001), así que no hay *dropout* ni otra regularización que agregar.
- **Decisión:** exportar el checkpoint final del run de **1000 pasos** (`MyDrive/tinyllm/runs/steps-1000/ckpts/step-01000.pt`, igual a su `ckpt.pt`): validación 3,642, perplejidad 38,2, el mejor de EXP-007 y EXP-008. El resto de la configuración queda en los valores por defecto (d_model 256, 6 capas, 4 cabezas, contexto 256, semilla 1337, FP32).
- **Alternativas:**
  - El paso 750 del run de 3000 pasos: peor validación (3,698) y cortado con la tasa de aprendizaje todavía alta.
  - El checkpoint final de 3000 pasos: perplejidad 916 en validación; recita el entrenamiento.
  - Más corpus (otros textos de dominio público con el mismo tokenizer): ataca la causa, pero cuesta medio día; queda como tarea extra del calendario.
  - Barrer más duraciones y semillas: el margen restante es de centésimas de nat y no cambia el motor.
- **Consecuencias:**
  - La corrección del motor no depende de esta elección: CPU y GPU se validan contra los logits y los tokens greedy que `export.py` calcula con estos mismos pesos (2.3).
  - El modelo sigue siendo chico para el corpus: el texto generado tiene la forma del Quijote pero poca coherencia, y con greedy puede entrar en bucles. Es lo esperable con 5 M de parámetros y se declara en el informe.
  - Los runs de 750 y 1500 pasos y el de 3000 quedan en Drive como evidencia de EXP-007 y EXP-008; sus checkpoints intermedios se pueden borrar si falta espacio.

## ADR-019: Emulación de CUDA con la cabecera provista y una capa fina propia

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado · **Reemplaza a:** ADR-005
- **Contexto:** el código CUDA se prueba sin GPU con la cabecera de emulación provista, `external/course/ec2/common/cuda_compat.h` (copiada sin modificar en la 2.1a, ADR-001), en lugar de con una emulación propia: así los kernels se validan contra un modelo de ejecución común, que no se escribió a la medida del código que prueba. La cabecera provista emula bloques, hilos, `__syncthreads`, `__shared__`, shuffles y atómicas, pero el proyecto usa piezas que no trae:
  - lanzamiento con memoria compartida dinámica y stream;
  - `atomicMax` de 64 bits (el argmax del BPE);
  - eventos (los tiempos por fase del BPE y `gpu_timer.h`), streams y memoria fijada (EXP-001);
  - `__forceinline__`, `cudaErrorInvalidValue` y las intrínsecas que usará el motor.
  Una sonda con la cabecera provista mostró además dos diferencias de comportamiento: más de 1024 hilos por bloque da el código 9 (`cudaErrorInvalidConfiguration`) en lugar del 1 (`cudaErrorInvalidValue`) que da la T4, y un hilo que retorna antes de un `__syncthreads` bloquea al resto del bloque para siempre. La causa del bloqueo: la barrera de `__syncthreads` y la de fin de bloque son el mismo objeto, así que la llegada del hilo que terminó cuenta como llegada a la barrera de los demás, y en la siguiente faltan hilos.
- **Decisión:** `include/tinyllm/common/cuda_compat.h` incluye la cabecera provista, en los dos modos, como `"ec2/common/cuda_compat.h"` (CMake agrega `external/course` como ruta) y agrega solo lo que falta:
  - `TINYLLM_LAUNCH` valida más de 1024 hilos con el código de la T4, prepara un búfer de memoria compartida dinámica y llama a `launch` de la provista, con un mutex porque la provista guarda la barrera, `blockDim` y `gridDim` en variables globales;
  - `TINYLLM_DYNAMIC_SHARED` sobre ese búfer;
  - las atómicas de 64 bits y `double`, eventos, streams, memoria fijada, códigos de error con su texto (`tinyllm::cuda_compat::error_string`, que usa `TINYLLM_CUDA_CHECK`), `__forceinline__` e intrínsecas.
  - No define `__noinline__`, que chocaba con la biblioteca estándar de GCC reciente (P-009).
  - Con nvcc, `TINYLLM_LAUNCH` sigue siendo `<<< >>>`.
  Se agrega una regla para escribir kernels: ningún hilo retorna antes de un `__syncthreads` (se usan guardas `if (i < n)`), y los shuffles los llaman todos los carriles del warp.
- **Alternativas:**
  - Mantener la emulación propia (ADR-005): ya funcionaba, pero las pruebas no se validarían con la cabecera provista.
  - Modificar la cabecera provista para agregarle lo que falta: se pierde la verificación de integridad (`SHA256SUMS`) y queda una variante propia con el mismo nombre.
  - Incluir la provista solo en modo emulado: con nvcc no existirían sus nombres globales (`CHECK`, `Timer`, `cdiv`…), y el código podría compilar en un modo y no en el otro.
- **Consecuencias:**
  - La regla de no retornar antes de una barrera también es la correcta en la GPU: en CUDA, un `__syncthreads` en código divergente es comportamiento no definido. Los 5 kernels del BPE ya la cumplían. La prueba `ExitedThreadsDoNotBlockSyncthreads` pasa a ser `GuardedThreadsReachSyncthreads`, porque un interbloqueo no se puede probar sin colgar `ctest`.
  - Los nombres globales de la provista (`launch`, `CHECK`, `Timer`, `cdiv`, `imin`, `imax`, `fminf_`, `fmaxf_`, `BY_BACKEND`, `CUDA_BACKEND`) quedan reservados en todo el código CUDA.
  - La barrera de la provista espera con `yield` en lugar de con una variable de condición: en la laptop, `test_bpe_trainer` (emulado) bajó de 27,8 s a 18,4 s. Sigue sin servir para medir.
  - Los lanzamientos se serializan, como antes; la memoria compartida dinámica es un único búfer reutilizado por todos los bloques, que corren de a uno.

## ADR-020: Pesos del motor en un único búfer con disposición calculada

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** `weights.bin` (EXP-009) guarda una cabecera de 36 bytes y todos los tensores en `float32`, sin nombres ni formas: el orden y las formas se deducen de la configuración. El motor necesita esos pesos en la CPU (etapa 3) y en la GPU (etapa 4), y los kernels reciben punteros crudos (ADR-007). Con 6 capas son 100 tensores; con 12, 196.
- **Decisión:**
  - `WeightsLayout` calcula, solo a partir de `ModelConfig`, el desplazamiento, la forma y el nombre de cada tensor en el orden de `reference/model.py:ordered_tensors()`, y comprueba que el total coincide con `num_parameters()`.
  - `ModelWeights::load` lee el archivo de una vez en un único búfer alineado a 64 bytes, con el mismo orden; `layer_weights(layout, base, l)` da los punteros de una capa sobre cualquier copia del búfer (host o GPU).
  - Validaciones, cada una con el archivo y el motivo en el mensaje: firma `TLLM`, versión 1, dimensiones en rango y `d_model` divisible entre las cabezas (`head_dim` se deriva), tamaño exacto `36 + 4 × parámetros` (truncado o con bytes de sobra) y ningún peso `NaN` o `Inf`.
- **Alternativas:**
  - Un `Tensor` por peso: más directo de leer, pero 196 lecturas y, en la GPU, 196 reservas y copias.
  - Proyectar el archivo en memoria (`mmap`): evita la copia, pero no es portable entre Linux y Windows y deja los pesos sin la alineación de 64 bytes.
  - Validar solo la cabecera: un archivo truncado o de otra configuración cargaría pesos corridos, y el error aparecería como logits incorrectos lejos de su causa.
- **Consecuencias:**
  - Una sola lectura del disco y, en la etapa 4, un solo `cudaMemcpy`: los desplazamientos valen igual sobre el puntero del dispositivo.
  - Como todos los tamaños son múltiplos de `d_model` floats y `d_model` es múltiplo de 16 en todas las configuraciones, cada tensor empieza alineado a 64 bytes.
  - El tamaño exacto es la comprobación principal de que archivo y motor están de acuerdo; la prueba de orden y la comparación con `model.pt` (notebook 08) cubren el resto.

## ADR-021: Operaciones del motor como funciones sobre punteros con stride

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** el motor necesita embedding, LayerNorm, convolución causal, lineal, GELU, residual, atención (causal y con ventana) y logits, con la definición exacta de `reference/model.py`. Cada operación de CPU es además la referencia del kernel de la etapa 4, y la misma operación sirve para el prefill (N posiciones) y el decode (una posición, con la caché KV).
- **Decisión:**
  - Una función libre por operación en `tinyllm::engine::cpu` (`include/tinyllm/engine/ops.h`), sobre punteros crudos a matrices por filas, sin reservar memoria (salvo el búfer de puntuaciones de la atención). El kernel tendrá la misma firma, así que la prueba CPU contra GPU compara dos llamadas iguales.
  - `rows` es el número de posiciones: la lineal es matriz × matriz en el prefill y vector × matriz en el decode con el mismo código. Los logits son la lineal sin sesgo sobre `tok_emb`.
  - La atención recibe Q, K, V y la salida con su paso entre filas (*stride*): lee la salida de `qkv` (paso 3·d) sin copiarla y, en la 3.3, la caché (paso d). Se calcula consulta por consulta con un búfer de N puntuaciones; las claves fuera de la ventana no se recorren.
  - La convolución recibe la historia (las `width − 1` filas anteriores) o `nullptr` para ceros: el decode la usará con la historia guardada en la caché.
  - Acumulación en float, como en la GPU; LayerNorm en dos pasadas y softmax restando el máximo.
- **Alternativas:**
  - Clases por capa con su estado: más cerca de PyTorch, pero no se corresponden con kernels y esconden la memoria que cada uno toca.
  - Guardar la matriz de puntuaciones completa: con contexto 2048 y 16 cabezas son 268 MB por capa.
  - Acumular en double en la CPU: más exacto, pero la CPU dejaría de ser una referencia del mismo cálculo que hace la GPU, y el error en float ya queda muy por debajo de la tolerancia de 1e-3 de los logits.
- **Consecuencias:**
  - Pruebas contra una referencia en double con atol 1e-5 y rtol 1e-4: el error de sumar K productos en float crece como √K · ε, unos 8e-6 relativos con K = 4096. Las propiedades (causalidad, ventana, un paso igual al cálculo completo) cubren lo que una referencia escrita por la misma persona podría compartir mal; siete mutaciones típicas (varianza sin sesgo, filtro invertido, ventana corrida en uno, sin escala, GELU con tanh, W traspuesta, consulta que no se ve a sí misma) hacen fallar las pruebas.
  - La comparación con PyTorch es de punta a punta en la 3.4 (`reference.json`).
  - La 3.5 reparte entre hilos los bucles externos (filas y cabezas), que son independientes.

## ADR-022: Caché KV por secuencia, fuera del motor

- **Fecha:** 13 dic 2026 · **Estado:** Aceptado
- **Contexto:** para generar, el motor procesa el prompt una vez (prefill) y después un token por paso (decode). Sin caché, cada paso recalcularía K y V de todo el prefijo. La convolución causal también mira atrás: el decode necesita las últimas `conv_width − 1` salidas de LN1. En la etapa 6 un mismo motor atenderá muchas peticiones a la vez.
- **Decisión:**
  - `KvCache` guarda el estado de una secuencia: por capa, K y V `[max_seq_len, d_model]` (fila = posición, cabezas una tras otra en la fila), la historia de la convolución `[conv_width − 1, d_model]` y la posición actual.
  - `CpuEngine` no guarda estado de ninguna secuencia: recibe la caché en cada llamada. Sus búferes de trabajo se reservan una vez para el contexto máximo, así que el prefill y el decode no reservan memoria.
  - Un solo `forward(tokens, n, caché)` procesa n tokens nuevos desde `caché.pos()`: el prefill lo llama con el prompt y el decode con un token. Solo se calculan los logits de la última posición.
  - `generate_greedy` sigue a `reference/model.py`: argmax con el primer índice ante un empate y parada cuando la caché se llena (como máximo `max_seq_len − N + 1` tokens).
- **Alternativas:**
  - La disposición de PyTorch, `[cabeza][posición][head_dim]`: cada cabeza contigua, pero escribir un token obliga a repartir Q, K y V por cabeza. Con `[posición][d]` guardar un token es copiar d floats y la atención de la 3.2 lo lee con paso d. Se revisa en la etapa 4 si las lecturas en la GPU lo piden.
  - Guardar la caché dentro del motor: más simple para una sola petición, pero obliga a un motor por petición y duplica los búferes de trabajo.
  - Calcular los logits de todas las posiciones en el prefill: N × V × d multiplicaciones que nadie usa.
- **Consecuencias:**
  - Memoria por secuencia, 2 × capas × contexto × d × 4 B: 3,1 MB en el modelo entrenado y 201 MB en el de 12 capas, d 1024 y contexto 2048 (un lote de 8 ocupa 1,6 GB).
  - Pruebas: el motor coincide con un forward completo sin caché (atención sobre la salida de `qkv`) y partir el prompt en cualquier punto da los mismos logits y la misma caché. Nueve mutaciones típicas (no actualizar la historia, K en otra posición, no guardar V, posición desde 0 en el decode, logits de la primera fila, empates al último, no parar en el contexto, no avanzar la caché, convolución sin historia) hacen fallar las pruebas.
  - Un `CpuEngine` no se usa desde dos hilos a la vez; el servidor tendrá un hilo dueño del motor.

## ADR-023: CPU-seq con bloques en registros y CPU-mt por salidas, idénticos bit a bit

- **Fecha:** 14 dic 2026 · **Estado:** Aceptado
- **Contexto:** EXP-011 midió ~2 GFLOP/s en el prefill y en el decode, y el mismo costo por token en los dos. La lineal de la 3.2 calcula cada salida con un solo acumulador: cada suma espera a la anterior (~4 ciclos de latencia), y el compilador no puede reordenarlas para usar SIMD sin cambiar el resultado en float. CPU-seq y CPU-mt son filas de la tabla principal frente a la GPU, y Colab, la máquina de medición (ADR-016), tiene 1 núcleo físico con 2 hilos de hardware.
- **Decisión:**
  - `linear` calcula bloques de 4 filas × 4 salidas con 16 acumuladores independientes: el procesador avanza 16 cadenas de sumas a la vez y cada peso leído sirve a 4 filas. Cada acumulador suma en el mismo orden que la versión directa, que queda como `linear_reference`: el resultado es **idéntico bit a bit**. El proyecto compila en modo ISO (`CMAKE_CXX_EXTENSIONS OFF`), en el que GCC no fusiona multiplicación y suma (`-ffp-contract=off`), así que los dos caminos redondean igual.
  - CPU-mt: con un `ThreadPool`, la lineal reparte rangos de salidas (múltiplos de 16 floats, una línea de caché) para todas las filas, y la atención reparte los pares (consulta, cabeza). Cada valor lo calcula un solo hilo en el mismo orden: el resultado no depende del número de hilos. `CpuEngine(pesos, pool)` y `tinyllm_generate --threads N`.
  - LayerNorm, la convolución, GELU y las sumas residuales siguen en un hilo: son O(N·d) frente a O(N·d²) de las lineales.
- **Alternativas:**
  - Repartir filas entre hilos: en el decode hay una sola fila y los demás hilos no tendrían trabajo.
  - Repartir un mismo producto punto entre hilos (reducción paralela): cambia el orden de las sumas, el resultado deja de ser reproducible entre números de hilos, y exige sincronizar cada salida.
  - `-ffast-math` o acumuladores parciales a lo largo de k: el compilador vectorizaría, pero el resultado cambiaría con el compilador y las opciones; la referencia de los kernels perdería su valor.
  - Dejar CPU-seq sin optimizar: la comparación con la GPU exageraría la ventaja de la GPU.
- **Consecuencias:**
  - Las pruebas exigen igualdad exacta (tiling frente a la referencia en formas con bordes; 2, 3 y 4 hilos frente a 1 en la lineal, la atención y el motor completo), no una tolerancia. Cuatro mutaciones (suma en otro orden, una salida o una fila sin calcular, un par de la atención saltado) las hacen fallar; cruzar consulta y cabeza en el reparto no, porque recorre los mismos pares en otro orden (mutante equivalente).
  - `bench_engine_cpu` mide la referencia, CPU-seq y CPU-mt en la misma sesión, para separar el efecto del tiling del de los hilos (EXP-012).
  - El orden de las sumas de la CPU sigue siendo el más simple (k creciente): es la referencia natural de los kernels de la etapa 4.

## ADR-024: Kernels naive y tolerancia GPU frente a CPU por elemento

- **Fecha:** 14 dic 2026 · **Estado:** Aceptado
- **Contexto:** la etapa 4 lleva a la GPU cada operación de `ops.h`. La primera versión de cada kernel es la base con la que se miden las optimizaciones de la 4.3 (GPU-naive en la tabla del informe), así que debe ser correcta y directa. La GPU no puede reproducir bit a bit a la CPU: las reducciones en paralelo suman en otro orden, y nvcc fusiona `acc += a * b` en una FMA (un solo redondeo), que g++ no usa en modo ISO (ADR-023). Hace falta una tolerancia, y una global fija (atol/rtol) es arbitraria: demasiado laxa para una suma elemento a elemento y demasiado estricta cuando los términos de un producto punto se cancelan.
- **Decisión:**
  - `tinyllm::engine::gpu` (`ops_gpu.h`, `ops_gpu.cu`): las mismas firmas que `cpu::` sobre punteros de la GPU, más un `cudaStream_t`; cada función valida en el host como la de CPU, lanza y vuelve sin esperar. El motor GPU de la 4.2 llama a las mismas funciones en el mismo orden.
  - Reparto: un hilo por elemento en `embed`, `add`, `gelu` y la convolución (acceso coalescente); un bloque de 256 hilos por fila en LayerNorm, con reducción en árbol en memoria compartida y dos pasadas como en la CPU; un hilo por salida en `linear`; un bloque de 128 hilos por par (consulta, cabeza) en la atención, con las puntuaciones de las claves visibles en memoria compartida dinámica (hasta 8192 claves, 32 KB) y las tres fases de la CPU.
  - Funciones matemáticas de precisión completa (`expf`, `erff`, `1.0f / sqrtf`), no las intrínsecas rápidas, para no sumar otra diferencia a la del orden. FMA activada (lo normal en nvcc).
  - Tolerancia por elemento: |GPU − CPU| ≤ c · √k · ε · magnitud (`rounding_bound` y `compare_with_bounds` en `compare.h`), con ε = 2⁻²³, c = 8, k el largo de la reducción y la magnitud el tamaño de lo que se sumó: Σ|x·w| + |b| en la lineal y la convolución; |w|·(|x̂| + media(|x|)·inv_std) + |b| en LayerNorm; Σ p·|v|·(1 + 2·S) en la atención, con k = head_dim + claves visibles y S la mayor Σ|q·k|·escala; (|x| + |y|) en GELU; cota 0 (igualdad exacta) en `embed` y `add`, que hacen una sola suma en los dos lados.
- **Alternativas:**
  - Una tolerancia global (por ejemplo 1e-4): sin justificación por operación; con cancelación, una rtol relativa al resultado rechaza errores de redondeo normales (la prueba de LayerNorm con media 1000 da un error relativo de 1 % frente al resultado y usa menos del 1 % de su cota).
  - Forzar en la GPU el orden de suma de la CPU y desactivar la FMA (`--fmad=false`) para volver a la igualdad bit a bit: kernels artificiales, más lentos que lo que se mide en la 4.3, y la 4.3 lo rompería igual.
  - `linear` con un warp por salida (lectura coalescente de W y reducción con shuffles): ya es una optimización. El hilo por salida lee W con paso `in` entre hilos vecinos (no coalescente) a propósito: es la línea base que el tiling de la 4.3 debe mejorar, y ncu lo mostrará.
  - Atención con un hilo por par (consulta, cabeza): en el decode serían 4–16 hilos para toda la GPU. Con la matriz de puntuaciones en memoria global: 268 MB por capa con contexto 2048 y 16 cabezas.
- **Consecuencias:**
  - `test_ops_gpu`: 17 pruebas (14 en la emulación; las 3 de tamaño real, con d = 1024, K = 4096 y contexto 2048, solo en la T4). Cada una imprime su margen error/cota, que el notebook 09 reúne. En la emulación (mismo orden que la CPU para la lineal y sin FMA) los errores son 0 o casi; las reducciones en árbol de LayerNorm y la atención usan menos del 3 % de la cota.
  - La cota no tapa errores de significado: 13 mutantes típicos (posición del embedding, filtro invertido, historia ignorada, reducción sin el último paso, varianza con d − 1, W traspuesta, última salida sin calcular, ventana corrida en uno, consulta que no se ve a sí misma, softmax sin normalizar, sin escala, GELU con tanh, asignar en vez de sumar) hacen fallar las pruebas (`scripts/mutation`, objetivo `ops_gpu`).
  - `DeviceBuffer` pasa a `include/tinyllm/common/device_buffer.h` (se puede mover, con `upload`/`download`): lo usan el BPE en GPU, las pruebas y el motor GPU.
  - Límite de la atención naive: 8192 claves visibles por consulta (std::invalid_argument por encima); el modelo más grande usa 2048. La atención fusionada de la 4.3 no guarda todas las puntuaciones.
  - Un token fuera del vocabulario no se valida en la GPU (habría que copiar los tokens al host): `embed` escribe una fila de NaN en lugar de leer fuera del arreglo, y el motor valida los tokens antes de subirlos.

## ADR-025: Motor GPU con interfaz espejo de la CPU

- **Fecha:** 14 dic 2026 · **Estado:** Aceptado
- **Contexto:** con los kernels de ADR-024 hay que armar el forward completo en la GPU: pesos y caché KV en la memoria del dispositivo, prefill y decode, y una forma de validarlo contra PyTorch y medirlo. Quedaban dos pasos del forward de la CPU fuera de `ops.h` (copiar las últimas filas a la historia de la convolución y escribir K y V en la caché), escritos con `memcpy` dentro de `CpuEngine`; en la GPU tienen que ser kernels, y sin gemelo CPU no se pueden probar por separado.
- **Decisión:**
  - `GpuEngine` y `GpuKvCache` (`engine_gpu.h`, `engine_gpu.cu`) con la misma interfaz que `CpuEngine` y `KvCache`: `prefill`, `decode_step`, `generate_greedy`, `continue_greedy` y un alias `Engine::Cache`. Código genérico como `tinyllm_generate` es una plantilla sobre el motor y no duplica nada (`--device cpu|gpu`).
  - El forward es el de la CPU línea por línea, con `gpu::` en lugar de `cpu::`. `update_conv_history` y `store_kv` pasan a ser operaciones de `ops.h` con su kernel (un hilo por columna de la historia, que recorre las filas hacia adelante y no pisa nada que vaya a leer; un hilo por elemento de K y V).
  - Pesos subidos una vez en el constructor, en un solo búfer con el mismo layout que `weights.bin` (`WeightsLayout`). La cabecera pública no incluye CUDA: los búferes viven en una estructura privada (patrón pimpl), así que `tinyllm_generate` y las pruebas compilan igual sin `nvcc`.
  - Todo en el stream por defecto, sin sincronizar entre kernels. Los logits de la última fila se copian al host (4 KB con V = 1024): la copia es la única espera y devuelve el error de cualquier kernel anterior. El argmax se hace en el host; `device_logits()` deja los logits en la GPU para el muestreo de la etapa 5.
  - Validación en dos niveles: `test_engine_gpu` contra `CpuEngine` en modelos diminutos (mismo token en cada paso, *teacher forcing*, para comparar logits sin depender de un casi empate), y el notebook 09 contra PyTorch con las 5 exportaciones y el criterio de la CPU (1e-3 absoluto; margen top-2 si el greedy difiere).
  - `bench_engine_gpu`: la lineal naive aislada y el prefill y el decode de punta a punta, con eventos CUDA y las formas de `bench_engine_cpu`. Es la línea base GPU-naive de la 4.3.
- **Alternativas:**
  - Una clase base abstracta `Engine` con métodos virtuales: hace falta cuando se elige el motor en tiempo de ejecución desde muchos lugares; aquí basta una plantilla y un `if` en `main`, y el servidor de la etapa 6 usará un solo motor.
  - Argmax en la GPU (reducción) para no copiar los logits: ahorra 4 KB por token, pero la etapa 5 trae el muestreo en GPU, que reemplaza ese paso. Hoy la copia también es el punto de sincronización y de error.
  - Streams propios y CUDA Graphs para reducir el costo de lanzar unos 80 kernels por token: son optimizaciones (4.3), y primero hay que medir cuánto pesa ese costo.
  - Mantener la copia a la historia y a la caché con `cudaMemcpy2D`: no existe en la emulación, y un kernel con gemelo CPU se prueba igual que los demás.
- **Consecuencias:**
  - `test_ops`: +3 pruebas de los dos gemelos CPU; `test_ops_gpu`: +2 (igualdad exacta, son copias); `test_engine_gpu`: 6 (prefill de 1, 5 y 12 tokens y decode hasta llenar el contexto, ventana deslizante, bloques parciales con d = 48, parada del greedy, reinicio de la caché, entradas inválidas). En la emulación, el peor error contra la CPU es 6e-7.
  - Mutantes nuevos (`scripts/mutation`, objetivo `engine_gpu` y los de los dos kernels): historia actualizada antes de la convolución, K y V en la posición 0, pesos de la capa 0 en todas, residual olvidado, historia sin borrar al reiniciar, logits de la primera fila. Con ellos, los cuatro objetivos del motor suman 43 mutantes, y las pruebas detectan los 43.
  - La caché K/V no se borra al reiniciar: solo se leen posiciones ya escritas. La historia de la convolución sí se pone en cero, porque el primer token la lee.
  - Un token fuera del vocabulario se rechaza en el host antes de subirlo (ADR-024).

## ADR-026: Versiones de la lineal según las filas, conservando la naive

- **Fecha:** 14 dic 2026 · **Estado:** Aceptado
- **Contexto:** EXP-016 midió que la lineal es casi todo el tiempo del motor GPU, con dos problemas distintos. Con 1 fila (el decode) hay solo `out` hilos y cada uno recorre su producto punto en serie: ~190 ns por elemento de la entrada, la latencia de memoria sin ocultar. Con 256 filas (el prefill) hay hilos de sobra, pero la lectura de W no es coalescente y se queda en 53–61 GFLOP/s. Un solo kernel no resuelve bien los dos. Además, para medir cada optimización hace falta la versión anterior en la misma sesión de Colab, porque los tiempos de sesiones distintas no se comparan.
- **Decisión:**
  - Varias versiones de la lineal en `ops_gpu.h`, todas con la firma de `cpu::linear`: `linear_naive` (la de la 4.1, un hilo por salida) y `linear_warp` (4.3a: un warp por salida; los 32 carriles se reparten k de 32 en 32, leen W y x de forma coalescente y suman con 5 pasos de `__shfl_down_sync`). `gpu::linear` elige la versión según la forma; en la 4.3a usa el warp por salida en todas las filas, y el umbral con los mosaicos de la 4.3b sale del barrido de filas de `bench_engine_gpu`.
  - `GpuEngine` recibe `GpuKernels::naive | optimized` (por defecto optimizado): el modo naive usa `linear_naive`, así `bench_engine_gpu` mide el motor de la 4.2 y el optimizado en la misma sesión.
  - Cada versión se prueba contra `cpu::linear` con la cota de ADR-024 (solo cambia el orden de las sumas) y `test_engine_gpu` prueba el motor en los dos modos.
- **Alternativas:**
  - Reemplazar el kernel naive: más simple, pero la tabla GPU-naive frente a GPU-optimizado quedaría con números de sesiones distintas.
  - Un bloque por salida con reducción en memoria compartida: también da paralelismo al decode, pero con 256 hilos por salida el bucle de cada hilo es de 1–16 pasos (in de 256 a 4096) y la reducción con barreras pesa más que el trabajo. Un warp no necesita barreras de bloque.
  - Varias salidas por warp, o lecturas de 16 bytes (`float4`): más rendimiento posible, pero más casos de borde (in no múltiplo de 4, alineación). Quedan como un paso medible si el warp por salida no alcanza el piso del ancho de banda.
- **Consecuencias:**
  - 3 versiones en cada prueba de la lineal (naive, warp y la que elige `gpu::linear`), con un caso nuevo de in = 5 (la mayoría de los carriles no suma nada). Mutantes del warp: falta el último paso del shuffle, carriles que saltan de a 16, cualquier carril escribe, el último bloque calcula salidas de más (este último escribe fuera del búfer: en la emulación la prueba se cae, y en la T4 lo detecta memcheck). Los objetivos GPU suman 25 mutantes, y las pruebas detectan los 25.
  - Ya no hay igualdad bit a bit con la CPU en la lineal (la naive sumaba en el mismo orden): el peor caso en la emulación usa el 3,8 % de la cota.
  - En la emulación el warp por salida lanza 32 veces más hilos del sistema: `test_engine_gpu` pasa de ~60 a ~225 s, dentro del límite de 600 s por prueba. En la GPU no hay tal costo.
  - El modo naive del motor no se distingue del optimizado en las pruebas de corrección (los dos dan lo mismo); lo que los separa es la medición.

## ADR-027: Cómo se perfila un kernel: ncu con región marcada

- **Fecha:** 14 dic 2026 · **Estado:** Aceptado; el tiempo por kernel pasa a nsys en ADR-030 (ncu queda para los contadores)
- **Contexto:** los eventos CUDA (ADR-009) dan el tiempo de una fase entera, no por qué tarda ni qué kernel pesa. EXP-016 dejó dos hipótesis (latencia sin ocultar en el decode, lectura no coalescente en el prefill) que solo los contadores de hardware confirman, y no se sabe cuánto pesan la atención, LayerNorm y el costo de lanzar.
- **Decisión:**
  - **Contadores de la lineal:** ncu sobre `bench_engine_gpu --warmup 0 --runs 1` filtrando los kernels `linear`: una ejecución por forma, filas y versión, con métricas elegidas (duración, ciclos activos de los SM, ocupación lograda, sectores por pedido, bytes útiles por sector, bytes y % del pico de la DRAM, aciertos de L2, esperas por memoria por instrucción).
  - **Tiempo por kernel:** `bench_engine_gpu --profile prefill|decode` hace una corrida de calentamiento y una sola corrida de la fase entre `cudaProfilerStart` y `cudaProfilerStop`; `ncu --profile-from-start off` mide solo esa región, con una sola métrica (la duración), así cada kernel se ejecuta una vez. Se suma por tipo de kernel y se compara con el tiempo del bench: la diferencia es lo que no es kernel.
  - Siempre `--clock-control none`: por defecto ncu fija los relojes en su frecuencia base, y sus duraciones no serían comparables con el bench.
  - Las tablas de tiempos del informe siguen saliendo del bench (eventos CUDA, mediana); ncu explica, no mide.
- **Alternativas:**
  - nsys con rangos NVTX: da la línea de tiempo completa, incluidos los huecos entre kernels, pero no los contadores. Llega en la 4.4 junto con NVTX.
  - Eventos CUDA alrededor de cada kernel dentro del motor: mide en la misma corrida, pero agrega una sincronización por kernel y cambia lo que se mide.
- **Consecuencias:**
  - El notebook 09 (sección 6) guarda los CSV crudos de ncu en `results/raw/<sello>/ncu/`.
  - Los nombres de algunas métricas cambian entre versiones de ncu: la celda quita la que no existe, lo informa y sigue.

## ADR-028: Lineal con mosaicos en memoria compartida para el prefill

- **Fecha:** 14 dic 2026 · **Estado:** Aceptado
- **Contexto:** con el warp por salida (ADR-026), el decode quedó limitado por el ancho de banda (W a ~240 GB/s, EXP-018), pero el prefill no: con 256 filas y d = 1024 el warp por salida lee W 295 veces desde la DRAM, con 1,7 % de aciertos en L2, y rinde 135 GFLOP/s (EXP-017). W (12,6 MB) no cabe en L2 (4 MB): cuando la siguiente fila de x la necesita, ya salió de la caché. La lineal es el 66–98 % de los kernels del prefill.
- **Decisión:**
  - Dos versiones más de la lineal, con la firma de las otras: `linear_tiled` (un bloque de 1024 hilos por mosaico de 32 × 32 de la salida, trozos de k de 32, una salida por hilo) y `linear_tiled4x4` (un bloque de 256 hilos por mosaico de 64 × 64, trozos de k de 16, 4 × 4 salidas por hilo con sus valores de x y W en registros). Los trozos de x y de W se copian a memoria compartida con lecturas coalescentes; cada valor copiado sirve a todo un lado del mosaico, así W se lee rows / 64 veces en lugar de rows.
  - Las matrices compartidas llevan una columna de relleno (33 o 65 floats por fila), para que las lecturas de un warp caigan en bancos distintos.
  - Cada salida suma k en orden creciente, como `cpu::linear`. Los bordes se cargan como ceros y todos los hilos recorren los mismos trozos de k, así nadie sale antes de una barrera.
  - `gpu::linear` usa `linear_tiled4x4` o el warp por salida según `linear_uses_tiles(rows, in, out)`: mosaicos desde **16 filas si W (in · out floats) ocupa más de la mitad de la caché L2** y desde **128 si ocupa como mucho la mitad**. La mitad, y no la L2 entera, porque la L2 también guarda x, y y los datos de otros kernels: con el límite en la L2 entera, la proyección de salida de d = 1024 (W de 4 MB, exactamente la L2 de la T4) pasó al warp con 64 filas y el prefill del 154 M empeoró de 16,9 a 20,0 ms. Las mediciones solo fijan los extremos (≤ 1 MB se comporta como si cupiera; 4 MB, no); la forma de 4 MB se agregó al barrido para medirla directamente. Medida aislada, esa forma (`o d1024`) cruza recién en 64 filas: con 16–32 filas los mosaicos tardan hasta 2,2 veces más (0,134 contra 0,061 ms). Se mantiene igual el límite en la mitad de la L2, porque dentro del motor el resultado es el contrario: con esa W en el warp, el prefill de 64 tokens del 154 M empeoró un 18 % (la L2 la comparten los demás kernels, y el bench aislado la tiene para ella sola). El costo aceptado: hasta ~0,07 ms por capa en prompts de 16–63 tokens del modelo de d = 1024. *Split-K* quitaría ese costo de raíz (los mosaicos pierden con pocas filas por lanzar pocos bloques). El tamaño de la L2 se lee de la GPU (`cudaDevAttrL2CacheSize`); en la emulación, y si CUDA no lo informa, se usa el de la T4 (4 MB), para que el camino elegido sea el mismo en los dos modos.
  - Por qué esa regla (EXP-019): el diseño preveía un umbral fijo (16, provisional), pero el barrido en la T4 dio que los mosaicos ganan desde 8–16 filas con W de 12,6–16,8 MB y desde 32–256 con W de ~1 MB. El warp por salida solo sufre cuando relee W desde la DRAM, y eso pasa cuando W no cabe en L2; si cabe, aguanta muchas filas. Una regla basada en esa causa vale también para formas no medidas (d = 512 o 768); una tabla de umbrales por forma ajustaría mejor las 5 medidas pero no diría nada de las demás. Con 128 filas, fc2 de d = 256 todavía pierde un 7 % (0,122 contra 0,114 ms): se acepta a cambio de una regla de dos números.
  - Las cuatro versiones se conservan y se miden en la misma sesión, como en ADR-026.
- **Alternativas:**
  - Solo la versión de 64 × 64 con bloqueo en registros: menos código, pero sin el paso intermedio no se ve cuánto aporta la memoria compartida y cuánto el bloqueo en registros.
  - Mosaicos más grandes (128 × 128, 8 × 8 por hilo, lecturas `float4`): más rendimiento en matrices grandes, pero el prefill del 154 M (64 filas) tendría aún menos bloques para 40 SM, y `float4` exige `in` múltiplo de 4 y punteros alineados. Queda como paso medible si EXP-019 lo justifica.
  - cuBLAS: fuera de alcance; el motor no usa bibliotecas de álgebra lineal, para que cada kernel tenga su gemelo CPU y su prueba.
  - *Split-K* (repartir k entre varios bloques y sumar los parciales): ataca la causa de que los mosaicos pierdan con pocas filas, que es lanzar pocos bloques (fc2 de d = 256: 4 bloques para 40 SM, ocupación del 25 %, EXP-019). Necesita un segundo kernel o sumas atómicas y cambia el orden de las sumas; queda como idea medible para después, no para este PR.
- **Consecuencias:**
  - En la emulación los mosaicos dan el resultado de la CPU bit a bit (mismo orden de suma, sin FMA). En la T4 la diferencia es solo la FMA, dentro de la cota de ADR-024.
  - Prueba nueva con formas que no son múltiplos de ningún mosaico, otra justo en el umbral y una del motor con un prompt de `kTiledMinRows` + 4 tokens, que pasa por los mosaicos en el prefill y vuelve al warp en el decode.
  - Mutantes de los mosaicos: W con la fila de x, x sin la guarda de k, k que avanza dos trozos, filas de x equivocadas en los registros, trozo de W desde la fila del mosaico, sesgo de la primera salida. Falta una barrera no se incluye como mutante: en la emulación el error depende del orden de los hilos y no siempre aparece; lo cubren racecheck y synccheck en la T4. La regla es una función pública (`linear_uses_tiles`) con su propia prueba en los dos umbrales, así que sus mutantes sí se detectan (umbrales intercambiados, W que cabe si ocupa toda la L2, una fila de más). Con ellos, `ops_gpu` suma 28 mutantes y las pruebas detectan los 28; el de las filas de x equivocadas solo lo detecta la prueba de bordes nueva, porque con 5 filas o menos la fila equivocada también es un relleno de ceros.
  - La prueba del motor con prompt largo usa 132 tokens: las W del modelo diminuto caben en L2.
- **Actualización (16 dic, EXP-023):** desde EXP-022 el warp por salida agrupa los warps de una misma salida y lee W una vez para todas las filas, así que aguanta más filas. Nuevo barrido en la T4 (warp frente a `tiled4x4`): los mosaicos ganan desde **32 filas** en qkv de d = 1024 y desde **48** en fc2 y en la proyección de salida; con 16 filas el warp es 1,7–2,5× más rápido. El umbral de W grande pasa de 16 a **32** filas (con 32, la suma de las tres formas empata entre las dos versiones). El de W chica (128) no cambia. Con pocas filas, `tiled4x4` pierde por lanzar pocos bloques (fc2: 16 bloques de 64 × 64 para 40 SM, 0,77 ms con 1 fila o con 128); split-K sigue siendo la solución de fondo.
## ADR-029: Atención del decode con las claves repartidas (split-K)

- **Fecha:** 16 dic 2026 · **Estado:** Aceptado
- **Contexto:** tras la 4.3b, la atención es el 55–56 % de los kernels del decode del modelo entrenado (EXP-017, EXP-019). El kernel naive lanza un bloque por (consulta, cabeza): en el decode, 4 bloques (entrenado) o 16 (154 M) para 40 SM, el mismo problema de paralelismo que tenía la lineal. Además guarda todas las puntuaciones en memoria compartida, de ahí el límite de 8192 claves.
- **Decisión:**
  - `attention_split`: las claves visibles se reparten en trozos de `kAttentionSplitKeys` = 32; un warp (bloque de 32 hilos) por (trozo, consulta, cabeza). Por cada clave, los 32 carriles se reparten las columnas de q·k (fila de K leída de forma coalescente) y suman con `__shfl_xor_sync`. **Softmax en línea:** el warp lleva m (máximo), l (Σ exp(s − m)) y o (Σ exp(s − m)·v); con un máximo nuevo reescala lo acumulado por exp(m_viejo − m_nuevo). No guarda puntuaciones: no hay límite de claves.
  - `attention_combine`: une los trozos con w_s = exp(m_s − M): salida = Σ w_s·o_s / Σ w_s·l_s.
  - `gpu::attention` usa split-K con hasta `kAttentionSplitMaxQueries` = 8 consultas (el decode y prompts muy cortos) y el kernel naive en el prefill. El motor naive usa siempre `attention_naive` (línea base).
  - El búfer de trabajo de los parciales (o, m, l por trozo) lo reserva `GpuEngine` una vez, para el peor caso: un `cudaMalloc` dentro del forward sincronizaría la GPU en cada token.
- **Alternativas:**
  - Además, prefill fusionado con mosaicos de consultas (tipo FlashAttention): reduce la relectura de K y V en el prefill largo (la atención es el 67 % del prefill de 1024 tokens del 154 M). **Se recorta** por calendario: el decode es lo que usa el servidor en cada token, y el prefill naive ya está validado. Queda como trabajo futuro; mientras, el prefill conserva el límite de 8192 claves (ningún modelo pasa de 2048).
  - Un bloque de 4 warps por trozo con reducción en memoria compartida: más trabajo por bloque, pero barreras y una reducción más; con 1 warp por bloque no hay `__syncthreads`.
  - Puntuaciones del trozo en memoria compartida y un solo exp por trozo: menos exp, más código; en el decode el costo está en leer K y V.
- **Consecuencias:**
  - Las pruebas de la atención corren las tres entradas (naive, split, `attention`) contra la CPU con la cota de ADR-024, con casos de 1 clave, `head_dim` que no es múltiplo de 32, `head_dim` = 128 y 8492 claves (más que el límite de la naive).
  - El orden de las sumas cambia (por trozos y con reescalados); en la emulación el peor caso usa el 1 % de la cota.

## ADR-030: Línea de tiempo con nsys y marcas NVTX

- **Fecha:** 16 dic 2026 · **Estado:** Aceptado
- **Contexto:** los tiempos por kernel de ncu suman más que el bench (P-013): ncu detiene la GPU entre kernels y el reloj baja (~800 MHz en el decode, frente a 1590).
- **Decisión:**
  - Tiempo por kernel con **nsys** (`--capture-range=cudaProfilerApi` sobre `bench_engine_gpu --profile`): registra inicio y fin de cada kernel sin detener la GPU. ncu queda para los contadores de hardware (ADR-027).
  - Marcas **NVTX** en `GpuEngine` (`prefill`, `decode`, `capa`, `logits`) con `TINYLLM_NVTX_RANGE` (`common/nvtx.h`): un objeto local que hace push al crearse y pop al destruirse. NVTX3 es solo cabeceras y viene con el CUDA Toolkit; en la emulación la macro no hace nada.
- **Alternativas:** eventos CUDA por kernel dentro del motor (agrega sincronizaciones y cambia lo que se mide); seguir con ncu y escalar por el reloj (supone que el tiempo es proporcional al reloj, falso en kernels limitados por memoria).
- **Consecuencias:** el notebook 09 (sección 7) guarda los `.nsys-rep` en Drive para abrirlos en Nsight Systems, y compara la suma de los kernels con el bench.

## ADR-031: Muestreo con un sorteo dado por el host y orden bitónico en la GPU

- **Fecha:** 16 dic 2026 · **Estado:** Aceptado
- **Contexto:** la etapa 5 elige el siguiente token con greedy, temperatura, top-k y top-p, en CPU y en GPU, reproducible con una semilla. Top-k y top-p necesitan los logits ordenados y su masa acumulada; el vocabulario es de 1024.
- **Decisión:**
  - **Una sola definición** para las dos versiones (`sampling.h`): T <= 0 es greedy; e = exp((l − máx)/T); orden por e descendente y, ante un empate, índice ascendente; top-k toma los K primeros; top-p, sobre la distribución de los K, deja la posición r si la masa de las anteriores es menor que p (la regla de `bench_torch.py`); el token es el primero cuya masa acumulada supera u · M.
  - **El número aleatorio lo da el host:** `uniform(seed, step)` con splitmix64, 24 bits. Es una función pura: la CPU y la GPU sortean con el mismo u y la misma semilla repite el texto. Generar números en la GPU (cuRAND o un generador por hilo) daría secuencias distintas en cada lado y no se podría comparar token por token.
  - **GPU, un bloque de 256 hilos por fila:** máximo con una reducción, orden bitónico de (e, índice) en memoria compartida (la fila completa cabe: hasta 2048 tokens, 24 KB), masa acumulada con un scan por trozos y de Hillis–Steele, y conteos con reducciones (el prefijo que queda y la posición elegida). Greedy usa un kernel aparte con una reducción del máximo.
  - **Tolerancia:** el mismo token. Como la GPU suma la masa acumulada en otro orden, solo se acepta otro token si u · M (o el corte de top-p) cae a menos de 1e-5 de un límite; la prueba lo comprueba en double.
  - Con `--device gpu`, `tinyllm_generate` sortea con el kernel sobre los logits que ya están en la GPU y baja un solo entero.
- **Alternativas:**
  - Selección parcial (top-k con un montículo, o umbral por búsqueda binaria sobre los logits) en lugar del orden completo: menos trabajo, pero top-p necesita la masa en orden y para 1024 tokens el orden completo cuesta 55 pasos con barrera.
  - Radix sort o CUB: más rápido en filas largas, pero el muestreo no usa bibliotecas y para 1024 elementos el bitónico en memoria compartida es lo más simple.
  - Muestrear siempre en la CPU (bajar los logits): con una fila cuesta lo mismo, pero en un lote de 64 filas la copia y el orden secuencial crecen con el lote.
- **Consecuencias:** marca NVTX `sample` en el lanzador. Pruebas: 10 de CPU (definición, frecuencias de 200 000 sorteos contra la softmax con temperatura, semilla) y 4 de GPU contra CPU. El servidor (etapa 6) usa los mismos parámetros para todas las peticiones de un lote.

## ADR-032: Servidor con un planificador dueño del motor y decode en lote real en la GPU

- **Fecha:** 16 dic 2026 · **Estado:** Aceptado
- **Contexto:** la etapa 6 atiende peticiones de varios clientes a la vez. La GPU tiene un solo contexto y el motor guarda estado (búferes, cachés): si varios hilos lanzaran kernels sin orden, se pisarían. Además, el decode de una secuencia en la T4 es casi todo costo fijo (EXP-018: 0,68 ms por token, decenas de lanzamientos y la lectura de los pesos), así que atender las peticiones de a una desperdicia la GPU.
- **Decisión:**
  - **Un solo hilo planificador es dueño del motor** (la estructura de `server_example/tiny_server.cpp`). Los clientes llaman a `submit` desde cualquier hilo: la petición entra en una cola protegida por un mutex, se avisa a una variable de condición y el cliente recibe un `std::future`. El planificador espera en la variable de condición solo cuando no tiene nada que hacer (sin espera activa).
  - **Batching continuo:** en cada vuelta, el planificador admite de la cola tantas peticiones como lugares libres haya (tokeniza y hace el prefill, que ya sortea el primer token), da **un paso de decode para todo el lote** y completa las peticiones terminadas (`promise.set_value`), liberando su lugar. Las peticiones entran y salen entre pasos.
  - **Decode en lote real:** `GpuEngine::decode_batch` procesa las B filas en un solo forward. Las lineales y las LayerNorm ven B filas (los pesos se leen una vez por paso, no una por secuencia); embed, convolución, historia, `store_kv` y atención usan kernels **por filas** (`*_rows`): cada fila tiene su caché y su posición, pasadas como tablas de punteros en la GPU. La atención por filas reutiliza el trozo split-K de ADR-029 (una función de dispositivo común). Cada kernel tiene su gemelo CPU en `ops.h` y una prueba que los compara.
  - **`BatchEngine`** separa al servidor del dispositivo: `CpuBatchEngine` (CpuEngine, recorre las filas una por una) y `GpuBatchEngine` (decode_batch y el muestreo en la GPU: por el bus solo pasan los ids y los tokens). El muestreo usa la semilla de cada petición y el número de paso (`uniform(seed, paso)`), así que una petición genera lo mismo sola que dentro de un lote.
  - **Métricas con `std::atomic`** (tokens, peticiones hechas, en curso, pasos y filas por paso): las escribe el planificador y las lee el hilo que las imprime, sin carreras ni bloqueos. Se actualizan **antes** de cumplir la promesa de la respuesta, para que un cliente que vuelve de `future.get()` ya vea su petición contada (P-014).
  - **Errores:** una petición inválida (prompt vacío, más largo que el contexto, token fuera del vocabulario) termina solo su `future` con la excepción; un error del motor en un paso termina las peticiones del lote, no el proceso. `shutdown` cierra la cola, deja terminar lo pendiente y espera al planificador.
- **Alternativas:**
  - Un hilo por petición con un mutex sobre el motor: las peticiones se serializan y nunca comparten un paso; además, el orden de los lanzamientos dependería del sistema operativo.
  - Batching estático (esperar a juntar B peticiones y procesarlas hasta que termine la más larga): más simple, pero una petición corta espera a la más larga y una petición sola espera a que se llene el lote.
  - Un lote con relleno (todas las secuencias alineadas a la misma posición, con máscara): evita las tablas de punteros, pero gasta cómputo en el relleno y obliga a mover las cachés cuando una secuencia termina.
  - Un mutex para las métricas: correcto, pero el lector bloquearía al planificador; con contadores independientes, los atomics bastan (se mide el costo de los dos en `bench_server`).
- **Consecuencias:** nueva biblioteca `tinyllm_serving` (`src/server/`), app `tinyllm_server` (demo con métricas en vivo), `bench_server` (lote 1/4/16/64, latencia p50/p95 con 1/4/16 clientes, atomic frente a mutex) y el notebook `11_server` (pruebas en la T4, compute-sanitizer, ThreadSanitizer, nsys). Rango NVTX `tokenize` en el planificador. El lote máximo está limitado por la memoria de las cachés: 3 MB por lugar en el modelo entrenado y 201 MB en el de 154 M. Todas las peticiones de un servidor comparten los parámetros de muestreo.

## ADR-033: encode multihilo por bordes seguros y encode en GPU por fusiones en orden de rango

- **Fecha:** 16 dic 2026 · **Estado:** Aceptado
- **Contexto:** la medición del tokenizer compara la codificación de todo el corpus en CPU-seq, CPU-mt y GPU, con el mismo resultado que `encode` (montículo de candidatos, O(n log n), ADR-014). El BPE no tiene pretokenización: cualquier fusión puede cruzar cualquier posición del texto, así que partirlo en trozos fijos cambiaría los tokens.
- **Decisión:**
  - **CPU-mt (`Tokenizer::encode_mt`):** el texto se parte solo entre dos bytes (x, y) que no aparecen juntos **dentro de ningún token del vocabulario** (una tabla de 256 × 256 calculada al construir el tokenizer). Una fusión que cruzara ese borde crearía un token que contiene x·y, y no existe ninguno: cada trozo se codifica con `encode` por su cuenta y se concatenan. Cada corte se busca desde n·k/T hacia adelante; si no aparece un borde seguro, ese trozo queda más largo (con un texto que el vocabulario puede fusionar entero, no se parte).
  - **GPU (`encode_gpu`):** las fusiones se aplican en orden de rango, cada una sobre toda la secuencia, con los tres kernels de fusión del entrenamiento (contar → prefijo → escribir, ADR-017). Equivale al montículo porque fusionar el par de rango r solo crea pares que contienen el token nuevo (256 + r), y todo par que lo contiene tiene un rango mayor que r: ningún candidato de rango menor aparece después. Tras contar y hacer el prefijo se lee la nueva longitud (4 bytes); si no cambió, el par no aparece y se salta la escritura.
- **Alternativas:**
  - Partir por tamaño fijo y corregir los bordes después: hay que re-codificar una zona alrededor de cada borde de largo no acotado (una racha puede seguir fusionándose); más código para el mismo resultado.
  - Montículo en la GPU: secuencial por naturaleza (un candidato por vez), sin paralelismo que aprovechar.
  - Pretokenizar (como los tokenizers de Hugging Face) para paralelizar por palabras: cambia las reglas del BPE y el tokenizer ya entrenado (ADR-013).
- **Consecuencias:**
  - Las dos versiones dan exactamente los tokens de `encode` (pruebas con 1, 2, 3 y 7 hilos, un texto sin bordes seguros, rachas y bytes no vistos; la GPU en la emulación y en la T4).
  - La GPU hace O(fusiones · n) trabajo en paralelo con una espera por fusión (768 lecturas de 4 bytes): pierde con textos chicos por los lanzamientos y gana con el corpus entero (EXP-023).
