# Registro de experimentos

Cada experimento del proyecto, incluidos los que fallaron o no cambiaron nada,
en el orden en que se ejecutaron. Los datos crudos están en `results/raw/<sello>/` y en Drive.

**Plantilla**

```
## EXP-NNN: título corto
- Fecha · subetapa · máquina:
- Pregunta y lo que esperaba:
- Qué cambié (manteniendo todo lo demás fijo):
- Cómo lo medí: configuración, tamaños, número de corridas, comando.
- Resultado: números clave y gráfica (results/figures/...).
- Conclusión y qué me hizo probar después:
```

---

## EXP-001: techos de ancho de banda de la máquina de Colab
- **Fecha · subetapa · máquina:** 13 dic 2026 · 0.4 · Colab, Tesla T4, CPU de 2 núcleos virtuales. Sello `20261213-031218`.
- **Pregunta y lo que esperaba:** ¿cuánto ancho de banda real hay en memoria de la GPU, en PCIe y en memoria de la CPU?
  Se esperaba ~250–300 GB/s en la T4 (80–90 % de los 320 GB/s teóricos), ~12 GB/s en PCIe con memoria fijada
  y bastante menos con memoria paginable.
- **Qué cambié:** tamaño de la transferencia de 4 KiB a 256 MiB (×4) y tipo de memoria (paginable o fijada).
- **Cómo lo medí:** `bench_memory`, 3 de calentamiento + 10 corridas, mediana; eventos CUDA en GPU y `steady_clock` en CPU. Notebook `00_setup_colab.ipynb`, sección 7.
- **Resultado (256 MiB):**

  | Medición | Implementación | Mediana (ms) | GB/s | Nota |
  | --- | --- | --- | --- | --- |
  | `memcpy` CPU | CPU-seq | 52,04 | 10,3 | lectura + escritura |
  | `memcpy` CPU | CPU-mt (2 hilos) | 46,70 | 11,5 | +11 % con el segundo hilo |
  | H2D | paginable | 56,39 | 4,8 | |
  | H2D | fijada | 21,71 | 12,4 | 2,6× la paginable |
  | D2H | fijada | 20,44 | 13,1 | |
  | D2D (kernel `float4`) | GPU | 2,34 | 229,8 | 72 % del pico teórico de 320 GB/s |

- **Reproducibilidad:** una segunda sesión (`20261213-031859`) dio 230,2 GB/s en GPU, 12,4 / 13,1 GB/s en PCIe fijada y 10,3 / 11,4 GB/s en CPU: diferencias por debajo del 2 % entre sesiones.
- **Conclusión:**
  - El techo de memoria práctico de la T4 para el roofline es **~230 GB/s**, por debajo de lo esperado. Hipótesis a comprobar: la ECC activa en las T4 de Colab y la configuración del kernel de copia (rejilla limitada a 4096 bloques).
  - La CPU de Colab está limitada por memoria (~10–11 GB/s) y el segundo hilo casi no ayuda: CPU-mt solo ganará en operaciones con más cómputo que tráfico.
  - PCIe con memoria fijada es 2,6× más rápida que con paginable: las copias del motor (prompts, logits) deben usar memoria fijada.
  - La GPU mueve datos ~22× más rápido que la CPU: un decode limitado por memoria debería ganar por un factor de ese orden si no lo frenan los lanzamientos y las copias.
- **Qué probar después:** EXP-002, barrer el tamaño de la rejilla del kernel de copia y revisar `nvidia-smi -q | grep -i ecc` para explicar el 72 %.

## EXP-002: características del corpus preparado
- **Fecha · subetapa · máquina:** 13 dic 2026 · 1.1 · Colab (CPU).
- **Pregunta y lo que esperaba:** ¿cuánto texto queda tras limpiar el Quijote y qué alfabeto tiene? Se esperaban ~2 MB y menos de 100 símbolos distintos.
- **Qué cambié:** nada; es la caracterización de la línea base del corpus.
- **Cómo lo medí:** `scripts/prepare_corpus.py` en `notebooks/01_corpus.ipynb`, salida `corpus_stats.json`.
- **Resultado:**

  | Parte | Bytes | Caracteres | Párrafos | SHA-256 (inicio) |
  | --- | --- | --- | --- | --- |
  | train | 1 946 195 | 1 894 566 | 4 668 | `afcfea76…` |
  | val | 216 352 | 210 398 | 666 | `4ccdaffc…` |
  | total | 2 162 547 | 2 104 964 | 5 334 | |

  - Proporción por bytes: 90,0 % / 10,0 %.
  - 92 caracteres distintos y solo **95 de los 256 bytes posibles** aparecen en el texto.
  - No ASCII más frecuentes: í 12 464, ó 9 224, á 7 136, é 7 104, — 6 923, ñ 4 272, ú 1 272, ¿ 959, ¡ 685.
  - El inicio de train es el índice del libro (títulos de capítulos que luego se repiten en el cuerpo).
- **Conclusión:**
  - El corpus supera con margen el mínimo de 1 MB del plan (2,16 MB).
  - Con 95 bytes usados, 161 de los 256 tokens base del BPE nunca aparecen: el vocabulario efectivo será ~95 + 768 fusiones.
  - Cada vocal acentuada ocupa 2 bytes en UTF-8 (`í` = `C3 AD`) y la raya de diálogo `—` ocupa 3 (`E2 80 94`): se espera que las primeras fusiones del BPE reconstruyan estos caracteres.
  - El índice duplica ~126 títulos de capítulo, estimado en menos del 1 % del corpus. Se conserva: quitarlo exige una regla específica de este archivo y su efecto en las fusiones es despreciable. Si las fusiones mostraran títulos completos memorizados, se revisa.
- **Qué probar después:** en la 1.2, verificar que las primeras fusiones son los pares de bytes de `í`, `ó`, `á`, `é` y `—`.

## EXP-003: BPE secuencial en CPU sobre el corpus real
- **Fecha · subetapa · máquina:** 13 dic 2026 · 1.2 · Colab (CPU, AMD EPYC 7B12, 2 vCPU). Sesión `20261213-040944`.
- **Pregunta y lo que esperaba:** ¿qué aprende el BPE con 768 fusiones y cuánto tarda la referencia secuencial? Esperaba (EXP-002) que las **primeras** fusiones reconstruyeran `í`, `ó`, `á`, `é` y `—`.
- **Qué cambié:** nada; es la línea base CPU-seq del tokenizer.
- **Cómo lo medí:** `tinyllm_bpe_train --vocab-size 1024 --repeat 10` en `notebooks/02_bpe_cpu.ipynb`; SHA-256 de `train.txt` verificado (`afcfea76…`).
- **Resultado:**

  | Métrica | Valor |
  | --- | --- |
  | Fusiones | 768 (vocabulario 1024) |
  | Tokens finales | 629 855 |
  | Compresión | 3,09 bytes/token |
  | Tiempo, mediana de 10 | 3 530 ms (mín 3 481, máx 4 340) ≈ 4,6 ms por fusión |

  - Primeras fusiones: `e·` (63 786), `a·`, `o·`, `s·`, `,·`, `en`, `qu`… `que·` en la 9.
  - Caracteres de varios bytes, fusión en la que se vuelven token propio: `í` 20, `ó` 30, `á` 38, `é` 40, `—` 42, `ñ` 67, `ú` 186, `¿` 242, `¡` 322. Todos llegan a ser token propio.
  - Tokens más largos: `—respondió·Sancho` (20 bytes, 234 veces), `—dijo·don·Quijote` (19), `vuestra·merced·` (15), `don·Quijote,·` (13). Ninguno es un título de capítulo.
- **Conclusión:**
  - **La predicción falló en el orden, no en el fondo.** Los pares ASCII más comunes (`e` + espacio, 63 786) pesan mucho más que cualquier acento (`í`, 11 255): los acentos llegan entre las fusiones 20 y 40, no primero. Lo que decide es la frecuencia del par, no que los bytes "pertenezcan" al mismo carácter.
  - Sin pretokenización el BPE aprende fórmulas de diálogo enteras (`—dijo·don·Quijote`): es la consecuencia esperada de ADR-013 y le da al modelo unidades de texto muy frecuentes del Quijote.
  - 3,5 s es la línea base que deben batir CPU-mt (1.4) y GPU (1.5).
  - Índice (ADR-012): la región preliminar (portada + índice, hasta la «Tasa») son 143 párrafos y 12 746 caracteres, el 0,67 % de train. **0 de 140** tokens de 6 bytes o más viven mayormente en ella: el índice no influye en las fusiones y se conserva. (La primera versión del chequeo no detectó la región: P-006.)
  - Detalle: los títulos del índice no empiezan con «Capítulo» (0 en la región, 111 en todo train); el índice lista solo el texto del título.
- **Qué probar después:** en la 1.3, medir la compresión sobre `val.txt`; en la 1.4 y la 1.5, comparar contra los 3,53 s.

## EXP-004: tokenizer final, compresión en validación y velocidad de encode
- **Fecha · subetapa · máquina:** 13 dic 2026 · 1.3 · Colab (CPU, Intel Xeon @ 2,20 GHz). Sesión `20261213-043600`.
- **Pregunta y lo que esperaba:** ¿el vocabulario aprendido en train comprime igual un texto que no vio? Esperaba una compresión algo peor en val, porque es el final del libro (ADR-011).
- **Qué cambié:** nada; se guardó el tokenizer y se codificó el corpus completo.
- **Cómo lo medí:** `notebooks/03_tokenizer.ipynb`: `tinyllm_bpe_train --save` y `tinyllm_encode --repeat 10` sobre train y val; lectura de los `.bin` desde Python con NumPy.
- **Resultado:**

  | Parte | Bytes | Tokens | Bytes/token | Tokens distintos | Encode (mediana de 10) |
  | --- | --- | --- | --- | --- | --- |
  | train | 1 946 195 | 629 855 | 3,090 | 848 de 1024 | 949 ms (2,1 MB/s) |
  | val | 216 352 | 70 514 | 3,068 | 829 de 1024 | 104 ms (2,1 MB/s) |

  - `encode(train)` da los mismos 629 855 tokens que el entrenamiento (EXP-003); ida y vuelta exacta en los dos archivos; Python reconstruye `val.txt` desde `val.bin` y el `.bpe`.
  - Entrenamiento del BPE en esta máquina: **8 904 ms** (1 corrida), contra 3 530 ms en la AMD EPYC 7B12 de EXP-003.
- **Conclusión:**
  - **El vocabulario generaliza:** val comprime incluso un poco mejor que train (3,068 contra 3,090 bytes/token, −0,7 %). La predicción de que sería peor no se cumplió: el final del libro tiene el mismo estilo y los mismos personajes.
  - **176 tokens nunca aparecen en train** (848 de 1024): son tokens intermedios que fusiones posteriores consumen siempre (por ejemplo, un prefijo que solo existe dentro de una palabra más larga). Sus filas del embedding no recibirán gradiente en la etapa 2; se espera verlas cerca de su inicialización.
  - **La CPU de Colab cambia entre sesiones** (AMD EPYC contra Intel Xeon) y el mismo entrenamiento tarda 2,5× más. Los tiempos de CPU solo se comparan dentro de una misma sesión, y cada resultado guarda el modelo de CPU (`cpu.txt`). Esto aplica a las comparaciones de la 1.4 y la 1.5.
  - Encode tarda ~9× menos que entrenar en la misma máquina (949 ms contra 8,9 s); 2,1 MB/s alcanza de sobra para prompts del servidor.
- **Qué probar después:** en la 1.4 y la 1.5, medir CPU-seq, CPU-mt y GPU en la **misma** sesión; en la etapa 2, revisar las filas del embedding de los 176 tokens sin uso.

## EXP-005: BPE CPU-seq contra CPU-mt en Colab
- **Fecha · subetapa · máquina:** 13 dic 2026 · 1.4 · Colab (CPU, Intel Xeon @ 2,20 GHz, **1 núcleo físico con 2 hilos SMT**, L2 256 KiB, L3 55 MiB). Sesión `20261213-050049`.
- **Pregunta y lo que esperaba:** ¿cuánto acelera el BPE multihilo? Por EXP-001 (memcpy: +11 % con el segundo hilo) esperaba poco: entre 1,1× y 1,4× con 2 hilos.
- **Qué cambié:** CPU-seq (`--threads 0`) contra CPU-mt con 1, 2 y 4 hilos, en la misma sesión.
- **Cómo lo medí:** `notebooks/04_bpe_cpu_mt.ipynb`, 768 fusiones sobre `train.txt`, mediana de 10 corridas cada una.
- **Resultado:**

  | Implementación | Hilos | Mediana (ms) | Mín – máx | Aceleración | Tokenizer idéntico |
  | --- | --- | --- | --- | --- | --- |
  | CPU-seq | 1 | 6 740 | 5 996 – 7 626 | 1,00× | — |
  | CPU-mt | 1 | 8 618 | 6 653 – 8 916 | 0,78× | sí |
  | CPU-mt | 2 | 9 127 | 7 124 – 9 396 | 0,74× | sí |
  | CPU-mt | 4 | 10 022 | 8 551 – 10 476 | 0,67× | sí |

  - Los cuatro `.bpe` son idénticos byte a byte entre sí y al tokenizer guardado en la 1.3.
  - En el contenedor de desarrollo (4 vCPU) el mismo código daba ~1,35× con 2 hilos y ~1,5× con 4 (ADR-015).
- **Conclusión:**
  - **La corrección se cumple; la aceleración no, y la causa es el hardware.** Esta máquina tiene **un solo núcleo físico**: los dos "CPU" de `nproc` son hilos SMT que comparten unidades de ejecución, L1 y L2. El conteo es de acceso aleatorio a memoria y la fusión es de ancho de banda; dos hilos SMT compiten por los mismos recursos en lugar de sumarlos.
  - **CPU-mt con 1 hilo cuesta 28 % más que CPU-seq:** es el precio de la formulación paralela (la reducción de celdas tocadas y la segunda pasada de la fusión, contar y luego escribir), que CPU-seq no paga. Con un solo núcleo no hay paralelismo que lo compense.
  - Con 4 hilos sobre 2 hilos de hardware se suman cambios de contexto: 0,67×.
  - Lección para el informe: el mismo código pasa de 0,74× a 1,35× con 2 hilos según la máquina. Una aceleración de CPU-mt solo tiene sentido junto con la topología (`lscpu`), por eso el notebook la guarda.
  - Para la 1.5 esto no cambia nada: la comparación importante es CPU-seq contra GPU, y el esquema contar → prefijo → escribir sí aprovecha los miles de hilos de la T4.
- **Qué probar después:** en la 1.5, medir GPU contra CPU-seq y CPU-mt en la misma sesión de Colab. Solo si alcanza el tiempo, repetir en la laptop (4 núcleos físicos) con `scripts/bench_bpe_cpu.sh` y reportarla en una tabla aparte (ADR-016).

## EXP-006: BPE en GPU contra CPU-seq y CPU-mt en la T4
- **Fecha · subetapa · máquina:** 13 dic 2026 · 1.5 · Colab (Tesla T4 y su CPU, misma sesión). Sesión `20261213-063650` (topología de la CPU en `cpu.txt`, GPU y driver en `gpu.txt`).
- **Pregunta y lo que esperaba:** ¿cuánto acelera la GPU el entrenamiento del BPE y qué fase domina? Por iteración estimo, con los techos de EXP-001 (230 GB/s): limpiar la tabla (4 MiB) ≈ 20 µs; contar ≈ 8 MiB de lectura más las atómicas, con contención en los pares calientes (`e·` aparece 63 000 veces) ≈ 50–100 µs; buscar el máximo (4 MiB) ≈ 20 µs; fusionar ≈ 40 µs; cinco lanzamientos y dos copias cortas al host ≈ 30–50 µs. En total, 0,15–0,25 ms por fusión, es decir 0,1–0,2 s para 768 fusiones frente a 3,5–7 s de CPU-seq: **entre 15× y 40×**. Espero que la latencia fija (lanzamientos y sincronizaciones) pese tanto como el trabajo, porque la secuencia se acorta y cada iteración mueve pocos megabytes.
- **Qué cambié:** la implementación (CPU-seq, CPU-mt con 2 hilos, GPU) y el número de fusiones (256, 512, 768); el corpus y las reglas, fijos.
- **Cómo lo medí:** `notebooks/05_bpe_gpu.ipynb`, `tinyllm_bpe_train --repeat 10 --warmup 1`, mediana de extremo a extremo (`steady_clock`, incluye copias y reservas de memoria) y desglose por fase con eventos CUDA. Los `.bpe` de las tres implementaciones se comparan byte a byte.
- **Resultado:**

  | Fusiones | CPU-seq (ms) | CPU-mt 2 hilos (ms) | GPU (ms) | GPU mín – máx | GPU / CPU-seq | GPU / CPU-mt | `.bpe` idénticos |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | 256 | 1 902,2 | 1 822,6 | 54,2 | 53,2 – 74,0 | 35,1× | 33,6× | sí |
  | 512 | 3 429,1 | 3 552,3 | 101,2 | 98,7 – 109,1 | 33,9× | 35,1× | sí |
  | 768 | 5 339,7 | 6 708,2 | 147,6 | 146,5 – 174,0 | 36,2× | 45,4× | sí |

  Desglose de la GPU con 768 fusiones (eventos CUDA, última corrida, 138,6 ms en fases):

  | Fase | ms | % | Por fusión |
  | --- | --- | --- | --- |
  | Subir el texto (7,8 MB) | 1,6 | 1,1 | — |
  | Contar pares (memset 4 MiB + atomicAdd) | 50,4 | 36,3 | 66 µs |
  | Mejor par + 8 B al host | 26,9 | 19,4 | 35 µs |
  | Fusionar (3 kernels) + 4 B al host | 59,1 | 42,7 | 77 µs |
  | Bajar los tokens | 0,7 | 0,5 | — |

  - Corrección: las 24 pruebas pasan en la T4 (las 6 de GPU como OK, no omitidas); `compute-sanitizer` sin errores (`memcheck`: 0 errors; `racecheck`: 0 hazards). El tokenizer de la GPU es idéntico byte a byte al de la 1.3 guardado en Drive.
- **Conclusión:**
  - **La GPU entrena el BPE unas 35× más rápido que CPU-seq** (147,6 ms frente a 5,3 s con 768 fusiones), en el extremo alto de la predicción (15–40×), con exactamente las mismas fusiones. La dispersión es baja: el máximo está a 18 % de la mediana.
  - **El costo por fusión es casi constante:** 0,21 ms con 256 fusiones, 0,20 con 512 y 0,19 con 768, aunque la secuencia se acorta de 1,95 M a ~0,63 M tokens. Lo que domina no es el tamaño del texto sino el trabajo fijo de cada iteración: limpiar y recorrer la tabla de 4 MiB (independiente de `n`), cinco lanzamientos y dos sincronizaciones con el host. Era la segunda parte de la predicción.
  - **La copia del texto confirma EXP-001:** 7,8 MB en 1,6 ms ≈ 4,9 GB/s, el techo de la memoria paginable (4,8 GB/s). Con memoria fijada sería ~0,6 ms, pero es el 1 % del total: no vale la pena.
  - Unos 9 ms del total de extremo a extremo no están en las fases: reservar y liberar memoria de la GPU y armar el resultado en el host.
  - CPU-mt vuelve a ser más lento que CPU-seq en Colab (0,80× con 768 fusiones), como en EXP-005. Los tiempos de CPU-seq difieren de EXP-005 (5,3 s frente a 6,7 s) porque es otra sesión y otra CPU: por eso la comparación se hace dentro de una sola sesión (ADR-016).
- **Qué probar después (GPU-opt, un paso a la vez):** como el costo fijo domina, lo que más promete es atacarlo: (1) no limpiar la tabla entera, sino solo las celdas que la secuencia toca (como CPU-seq), y buscar el máximo solo en ellas; (2) dejar la decisión de parar en la GPU para quitar las dos sincronizaciones por iteración; (3) ids `uint16` para reducir a la mitad el tráfico de conteo y fusión. Cada uno se mide por separado contra esta línea base.

## EXP-007: entrenamiento con la configuración de partida (3000 pasos)
- **Fecha · subetapa · máquina:** 13 dic 2026 · 2.2 · Colab, Tesla T4 (driver 580.82.07), Intel Xeon @ 2,00 GHz, PyTorch 2.14.1 + CUDA 13.0. Run `MyDrive/tinyllm/runs/trained-v1024-d256/`, sesión `20261213-211026`.
- **Pregunta y lo que esperaba:** ¿cómo entrena la configuración de partida sobre los ids del tokenizer propio? Antes de entrenar estimé la exposición a los datos: 3000 pasos × 32 × 256 = 24,6 M tokens, unas **39 épocas** sobre los 629 855 tokens de train, con 5,08 M de parámetros (8 por token de entrenamiento). Esperaba **sobreajuste**: la pérdida de validación tocaría fondo mucho antes del final y después subiría. Por eso el notebook copia el checkpoint de cada evaluación.
- **Qué cambié:** nada; valores por defecto de `train.py` (d_model 256, 6 capas, 4 cabezas, contexto 256, convolución de ancho 4, sin ventana, lote 32, AdamW con lr 1e-3 → 1e-4 coseno tras 100 pasos de calentamiento, *weight decay* 0,1, semilla 1337, FP32).
- **Cómo lo medí:** `notebooks/06_train.ipynb`; `train.py` evalúa cada 250 pasos con 20 lotes de validación, siempre los mismos (generador con semilla fija). Pérdida de entropía cruzada en nats por token; perplejidad = e^pérdida.
- **Resultado:** 438 s en total (0,15 s por paso). Curvas en `results/figures/losses-steps-3000.png`.

  | Paso | Épocas | Train | Val | Perplejidad val |
  | --- | --- | --- | --- | --- |
  | 250 | 3,3 | 5,766 | 4,500 | 90,0 |
  | 500 | 6,5 | 3,864 | 3,791 | 44,3 |
  | **750** | **9,8** | 3,203 | **3,698** | **40,4** |
  | 1000 | 13,0 | 2,685 | 3,887 | 48,7 |
  | 1500 | 19,5 | 1,644 | 4,764 | 117,2 |
  | 2000 | 26,0 | 0,838 | 5,751 | 314,5 |
  | 2500 | 32,5 | 0,434 | 6,423 | 615,7 |
  | 3000 | 39,0 | 0,277 | 6,821 | 916,5 |

  - Curvas en `losses.png` (Drive). Checkpoints de las 12 evaluaciones en `ckpts/step-NNNNN.pt`, 61 MB cada uno.
  - Muestra greedy del paso 3000 sobre un fragmento de val: castellano con la forma del Quijote pero sin sentido y con palabras inventadas («rioma», «pajarte»).
- **Conclusión:**
  - **La predicción se cumplió:** la validación toca fondo en el paso 750 (≈ 10 épocas, perplejidad 40) y desde ahí sube sin parar; train baja hasta 0,28 (perplejidad 1,3): el modelo memoriza el texto de entrenamiento.
  - La causa es la proporción de datos: 0,12 tokens de entrenamiento por parámetro, más de 100 veces por debajo de la regla de ~20 tokens por parámetro (Chinchilla). Con este corpus el sobreajuste es inevitable con 3000 pasos.
  - Para el motor no cambia nada: la corrección se valida contra los logits de PyTorch con los mismos pesos, sean cuales sean. Sí importa para la calidad del texto de la demo: el checkpoint final (paso 3000) no es el que conviene exportar.
  - El paso 750 llega con la tasa de aprendizaje todavía alta (8,9e-4): el calendario coseno no terminó de bajar.
- **Qué probar después:** EXP-008, el mismo entrenamiento acortado para que el calendario de la tasa de aprendizaje termine cerca del mínimo de validación. Con más tiempo, más datos de dominio público codificados con el mismo tokenizer (tarea extra del calendario).

## EXP-008: barrido de la duración del entrenamiento (750, 1000 y 1500 pasos)
- **Fecha · subetapa · máquina:** 13 dic 2026 · 2.2 · Colab, Tesla T4, misma configuración que EXP-007. Runs `MyDrive/tinyllm/runs/steps-0750/`, `steps-1000/` y `steps-1500/` (entorno de cada uno en `env-<sello>.txt`).
- **Pregunta y lo que esperaba:** si el entrenamiento se acorta para que el calendario coseno termine cerca del punto donde la validación toca fondo, ¿mejora la mejor pérdida de validación respecto de EXP-007 (3,698 en el paso 750)? Espero que sí, un poco, porque los últimos pasos con tasa baja afinan el modelo sin darle tiempo a memorizar. Mi predicción: el mejor de los tres es el de **1000 pasos**, con validación entre **3,55 y 3,65**; el de 750 queda cerca, y el de 1500 peor que ambos porque vuelve a sobreajustar (≈ 19,5 épocas).
- **Qué cambié (todo lo demás fijo):** solo `--steps` (750, 1000, 1500). Se evalúa cada 125 pasos (`--eval-every 125`) para ver mejor dónde está el mínimo. La semilla fija hace que los tres runs partan de los mismos pesos, vean los mismos lotes en el mismo orden y se validen con los mismos 20 lotes: la única diferencia es la duración del calendario (más el ruido numérico de la GPU, cuyas sumas en paralelo no son deterministas).
- **Cómo lo medí:** `notebooks/06_train.ipynb`, un run por duración: `RUN = "steps-0750"`, `"steps-1000"`, `"steps-1500"` con `TRAIN_ARGS = ["--steps", "N", "--eval-every", "125"]`.
- **Resultado:** pérdida de validación en cada evaluación (nats por token; en negrita, el mínimo de cada run).

  | Paso | Épocas | 750 pasos | 1000 pasos | 1500 pasos | EXP-007 (3000 pasos) |
  | --- | --- | --- | --- | --- | --- |
  | 125 | 1,6 | 6,185 | 6,185 | 6,185 | — |
  | 250 | 3,3 | 4,525 | 4,512 | 4,504 | 4,500 |
  | 375 | 4,9 | 4,059 | 4,028 | 4,012 | — |
  | 500 | 6,5 | 3,863 | 3,820 | 3,800 | 3,791 |
  | 625 | 8,1 | 3,775 | 3,717 | 3,703 | — |
  | 750 | 9,8 | **3,740** | 3,671 | **3,675** | **3,698** |
  | 875 | 11,4 | | 3,649 | 3,689 | — |
  | 1000 | 13,0 | | **3,642** | 3,735 | 3,887 |
  | 1500 | 19,5 | | | 3,927 | 4,764 |

  | Run | Mejor val | Paso | Perplejidad | Train en ese paso | Tiempo total |
  | --- | --- | --- | --- | --- | --- |
  | 750 pasos | 3,740 | 750 | 42,1 | 3,437 | 93 s |
  | **1000 pasos** | **3,642** | 1000 | **38,2** | 3,051 | 131 s |
  | 1500 pasos | 3,675 | 750 | 39,4 | 3,130 | 199 s |
  | EXP-007 (3000 pasos) | 3,698 | 750 | 40,4 | 3,203 | 438 s |

  - Curvas de pérdida: `results/figures/losses-steps-750.png`, `losses-steps-1000.png` y `losses-steps-1500.png`.
  - Las tres primeras evaluaciones casi coinciden entre runs (6,185 en el paso 125): mismos pesos iniciales y mismos lotes; las diferencias crecen a medida que los calendarios de la tasa de aprendizaje se separan.
  - Muestras greedy sobre el mismo fragmento de val: la de 1000 pasos combina vocabulario del libro («los galeotes», «los caballeros andantes», «un gigante»); las de 750 y 1500 (paso 750) caen en un bucle («por lo que yo… me ha dicho…»), típico de la decodificación greedy en modelos chicos.
- **Conclusión:**
  - **El mejor modelo es el de 1000 pasos:** validación 3,642 (perplejidad 38,2), 0,056 nats por debajo de EXP-007 (perplejidad −5,5 %), en 131 s. Se exporta su checkpoint final (ADR-018).
  - **Predicción:** acertó el ganador (1000 pasos) y su rango (3,55–3,65, en el borde alto). Falló el orden de los otros dos: esperaba 750 cerca del mejor y 1500 último, y fue al revés (750: 3,740; 1500: 3,675).
  - **Por qué 750 pasos queda peor que el paso 750 de los demás:** con un calendario corto la tasa de aprendizaje baja antes, y el modelo aprende menos (train 3,44 contra 3,13–3,20 en el mismo paso). Bajar la tasa ayuda solo si antes hubo suficiente aprendizaje: con 750 pasos el modelo queda **subentrenado**, no afinado.
  - **Con 1000 pasos los dos efectos se equilibran:** la validación sigue bajando hasta el último paso (3,649 → 3,642), con la tasa ya en el mínimo, y termina antes de que empiece la memorización. Con 1500, a partir del paso 875 vuelve a sobreajustar.
  - El margen entre runs es chico (0,03–0,10 nats); con un solo run por duración no hay forma de medir cuánto es ruido. La conclusión práctica (exportar 1000 pasos) no cambia si el orden de los otros dos fuera ruido.
- **Qué probar después:** con tiempo, duraciones intermedias (1100–1250 pasos) y varias semillas por duración para medir la dispersión; y la tarea extra de más datos, que ataca la causa del sobreajuste en lugar de esquivarla.

## EXP-009: exportación de pesos y salidas de referencia
- **Fecha · subetapa · máquina:** 13 dic 2026 · 2.3 · Colab, Tesla T4. Salida en `MyDrive/tinyllm/export/<nombre>/` (entorno en `env-<sello>.txt`).
- **Pregunta y lo que esperaba:** ¿el formato de `weights.bin` que leerá el cargador del motor (etapa 3) contiene exactamente los tensores del modelo de PyTorch, en el orden documentado, para las cinco configuraciones? Es una verificación, no una medición: esperaba que todas pasaran y que los parámetros coincidieran con `ModelConfig::num_parameters()`.
- **Qué cambié:** la configuración exportada. El modelo entrenado sale del checkpoint de 1000 pasos (ADR-018); las cuatro de escala, de pesos aleatorios con semilla 0 (la variante con ventana tiene los mismos pesos que `scale_512x6_c512`).
- **Cómo lo medí:** `notebooks/07_export.ipynb`. Por cada exportación:
  - se lee la cabecera (`TLLM`, versión 1, 7 enteros) y se comprueba que el tamaño del archivo sea 36 + 4 × parámetros;
  - se reconstruye cada tensor desde `weights.bin` y se compara con `model.pt` (`np.array_equal`);
  - se revisa que `reference.json` tenga logits de largo V y la cantidad esperada de tokens greedy.
- **Resultado:**

  | Exportación | d_model | Capas | Cabezas | Contexto | Ventana | Parámetros | `weights.bin` | Tensores idénticos | Tiempo |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | `trained` | 256 | 6 | 4 | 256 | — | 5 077 504 | 20,3 MB | 100 de 100 | 8 s |
  | `scale_512x6_c512` | 512 | 6 | 8 | 512 | — | 19 723 264 | 78,9 MB | 100 de 100 | 6 s |
  | `scale_512x6_c512_w128` | 512 | 6 | 8 | 512 | 128 | 19 723 264 | 78,9 MB | 100 de 100 | 8 s |
  | `scale_768x12_c1024` | 768 | 12 | 12 | 1024 | — | 86 693 376 | 346,8 MB | 196 de 196 | 27 s |
  | `scale_1024x12_c2048` | 1024 | 12 | 16 | 2048 | — | 154 388 480 | 617,6 MB | 196 de 196 | 54 s |

  - Prompts de referencia: 1, 8, 32, 128 tokens y el contexto completo de cada configuración (256 a 2048). En los cinco del modelo entrenado, el argmax de los logits coincide con el primer token greedy (304, 117, 272, 112, 277).
  - Con el prompt de 256 tokens el greedy tiene un solo token: el contexto ya está lleno.
  - Muestras greedy del modelo entrenado: frases con vocabulario y puntuación del libro («—¿Qué es lo que yo digo eso? —replic…») y bucles de repetición («con las manos con las manos con las manos»).
- **Conclusión:**
  - **El formato es correcto en las cinco configuraciones:** 100 tensores por modelo de 6 capas y 196 por el de 12 (16 por capa + 4 globales), todos idénticos a PyTorch. El cargador del motor puede seguir el orden documentado en `docs/architecture.md`.
  - **Los parámetros coinciden con `ModelConfig::num_parameters()`**; desde esta subetapa, la prueba `ModelConfig.ParameterCountsMatchExportedModels` fija esos cinco números.
  - Los bucles son propios de la decodificación greedy en un modelo de 5 M de parámetros. Para el motor no importan: lo que se valida es que reproduzca **estos mismos** tokens. La temperatura, top-k y top-p (etapa 5) son la forma de evitarlos.
  - Los 2,3 GB de exportaciones ocupan Drive; los checkpoints intermedios de EXP-007 y EXP-008 se pueden borrar si falta espacio.
- **Qué probar después:** en la 3.4, comparar los logits del motor en CPU contra `reference.json` con `compare()` y reproducir los 50 tokens greedy; en la 4.2, lo mismo en la GPU.

## EXP-010: el cargador del motor contra `model.pt`
- **Fecha · subetapa · máquina:** 13 dic 2026 · 3.1 · Colab (notebook `08_engine_cpu`, build CPU en Release); pesos leídos de `MyDrive/tinyllm/export/<nombre>/`.
- **Pregunta y lo que esperaba:** ¿`ModelWeights::load` deja cada tensor donde PyTorch lo tiene, en las 5 exportaciones de EXP-009? Es una verificación: esperaba que todas pasaran y que un archivo truncado se rechazara.
- **Qué cambié:** la exportación cargada.
- **Cómo lo medí:** `tinyllm_weights --tsv` imprime por tensor nombre, forma, número de elementos, suma en double (en el orden del archivo) y primer y último valor; el notebook calcula lo mismo desde `model.pt` y exige número de tensores y formas iguales, extremos idénticos en float32 y suma con error relativo menor que 1e-9. Después trunca una copia del modelo entrenado en 4 bytes. El tiempo de carga es de una sola corrida, con el archivo ya leído una vez (caché de Drive): orientativo, no sigue el protocolo de ADR-009.
- **Resultado:**

  | Exportación | Tensores | `weights.bin` | Peor error relativo de la suma | Carga (1 corrida) |
  | --- | --- | --- | --- | --- |
  | `trained` | 100 | 20,3 MB | 2,5e-16 | 40,8 ms |
  | `scale_512x6_c512` | 100 | 78,9 MB | 4,3e-18 | 199,9 ms |
  | `scale_512x6_c512_w128` | 100 | 78,9 MB | 4,3e-18 | 149,1 ms |
  | `scale_768x12_c1024` | 196 | 346,8 MB | 2,9e-18 | 657,5 ms |
  | `scale_1024x12_c2048` | 196 | 617,6 MB | 8,6e-18 | 1519,6 ms |

  - Archivo truncado: código de salida 1 y `mide 20310048 bytes y la configuración (…) pide 20310052: está truncado`.
- **Conclusión:**
  - **El cargador lee exactamente lo que exportó PyTorch** en las 5 configuraciones: mismos tensores, mismas formas, extremos idénticos. Las diferencias en las sumas son del orden del épsilon de double (~1e-16): solo el redondeo de sumar en otro orden.
  - Un archivo incompleto se rechaza con el motivo exacto (le falta un float), en vez de cargar pesos corridos.
  - La carga ronda los 400–500 MB/s; el modelo más grande tarda ~1,5 s. Es un costo de arranque, una vez por proceso: no afecta a la latencia por token.
- **Qué probar después:** en la 3.4, el forward completo contra los logits y los tokens greedy de `reference.json`.

## EXP-011: el motor en CPU contra PyTorch
- **Fecha · subetapa · máquina:** 14 dic 2026 · 3.4 · Colab, AMD EPYC 7B12 (notebook `08_engine_cpu`, sección 2; build CPU en Release, un hilo). Resultados en `MyDrive/tinyllm/results/raw/20261214-023350/engine_cpu/validation.csv`.
- **Pregunta y lo que esperaba:** ¿el motor reproduce los logits y el greedy de PyTorch en las 5 exportaciones de EXP-009? Esperaba errores absolutos de 1e-5 a 1e-4 en los logits: PyTorch suma en otro orden (bloques de MKL/oneDNN), y tras 6–12 capas en float32 la diferencia se acumula.
- **Qué cambié:** la exportación (entrenada y 4 de escala, una con ventana de 128) y el prompt (1, 8, 32 y 128 tokens y el contexto completo): 25 casos.
- **Cómo lo medí:** `tinyllm_generate` hace el prefill de cada prompt de `reference.json`, escribe los logits de la última posición y sigue con el greedy (hasta 50 tokens) usando la caché KV. El notebook compara con `last_logits` y `greedy`. Criterios: error absoluto máximo ≤ 1e-3 (los logits del modelo entrenado llegan a ~14, así que equivale a ~1e-4 relativo) y greedy igual o, si difiere, con la primera diferencia en un casi empate (margen entre los dos mejores logits de PyTorch ≤ 1e-3). Los tiempos son de una sola corrida: orientativos, no siguen el protocolo de ADR-009.
- **Resultado:** 25/25 con logits dentro de la tolerancia y **25/25 con el greedy idéntico** (ningún casi empate).

  | Exportación | Peor error absoluto | Peor error relativo (al mayor \|logit\|) | Mayor \|logit\| | Greedy | Prefill del contexto completo | Decode por token |
  | --- | --- | --- | --- | --- | --- | --- |
  | `trained` (256) | 1,05e-5 | 9,9e-7 | 8,4–14,3 | 50/50 en 4 prompts, 1/1 en el completo | 1,06 s | 4,4–4,8 ms |
  | `scale_512x6_c512` | 1,8e-6 | 1,3e-6 | 1,4–1,5 | idéntico | 9,06 s | 18,0–19,3 ms |
  | `scale_512x6_c512_w128` | 1,8e-6 | 1,3e-6 | 1,4–1,5 | idéntico | 9,02 s | 18,1–19,5 ms |
  | `scale_768x12_c1024` | 2,9e-6 | 1,8e-6 | 1,6–2,4 | idéntico | 86,2 s | 80,9–82,9 ms |
  | `scale_1024x12_c2048` | 4,5e-6 | 2,4e-6 | 1,9–2,9 | idéntico | 324 s | 145–148 ms |

  - Modelo entrenado: el texto del motor y el de PyTorch son idénticos en los 5 prompts (por ejemplo, tras «…se adelantaba a sus añ»: «os a sus señores del mundo. Y así, le dijo: — ¿Qué es lo que yo me ha dicho, señor mío…»).
  - Prefill por token: `trained` 4,4 ms con 1 token y 4,1 ms con 256; `scale_1024x12_c2048` 140 ms con 1 token y 158 ms con 2048.
  - Demo («En un lugar de la Mancha», 8 tokens, 60 generados): prefill 41,4 ms y decode 5,11 ms por token.
- **Conclusión:**
  - **El motor en CPU reproduce a PyTorch**: el peor error (1,05e-5) queda en el extremo bajo de lo esperado y unas 100 veces por debajo de la tolerancia, también con 12 capas, contexto 2048 y atención con ventana. La caché KV, la historia de la convolución y la regla de parada del greedy coinciden con la referencia. El error absoluto es mayor en el modelo entrenado porque sus logits son unas 5 veces más grandes; el relativo es parecido en todos (~1e-6).
  - **En CPU-seq, el prefill cuesta lo mismo por token que el decode** (4,1 frente a 4,4 ms; 158 frente a 145 ms): procesar N filas a la vez no aprovecha que todas usan los mismos pesos, porque `linear` vuelve a leer W entera para cada fila. Las dos fases rinden ~2 GFLOP/s (unos 300 MFLOP por token en el modelo de 154 M, en ~145 ms). El prefill solo crece un poco por token con N largo, por la atención (cuadrática).
  - La ventana de 128 no cambia el tiempo con 512 tokens (9,02 frente a 9,06 s): a ese tamaño la atención pesa poco frente a las lineales.
  - Con un error de ~1e-5, la tolerancia de 1e-3 deja margen de sobra para el motor en GPU (etapa 4), que sumará en otro orden.
- **Qué probar después:** el mismo criterio para la versión multihilo (3.5) y el motor en GPU (4.2). En la 3.5, aprovechar en el prefill que todas las filas comparten W (bloques de filas que reutilizan cada peso leído) además de repartir entre hilos; en la GPU, es lo que distingue el prefill (matriz × matriz) del decode (vector × matriz).

## EXP-012: CPU-seq con tiling y CPU-mt
- **Fecha · subetapa · máquina:** 14 dic 2026 · 3.5 · Colab, CPU de 1 núcleo físico con 2 hilos de hardware (ADR-016; modelo y topología en `engine_cpu.env.json`). Resultados en `MyDrive/tinyllm/results/raw/20261214-034330/engine_cpu_bench/`.
- **Pregunta y lo que esperaba:** ¿cuánto acelera la lineal con bloques de 4×4 en registros, y cuánto un segundo hilo? EXP-011 dio ~2 GFLOP/s, el límite de una sola cadena de sumas (~4 ciclos por suma). Predicción escrita antes de medir: **2–4× por el tiling** (más con 256 filas, que reutilizan cada peso) y **1,0–1,3× con 2 hilos**, porque en un solo núcleo el segundo hilo solo aprovecha los huecos que el tiling ya llena.
- **Qué cambié:** la variante de la lineal (`linear_reference`, CPU-seq con tiling, CPU-mt con 2 hilos), la forma (las lineales del modelo entrenado y del de 154 M, con 1 fila como en el decode y 256 como en el prefill) y, de punta a punta, el modelo.
- **Cómo lo medí:** `bench_engine_cpu` en una sola sesión: 3 corridas de calentamiento y mediana de 10 en la lineal y en el modelo entrenado (prefill de 256 tokens; decode de 32 pasos tras 128). El modelo de 154 M, con 1 + 3 corridas porque cada una tarda segundos (prefill de 64 tokens; decode de 8 pasos tras 128). GFLOP/s cuenta solo las multiplicaciones de las lineales.
- **Resultado:**

  | Lineal (in → out) | Filas | Referencia | CPU-seq | CPU-mt | Tiling × | 2 hilos × | GFLOP/s CPU-seq |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | qkv 256 → 768 | 1 | 0,279 ms | 0,106 ms | 0,093 ms | 2,63 | 1,14 | 3,7 |
  | qkv 256 → 768 | 256 | 75,0 ms | 28,8 ms | 26,3 ms | 2,60 | 1,09 | 3,5 |
  | fc1 256 → 1024 | 1 | 0,375 ms | 0,127 ms | 0,132 ms | 2,97 | 0,96 | 4,1 |
  | fc1 256 → 1024 | 256 | 98,5 ms | 22,7 ms | 22,5 ms | 4,34 | 1,01 | 5,9 |
  | fc2 1024 → 256 | 1 | 0,389 ms | 0,100 ms | 0,102 ms | 3,88 | 0,99 | 5,2 |
  | fc2 1024 → 256 | 256 | 99,3 ms | 22,7 ms | 21,8 ms | 4,38 | 1,04 | 5,9 |
  | qkv 1024 → 3072 | 1 | 4,75 ms | 1,38 ms | 1,08 ms | 3,45 | 1,27 | 4,6 |
  | qkv 1024 → 3072 | 256 | 1250 ms | 311 ms | 456 ms | 4,01 | 0,68 | 5,2 |
  | fc2 4096 → 1024 | 1 | 6,55 ms | 2,36 ms | 2,36 ms | 2,78 | 1,00 | 3,6 |
  | fc2 4096 → 1024 | 256 | 1690 ms | 400 ms | 366 ms | 4,23 | 1,09 | 5,4 |

  | De punta a punta | CPU-seq | CPU-mt | 2 hilos × | GFLOP/s CPU-seq |
  | --- | --- | --- | --- | --- |
  | `trained`, prefill de 256 | 520 ms (2,0 ms/token) | 494 ms | 1,05 | 4,7 |
  | `trained`, decode tras 128 | 5,11 ms/token | 4,32 ms/token | 1,18 | 2,0 |
  | `scale_1024x12_c2048`, prefill de 64 | 4,32 s (67,5 ms/token) | 3,40 s | 1,27 | 4,5 |
  | `scale_1024x12_c2048`, decode tras 128 | 85,4 ms/token | 64,5 ms/token | 1,32 | 3,6 |

  - ThreadSanitizer sobre las pruebas multihilo de la lineal, la atención y el motor: 0 avisos (P-011 explica cómo se ejecuta en Colab).
- **Conclusión:**
  - **El tiling cumple la predicción: 2,6–4,4×**, de ~1,3–1,5 a 3,5–5,9 GFLOP/s, sin cambiar un solo bit. Rinde más con 256 filas (4,0–4,4× en las formas grandes) porque, además de romper la cadena de sumas, cada peso leído sirve a 4 filas.
  - **El prefill ya es más barato por token que el decode**: 2,0 frente a 5,1 ms en el modelo entrenado. En EXP-011 costaban lo mismo; ahora el prefill aprovecha que todas las filas comparten W, y el decode (1 fila) no puede. Es, en la CPU, la diferencia entre matriz × matriz y vector × matriz.
  - **El segundo hilo da 0,7–1,3×, dentro de lo previsto**: en un solo núcleo físico los dos hilos comparten unidades de cálculo y cachés. Gana más donde quedan huecos (el decode, 1,2–1,3×, con más esperas a memoria) y nada donde el tiling ya llena el núcleo. El 0,68× de `qkv 1024 → 3072` con 256 filas (W de 12 MB) es compatible con dos hilos compitiendo por la misma caché; la medición no basta para confirmarlo.
  - El decode del modelo entrenado rinde 2,0 GFLOP/s frente a 3,7–5,2 de sus lineales aisladas: con d = 256, LayerNorm, la convolución, la atención y los logits pesan en cada token.
- **Qué probar después:** el escalado con núcleos reales (la laptop, 4 núcleos, opcional según ADR-016) y, en la etapa 4, la misma separación entre prefill y decode en la GPU, donde la reutilización de W en memoria compartida es la optimización central.

## EXP-013: kernels naive contra la CPU en la T4
- **Fecha · subetapa · máquina:** 14 dic 2026 · 4.1 · Colab, Tesla T4 (notebook `09_engine_gpu`). Resultados en `MyDrive/tinyllm/results/raw/<sello>/ops_gpu/` (`margins.csv`, `test_ops_gpu.log`).
- **Pregunta y lo que esperaba:** ¿cuánto se apartan los kernels naive de sus gemelos CPU, y alcanza la cota por elemento de ADR-024 (8·√k·ε·magnitud)? Las diferencias vienen del orden de las sumas (reducciones en árbol) y de la FMA de nvcc. Predicción escrita antes de medir: errores absolutos de **1e-7 a 1e-5** y un cociente error/cota de **0,001 a 0,1**, porque el error real crece como √k con signos al azar y la cota ya lleva un factor 8.
- **Qué cambié:** la operación y la forma: casos pequeños con bordes (bloques parciales, decode de 1 fila, ventana, historia de la convolución, términos que se cancelan) y las formas del modelo (lineal hasta K = 4096, LayerNorm de 2048 × 1024, atención con contexto 2048 y 16 cabezas, con y sin ventana).
- **Cómo lo medí:** `test_ops_gpu` compilado con nvcc (`sm_75`, Release); cada prueba imprime el error máximo y el mayor cociente error/cota de su caso, y el notebook los agrupa por operación. Es una medición de exactitud, no de tiempo: una sola corrida, determinista para cada entrada.
- **Resultado:**

  | Operación | Casos | Error absoluto máximo | Error / cota máximo |
  | --- | --- | --- | --- |
  | `embed` | 1 | 0 | 0 (exacto) |
  | `add` | 1 | 0 | 0 (exacto) |
  | `gelu` | 1 | 4,77e-7 | 0,059 |
  | `layernorm` | 6 | 8,83e-5 | 0,023 |
  | `linear` | 8 | 5,72e-6 | 0,012 |
  | `causal_conv1d` | 6 | 7,15e-7 | 0,068 |
  | `attention` | 10 | 7,15e-7 | 0,0099 |

  - Las 17 pruebas pasan, también las 3 de tamaño real. Las pruebas de `DeviceBuffer` (14 de `test_cuda_compat`) y del BPE en GPU (6), que lo usa desde la 4.1, pasan en la T4.
  - compute-sanitizer sobre `test_ops_gpu` en la T4: `memcheck` (todas las pruebas, también las de tamaño real) 0 errores; `racecheck` 0 riesgos en memoria compartida; `synccheck` 0 errores de barrera; `initcheck` 0 lecturas de memoria sin inicializar (las tres últimas sobre `OpsGpu.*`).
- **Conclusión:**
  - **Predicción cumplida.** El peor caso usa el 6,8 % de su cota (la convolución) y la atención menos del 1 %: la cota no está justa, y aun así los 13 mutantes de ADR-024 la superan por órdenes de magnitud. La tolerancia separa redondeo de errores de significado.
  - **compute-sanitizer limpio en las cuatro herramientas.** Coincidir con la CPU no descartaba un acceso fuera de rango con suerte ni una carrera en las reducciones en árbol; `racecheck` y `synccheck` confirman en la GPU real que las barreras de `block_reduce_*` bastan y que ningún hilo sale antes de una (ADR-019).
  - `embed` y `add` son **idénticos bit a bit**, como se esperaba: una sola suma por elemento redondea igual en los dos lados.
  - El mayor error absoluto, 8,8e-5 en LayerNorm, es el caso con media 1000: ahí la magnitud de los datos es 1000 veces la del resultado normalizado, y una tolerancia relativa al resultado lo habría rechazado; frente a la cota es el 2,3 %.
  - La lineal con K = 4096 queda en el 1,2 % de su cota: la FMA y el orden k creciente (el mismo de la CPU) mantienen el error muy por debajo de √K·ε.
- **Qué probar después:** el forward completo en la GPU contra PyTorch (4.2), donde estos errores se acumulan a lo largo de 6–12 capas, y los tiempos por kernel de GPU-naive frente a CPU-seq y CPU-mt (7.1), con los que se medirán las optimizaciones de la 4.3.

## EXP-014: CPU-seq y CPU-mt en la laptop (núcleos reales)
- **Fecha · subetapa · máquina:** 14 dic 2026 · 4.1 (pendiente aprobado de la 3.5) · laptop Intel Core i5-1135G7 (4 núcleos físicos, 8 hilos lógicos, 11,8 GB), Windows 11, enchufada, plan de energía "Equilibrado", g++ 16.2 (MSYS2), Release. **Tabla aparte**: no se compara con las de Colab (ADR-016). Resultados y entorno en `results/raw/20261214-162254/engine_cpu_laptop/` (máquina local), con `scripts/bench_engine_cpu_laptop.ps1`.
- **Pregunta y lo que esperaba:** ¿cómo escala CPU-mt con núcleos físicos reales? En Colab (1 núcleo) el segundo hilo daba 0,7–1,3× (EXP-012). Esperaba: cerca de **2× con 2 hilos y 3–3,5× con 4** en las lineales de 256 filas (cada hilo tiene su rango de salidas, sin sincronizar), menos en el decode (1 fila: poco trabajo por llamada frente al costo de despertar los hilos), y **1,0–1,3× más al pasar de 4 a 8** (hyperthreading: dos hilos comparten las unidades de cálculo de un núcleo).
- **Qué cambié:** el número de hilos (1, 2, 4 y 8), con las mismas formas y corridas que EXP-012.
- **Cómo lo medí:** `bench_engine_cpu` con el protocolo de ADR-009: 3 corridas de calentamiento y mediana de 10 en la lineal y en el modelo entrenado; el modelo de 154 M con 1 + 3 corridas (cada una tarda segundos).
- **Resultado** (aceleración = CPU-seq / CPU-mt; CPU-seq ya incluye el tiling):

  | Caso | CPU-seq | 2 hilos | 4 hilos | 8 hilos |
  | --- | --- | --- | --- | --- |
  | lineal qkv 256 → 768, 256 filas | 20,0 ms | 1,29× | 2,67× | 4,61× |
  | lineal fc1 256 → 1024, 256 filas | 16,9 ms | 1,10× | 2,06× | 3,11× |
  | lineal fc2 1024 → 256, 256 filas | 22,4 ms | 1,44× | 2,42× | 3,43× |
  | lineal qkv 1024 → 3072, 256 filas | 283 ms | 1,39× | 2,53× | 5,69× |
  | lineal fc2 4096 → 1024, 256 filas | 324 ms | 1,26× | 2,40× | 4,25× |
  | lineal fc2 4096 → 1024, 1 fila | 3,81 ms | 1,55× | 2,87× | 3,96× |
  | `trained`, prefill de 256 | 433 ms | 1,05× | 1,50× | 3,06× |
  | `trained`, decode tras 128 | 3,85 ms/token | **0,81×** | 1,57× | 1,66× |
  | `scale_1024x12_c2048`, prefill de 64 | 4,22 s | 1,66× | 2,76× | 6,24× |
  | `scale_1024x12_c2048`, decode tras 128 | 124 ms/token | 1,75× | 2,36× | 3,74× |

  - El tiling (referencia / CPU-seq) da 2,4–5,1× con 256 filas y 1,7–2,5× con 1, como en Colab.
  - Dispersión alta en algunas filas (p25–p75 de ±10–20 %): una laptop con Windows tiene más procesos de fondo y cambios de frecuencia que Colab.
- **Conclusión:**
  - **Con núcleos reales, CPU-mt sí escala:** 2,4–2,9× con 4 hilos en las lineales grandes, por debajo del ideal de 4. Es la parte que Colab (1 núcleo físico) no podía mostrar.
  - **Con 2 hilos el decode del modelo entrenado es más lento (0,81×).** Cada token hace ~31 repartos entre hilos (4 lineales y la atención por capa, más los logits) sobre muy poco trabajo (d = 256). La diferencia, ~0,9 ms por token, es del orden de 31 veces el costo de despertar un hilo con una variable de condición en Windows (decenas de µs). Con el modelo grande (d = 1024) hay trabajo de sobra y el decode escala 1,75–3,7×. En el servidor, el número de hilos debería depender del tamaño del modelo.
  - **8 hilos rinden mucho más de lo esperado frente a 4: 1,7–2,3× en el prefill** (hasta 6,24× sobre CPU-seq con solo 4 núcleos físicos). El hyperthreading suele aportar 1,0–1,3×. La medición no basta para explicarlo. Dos hipótesis: (a) con el plan "Equilibrado", Windows estaciona núcleos (*core parking*) o coloca 4 hilos en 2 núcleos físicos, así que "4 hilos" no son 4 núcleos; (b) en las formas grandes, W (12 MB) no cabe en la caché y dos hilos por núcleo esconden la espera a memoria. La lineal `qkv 256 → 768` (W de 0,8 MB, cabe en la caché) también gana 1,73× de 4 a 8 hilos, lo que apunta más a (a) que a (b).
- **Qué probar después:** repetir 4 y 8 hilos con el plan de energía "Alto rendimiento" (sin estacionamiento de núcleos): si (a) es la causa, 4 hilos debería acercarse a 4× y la ganancia de 8 bajar a 1,0–1,3×. Hecho en EXP-015: lo confirma para la lineal.

## EXP-015: ¿el modo de energía explicaba el escalado de EXP-014?
- **Fecha · subetapa · máquina:** 14 dic 2026 · 4.1 · la misma laptop de EXP-014, enchufada, con el modo de energía de Windows 11 en **"Mejor rendimiento"** (en EXP-014 no se había cambiado; el script ahora registra este modo, que es aparte del plan de `powercfg`). Mismo binario y mismas formas. Resultados en `results/raw/20261214-164820/engine_cpu_laptop/` (máquina local).
- **Pregunta y lo que esperaba:** si la ganancia anómala de 8 hilos frente a 4 (1,7–2,3×) venía de que Windows estacionaba núcleos, con "Mejor rendimiento" 4 hilos debería acercarse a 4× y el paso de 4 a 8 bajar a 1,0–1,3× (lo normal del hyperthreading).
- **Qué cambié:** solo el modo de energía.
- **Cómo lo medí:** igual que EXP-014 (`scripts/bench_engine_cpu_laptop.ps1`).
- **Resultado** (aceleración sobre CPU-seq; entre paréntesis, la de EXP-014):

  | Caso | CPU-seq | 2 hilos | 4 hilos | 8 hilos | 8 / 4 |
  | --- | --- | --- | --- | --- | --- |
  | lineal qkv 256 → 768, 256 filas | 12,1 ms (20,0) | 2,14× (1,29) | 4,07× (2,67) | 4,32× (4,61) | 1,06 (1,73) |
  | lineal fc1 256 → 1024, 256 filas | 14,0 ms (16,9) | 2,02× (1,10) | 3,55× (2,06) | 3,79× (3,11) | 1,07 (1,51) |
  | lineal qkv 1024 → 3072, 256 filas | 174 ms (283) | 1,96× (1,39) | 2,89× (2,53) | 3,91× (5,69) | 1,35 (2,25) |
  | lineal fc2 4096 → 1024, 256 filas | 238 ms (324) | 1,88× (1,26) | 2,93× (2,40) | 3,76× (4,25) | 1,29 (1,77) |
  | lineal fc2 4096 → 1024, 1 fila | 1,76 ms (3,81) | 1,93× (1,55) | 2,84× (2,87) | 2,83× (3,96) | 1,00 (1,39) |
  | `trained`, prefill de 256 | 293 ms (433) | 1,15× (1,05) | 1,93× (1,50) | 3,13× (3,06) | 1,62 (2,05) |
  | `trained`, decode tras 128 | 2,73 ms/token (3,85) | 1,10× (0,81) | 1,41× (1,57) | 1,41× (1,66) | 1,00 (1,06) |
  | `scale_1024x12_c2048`, prefill de 64 | 2,26 s (4,22) | 1,20× (1,66) | 1,76× (2,76) | 2,44× (6,24) | 1,39 (2,26) |
  | `scale_1024x12_c2048`, decode tras 128 | 84,9 ms/token (124) | 1,89× (1,75) | 2,55× (2,36) | 2,17× (3,74) | 0,85 (1,59) |

  - La fila `fc2 256 → 1024` (no mostrada) tuvo una mediana de 4 hilos muy dispersa (p25 4,2 ms, mediana 6,8 ms); no se usa para concluir.
- **Conclusión:**
  - **En la lineal aislada, la hipótesis se confirma:** 2 hilos dan ~2×, 4 hilos 2,9–4,1×, y pasar de 4 a 8 aporta solo 1,0–1,35×, lo esperable del hyperthreading. La "ganancia de 8 hilos" de EXP-014 era sobre todo que 4 hilos rendían de menos con el modo por defecto.
  - **El modo de energía cambia también CPU-seq:** 1,2–2,2× más rápido con un solo hilo. Los tiempos absolutos de la laptop solo son comparables con el mismo modo, por eso ahora el script lo registra.
  - **El decode del modelo grande deja de mejorar con 8 hilos (0,85× frente a 4)** y queda en 33 ms/token: leer 617 MB de pesos por token a ese ritmo son ~18,5 GB/s, del orden del ancho de banda de memoria de la laptop. A partir de 4 hilos el decode está limitado por memoria, no por cálculo: más hilos solo compiten por el mismo bus.
  - **Sin explicar:** el prefill del modelo completo escala bastante menos que su lineal aislada (2 hilos: 1,15–1,20× frente a ~2×), aunque la lineal es la mayor parte del cálculo. Con estas mediciones (tiempo total por forward) no se puede saber qué parte del forward no escala.
- **Qué probar después:** medir el tiempo por operación dentro del forward (lineales, atención y el resto) con 1, 2 y 4 hilos, para encontrar la parte del prefill que no escala.

## EXP-016: Motor GPU-naive contra PyTorch y su línea base
- **Fecha · subetapa · máquina:** 14 dic 2026 · 4.2 · Colab, Tesla T4 (ADR-016). Resultados en `MyDrive/tinyllm/results/raw/20261214-215323/` (`ops_gpu/`, `engine_gpu/`, `engine_gpu_bench/`).
- **Pregunta y lo que esperaba:** ¿el motor GPU completo da los mismos logits y el mismo greedy que PyTorch, y cuánto tarda la versión naive? Predicciones escritas antes de medir (notebook 09):
  1. errores contra PyTorch del mismo orden que la CPU en EXP-011 (peor 1,05e-5);
  2. decode del modelo entrenado en **0,5–1 ms/token**, limitado por el costo de lanzar ~80 kernels;
  3. decode del modelo de 154 M en **5–20 ms/token** (leer ~0,6 GB de pesos a 230 GB/s ya cuesta 2,7 ms);
  4. lineal naive con 256 filas a **100–500 GFLOP/s**, muy por debajo del pico de 8,1 TFLOP/s.
- **Qué cambié:** el modelo (las 5 exportaciones) y, en el bench, la forma de la lineal (las del modelo entrenado y del de 154 M, con 1 fila como en el decode y 256 como en el prefill).
- **Cómo lo medí:**
  - Validación: `tinyllm_generate --device gpu` contra `reference.json`, con el criterio de la CPU (1e-3 absoluto; margen top-2 si el greedy difiere).
  - Motor contra CPU: `test_engine_gpu`, con memcheck e initcheck de compute-sanitizer.
  - Bench: `bench_engine_gpu` con eventos CUDA, 3 corridas de calentamiento y mediana de 10. La lineal mide solo el kernel; el prefill y el decode van de punta a punta (subir los ids, los kernels y bajar los logits).
- **Resultado:**
  - **Kernels de la 4.1 en la misma sesión:** el peor caso usa el 6,8 % de su cota. `update_conv_history` y `store_kv` dan exactamente lo mismo que la CPU. compute-sanitizer da 0 errores con sus 4 herramientas.
  - **Motor contra CPU** (6 casos, prefill y decode hasta llenar el contexto): peor error 7,2e-7. memcheck e initcheck sobre el motor: 0 errores.
  - **Contra PyTorch:** 25/25 logits dentro de 1e-3 y 25/25 greedy idénticos (50 de 50 tokens). Peor error absoluto 8,6e-6 y relativo 2,2e-6. La demo, desde "En un lugar de la Mancha", genera 60 tokens a 2,43 ms/token.

  | Lineal naive (in → out) | 1 fila | ns por elemento de la entrada | 256 filas | GFLOP/s (256 filas) |
  | --- | --- | --- | --- | --- |
  | qkv 256 → 768 | 0,052 ms | 203 | 1,70 ms | 59,3 |
  | fc1 256 → 1024 | 0,053 ms | 206 | 2,23 ms | 60,1 |
  | fc2 1024 → 256 | 0,193 ms | 189 | 2,40 ms | 56,0 |
  | qkv 1024 → 3072 | 0,196 ms | 191 | 30,4 ms | 53,0 |
  | fc2 4096 → 1024 | 0,766 ms | 187 | 35,3 ms | 60,8 |

  | De punta a punta | GPU-naive | GFLOP/s | CPU-seq en EXP-012 (otra sesión) | × orientativo |
  | --- | --- | --- | --- | --- |
  | `trained`, prefill de 256 | 43,7 ms (0,17 ms/token) | 55,3 | 520 ms | 11,9 |
  | `trained`, decode tras 128 | 2,63 ms/token | 3,8 | 5,11 ms/token | 1,9 |
  | `scale_1024x12_c2048`, prefill de 64 | 341 ms (5,3 ms/token) | 56,7 | 4,32 s | 12,7 |
  | `scale_1024x12_c2048`, decode tras 128 | 17,8 ms/token | 17,1 | 85,4 ms/token | 4,8 |

  La columna × compara sesiones distintas de Colab: es una referencia. La tabla oficial CPU contra GPU se mide en una sola sesión (7.1).
- **Conclusión:**
  - **Predicción 1 cumplida:** la GPU está tan cerca de PyTorch como la CPU (8,6e-6 frente a 1,05e-5). Sumar en otro orden y usar FMA no se nota a la escala de 1e-3.
  - **Predicción 2 fallida, y el motivo es el hallazgo principal:**
    - Con 1 fila, la lineal naive tarda **~190–205 ns por cada elemento de la entrada, sea cual sea la salida**: el tiempo depende de `in`, no de cuánto trabajo hay.
    - Cada hilo recorre su producto punto en serie, y con una fila solo hay `out` hilos. En fc2 de d = 256 son 256 hilos, un solo bloque para las 40 SM de la T4. No hay hilos suficientes para ocultar la latencia de cada lectura de memoria.
    - Las lineales explican ~2,15 de los 2,63 ms del decode (fc2 solo, el 44 %). El costo de lanzar los ~80 kernels es como mucho el medio milisegundo restante.
  - **Predicción 3 cumplida en el número (17,8 ms), pero no por la razón que suponía:**
    - El decode del modelo de 154 M lee los pesos a 34 GB/s, el 15 % de lo medido en EXP-001.
    - No lo limita el ancho de banda sino la misma latencia: con la regla de ~190 ns por elemento, sus lineales suman ~16,4 ms.
  - **Predicción 4 fallida:**
    - Con 256 filas la lineal se queda en **53–61 GFLOP/s en todas las formas** (0,75 % del pico), con W de 0,75 MB a 16 MB.
    - Que no dependa del tamaño de W sugiere que no la limita la DRAM, sino las transacciones: cada carga de un warp pide 32 sectores de W distintos para usar 4 bytes de cada uno.
    - Es una hipótesis; ncu la confirma o la descarta en la 4.3.
    - El prefill entero es esa lineal: ~41 de los 43,7 ms.
- **Qué probar después (4.3):**
  - ncu sobre la lineal naive (sectores por petición, eficiencia de carga, ocupación) como línea base.
  - Para 1 fila (decode): más hilos por salida, por ejemplo un warp por salida con lectura coalescente de W y reducción con shuffles. Ataca la latencia, que es lo que hoy domina.
  - Para 256 filas (prefill): tiling en memoria compartida, para que cada W leída sirva a muchas filas.

## EXP-017: Qué limita a la lineal naive y cuánto pesa cada kernel (ncu)
- **Fecha · subetapa · máquina:** 14 dic 2026 · 4.3a · Colab, Tesla T4, ncu 2025.3.1 (ADR-027). Resultados en `MyDrive/tinyllm/results/raw/20261214-234436/ncu/`.
- **Pregunta y lo que esperaba:** ¿los contadores de hardware confirman las hipótesis de EXP-016? Escrito antes de medir:
  - naive con 1 fila: SM activos muy poco tiempo, muchos warps esperando memoria, DRAM por debajo del 5 % de su pico;
  - naive con 256 filas: ~32 sectores por pedido y ~12,5 % de bytes útiles, lecturas servidas por L1/L2;
  - warp por salida: ~4 sectores por pedido, ~100 % de bytes útiles y más SM activos con 1 fila.
- **Qué cambié:** la versión de la lineal (naive, warp por salida), las filas (1 y 256) y la forma. Para los tiempos por kernel: el modelo, la fase y los kernels (naive u optimizados).
- **Cómo lo medí:** ncu sobre `bench_engine_gpu --warmup 0 --runs 1` (una ejecución de cada lineal, con la caché vacía, que es el valor por defecto de ncu), con `--clock-control none`. Para los tiempos por kernel, `bench_engine_gpu --profile` y `ncu --profile-from-start off` con solo la duración.
- **Resultado:**

  | Lineal | Filas | Versión | µs | SM activo % | Sectores/pedido | B útiles/sector % | DRAM % pico | L2 aciertos % |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | fc2 1024 → 256 | 1 | naive | 193 | 2,5 | 16,5 | 12,5 | 3,5 | 58 |
  | fc2 1024 → 256 | 1 | warp | 7,0 | 68 | 3,95 | 99,7 | 58 | 15 |
  | qkv 1024 → 3072 | 1 | naive | 195 | 30 | 16,5 | 12,5 | 42 | 50 |
  | qkv 1024 → 3072 | 1 | warp | 56 | ~100 | 3,95 | 99,7 | 98 | 2,2 |
  | qkv 256 → 768 | 256 | naive | 1710 | 96 | 16,5 | 12,5 | 0,4 | 99,9 |
  | qkv 256 → 768 | 256 | warp | 242 | ~100 | 3,82 | 98,7 | 3,9 | 99,4 |
  | qkv 1024 → 3072 | 256 | naive | 27 000 | ~100 | 16,5 | 12,5 | 39 | 81 |
  | qkv 1024 → 3072 | 256 | warp | 12 000 | 99 | 3,95 | 99,7 | 97 | 1,7 |

  Las 20 combinaciones (5 formas × 2 filas × 2 versiones) están en `linear_metrics.csv`. «SM activo» pasa del 100 % en dos casos por cómo ncu promedia los ciclos; se lee como «todos».

  | Tiempo por kernel (% de la suma de kernels) | Lineal | Atención | LayerNorm | Resto |
  | --- | --- | --- | --- | --- |
  | `trained`, prefill de 256, naive → opt | 94 % → 66 % | 5 % → 30 % | 0,3 % → 1,9 % | < 2 % |
  | `trained`, decode, naive → opt | 84 % → 18 % | 10 % → 55 % | 2,5 % → 13 % | ~14 % |
  | 154 M, prefill de 64, naive → opt | 99,5 % → 97,5 % | 0,4 % → 1,8 % | < 0,3 % | < 0,5 % |
  | 154 M, decode, naive → opt | 95 % → 57 % | 2,9 % → 26 % | 1,1 % → 9,5 % | ~7 % |
  | 154 M, prefill de 1024, naive → opt | 96 % → 88 % | 4,1 % → 12 % | < 0,1 % | < 0,2 % |

- **Conclusión:**
  - **Coalescencia, confirmada con números exactos:**
    - La naive pide 16,5 sectores por pedido y usa el 12,5 % de cada sector. 16,5 es el promedio de sus dos lecturas por vuelta: W, 32 sectores (un hilo por fila), y x, 1 sector (todo el warp lee la misma dirección).
    - El warp por salida pide 3,8–4 sectores por pedido y usa el 99 %.
  - **Decode naive: latencia sin ocultar, confirmada.**
    - fc2 de d = 256 tiene a un SM promedio activo el 2,5 % del tiempo: 1 bloque para 40 SM.
    - La DRAM al 3,5 % de su pico sí cumple la predicción en esa forma, pero no en qkv de d = 1024 (42 %), que lanza 12 bloques.
  - **Una métrica mal elegida.** La de esperas por memoria («warps esperando por instrucción emitida») sale más alta en el warp por salida (20–67) que en la naive (2–3), al revés de lo previsto. No mide qué fracción del tiempo espera un warp, sino cuántos warps esperan cada vez que uno emite. Con más warps en vuelo el número crece, y eso es justamente ocultar la latencia. La hipótesis estaba bien; la métrica no servía para comprobarla.
  - **Hallazgo nuevo: con muchas filas y W grande, el warp por salida queda limitado por la DRAM.**
    - qkv de d = 1024 con 256 filas lee 3,7 GB de la DRAM (295 veces los 12,6 MB de W) al 97 % del pico, con un 1,7 % de aciertos en L2.
    - Los warps vecinos recorren todas las salidas de una fila de x antes de pasar a la siguiente. Así W entera (más grande que los 4 MB de L2) vuelve a leerse desde la DRAM para cada fila.
    - Con d = 256, W cabe en L2 (99 % de aciertos) y la misma lineal llega a 432 GFLOP/s.
    - Es lo que arreglan los mosaicos de la 4.3b: que cada trozo de W leído sirva a muchas filas.
  - **Qué pesa ahora:**
    - En el prefill, la lineal sigue mandando (66–98 %): la 4.3b es el paso correcto.
    - En el decode del modelo entrenado, la lineal bajó al 18 % y la **atención pasó al 55 %**. En el de 154 M, al 26 %. La atención del decode lanza un bloque por cabeza (4 o 16 bloques para 40 SM): el mismo problema de paralelismo que tenía la lineal. La 4.3c tiene motivo.
    - Con cautela: estas proporciones vienen de mediciones con la caché vacía, que inflan sobre todo a la atención (lee la caché K/V). La suma de kernels de un paso (1,23 ms) supera al bench (0,68 ms) (P-013).
- **Qué probar después:**
  - Repetir los tiempos por kernel con `--cache-control none` (ya en el notebook), en la corrida de la 4.3b.
  - 4.3b: mosaicos para el prefill, con el objetivo de bajar la DRAM leída por la lineal de d = 1024 cerca del tamaño de W.
  - 4.3c: atención del decode con más bloques, repartiendo las claves.
## EXP-018: La lineal con un warp por salida
- **Fecha · subetapa · máquina:** 14 dic 2026 · 4.3a · Colab, Tesla T4 (ADR-016). Resultados en `MyDrive/tinyllm/results/raw/20261214-234436/` (`engine_gpu_bench/`, `ops_gpu/`, `engine_gpu/`).
- **Pregunta y lo que esperaba:** ¿cuánto acelera el warp por salida (ADR-026), en la lineal sola y en el motor? Predicciones escritas antes de medir (notebook 09, sección 5):
  1. fc2 de d = 256 con 1 fila, de 193 µs a **6–15 µs**;
  2. decode del entrenado, de 2,63 a **0,6–0,9 ms/token**, ya dominado por los demás kernels y por lanzarlos;
  3. decode del 154 M, de 17,8 a **3,5–6 ms/token** (piso: ~0,6 GB a 230 GB/s, 2,6 ms);
  4. con 256 filas, más rápido que la naive pero lejos del pico.
- **Qué cambié:** la versión de la lineal y de 1 a 256 filas, y el motor naive frente al optimizado, en la misma sesión.
- **Cómo lo medí:**
  - `bench_engine_gpu`: eventos CUDA, mediana de 10 tras 3 de calentamiento.
  - Corrección: las pruebas de la lineal con las 3 versiones contra la CPU, el motor en los dos modos contra la CPU, la validación contra PyTorch de las 5 exportaciones y compute-sanitizer.
- **Resultado:**

  | Lineal (in → out) | 1 fila: naive → warp | × | 16 filas × | 256 filas: naive → warp | × | GFLOP/s warp (256) |
  | --- | --- | --- | --- | --- | --- | --- |
  | qkv 256 → 768 | 53,3 → 7,5 µs | 7,1 | 6,5 | 1,71 → 0,233 ms | 7,4 | 432 |
  | fc1 256 → 1024 | 53,4 → 8,1 µs | 6,6 | 6,8 | 2,23 → 0,299 ms | 7,4 | 449 |
  | fc2 1024 → 256 | 194,6 → 8,2 µs | 23,8 | 9,4 | 2,40 → 0,224 ms | 10,7 | 600 |
  | qkv 1024 → 3072 | 198,7 → 53,5 µs | 3,7 | 2,3 | 28,2 → 12,0 ms | 2,4 | 135 |
  | fc2 4096 → 1024 | 765 → 69,6 µs | 11,0 | 2,7 | 35,5 → 15,9 ms | 2,2 | 135 |

  | De punta a punta | GPU-naive | GPU-opt | × | CPU-seq EXP-012 (otra sesión) |
  | --- | --- | --- | --- | --- |
  | `trained`, prefill de 256 | 43,8 ms | 9,82 ms | 4,5 | 520 ms |
  | `trained`, decode tras 128 | 2,63 ms/token | 0,676 ms/token | 3,9 | 5,11 ms/token |
  | 154 M, prefill de 64 | 339 ms | 138 ms | 2,5 | 4,32 s |
  | 154 M, decode tras 128 | 17,6 ms/token | 3,84 ms/token | 4,6 | 85,4 ms/token |

  - **Corrección:**
    - Las 27 comparaciones de la lineal con la CPU usan como mucho el 3,8 % de su cota.
    - El motor contra la CPU, en los dos modos: peor error 7,2e-7.
    - Contra PyTorch: 25/25 logits dentro de 1e-3 y 25/25 greedy idénticos (peor error 7,6e-6).
    - compute-sanitizer: 0 errores.
- **Conclusión:**
  - **Las predicciones 1, 2 y 3 se cumplen:** 8,2 µs, 0,68 ms/token y 3,84 ms/token, dentro de los rangos escritos.
    - La lineal de 1 fila de d = 1024 lee W a **235–241 GB/s**, al techo del ancho de banda medido (EXP-001, 230 GB/s). La Ley de Little ya no es el límite: es el bus. En esa forma no queda nada por ganar en la lineal; el decode del 154 M lee sus pesos a 158 GB/s de media, y el resto del tiempo es la atención y los demás kernels (EXP-017).
    - En el modelo entrenado, la lineal de 1 fila (8 µs) ya no limita el decode: la atención y el costo de lanzar ~80 kernels sí.
  - **Predicción 4, cumplida:** con 256 filas el warp gana en todas las formas (2,2–10,7×). Con d = 256 llega a 430–600 GFLOP/s, porque W cabe en L2. Con d = 1024 se queda en 135, limitado por releer W desde la DRAM (EXP-017).
  - **Umbral:** el warp por salida gana a la naive con cualquier número de filas, así que `gpu::linear` lo usa siempre. Cuándo pasar a los mosaicos lo decide la 4.3b con el mismo barrido.
  - **Frente a la CPU** (sesiones distintas, solo orientativo): el decode del entrenado pasó de 1,9× a 7,6× la CPU-seq, y el del 154 M de 4,8× a 22×.
- **Qué probar después:** 4.3b, mosaicos en memoria compartida para el prefill (la lineal es el 66–98 % de sus kernels), y 4.3c, la atención del decode.

## EXP-019: La lineal con mosaicos en memoria compartida
- **Fecha · subetapa · máquina:** 14 dic 2026 · 4.3b · Colab, Tesla T4, ncu 2025.3.1. Resultados en `MyDrive/tinyllm/results/raw/20261215-002819/`.
- **Pregunta y lo que esperaba:** ¿cuánto aceleran los mosaicos (ADR-028) el prefill, y desde cuántas filas ganan al warp por salida? Predicciones escritas antes de medir (notebook 09, sección 5):
  1. qkv de d = 1024 con 256 filas: de 12,0 ms a 3–5 ms con `tiled` y 0,8–1,6 ms con `tiled4x4` (1–2 TFLOP/s);
  2. DRAM leída en ese caso: de 3,7 GB a 50–100 MB, y las unidades FMA activas más del 30 % del tiempo;
  3. conflictos de banco cerca de 0, por el relleno;
  4. los mosaicos ganan al warp desde 8–16 filas;
  5. prefill del entrenado de 9,82 a 5–7 ms, y del 154 M de 138 a 12–25 ms; el decode, igual.
- **Qué cambié:** la versión de la lineal (naive, warp, `tiled`, `tiled4x4`) y de 1 a 256 filas; el motor naive frente al optimizado.
- **Cómo lo medí:** `bench_engine_gpu` (eventos CUDA, mediana de 10 tras 3 de calentamiento) y ncu (ADR-027). Corrección: las 5 versiones de la lineal contra la CPU (65 casos), el motor en los dos modos contra la CPU, PyTorch con las 5 exportaciones y compute-sanitizer.
- **Resultado:**

  | Lineal, 256 filas | warp | `tiled` | `tiled4x4` | TFLOP/s `tiled4x4` | DRAM warp → `tiled4x4` | FMA activo `tiled` / `tiled4x4` |
  | --- | --- | --- | --- | --- | --- | --- |
  | qkv 256 → 768 | 0,448 ms | 0,171 | **0,082** | 1,2 | 2,7 → 2,1 MB | 12 % / 32 % |
  | fc1 256 → 1024 | 0,377 | 0,225 | **0,080** | 1,7 | 3,5 → 2,6 MB | 12 % / 35 % |
  | fc2 1024 → 256 | 0,221 | 0,199 | **0,121** | 1,1 | 3,4 → 4,1 MB | 11 % / 33 % |
  | qkv 1024 → 3072 | 11,96 | 2,43 | **0,674** | 2,4 | 3710 → 85 MB | 11 % / 38 % |
  | fc2 4096 → 1024 | 15,94 | 3,26 | **1,057** | 2,0 | 4980 → 74 MB | 11 % / 36 % |

  | Forma | W | ¿Cabe en L2? | `tiled4x4` gana al warp desde |
  | --- | --- | --- | --- |
  | qkv d = 1024 | 12,6 MB | no | 8 filas |
  | fc2 d = 1024 | 16,8 MB | no | 16 |
  | fc1 d = 256 | 1,0 MB | sí | 32 |
  | qkv d = 256 | 0,75 MB | sí | 64 |
  | fc2 d = 256 | 1,0 MB | sí | 256 |

  | De punta a punta | GPU-naive | GPU-opt (4.3a) | GPU-opt (4.3b) | naive / opt |
  | --- | --- | --- | --- | --- |
  | `trained`, prefill de 256 | 43,7 ms | 9,82 ms | **4,15 ms** | 10,5× |
  | `trained`, decode tras 128 | 2,62 ms/token | 0,676 | 0,676 | 3,9× |
  | 154 M, prefill de 64 | 332 ms | 138 ms | **16,9 ms** | 19,6× |
  | 154 M, decode tras 128 | 17,5 ms/token | 3,84 | 3,62 | 4,8× |

  La columna 4.3a es de otra sesión (EXP-018), solo como referencia. Corrección: la lineal usa como mucho el 10,8 % de su cota (el peor es del warp, como en la emulación); el motor contra la CPU, peor 7,2e-7 (prompt largo con mosaicos: 3,6e-7); PyTorch 25/25 (peor 8,1e-6); compute-sanitizer sin errores, y racecheck sin conflictos: las barreras de los mosaicos están bien puestas.

  Tiempo por kernel tras la 4.3b (proporciones; los milisegundos de ncu no son confiables, P-013): en el prefill del entrenado, atención 53 % y lineal 41 %; en el del 154 M de 64 tokens, lineal 89 %; en el del 154 M de 1024 tokens, **atención 67 %** y lineal 31 %; el decode no cambia (atención 56 % en el entrenado).
- **Conclusión:**
  - **Predicciones 1, 2, 3 y 5 se cumplen, varias con margen:** `tiled4x4` llega a 2,4 TFLOP/s (29 % del pico), la DRAM baja de 3,7 GB a 85 MB, con d = 1024 las unidades FMA pasan del 3–4 % (warp) al 36–38 %, y no hay conflictos de banco en ninguna versión. `tiled` se queda en 11 % de FMA: hace 2 lecturas de memoria compartida por FMA, y ese es su límite; el bloqueo en registros de `tiled4x4` (8 lecturas por 16 FMA) lo triplica.
  - **Predicción 4 falla:** el umbral no es un número. Los mosaicos ganan pronto cuando W no cabe en L2 (el warp relee W de la DRAM) y tarde cuando cabe (el warp lee de L2). De ahí la regla de ADR-028: 16 filas si W no cabe en L2, 128 si cabe.
  - **Por qué los mosaicos pierden con pocas filas:** tardan casi lo mismo con 1 que con 32 filas, porque lanzan un bloque por mosaico de salida: fc2 de d = 256 lanza 4 bloques para 40 SM (ncu: SM activos el 9,9 % del tiempo, ocupación del 25 %), y cada bloque recorre sus 64 trozos de k uno tras otro sin otros warps que oculten la espera. Es la latencia sin ocultar de EXP-016, ahora dentro de los mosaicos. `tiled` gana en fc2 de d = 1024 con 8–32 filas porque lanza el doble de bloques.
  - **Lo que queda:** en el prefill largo la atención es ya el 67 %, y en el decode, el 56 %: la 4.3c (atención) tiene motivo medido.
- **Corrida de verificación de la regla (sello `20261215-005532`):** con el límite en la L2 entera, el prefill del 154 M empeoró de 16,9 a 20,0 ms; `linear_warp_kernel` pasó de 0,02 a 3,69 ms en esa fase. La causa: la proyección de salida de d = 1024 tiene W de exactamente 4 MB, la regla la contó como "cabe" y con 64 filas eligió el warp. Se corrigió a "cabe si ocupa como mucho la mitad de la L2" (ADR-028) y se agregó la forma `o d1024` al barrido. El resto de la corrida repite lo medido (prefill del entrenado 4,16 ms, decode 0,675 y 3,61 ms/token).
- **Corrida final (sello `20261215-011203`, código del PR):** con el límite en la mitad de la L2, el prefill del 154 M vuelve a 16,9 ms (`linear_warp_kernel` 0,02 ms en esa fase); prefill del entrenado 4,16 ms; decode 0,673 y 3,62 ms/token. La forma de 4 MB (`o d1024`) medida aislada: el warp lee W con 96 % de aciertos en L2 (con 256 filas), y `tiled4x4` gana desde 64 filas (2,3 TFLOP/s con 256). Dentro del motor, en cambio, esa W en el warp costó un 18 % del prefill: el bench aislado tiene la L2 para él solo, el motor la comparte. Por eso la regla se queda en la mitad de la L2 (ADR-028).
- **Qué probar después:** 4.3c, la atención; *split-K* para los mosaicos con pocos bloques (ADR-028, alternativas); la hipótesis del reloj de P-013.

## EXP-020: Atención del decode con split-K y tiempos por kernel con nsys
- **Fecha · subetapa · máquina:** 16 dic 2026 · 4.3c y 4.4 · Colab, Tesla T4. Resultados en `MyDrive/tinyllm/results/raw/20261216-192019/`.
- **Pregunta y lo que esperaba:** ¿cuánto acelera el decode repartir las claves entre warps (split-K con softmax en línea, ADR-029)? ¿Cuadra la suma de los kernels de nsys con el bench (P-013)? Predicciones escritas antes de medir (notebook 09, sección 5):
  1. decode del entrenado tras 128 tokens: de 0,68 a 0,40–0,55 ms/token;
  2. decode del 154 M tras 128 tokens: de 3,84 a 3,4–3,7 ms/token (domina la lineal);
  3. decode con el contexto casi lleno: 1,3–2× de punta a punta;
  4. el kernel de atención solo: 5× o más con el contexto largo;
  5. prefill sin cambios (sigue la atención naive).
- **Qué cambié:** la atención del decode (naive: un bloque por consulta y cabeza; split-K: un warp por trozo de 32 claves y un kernel que une los parciales). Dos casos nuevos con el contexto casi lleno: entrenado tras 224 tokens y 154 M tras 1900.
- **Cómo lo medí:** `bench_engine_gpu` (eventos CUDA, mediana de 10 tras 3 de calentamiento), naive frente a optimizado en la misma sesión; nsys (`--trace cuda,nvtx`, una corrida de cada fase entre `cudaProfilerStart` y `cudaProfilerStop`) para el tiempo por kernel. Corrección: kernels contra la CPU, compute-sanitizer (4 herramientas), motor contra la CPU, PyTorch con las 5 exportaciones.
- **Resultado:**

  | De punta a punta | GPU-naive | GPU-opt (4.3b, EXP-019) | GPU-opt (4.3c) | naive / opt |
  | --- | --- | --- | --- | --- |
  | `trained`, decode tras 128 | 2,62 ms/token | 0,673 | **0,431** | 6,1× |
  | `trained`, decode tras 224 | 2,84 | — | **0,431** | 6,6× |
  | 154 M, decode tras 128 | 17,6 | 3,62 | **3,20** | 5,5× |
  | 154 M, decode tras 1900 | 26,4 | (~12, estimado) | **4,23** | 6,3× |
  | `trained`, prefill de 256 | 43,9 ms | 4,16 | 4,16 | 10,6× |
  | 154 M, prefill de 64 | 338 | 16,9 | 17,1 | 19,7× |

  | Atención del decode (nsys, µs por capa y token) | naive | split-K + combine | × |
  | --- | --- | --- | --- |
  | `trained`, 128 claves | 61,7 | 36,9 | 1,7 |
  | `trained`, 224 claves | 95,3 | 39,7 | 2,4 |
  | 154 M, 128 claves | 56,2 | 30,4 | 1,9 |
  | 154 M, 1900 claves | 733 | 75,7 | **9,7** |

  El "~12 ms" del 154 M largo con la 4.3b es una estimación: el tiempo actual más lo que ahorra la atención según nsys, 12 capas × (733 − 76) µs. Corrección: la atención usa como mucho el 1,05 % de su cota (41 casos); compute-sanitizer sin errores ni conflictos; el motor contra la CPU, peor 6,6e-7; PyTorch 25/25 (peor 7,6e-6, relativo 1,6e-6). La demo genera a 0,45 ms/token.
- **Conclusión:**
  - **Predicciones 1, 4 (en el contexto largo) y 5 se cumplen.** El decode del entrenado baja a 0,431 ms/token y ya **no crece con el contexto** (igual tras 128 que tras 224 tokens): el trabajo de la atención se reparte en más warps a medida que hay más claves.
  - **La 2 falla por conservadora:** el 154 M bajó a 3,20, más que lo previsto (3,4–3,7).
  - **La 3 se supera en el 154 M:** de ~12 a 4,23 ms/token (~2,9×, estimado). Con 1900 claves, la naive lanzaba 16 bloques por capa (uno por cabeza) que recorrían las 1900 claves cada uno, para 40 SM; split-K lanza 60 trozos por cabeza, 960 warps.
  - **La 4 falla con el contexto corto:** con 128–224 claves el kernel solo gana 1,7–2,4×. Con pocas claves hay pocos trozos (4–7 por cabeza) y el segundo kernel (combine) agrega un lanzamiento: el costo fijo pesa tanto como el trabajo.
  - **P-013 sigue abierto, con una explicación nueva** (journal): nsys no se detiene entre kernels y aun así la suma de los kernels supera al bench en las fases optimizadas (86–206 %), no en las naive (96–106 %).
- **Qué probar después:** repetir la sección 7 con el calentamiento de 0,5 s (en la 7.3); el prefill con mosaicos en la atención (FlashAttention, ADR-029, trabajo futuro).

## EXP-021: Muestreo en CPU y en GPU, y PyTorch (escenario S5)
- **Fecha · subetapa · máquina:** 16 dic 2026 · 5 · Colab, Tesla T4 (CPU de la misma sesión). Resultados en `MyDrive/tinyllm/results/raw/20261216-194702/sampling/`.
- **Pregunta y lo que esperaba:** ¿elige la GPU el mismo token que la CPU, y desde cuántas filas conviene sortear en la GPU? Predicciones escritas antes de medir (notebook 10, sección 2):
  1. ninguna fila cae a menos de un redondeo de un límite (mismo token siempre);
  2. CPU con top-p: 30–60 µs por fila; greedy ~1 µs;
  3. GPU con 1 fila: 20–40 µs, casi todo costo fijo; con 1 fila apenas gana o pierde, con 64 gana 10× o más; en greedy la CPU gana con pocas filas;
  4. subir 64 filas de logits agrega 20–40 µs.
- **Qué cambié:** el caso (greedy; top-p 0,9; top-k 50 + top-p 0,9 con T 0,8), las filas (1, 4, 16, 64) y la implementación (CPU-seq; GPU con los logits ya en la GPU; GPU+copia: subir los logits y bajar los tokens).
- **Cómo lo medí:** `bench_sampling` (CPU con `steady_clock`, GPU con eventos CUDA; mediana de 10 tras 3 de calentamiento), vocabulario 1024, logits normales con desvío 3. PyTorch: `reference/bench_torch.py --only S5` (top-p 0,9 con `sort`, `cumsum` y `multinomial`) en la GPU y en la CPU con 2 hilos. Corrección: 10 pruebas de CPU, 4 de GPU contra CPU y compute-sanitizer (4 herramientas).
- **Resultado:**

  | Caso, filas | CPU-seq | GPU | GPU+copia | GPU / CPU |
  | --- | --- | --- | --- | --- |
  | greedy, 1 | 1,5 µs | 6,2 | 20,9 | 0,24× |
  | greedy, 16 | 21,9 | 6,2 | 47,3 | 3,5× |
  | greedy, 64 | 87,5 | 6,3 | 99,2 | 13,8× |
  | top-p 0,9, 1 | 62,8 | 52,9 | 70,3 | 1,2× |
  | top-p 0,9, 4 | 281 | 52,7 | 73,6 | 5,3× |
  | top-p 0,9, 64 | 5440 | 66,8 | 156 | **81×** |
  | top-k 50 + top-p 0,9 (T 0,8), 64 | 4400 | 63,5 | 157 | 69× |

  | Escenario S5 (top-p 0,9, vocabulario 1024) | Lote 1 | Lote 64 |
  | --- | --- | --- |
  | Nuestro, GPU (solo el kernel) | **0,053 ms** | **0,067 ms** |
  | PyTorch GPU, eager | 0,373 | 0,361 |
  | PyTorch GPU, `torch.compile` | 0,342 | 0,418 |
  | Nuestro, CPU-seq (1 hilo) | 0,063 | 5,44 |
  | PyTorch CPU, 2 hilos | 0,253 | 6,82 |

  Corrección: mismo token en CPU y GPU en todas las filas de todos los casos (también con vocabularios de 10, 1000 y 2048), 0 filas en un límite; compute-sanitizer sin errores ni conflictos. La demo da el mismo texto en CPU y en GPU con la semilla 1, y otro con la semilla 2.
- **Conclusión:**
  - **Predicciones 1 y 2 se cumplen** (CPU con top-p: 63–85 µs por fila, algo por encima de lo previsto).
  - **La 3 se cumple en la forma pero no en el número:** la GPU tarda 53 µs con 1 fila, no 20–40. El orden bitónico de 1024 elementos son 55 pasos con barrera, y el scan y los conteos suman unas 20 más; con un solo bloque no hay otro trabajo que oculte esas esperas. Como el costo es fijo, con 64 filas (64 bloques) casi no sube: 67 µs, 81× la CPU. En greedy la CPU gana hasta ~4 filas.
  - **La 4 falla:** las copias de 64 filas cuestan ~90 µs, no 20–40 (256 KB desde memoria paginable, ~5 GB/s según EXP-001, más la bajada de los tokens y la espera). Por eso el muestreo se hace donde ya están los logits: en el motor GPU, por el bus solo baja un entero por fila.
  - **Frente a PyTorch (S5), 5–7× más rápido en la GPU.** PyTorch lanza varios kernels por paso (softmax, `sort`, `cumsum`, máscara, `multinomial`), y con 1024 elementos el tiempo es casi todo lanzamientos y esperas: 0,34–0,42 ms con cualquier lote. El kernel propio hace todo en un bloque por fila, sin salir de la memoria compartida.
- **Qué probar después:** con 1 fila, el orden bitónico completo es lo que domina: un top-k con selección (sin ordenar todo) bajaría el costo fijo, a cambio de complicar top-p (ADR-031, alternativas).

## EXP-022: Servidor con decode en lote: rendimiento, latencia y concurrencia
- **Fecha · subetapa · máquina:** 16 dic 2026 · 6 · Colab, Tesla T4, 2 vCPU (`nproc` = 2). Dos corridas del notebook 11 en la misma tarde: la primera mostró el problema de la lineal en lote; la segunda es con el arreglo. Resultados en `MyDrive/tinyllm/results/raw/<sello>/server/`.
- **Pregunta y lo que esperaba:** ¿cuánto rinde el decode en lote y cuánto espera una petición con varios clientes? Predicciones escritas antes de medir (notebook 11, sección 4):
  1. con el entrenado, los tokens/s crecen casi en proporción al lote hasta 16 (~1500 → ~15 000) y menos con 64; la CPU no gana con el lote (~100–200 tokens/s);
  2. con 16 clientes y lote 16, una petición de 32 tokens tarda ~25–40 ms, cerca de 1 cliente;
  3. un `fetch_add` sin competencia, ~5–20 ns; con 16 hilos, el mutex varias veces más caro que el atomic;
  4. (segunda corrida) el paso de 4 filas del 154 M baja de 9,4 a 3,3–4 ms al leer W una vez.
- **Qué cambié:** el tamaño del lote (1, 4, 16, 64; el 154 M hasta 32 por la memoria de la caché), el número de clientes (1, 4, 16) y el dispositivo; entre corridas, el orden de los warps de `linear_warp_kernel` (los de una misma salida juntos).
- **Cómo lo medí:** `bench_server` con `steady_clock` (cada paso termina bajando los tokens: el reloj del host mide el paso completo), mediana de 10 corridas tras 2 de calentamiento; latencias con clientes en lazo cerrado (10 peticiones de 32 tokens por cliente, prompts de 16 tokens, lote máx. 16), p50 y p95 de todas las peticiones; métricas con 10⁶ actualizaciones por hilo. Corrección: pruebas en la T4, compute-sanitizer y ThreadSanitizer (100 repeticiones).
- **Resultado:**

  | Entrenado, lote | GPU ms/paso | GPU tokens/s | CPU tokens/s | GPU / CPU | Caché KV |
  | --- | --- | --- | --- | --- | --- |
  | 1 | 0,474 | 2 110 | 366 | 5,8× | 3,0 MB |
  | 4 | 0,501 | 7 989 | 340 | 23× | 12,1 MB |
  | 16 | 0,787 | 20 340 | 414 | 49× | 48,3 MB |
  | 64 | 1,986 | **32 230** | 401 | **80×** | 193 MB |

  | 154 M (GPU), lote | 1 | 4 | 16 | 32 |
  | --- | --- | --- | --- | --- |
  | ms/paso, 1.ª corrida | 3,12 | 9,40 | 14,88 | 15,56 |
  | ms/paso, con el arreglo | 3,13 | **3,35** | 14,98 | 15,62 |
  | tokens/s, con el arreglo | 319 | 1 195 | 1 068 | 2 048 |
  | caché KV | 192 MB | 769 MB | 3,1 GB | 6,1 GB |

  | Latencia (32 tokens, lote máx. 16) | p50 total | p95 total | p50 1.er token | tokens/s |
  | --- | --- | --- | --- | --- |
  | GPU entrenado, 1 cliente | 16,9 ms | 17,4 | 0,70 | 1 880 |
  | GPU entrenado, 4 clientes | 19,9 | 27,8 | 1,05 | 5 912 |
  | GPU entrenado, 16 clientes | 36,6 | 38,7 | 4,97 | 13 785 |
  | CPU entrenado, 1 / 16 clientes | 103 / 1 874 | 112 / 2 575 | 26 / 228 | 303 / 263 |
  | GPU 154 M, 1 / 4 / 16 clientes | 112 / 182 / 713 | 112 / 183 / 723 | 15 / 49 / 120 | 285 / 700 / 716 |

  | Actualizar una métrica | 1 hilo | 4 hilos | 16 hilos |
  | --- | --- | --- | --- |
  | `std::atomic` (`fetch_add`) | 6,3 ns | 6,6 | 6,5 |
  | contador con `std::mutex` | 26,2 | 26,7 | 85,8 |

  Demo (4 clientes × 3 peticiones de 60 tokens, lote máx. 4): 5 329 tokens/s, lote medio 4,00, cada petición respondida una vez. Línea de tiempo (nsys, lote de 16): `capa` 44 %, `decode` 31 %, `prefill` 20 % (16 prefill de ~1 ms, de a uno), `logits` 3 %, `sample` 1 %, `tokenize` 8 µs por petición. Corrección: kernels por filas ≤ 5,5 % de su cota, `decode_batch` contra la CPU 6e-7, servidor GPU = CPU, compute-sanitizer sin errores, ThreadSanitizer 0 avisos en 100 repeticiones (tras P-014).
- **Conclusión:**
  - **Predicción 1 se cumple (y la supera):** 16 filas cuestan 1,7× una, y dan 9,6× los tokens/s; con 64, 15×. La CPU se queda en ~400 tokens/s con cualquier lote.
  - **Predicción 2 se cumple:** con 16 clientes una petición tarda 36,6 ms, 2,2× la de 1 cliente, atendiendo 7,3× los tokens/s.
  - **Predicción 3 se cumple:** el atomic cuesta lo mismo con 1 que con 16 hilos; el mutex se triplica con 16 hilos sobre 2 vCPU. El servidor actualiza ~3 métricas por paso de ~500 µs: con cualquiera de los dos el costo es despreciable; el atomic se eligió porque el lector nunca bloquea al planificador.
  - **Hallazgo de la primera corrida (predicción 4, se cumple):** con el 154 M, 4 filas costaban 3× una. `linear_warp_kernel` ordenaba los warps por fila: cada fila recorría W entera y, como W (12–17 MB) no cabe en la L2 de 4 MB, la releía de la DRAM. Con los warps de una misma salida juntos, W baja una vez por paso: 9,40 → 3,35 ms (2,8×), el lote de 4 cuesta un 7 % más que el de 1.
  - **Lo que queda:** con el 154 M, 16 filas cuestan 4,5× que 4: desde 16 filas la lineal cambia a los mosaicos (`linear_uses_tiles`, ADR-028), regla medida en EXP-019 con el orden de warps anterior. Hay que volver a medir el umbral (etapa 7). Y los prefill de las admisiones van de a uno (20 % de la línea de tiempo con 16 clientes): un prefill en lote bajaría la espera del primer token.
- **Qué probar después:** el barrido de la lineal de 1 a 256 filas con el nuevo orden de warps para recalibrar ADR-028; prefill en lote al admitir varias peticiones.

## EXP-023: Mediciones del informe y marcador S1–S7 en una sola sesión
- **Fecha · subetapa · máquina:** 16 dic 2026 · 7 · Colab: Tesla T4 (driver 580.82.07, CUDA 13.0, reloj máx. 1590 MHz), Intel Xeon @ 2,00 GHz con 2 vCPU (1 núcleo físico con 2 hilos), PyTorch 2.14.1+cu130. Notebook `12_benchmarks`, resultados en `MyDrive/tinyllm/results/raw/20261216-210149/bench/`.
- **Pregunta y lo que esperaba:** todas las mediciones del informe y el marcador contra PyTorch, en la misma sesión para poder compararlas. Cada sección del notebook tiene su predicción escrita antes de medir; las principales: la lineal en GPU gana desde 1 fila aun con copias; LayerNorm/GELU/convolución con copias cruzan entre 64 y 256 filas; la atención entre 16 y 64; el umbral de los mosaicos sube de 16 a 32–64 filas; el encode en GPU, sin ventaja clara sobre CPU-seq; ganamos S1 (2–4×), S5 y S7, perdemos S3 (0,3–0,6×) y S4.
- **Qué cambié:** nada del motor durante la medición; las mediciones nuevas usan `bench_ops`, `bench_tokenizer` y el encode CPU-mt/GPU de ADR-033.
- **Cómo lo medí:** mediana de 10 corridas tras el calentamiento (CPU-seq del 154 M y entrenar el BPE en CPU: 3 corridas tras 1, indicado en el CSV); GPU con eventos CUDA, CPU con `steady_clock`. Corrección en la misma sesión: motor GPU contra PyTorch 10/10 (peor error 7,6e-6, mismos 50 tokens greedy) y encode CPU-mt/GPU iguales a `encode`.
- **Resultado:**

  *Cada operación* (d = 1024; ms; "cruce" = filas desde las que la GPU gana siempre a la mejor CPU):

  | Operación | 1 fila: CPU-seq / GPU / GPU+copia | 2048 filas: mejor CPU / GPU | Cruce GPU | Cruce GPU+copia |
  | --- | --- | --- | --- | --- |
  | layernorm | 0,0033 / 0,0081 / 0,031 | 8,1 / 0,092 (88×) | 16 | 64 |
  | gelu (4d) | 0,039 / 0,0051 / 0,030 | 143 / 0,28 (507×) | 1 | 1 |
  | conv1d | 0,0070 / 0,0056 / 0,022 | 8,7 / 0,100 (87×) | 1 | 16 |
  | linear qkv | 1,30 / 0,053 / 0,073 | 2 172 / 11,5 (189×) | 1 | 1 |
  | linear fc2 | 1,60 / 0,069 / 0,092 | 3 513 / 15,3 (230×) | 1 | 1 |
  | atención causal | 0,0030 / 0,0095 / 0,029 | 4 189 / 119 (35×) | 16 | 16 |
  | atención ventana 128 | 0,0031 / 0,0089 / 0,029 | 404 / 25,1 (16×) | 16 | 16 |
  | muestreo top-p (V = 1024) | 0,087 / 0,054 / 0,074 | 64 filas: 6,5 / 0,065 (99×) | 1 | 1 |

  *Lineal, warp frente a `tiled4x4`* (los mosaicos ganan desde): qkv d1024 **32** filas, fc2 d1024 **48**, o d1024 **48**. Con 16 filas, fc2: warp 0,34 ms, mosaicos 0,77. `tiled4x4` tarda lo mismo con 1 que con 128 filas (0,77 ms en fc2). Servidor, 154 M, ms por paso: B1 3,17 · B4 3,49 · B8 6,83 · B16 16,1 · B32 17,0.

  *Prefill* (ms hasta el primer token):

  | Modelo · tokens | CPU-seq | CPU-mt | GPU-naive | GPU-opt | CPU-mt / GPU-opt |
  | --- | --- | --- | --- | --- | --- |
  | entrenado · 32 / 128 / 256 | 57 / 239 / 510 | 54 / 339 / 486 | 6,1 / 21,8 / 43,8 | 0,94 / 2,54 / 4,45 | 57 / 134 / 109 |
  | 154 M · 32 / 128 / 512 | 1 728 / 6 932 / 33 510 | 1 589 / 7 931 / 31 730 | 184 / 728 / 3 272 | 17,4 / 31,3 / 162 | 92 / 254 / 196 |
  | 154 M · 2048 | — | — | 15 130 | 1 938 | — |
  | 512 × 6 sin / con ventana · 512 | | | 344 / 340 | 28,4 / 19,0 | |

  *Decode* (GPU-opt, ms por token según el contexto): entrenado 0,390 (1) → 0,432 (224); 154 M 3,06 (1) → 3,39 (512) → 3,66 (1024) → 4,33 (2040); 512 × 6 a 480 tokens: 0,741 sin ventana, 0,734 con ventana. CPU: entrenado 3,3 ms (CPU-seq), 154 M 70–89 ms. **Sin caché KV** (un prefill de n tokens por token) frente a con caché: entrenado 2,2× (32) → 10× (256); 154 M 5,7× (32) → 48× (512) → **448× (2048)**.

  *Tokenizer* (ms; corpus de 1,95 MB):

  | | CPU-seq | CPU-mt | GPU | CPU-seq / GPU |
  | --- | --- | --- | --- | --- |
  | entrenar 256 / 512 / 768 fusiones | 2 079 / 3 523 / 5 884 | 1 905 / 3 596 / 7 870 | 53,6 / 98,9 / 146,5 | 39 / 36 / 40 |
  | encode 16 KB / 128 KB / 1 MB / todo | 2,8 / 28,1 / 344 / 720 | 1,8 / 18,9 / 213 / 468 | 12,9 / 17,3 / 39,4 / 65,6 | 0,22 / 1,6 / 8,7 / 11,0 |

  Hugging Face (768 fusiones, CPU): 1 036 ms.

  *Servidor* (entrenado): GPU 7 869 tokens/s con lote 4, 19 890 con 16 y 31 480 con 64; CPU-mt 259–354 tokens/s con cualquier lote. Latencia GPU (32 tokens): 1 cliente p50 16,0 ms, 4 → 19,3 / 20,4, 16 → 37,5 / 41,2 (13 490 tokens/s); CPU-mt: 116 ms, 16 → 1 841 / 2 652. Métricas: atomic 6,7–7,2 ns con 1–16 hilos; mutex 27 → 85 ns con 16.

  *Marcador* (ms; S7 en tokens/s; cociente = Torch-GPU eager / nuestro, > 1 el nuestro es más rápido):

  | Escenario | Nuestro | Torch-GPU | Torch-compiled | Torch-CPU (2 hilos) | Cociente |
  | --- | --- | --- | --- | --- | --- |
  | S1 decode entrenado, contexto 32 / 256 | 0,825 / 0,504 | 5,31 / 6,65 | 2,88 / 2,27 | 6,03 / 6,35 | **6,4 / 13,2** |
  | S2 decode 154 M, lote 1 / 16, contexto 2048 | 4,20 / 33,9 | 9,72 / 47,5 | 15,0 / 46,8 | — | **2,3 / 1,4** |
  | S3 prefill 154 M, 512 / 2048 | 162 / 1 938 | 63,2 / 305 | 64,4 / 303 | — | 0,39 / 0,16 |
  | S4 atención causal, N 512 / 1024 / 2048 | 12,1 / 26,7 / 119 | 0,48 / 0,73 / 2,98 | 0,45 / 0,99 / 3,96 | 14,8 / 42,8 / 217 | 0,040 / 0,027 / 0,025 |
  | S4 ventana 128, N 512 / 1024 / 2048 | 5,74 / 11,5 / 25,1 | 0,46 / 1,49 / 7,20 | 0,61 / 1,63 / 7,27 | 16,0 / 61,1 / 378 | 0,080 / 0,13 / 0,29 |
  | S5 top-p 0,9, lote 1 / 64 | 0,054 / 0,065 | 0,42 / 0,58 | 0,33 / 0,47 | 0,33 / 57,9 | **7,8 / 8,9** |
  | S6 entrenar 768 fusiones | 146,5 | — | — | HF 1 036 | **7,1** (frente a HF) |
  | S7 16 clientes, prompt 64, 64 tokens (tokens/s) | 10 140 | 2 716 | — | 781 | **3,7** |

  *Perfilado:* suma de los kernels con nsys frente al bench: entrenado prefill 92 %, decode 85 %; 154 M prefill 92 %, decode 88 %. Servidor (1 petición / lote de 16): kernels 62 / 72 %, copias 11 / 6 %, GPU sin trabajo 28 / 22 % del tiempo.
- **Conclusión:**
  - **La lineal gana en GPU desde 1 fila, aun con copias** (predicción cumplida): leer 12–16 MB de pesos cuesta ~1,3–1,6 ms en la CPU y ~0,06 ms en la GPU; las activaciones que se copian son pocos KB. LayerNorm cruza con copias en 64 filas y la convolución en 16 (predicción: 64–256). **GELU gana desde 1 fila**, contra lo previsto: `erf` cuesta ~10 ns por valor en la CPU y con 4 096 valores ya supera a las dos copias. La atención cruza en 16 filas (previsto 16–64).
  - **Umbral de los mosaicos:** previsto 32–64 filas, medido 32–48: se cambia a 32 (ADR-028). La otra predicción falló: el paso de 16 filas del 154 M no costó 1,5× el de 4 sino 4,6×. Desde 8 filas el warp ya no es plano (8 filas: 2,2× el tiempo de 4), porque cada warp hace un producto de 1 024–4 096 términos por fila y la reducción con shuffles pesa. Con el umbral nuevo, el lote de 16 usa el warp (0,34 ms frente a 0,77 en fc2); se mide en la corrida del notebook maestro.
  - **El prefill del 154 M con 2048 tokens tarda 1,94 s, 12× el de 512, y PyTorch 0,31 s.** La causa es la atención naive del prefill: 119 ms por capa con N = 2048, es decir el ~74 % del prefill, y 40× más lenta que `scaled_dot_product_attention` (S4). Cada bloque (consulta, cabeza) relee todas sus claves y valores; FlashAttention carga trozos de K y V en memoria compartida y los reutiliza entre muchas consultas. El prefill fusionado se recortó de la 4.3c; queda como limitación principal. La ventana de 128 la abarata 4,7× con N = 2048 (25 ms), menos que las ~8× de trabajo, porque el kernel naive lanza un bloque por consulta aunque vea solo 128 claves.
  - **Sin caché KV** el costo por token crece con el contexto: 448× con 2048 tokens en el 154 M (previsto ~100×; el prefill crece más que lineal por la atención). La caché KV del decode cuesta 3,06 → 4,33 ms de 1 a 2040 tokens (+41 %, la atención split-K).
  - **Ventana en el decode:** 1 % con 480 tokens en el 512 × 6 (previsto "poco"); la atención es una parte chica del paso.
  - **Encode en GPU: 11× más rápido que CPU-seq con el corpus entero** (65,6 frente a 720 ms), contra lo previsto ("sin ventaja clara"). El montículo de CPU-seq tarda más de lo estimado (~370 ns por byte: muchos candidatos obsoletos y accesos dispersos en memoria). La GPU aplica las 768 fusiones, pero cada una sobre una secuencia que se va acortando (de 1,95 M a ~0,63 M tokens) y en ~85 µs de media, casi todo latencia de lanzamiento y de la lectura de la longitud. Cruza entre 16 y 128 KB. CPU-mt: 1,5× con 2 hilos de un mismo núcleo. **Entrenar:** GPU 40× CPU-seq (previsto 30–40×) y 7× Hugging Face; CPU-mt no gana entrenando (un solo núcleo físico).
  - **Marcador:** ganamos S1 (6–13×, previsto 2–4×), S2 (1,4–2,3×), S5 (8–9×), S6 y S7 (3,7×); PyTorch gana S3 (0,16–0,39×) y S4 (0,03–0,3×). Patrón: con poco trabajo por kernel, PyTorch paga su despacho desde Python (~5 ms por token en S1, frente a 0,5 ms nuestros); con mucho trabajo, manda la atención de FlashAttention y las GEMM de cuBLAS. `torch.compile` reduce el despacho (S1: 5,3 → 2,3–2,9 ms) pero no lo elimina.
  - **P-013 cerrado:** con 0,5 s de calentamiento, los kernels suman 85–92 % del bench en todas las fases.
  - **Servidor:** la GPU pasa el 22–28 % del tiempo sin trabajo (previsto 40–60 %), esperando al host entre pasos.
  - **Una anomalía de medición:** el primer caso de cada proceso de `bench_server` salió lento (lote 1: 0,754 ms por paso, frente a 0,508 con lote 4 en el mismo proceso y 0,474 en EXP-022; S1 con contexto 32: 0,825 frente a 0,504 con 256). Es la subida del reloj de P-013: 2 corridas de calentamiento de 16 pasos son ~15 ms. `bench_server` ahora calienta al menos 0,5 s; S1 se vuelve a medir en el notebook maestro. Otra: la atención con ventana y 2048 filas dio 25 ms solo el kernel y 17,8 con copias; una medición con copias no puede ser más rápida, así que alguno de los dos números tiene ruido (a revisar en la corrida maestra).
- **Qué probar después:** prefill de la atención con mosaicos de K y V en memoria compartida (FlashAttention) para S3/S4; prefill en lote en el servidor (EXP-022); split-K en la lineal con pocas filas; repetir S1 y el lote 1 con el calentamiento nuevo.

## EXP-024: Notebook maestro: todas las pruebas y todas las mediciones del informe
- **Fecha · subetapa · máquina:** 16 dic 2026 · 8.2 · Colab: Tesla T4 (driver 580.82.07, CUDA 13.0, reloj máx. 1590 MHz), Intel Xeon @ 2,00 GHz con 2 vCPU (1 núcleo físico), PyTorch 2.14.1+cu130. Notebook `master`, resultados y `resumen.txt` en `MyDrive/tinyllm/results/raw/20261216-234447/bench/`.
- **Pregunta y lo que esperaba:** reproducir el informe entero desde un solo notebook (clonar, compilar, `run_all_tests.sh`, corrección y mediciones) y cerrar lo pendiente de EXP-023. Predicciones: el cruce de los mosaicos en 24–48 filas para d = 1024; con 0,5 s de calentamiento, S1 y el lote 1 bajan hasta un 10 %; el resto, los números de EXP-023 con ±10 %.
- **Qué cambié:** nada del motor. El notebook dibuja además la línea de tiempo de nsys del servidor (`nsys_lote16.png`) a partir de las trazas.
- **Cómo lo medí:** igual que EXP-023 (mediana de 10 tras calentamiento; eventos CUDA en GPU, `steady_clock` en CPU), todo en la misma sesión. Corrección: 10/10 contra PyTorch, peor error 7,6e-6, mismos 50 tokens greedy; todas las pruebas de los builds CPU y CUDA en verde.
- **Resultado:**

  | Medición | EXP-023 | EXP-024 |
  | --- | --- | --- |
  | S1 decode del entrenado, contexto 32 / 256 (ms) | 0,825 / 0,504 | 0,527 / 0,540 |
  | S1, Torch-GPU / nuestro | 6,4 / 13,2 | 9,1 / 8,9 |
  | S2 lote 1 / 16 (ms) | 4,20 / 33,9 | 4,16 / 28,4 |
  | S3 prefill 154 M, 512 / 2048 (ms) | 162 / 1938 | 154 / 1805 |
  | S4 atención causal / ventana 128, N = 2048 (ms) | 119 / 25,1 | 111 / 16,5 |
  | S5 top-p, Torch / nuestro, lote 1 / 64 | 7,8 / 8,9 | 6,9 / 6,0 |
  | S6 entrenar 768 fusiones (ms) y frente a HF | 146,5 · 7,1× | 146,2 · 9,9× |
  | S7 16 clientes (tokens/s) y frente a Torch | 10 140 · 3,7× | 10 410 · 4,4× |
  | Servidor, lote 1 / 64 (tokens/s) | 2110 / 31 480 | 2130 / 31 490 |
  | Cruce de los mosaicos, d = 1024 (filas) | 32–48 | 32–48 |
  | nsys: kernels / bench | 85–92 % | 86–97 % |
  | Servidor: GPU sin trabajo, 1 petición / lote 16 | 28 / 22 % | 41 / 26 % |

- **Conclusión:**
  - **El umbral de 32 filas se confirma** (predicción cumplida): en qkv d1024 los mosaicos ganan desde 32 filas, en fc2 y o d1024 desde 48.
  - **Hallazgo: el umbral de 128 filas (W cabe en la mitad de la L2) es alto para d = 256.** Desde que los warps de una misma salida van juntos (EXP-022), el warp también crece con las filas: qkv y fc1 de d = 256 cruzan en 32–48 filas, y con 96 filas el warp es 2,3–3× más lento que los mosaicos. Solo fc2 d256 cruza tarde, en 192: con solo 256 salidas, los mosaicos de 64 × 64 lanzan pocos bloques (4 para 40 SM con 64 filas). Afecta al prefill del modelo entrenado con 48–127 tokens; con 256 ya usa mosaicos.
  - **El caso lento de S1 era un artefacto** (la predicción falló por quedarse corta): con el calentamiento de 0,5 s, el contexto 32 bajó un 36 % y ahora cuesta lo mismo que el de 256, como corresponde a un decode con caché cuyo costo casi no depende del contexto.
  - **El reparto del marcador no cambia:** ganamos S1, S2, S5, S6 y S7; PyTorch gana S3 y S4 por la atención naive del prefill (74 % del prefill de 2048 tokens).
  - **La anomalía de las copias no desapareció:** con ventana y N = 2048 ya es coherente (16,5 solo el kernel, 17,2 con copias), pero la atención con N = 512 y 1024 volvió a medir menos con copias que sin ellas (7,9 frente a 13,0 ms con N = 512). La explicación más probable es la frecuencia de la T4, que cambia según la temperatura y su límite de 70 W; la sesión no registró el reloj de cada medición. Se reporta como limitación y las diferencias menores al ~10 % se tratan como empates.
  - **Servidor con una petición:** la GPU pasa más tiempo sin trabajo (41 %) que en EXP-023 (28 %): con una sola petición, el host (muestreo, bajar el token, lanzar los kernels) es lo que marca el ritmo.
- **Qué probar después:** bajar el umbral de W pequeña de 128 a ~48 filas, salvo cuando los mosaicos lanzan pocos bloques (fc2 d256); registrar el reloj de la GPU junto a cada medición (`nvidia-smi --query-gpu=clocks.sm`) para separar el ruido del reloj de las diferencias reales; prefill de la atención con mosaicos (FlashAttention).