# Bitácora de problemas

Cada problema encontrado, cómo se diagnosticó y cómo se resolvió.
Las entradas van en orden cronológico; un problema sin resolver también se registra, con lo que se probó.

**Plantilla**

```
## P-NNN: título corto
- Fecha · subetapa:
- Síntoma: qué se observó.
- Diagnóstico: cómo se acotó (pruebas, prints, sanitizers, nsys, caso más pequeño).
- Causa:
- Solución:
- Verificación: cómo se comprobó que quedó resuelto.
- Aprendizaje:
```

---

## P-001: GoogleTest no se descargaba como .tar.gz
- **Fecha · subetapa:** 13 dic 2026 · 0.1
- **Síntoma:** `cmake` fallaba al configurar: `FetchContent` recibía HTTP 403 al bajar `googletest/archive/refs/tags/v1.15.2.tar.gz`.
- **Diagnóstico:** el log de configuración mostraba el 403 en la descarga; el mismo repositorio por `git` sí era accesible.
- **Causa:** el proxy del entorno de desarrollo rechazaba la URL del archivo comprimido.
- **Solución:** `FetchContent` con `GIT_REPOSITORY` y `GIT_TAG v1.15.2` ([ADR-004](design-decisions.md#adr-004-googletest-descargado-por-git-con-versión-fijada)).
- **Verificación:** configuración limpia y 4/4 pruebas pasando.
- **Aprendizaje:** fijar la versión por etiqueta mantiene la reproducibilidad aunque cambie el método de descarga.

## P-002: carrera de datos en `atomicAdd(float)` emulado
- **Fecha · subetapa:** 13 dic 2026 · 0.5
- **Síntoma:** las pruebas pasaban, pero ThreadSanitizer reportó una *data race* en `atomic_cas_loop_add<float>` durante `AtomicHistogram`.
- **Diagnóstico:** el reporte señalaba una lectura simple contra una escritura atómica sobre la misma dirección.
- **Causa:** el bucle CAS leía el valor inicial con `*address`, una lectura no atómica.
- **Solución:** leer con `__atomic_load` antes del bucle.
- **Verificación:** 3 corridas de la prueba bajo TSan sin advertencias.
- **Aprendizaje:** que una prueba pase no prueba que no haya carreras; TSan se corre sobre todo código concurrente.

## P-003: pruebas CUDA fallaban con nvcc en una máquina sin GPU
- **Fecha · subetapa:** 13 dic 2026 · 0.5
- **Síntoma:** con `USE_CUDA=ON` y sin GPU, 10 pruebas abortaban con "CUDA driver version is insufficient for CUDA runtime version".
- **Diagnóstico:** el error salía de la primera llamada a `cudaMalloc`; el entorno no tiene driver ni GPU.
- **Causa:** las pruebas asumían que siempre hay una GPU cuando el código se compila con nvcc.
- **Solución:** `cuda_compat::device_available()` y `GTEST_SKIP()` en las pruebas que ejecutan kernels.
- **Verificación:** el build CUDA sin GPU termina con las pruebas de kernels marcadas como omitidas.
- **Aprendizaje:** separar "compila con nvcc" de "corre en GPU" permite comprobar lo primero en cualquier máquina.

## P-004: `float4` no existía en la emulación
- **Fecha · subetapa:** 13 dic 2026 · 0.3
- **Síntoma:** `bench_memory_gpu.cu` no compilaba en modo CPU: "'float4' does not name a type".
- **Causa:** `cuda_compat.h` no definía los tipos vectoriales de CUDA.
- **Solución:** `float2`, `float4`, `int2`, `int4` con la misma alineación que en CUDA (8 y 16 bytes).
- **Verificación:** compila en ambos modos; 50/50 pruebas.
- **Aprendizaje:** la alineación importa: con `alignas(16)` la copia `float4` emulada se comporta como un acceso de 16 bytes.

## P-005: código de error distinto en la T4 para un bloque de 2048 hilos
- **Fecha · subetapa:** 13 dic 2026 · 0.4 (primera corrida en Colab)
- **Síntoma:** en la T4, `CudaCompat.InvalidLaunchConfigurationIsReported` falló: `cudaGetLastError()` devolvió 1 (`cudaErrorInvalidValue`) y la prueba esperaba 9 (`cudaErrorInvalidConfiguration`). Las otras 49 pruebas pasaron en CPU y en GPU.
- **Diagnóstico:** el mismo archivo pasaba emulado; la diferencia estaba en el código que devuelve el runtime real, no en el kernel.
- **Causa:** la emulación y la prueba asumían el código de error de la documentación antigua; el runtime de CUDA 12 en la T4 informa un bloque de más de 1024 hilos como valor inválido.
- **Solución:** la emulación devuelve `cudaErrorInvalidValue` en ese caso, y la prueba exige que el lanzamiento se rechace y que el código coincida con el observado en la T4.
- **Verificación:** 50/50 en CPU y 50/50 en la T4 (sesión `20261213-031859`).
- **Aprendizaje:** la emulación se calibra contra el hardware real, no contra suposiciones; por eso cada archivo de pruebas corre en los dos modos.

## P-006: el chequeo del índice detectó una región de 0 caracteres
- **Fecha · subetapa:** 13 dic 2026 · 1.2 (primera corrida de `02_bpe_cpu.ipynb`)
- **Síntoma:** "Región del índice: 0 caracteres" y, por eso, 0 tokens sospechosos: el chequeo no medía nada.
- **Diagnóstico:** se buscaba la segunda aparición exacta del primer título (`Capítulo primero. Que trata de…`) como párrafo completo; esa segunda aparición no existe tal cual en el cuerpo.
- **Causa:** el chequeo suponía que el título del índice y el encabezado del cuerpo son el mismo párrafo, y no se verificó con el texto real (solo con un corpus sintético que sí cumplía esa suposición).
- **Solución:** la región preliminar se define como todo lo anterior al primer párrafo de más de 400 caracteres, y el notebook imprime su inicio, su final y cuántos títulos contiene para comprobarla a ojo.
- **Verificación:** con el corpus sintético detecta el índice y marca los títulos memorizados; con el corpus real encuentra 143 párrafos que van de la portada a la «Tasa», con el último título del índice justo antes. Además se vio por qué falló la primera versión: los títulos del índice no llevan la palabra «Capítulo».
- **Aprendizaje:** un chequeo que devuelve "0 problemas" tiene que mostrar también qué miró; si no, un fallo silencioso parece un éxito.

## P-007: *false sharing* en las listas de celdas tocadas del BPE multihilo
- **Fecha · subetapa:** 13 dic 2026 · 1.4
- **Síntoma:** CPU-mt casi no aceleraba: con 2 y 4 hilos el entrenamiento tardaba lo mismo que CPU-seq (0,93× a 1,08×), aunque un conteo aleatorio de prueba escalaba 3,4× con 4 hilos en la misma máquina.
- **Diagnóstico:** se cronometró cada fase. El conteo, que es la fase paralela más grande, casi no bajaba con más hilos.
- **Causa:** cada hilo hacía `push_back` en `touched[k]`. Los objetos `std::vector` de ese arreglo están contiguos, así que sus punteros de tamaño comparten una línea de caché de 64 bytes, y cada `push_back` de un hilo invalidaba la línea en los demás núcleos.
- **Solución:** cada hilo saca su vector con `std::move`, lo llena como variable local y lo devuelve al final del tramo.
- **Verificación:** el conteo con 4 hilos bajó de 1 428 a ~820 ms en total; el entrenamiento completo pasó de ~1,0× a ~1,5× con 4 hilos. Las 18 pruebas siguen pasando, también con TSan.
- **Aprendizaje:** el *false sharing* no aparece en las pruebas ni en TSan (no es una carrera); solo se ve midiendo cada fase por separado.

## P-008: `04_bpe_cpu_mt` terminaba con código 2 sin mostrar el motivo
- **Fecha · subetapa:** 13 dic 2026 · 1.4 (primera corrida en Colab)
- **Síntoma:** `CalledProcessError: ... returned non-zero exit status 2` en la celda de medición, sin ningún mensaje del programa.
- **Diagnóstico:** el código 2 es el de `usage()` en `tinyllm_bpe_train`. Con el binario de `main` se reproduce: `error: opción desconocida: --threads`.
- **Causa:** el notebook clonó `BRANCH = "main"`, que todavía no tiene la 1.4; y `subprocess.run(..., capture_output=True, check=True)` se tragaba el stderr con el mensaje.
- **Solución:** el notebook muestra stderr y stdout cuando el programa falla y sugiere revisar `BRANCH`; el comentario de `BRANCH` indica la rama del PR.
- **Verificación:** con el binario de `main` el error ahora dice "opción desconocida: --threads"; con la rama de la 1.4 la celda corre.
- **Aprendizaje:** al capturar la salida de un programa, mostrar siempre su stderr cuando falla; un código de salida solo no dice nada.

## P-009: compilar en la laptop (Windows, MSYS2 GCC 16) rompe dos cabeceras
- **Fecha · subetapa:** 13 dic 2026 · 1.5 (primera compilación en la laptop)
- **Síntoma:** dos errores distintos. (1) En `bpe_trainer_gpu.cu` emulado: `'noinline' was not declared in this scope`, señalando `cuda_compat.h:61`. (2) En `bench_memory.cpp` y `test_tensor`: `'aligned_alloc' is not a member of 'std'` en `tensor.h`.
- **Diagnóstico:** ninguno aparece en Colab (GCC 11, Linux). (1) depende del orden de los `#include`: con `cuda_compat.h` primero falla, con las cabeceras estándar primero compila. (2) pasa con cualquier orden.
- **Causa:** (1) en modo emulado `cuda_compat.h` define la macro `__noinline__`, y la biblioteca estándar de GCC reciente usa `__attribute__((__noinline__))` en sus cabeceras: la macro la reescribe. (2) la biblioteca de C de Windows no implementa `aligned_alloc` (usa `_aligned_malloc`).
- **Solución:** (1) primero, en `bpe_trainer_gpu.cu`, `cuda_compat.h` se incluyó después de las cabeceras estándar. Resuelto de raíz en la 2.1b: la cabecera provista no define `__noinline__` y la capa propia tampoco (ADR-019); `bpe_trainer_gpu.cu` compila con `cuda_compat.h` en cualquier posición. (2) Resuelto en la 3.1, cuando el motor necesitó `Tensor` en la laptop: `AlignedAllocator` usa `::operator new(bytes, std::align_val_t{64})`, la reserva alineada estándar de C++17, que funciona en Linux y en Windows sin `#ifdef`. Desde entonces compila todo el proyecto en la laptop y pasan las 93 pruebas (salvo un problema aparte de Windows, P-010).
- **Verificación:** `tinyllm_tokenizer`, `tinyllm_bpe_train` y `test_bpe_trainer` compilan sin advertencias en la laptop y sus 24 pruebas pasan (las de GPU, emuladas).
- **Aprendizaje:** una cabecera que define macros con nombres reservados (`__algo__`) puede chocar con la biblioteca estándar de otra versión del compilador. Compilar en una segunda plataforma saca a la luz supuestos que una sola máquina oculta.

## P-010: una prueba del harness falla solo en Windows al borrar su carpeta temporal
- **Fecha · subetapa:** 13 dic 2026 · 3.1 (primera compilación completa en la laptop)
- **Síntoma:** `Results.CsvWriterCreatesDirectoriesAndRows` lanza `filesystem error: cannot remove all: El proceso no tiene acceso al archivo porque está siendo utilizado por otro proceso`, señalando el CSV que la prueba acaba de leer.
- **Diagnóstico:** la prueba pasa en Colab. Es la primera vez que se compila en la laptop: antes `tensor.h` lo impedía (P-009).
- **Causa:** la prueba llama a `std::filesystem::remove_all` con el `std::ifstream` del CSV todavía abierto. Linux permite borrar un archivo abierto (se borra la entrada del directorio y los datos viven hasta el último `close`); Windows lo impide.
- **Solución:** cerrar el `ifstream` antes de borrar la carpeta.
- **Verificación:** la prueba pasa tres veces seguidas en la laptop, y la suite completa (93 pruebas) también.
- **Aprendizaje:** un recurso abierto es estado compartido con el sistema operativo; cerrarlo antes de borrar lo que usa hace que el código no dependa de la semántica de una plataforma.

## P-011: ThreadSanitizer no compila las pruebas en Colab
- **Fecha · subetapa:** 14 dic 2026 · 3.5 (notebook 08, sección 3)
- **Síntoma:** `cmake --build build-tsan --target test_ops test_engine` falla en Colab. La celda mostraba solo el final del log (el progreso de la compilación), sin el mensaje de error.
- **Diagnóstico:** el mismo código, compilado y ejecutado con ThreadSanitizer en Ubuntu sobre WSL (GCC 15), compila y pasa con 0 avisos: el fallo es del entorno, no del motor. Colab usa GCC 11, cuyo ThreadSanitizer aborta al arrancar ("unexpected memory mapping") con la aleatorización de direcciones (ASLR) de los kernels recientes. Además, `gtest_discover_tests` ejecuta cada binario de prueba al compilarlo para listar sus pruebas, así que ese aborto aparece como un error de compilación.
- **Causa:** el runtime de ThreadSanitizer de GCC 11 reserva regiones fijas de memoria sombra que chocan con la aleatorización amplia de los kernels nuevos; el descubrimiento de pruebas en tiempo de compilación lo dispara durante el build.
- **Solución:** en la celda, `-DCMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE=PRE_TEST` (las pruebas se listan al ejecutarlas) y las pruebas corren con `setarch x86_64 -R` (sin aleatorización, solo para ese proceso). También `-j 2` en lugar de `-j` sin límite y, si falla, la celda muestra las líneas con `error`, `FATAL`, `ThreadSanitizer` o `Killed` en lugar del final del log.
- **Verificación:** en Colab, las pruebas multihilo de `test_ops` y `test_engine` compilan con ThreadSanitizer y pasan con 0 avisos; los mismos comandos funcionan en WSL.
- **Aprendizaje:** una celda que muestra el final de un log puede esconder el error; mostrar las líneas relevantes ahorra una vuelta. Reproducir en otra máquina con otro compilador separa los problemas del código de los del entorno.
- **Actualización (16 dic, etapa 6, notebook 11):** Colab pasó a Ubuntu 24.04 con GCC 13 y `vm.mmap_rnd_bits = 31`. `setarch -R` ahora falla ("failed to set personality: Operation not permitted") y `vm.mmap_rnd_bits` es de solo lectura, así que ninguno de los dos desactiva la aleatorización. El aborto ("unexpected memory mapping 0x5c5a…") ocurre solo cuando el programa queda cargado fuera del rango que espera el ThreadSanitizer, y la dirección cambia en cada ejecución: la celda reintenta el arranque (hasta 40 veces) si el mensaje es exactamente ese, e informa cuántos arranques se abortaron. Una vez que arranca, el análisis es completo. Verificación: `test_server` × 100 arrancó al primer intento, 0 avisos, 100 de 100.

## P-012: `ctest -j` hace fallar las pruebas del cargador de pesos
- **Fecha · subetapa:** 14 dic 2026 · 4.1
- **Síntoma:** con `ctest -j4`, `Weights.RejectsTruncatedFile` falla; sola, o con la suite en serie, pasa (170 de 170).
- **Diagnóstico:** solo falla en paralelo y no siempre la misma prueba: apunta a un recurso compartido entre procesos. Todas las pruebas del fixture `Weights` usaban la misma carpeta, `<temp>/tinyllm_test_weights/weights.bin`.
- **Causa:** CTest corre cada prueba de GoogleTest en su propio proceso; con `-j`, varias a la vez. Una prueba escribía `weights.bin` mientras otra lo sobrescribía, o su `TearDown` borraba la carpeta entera (`remove_all`) a mitad de la lectura de otra.
- **Solución:** una carpeta por prueba, con el nombre de la suite y de la prueba (`current_test_info()`).
- **Verificación:** la suite completa con `ctest -j8` pasa 3 veces seguidas (170 de 170).
- **Aprendizaje:** las pruebas que tocan el sistema de archivos comparten estado aunque el código no lo parezca; cada una necesita su propio espacio. Correr la suite en paralelo de vez en cuando destapa esos acoplamientos (y además tarda menos).

## P-013: la suma de los tiempos por kernel de ncu supera el tiempo del bench
- **Fecha · subetapa:** 14 dic 2026 · 4.3a (abierto; sigue en la 4.3b y la 4.4; verificación final en la 7.3)
- **Síntoma:** en el notebook 09 (sección 6.2), la suma de las duraciones de los kernels de un paso de decode del modelo entrenado con kernels optimizados es ~1,2 ms, y el bench mide 0,68 ms para el paso entero, kernels y copias incluidos. Una parte no puede durar más que el todo. La comprobación automática del notebook (la suma de cada fase frente al bench) da del 100 % al 242 % según la fase.
- **Primera hipótesis, refutada: la caché.** Por defecto ncu vacía las cachés antes de medir cada kernel (`--cache-control all`), y en el motor cada kernel lee lo que el anterior dejó en L2. En la 4.3b se repitió con `--cache-control none` y no cambió nada de forma consistente:

  | Fase (naive / optimizado) | Caché vaciada (4.3a) | `--cache-control none` (4.3b) |
  | --- | --- | --- |
  | `trained`, prefill | 129 % / 137 % | 100 % / 172 % |
  | `trained`, decode | 242 % / 182 % | 241 % / 175 % |
  | 154 M, prefill | 112 % / 102 % | 152 % / 144 % |
  | 154 M, decode | 232 % / 118 % | 232 % / 128 % |

- **Segunda hipótesis, casi confirmada: el reloj de la GPU.** Con `--clock-control none` ncu deja que la T4 regule su frecuencia, y entre kernel y kernel se detiene a leer contadores: la GPU baja el reloj en esa pausa y el siguiente kernel arranca más lento. En el bench los kernels van seguidos y el reloj se mantiene alto. Encaja con dos cosas medidas: el exceso es mayor en las fases de muchos kernels cortos (el decode) y la misma fase varía entre corridas (el prefill naive del entrenado, 129 % y luego 100 %). El notebook 09 mide ahora el reloj de cada kernel (`gpc__cycles_elapsed.avg.per_second`). Resultado (sello `20261215-011203`): el reloj mediano bajo ncu es de ~800 MHz en el decode (mínimo 610) y de 924–1080 MHz en los prefill del entrenado, contra los 1590 MHz de la T4. Si se escala cada suma de kernels a 1590 MHz (tiempo × reloj medido / 1590):

  | Fase (naive / optimizado) | Suma bruta / bench | Escalada a 1590 MHz |
  | --- | --- | --- |
  | `trained`, prefill | 145 % / 167 % | 98 % / 97 % |
  | `trained`, decode | 191 % / 155 % | 96 % / 78 % |
  | 154 M, prefill | 121 % / 147 % | **119 %** / 86 % |
  | 154 M, decode | 183 % / 118 % | 93 % / 60 % |

  7 de 8 fases quedan por debajo del 100 %. La que no, el prefill naive del 154 M, corre a 1557 MHz de mediana: sus kernels son largos y mantienen el reloj alto, pero están limitados por la memoria, que tiene su propio reloj y no se midió. Escalar por el reloj de los SM también exagera la corrección en los kernels que esperan memoria (el 60 % del decode del 154 M, donde la lineal lee W a ~240 GB/s).
- **Solución (4.4):** los tiempos por kernel no se toman de ncu, que se detiene entre kernels, sino de una línea de tiempo de nsys, que no se detiene; ncu queda para los contadores de un kernel aislado. Se verifica en la 4.4 con la misma comprobación (la suma de kernels por debajo del bench). Mientras tanto, de la sección 6.2 valen las proporciones entre kernels de una misma corrida, y los tiempos del informe salen del bench (ADR-027).
- **Tercera medición, con nsys (4.4, EXP-020):** nsys registra los kernels sin detenerse entre ellos, así que la hipótesis de las pausas no aplica. Aun así:

  | Fase | Región perfilada | naive | optimizado |
  | --- | --- | --- | --- |
  | `trained`, prefill de 256 | 44 ms / 4 ms | 100 % | **206 %** |
  | `trained`, decode (32 pasos) | 84 ms / 14 ms | 102 % | **154 %** |
  | `trained`, decode tras 224 | 91 ms / 14 ms | 97 % | **165 %** |
  | 154 M, prefill de 64 | 338 ms / 17 ms | 106 % | **161 %** |
  | 154 M, decode (8 pasos) | 141 ms / 26 ms | 98 % | 105 % |
  | 154 M, decode tras 1900 | 211 ms / 34 ms | 96 % | 86 % |

  El exceso no depende de la versión de los kernels sino de **cuánto dura la región perfilada**: las de menos de 20 ms dan 154–206 %, las de 26–34 ms, 86–105 %, y las de más de 80 ms, ~100 %. El modo `--profile` hacía **una sola** corrida de calentamiento antes de la perfilada; con 4 ms de calentamiento la T4 todavía no subió el reloj (el bench, en cambio, calienta 3 corridas y mide 10). Es la misma causa que la segunda hipótesis, sin ncu de por medio: el reloj bajo.
- **Solución (4.4):** el modo `--profile` calienta repitiendo la fase durante al menos 0,5 s antes de perfilar. Se verifica en la 7.3, al repetir la sección 7 del notebook 09 (la comprobación debe quedar por debajo del 100 % en todas las fases). Hasta entonces, de nsys valen las proporciones entre kernels de una misma corrida; los tiempos absolutos del informe salen del bench (ADR-027).- **Aprendizaje:** una hipótesis que explica un síntoma no está confirmada hasta que un cambio que la ataca hace desaparecer el síntoma. Aquí el cambio (no vaciar la caché) no lo hizo, y la comprobación automática que se agregó por este mismo problema fue la que lo mostró.

- **Cierre (16 dic, EXP-023):** con 0,5 s de calentamiento antes de la región perfilada, la suma de los kernels de nsys es el 85–92 % del bench en las cuatro fases (prefill y decode del entrenado y del 154 M): **resuelto**. El mismo efecto apareció en `bench_server`: el primer lote medido de cada proceso salía ~1,5× más lento (2 corridas de calentamiento son ~15 ms); ahora también calienta al menos 0,5 s.

## P-014: el cliente recibía su respuesta antes de que las métricas la contaran
- **Fecha · subetapa:** 16 dic 2026 · 6 (notebook 11, ThreadSanitizer)
- **Síntoma:** con ThreadSanitizer, `Server.AnswersEveryRequestExactlyOnce` falló en 1 de 20 repeticiones: tras recibir las 30 respuestas, `requests_done` valía 29 e `in_flight` 1. ThreadSanitizer no informó ninguna carrera (0 avisos) y el código de salida fue 1. En la laptop no apareció en 3000 repeticiones.
- **Diagnóstico:** las métricas son `std::atomic`, así que no hay carrera de datos. El fallo es de orden: al terminar una petición, el planificador cumplía la promesa (`set_value`, que despierta al cliente) y después actualizaba las métricas. En esa ventana, un cliente que ya tenía su respuesta podía leer métricas que todavía no la contaban. ThreadSanitizer hace todo más lento y agranda la ventana.
- **Causa:** el orden de dos operaciones correctas por separado. `set_value` publica para el cliente todo lo escrito antes de llamarlo (relación *happens-before* entre la promesa y `future.get()`), pero nada de lo escrito después.
- **Solución:** en los tres lugares donde se entrega una respuesta (petición terminada, petición inválida, error del motor), primero las métricas y después la promesa. Prueba nueva: `Server.MetricsCountAnAnswerBeforeTheClientGetsIt` (300 respuestas seguidas, las métricas deben contarlas al volver de `get()`); en la laptop no detecta el orden anterior (la ventana es demasiado corta), queda como protección bajo ThreadSanitizer.
- **Verificación:** `test_server` con ThreadSanitizer, 100 repeticiones en Colab: 100 de 100, 0 avisos.
- **Aprendizaje:** "sin carreras de datos" no es "sin errores de concurrencia": ThreadSanitizer detecta accesos sin sincronizar, no un orden equivocado entre operaciones sincronizadas. Una prueba que falla 1 de cada 20 veces es un error hasta que se demuestre lo contrario. Regla: todo lo que el receptor deba ver se escribe antes de entregarle el resultado.
