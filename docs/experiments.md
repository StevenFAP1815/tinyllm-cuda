# Registro de experimentos

Cada experimento del proyecto, incluidos los que fallaron o no cambiaron nada (sección 6.4 del brief),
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
