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
- **Fecha · subetapa · máquina:** 13 dic 2026 · 0.4 · Colab, Tesla T4 *(pendiente de correr)*
- **Pregunta y lo que esperaba:** ¿cuánto ancho de banda real hay en memoria de la GPU, en PCIe y en memoria de la CPU?
  Se espera ~250–300 GB/s en la T4 (80–90 % de los 320 GB/s teóricos), ~12 GB/s en PCIe con memoria fijada
  (menos con paginable) y unos pocos GB/s a decenas de GB/s en la CPU de 2 núcleos.
- **Qué cambié:** tamaño de la transferencia de 4 KiB a 256 MiB (×4) y tipo de memoria (paginable o fijada).
- **Cómo lo medí:** `bench_memory`, 3 de calentamiento + 10 corridas, mediana; eventos CUDA en GPU y `steady_clock` en CPU. Notebook `00_setup_colab.ipynb`, sección 7.
- **Resultado:** *(pendiente)*
- **Conclusión:** *(pendiente)*. Estos valores son los techos de memoria del roofline de la etapa 7.
