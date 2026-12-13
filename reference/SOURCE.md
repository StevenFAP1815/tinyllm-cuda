# Origen de `reference/`

Código de referencia en PyTorch del modelo TinyLLM, copiado **sin modificar** de los materiales
de referencia del proyecto. `model.py` es la especificación del forward que reproducen los motores
en C++ y CUDA; los demás scripts entrenan el modelo, exportan sus pesos y miden PyTorch.

| Archivo | Uso en el proyecto | Subetapa |
| --- | --- | --- |
| `model.py` | especificación del modelo, `prefill` y `decode_step` con caché KV, formato de `weights.bin` | 2.2 en adelante |
| `train.py` | entrenamiento en la T4 a partir de los ids del tokenizer propio | 2.2 |
| `export.py` | `weights.bin`, `model.pt` y `reference.json` (logits y 50 tokens greedy) | 2.3 |
| `bench_torch.py` | tiempos de PyTorch para los escenarios S1 a S7 | 7 |
| `README.md` | instrucciones de uso de los scripts | — |

## Reglas

- Los archivos de esta carpeta no se editan. Lo propio (notebooks, pruebas, adaptaciones) vive
  fuera de ella; las rutas se pasan por argumentos (`--data`, `--out`, `--ckpt`).
- `.gitattributes` los guarda byte a byte. Para comprobar que siguen idénticos al original:

  ```bash
  cd reference && sha256sum -c SHA256SUMS
  ```

Detalle de la decisión en [ADR-001](../docs/design-decisions.md#adr-001-materiales-de-referencia-provistos-y-su-integración).
