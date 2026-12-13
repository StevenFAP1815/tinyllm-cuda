# Origen de `external/course/ec2/common/`

`cuda_compat.h`: cabecera de emulación de CUDA en CPU, copiada **sin modificar** de los materiales
de referencia del proyecto (ruta original `ec2/common/cuda_compat.h`). Con `nvcc` incluye el
runtime de CUDA; sin `nvcc` ejecuta los kernels con un hilo de sistema por hilo CUDA, de modo que
el código CUDA compila y se prueba sin GPU.

Su integración con el código CUDA del proyecto se hace en la subetapa 2.1b.

## Reglas

- El archivo no se edita; lo que el proyecto agregue encima vive en
  `include/tinyllm/common/cuda_compat.h`.
- Conserva sus finales de línea originales (CRLF). `.gitattributes` lo guarda byte a byte.
  Comprobación: `cd external/course/ec2/common && sha256sum -c SHA256SUMS`.

Detalle de la decisión en [ADR-001](../../../../docs/design-decisions.md#adr-001-materiales-de-referencia-provistos-y-su-integración).
