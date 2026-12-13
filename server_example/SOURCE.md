# Origen de `server_example/`

Servidor de ejemplo en C++17, copiado **sin modificar** de los materiales de referencia del
proyecto. Usa un modelo de juguete de caracteres en CPU y muestra la organización del servidor:
cola de peticiones con mutex y variable de condición, un único hilo planificador con batching
continuo, `std::future` por petición, métricas atómicas y un hilo que las imprime.

Es la base del servidor de la etapa 6, donde `CharModel::prefill` y `CharModel::decodeStep` se
reemplazan por llamadas al motor.

```bash
c++ -std=c++17 -O2 -pthread tiny_server.cpp -o tiny_server && ./tiny_server
c++ -std=c++17 -O1 -g -fsanitize=thread -pthread tiny_server.cpp -o tiny_server_tsan && ./tiny_server_tsan
```

## Reglas

- El archivo no se edita; el servidor propio vive en `src/server/` (etapa 6).
- `.gitattributes` lo guarda byte a byte. Comprobación: `cd server_example && sha256sum -c SHA256SUMS`.

Detalle de la decisión en [ADR-001](../docs/design-decisions.md#adr-001-materiales-de-referencia-provistos-y-su-integración).
