# Ejecutables: tinyllm_info verifica el entorno (CPU y GPU).
add_executable(tinyllm_info tinyllm_info.cpp)
target_link_libraries(tinyllm_info PRIVATE tinyllm_common)
tinyllm_configure_target(tinyllm_info)

# Entrenamiento del BPE secuencial en CPU con informe de fusiones (subetapa 1.2).
add_executable(tinyllm_bpe_train tinyllm_bpe_train.cpp)
target_link_libraries(tinyllm_bpe_train PRIVATE tinyllm_tokenizer)
tinyllm_configure_target(tinyllm_bpe_train)

# Codificación de un texto a ids (uint16) con un tokenizer guardado (subetapa 1.3).
add_executable(tinyllm_encode tinyllm_encode.cpp)
target_link_libraries(tinyllm_encode PRIVATE tinyllm_tokenizer)
tinyllm_configure_target(tinyllm_encode)

# Carga un weights.bin con el cargador del motor y lo describe por tensor (subetapa 3.1).
add_executable(tinyllm_weights tinyllm_weights.cpp)
target_link_libraries(tinyllm_weights PRIVATE tinyllm_engine)
tinyllm_configure_target(tinyllm_weights)

# Genera con el motor en CPU: validación contra PyTorch y demo (subetapa 3.4).
# .cu: con --device gpu muestrea con el kernel y usa DeviceBuffer (tipos de CUDA, ADR-019).
add_executable(tinyllm_generate)
tinyllm_target_cuda_sources(tinyllm_generate tinyllm_generate.cu)
target_link_libraries(tinyllm_generate PRIVATE tinyllm_engine tinyllm_tokenizer tinyllm_sampling)
tinyllm_configure_target(tinyllm_generate)

# Demo del servidor concurrente con batching continuo y métricas en vivo (etapa 6).
add_executable(tinyllm_server tinyllm_server.cpp)
target_link_libraries(tinyllm_server PRIVATE tinyllm_serving)
tinyllm_configure_target(tinyllm_server)
