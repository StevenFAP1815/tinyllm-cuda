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
