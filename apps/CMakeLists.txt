# Ejecutables: tinyllm_info verifica el entorno (CPU y GPU).
add_executable(tinyllm_info tinyllm_info.cpp)
target_link_libraries(tinyllm_info PRIVATE tinyllm_common)
tinyllm_configure_target(tinyllm_info)

# Entrenamiento del BPE secuencial en CPU con informe de fusiones (subetapa 1.2).
add_executable(tinyllm_bpe_train tinyllm_bpe_train.cpp)
target_link_libraries(tinyllm_bpe_train PRIVATE tinyllm_tokenizer)
tinyllm_configure_target(tinyllm_bpe_train)
