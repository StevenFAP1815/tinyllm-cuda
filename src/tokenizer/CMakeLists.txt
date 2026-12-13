# tinyllm_tokenizer: BPE a nivel de bytes. Entrenamiento secuencial en CPU (1.2), codificar,
# decodificar y serializar (1.3); CPU-mt (1.4) y GPU (1.5) se agregan aquí.
add_library(tinyllm_tokenizer STATIC
  bpe_trainer.cpp
  bpe_trainer_mt.cpp
  tokenizer.cpp)
target_include_directories(tinyllm_tokenizer PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(tinyllm_tokenizer PUBLIC tinyllm_common)
tinyllm_configure_target(tinyllm_tokenizer)
