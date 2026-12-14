# tinyllm_engine: motor de inferencia. Pesos (3.1); operaciones, prefill/decode y caché KV en CPU
# (3.2-3.5) y la versión en GPU (etapa 4) se agregan aquí.
add_library(tinyllm_engine STATIC
  weights.cpp
  ops_cpu.cpp
  engine_cpu.cpp)
target_include_directories(tinyllm_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(tinyllm_engine PUBLIC tinyllm_common)
tinyllm_configure_target(tinyllm_engine)
