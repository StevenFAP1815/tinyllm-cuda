# tinyllm_engine: motor de inferencia. Pesos (3.1); operaciones, prefill/decode y caché KV en CPU
# (3.2-3.5); operaciones en GPU (4.1) y el forward en GPU (4.2) se agregan aquí.
add_library(tinyllm_engine STATIC
  weights.cpp
  ops_cpu.cpp
  engine_cpu.cpp)
# Operaciones (4.1) y motor (4.2) en GPU: con nvcc corren en la GPU; sin nvcc, emulados con cuda_compat.h.
tinyllm_target_cuda_sources(tinyllm_engine ops_gpu.cu engine_gpu.cu)
target_include_directories(tinyllm_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
# PUBLIC: ops_gpu.h incluye cuda_compat.h, así que quien la use necesita sus rutas.
target_link_libraries(tinyllm_engine PUBLIC tinyllm_common tinyllm_cuda_compat)
tinyllm_configure_target(tinyllm_engine)
