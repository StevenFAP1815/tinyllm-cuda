# tinyllm_bench: harness común a todos los benchmarks (estadísticas, medición, CSV y entorno).
add_library(tinyllm_bench STATIC stats.cpp results.cpp)
target_link_libraries(tinyllm_bench PUBLIC tinyllm_common tinyllm_cuda_compat)
tinyllm_configure_target(tinyllm_bench)

# Benchmarks ejecutables.
add_executable(bench_memory bench_memory.cpp)
tinyllm_target_cuda_sources(bench_memory bench_memory_gpu.cu)
target_link_libraries(bench_memory PRIVATE tinyllm_bench)
tinyllm_configure_target(bench_memory)

# Motor en CPU: lineal (referencia, tiling, hilos) y prefill/decode de punta a punta (subetapa 3.5).
add_executable(bench_engine_cpu bench_engine_cpu.cpp)
target_link_libraries(bench_engine_cpu PRIVATE tinyllm_bench tinyllm_engine)
tinyllm_configure_target(bench_engine_cpu)

# Motor en GPU naive (4.2): lineal aislada y prefill/decode de punta a punta, con eventos CUDA.
add_executable(bench_engine_gpu)
tinyllm_target_cuda_sources(bench_engine_gpu bench_engine_gpu.cu)
target_link_libraries(bench_engine_gpu PRIVATE tinyllm_bench tinyllm_engine)
tinyllm_configure_target(bench_engine_gpu)

# Muestreo (etapa 5, escenario S5): CPU frente a GPU, con y sin copias.
add_executable(bench_sampling)
tinyllm_target_cuda_sources(bench_sampling bench_sampling.cu)
target_link_libraries(bench_sampling PRIVATE tinyllm_bench tinyllm_sampling)
tinyllm_configure_target(bench_sampling)

# Servidor (etapa 6): decode en lote, latencia con varios clientes y costo de las métricas.
add_executable(bench_server)
tinyllm_target_cuda_sources(bench_server bench_server.cu)
target_link_libraries(bench_server PRIVATE tinyllm_bench tinyllm_serving)
tinyllm_configure_target(bench_server)

# Etapa 7: cada operación del motor por separado (CPU-seq, CPU-mt, GPU, GPU+copia) y el tokenizer.
add_executable(bench_ops)
tinyllm_target_cuda_sources(bench_ops bench_ops.cu)
target_link_libraries(bench_ops PRIVATE tinyllm_bench tinyllm_engine)
tinyllm_configure_target(bench_ops)

add_executable(bench_tokenizer)
tinyllm_target_cuda_sources(bench_tokenizer bench_tokenizer.cu)
target_link_libraries(bench_tokenizer PRIVATE tinyllm_bench tinyllm_tokenizer)
tinyllm_configure_target(bench_tokenizer)
