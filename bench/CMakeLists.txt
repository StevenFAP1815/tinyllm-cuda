# tinyllm_bench: harness común a todos los benchmarks (estadísticas, medición, CSV y entorno).
add_library(tinyllm_bench STATIC stats.cpp results.cpp)
target_link_libraries(tinyllm_bench PUBLIC tinyllm_common tinyllm_cuda_compat)
tinyllm_configure_target(tinyllm_bench)

# Benchmarks ejecutables.
add_executable(bench_memory bench_memory.cpp)
tinyllm_target_cuda_sources(bench_memory bench_memory_gpu.cu)
target_link_libraries(bench_memory PRIVATE tinyllm_bench)
tinyllm_configure_target(bench_memory)
