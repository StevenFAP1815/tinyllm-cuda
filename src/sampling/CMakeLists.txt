# tinyllm_sampling: elegir el siguiente token (etapa 5): greedy, temperatura, top-k y top-p en CPU y GPU.
add_library(tinyllm_sampling STATIC sampling_cpu.cpp)
# Con nvcc corre en la GPU; sin nvcc, emulado con cuda_compat.h.
tinyllm_target_cuda_sources(tinyllm_sampling sampling_gpu.cu)
target_include_directories(tinyllm_sampling PUBLIC ${PROJECT_SOURCE_DIR}/include)
# PUBLIC: sampling_gpu.h incluye cuda_compat.h.
target_link_libraries(tinyllm_sampling PUBLIC tinyllm_common tinyllm_cuda_compat)
tinyllm_configure_target(tinyllm_sampling)