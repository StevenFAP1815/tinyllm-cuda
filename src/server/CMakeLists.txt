# tinyllm_serving: servidor concurrente con batching continuo (etapa 6): cola, planificador dueño del
# motor, y motores en lote para CPU y GPU.
add_library(tinyllm_serving STATIC server.cpp batch_engine_cpu.cpp)
tinyllm_target_cuda_sources(tinyllm_serving batch_engine_gpu.cu)
target_include_directories(tinyllm_serving PUBLIC ${PROJECT_SOURCE_DIR}/include)
find_package(Threads REQUIRED)
target_link_libraries(tinyllm_serving PUBLIC tinyllm_engine tinyllm_sampling tinyllm_tokenizer Threads::Threads)
tinyllm_configure_target(tinyllm_serving)