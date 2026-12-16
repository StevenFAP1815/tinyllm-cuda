add_library(tinyllm_engine STATIC
  weights.cpp
  ops_cpu.cpp
  engine_cpu.cpp)
tinyllm_target_cuda_sources(tinyllm_engine ops_gpu.cu engine_gpu.cu)
target_include_directories(tinyllm_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(tinyllm_engine PUBLIC tinyllm_common tinyllm_cuda_compat)
tinyllm_configure_target(tinyllm_engine)
