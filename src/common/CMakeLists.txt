# tinyllm_cuda_compat: solo cabecera. Con nvcc enlaza el runtime de CUDA; sin nvcc, la cabecera
# provista (external/course/ec2/common/cuda_compat.h) emula CUDA en CPU con hilos de sistema y
# include/tinyllm/common/cuda_compat.h agrega lo que le falta (ADR-019). external/course se agrega
# como ruta para incluirla como "ec2/common/cuda_compat.h": con el nombre solo, la inclusión
# encontraría primero la cabecera propia, que se llama igual.
add_library(tinyllm_cuda_compat INTERFACE)
target_include_directories(tinyllm_cuda_compat INTERFACE
  ${PROJECT_SOURCE_DIR}/include
  ${PROJECT_SOURCE_DIR}/external/course)
target_link_libraries(tinyllm_cuda_compat INTERFACE Threads::Threads)
if(USE_CUDA)
  target_link_libraries(tinyllm_cuda_compat INTERFACE CUDA::cudart)
endif()

# tinyllm_common: utilidades compartidas por todas las partes del sistema.
add_library(tinyllm_common STATIC
  build_info.cpp
  compare.cpp
  model_config.cpp
  thread_pool.cpp)

# La misma interfaz (device_info.h) tiene dos implementaciones; CMake elige una.
if(USE_CUDA)
  target_sources(tinyllm_common PRIVATE device_info.cu)
  target_compile_definitions(tinyllm_common PUBLIC TINYLLM_USE_CUDA=1)
  target_link_libraries(tinyllm_common PUBLIC CUDA::cudart)
else()
  target_sources(tinyllm_common PRIVATE device_info_cpu.cpp)
endif()

target_include_directories(tinyllm_common PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(tinyllm_common PUBLIC Threads::Threads)
target_compile_definitions(tinyllm_common PRIVATE
  TINYLLM_VERSION="${PROJECT_VERSION}"
  TINYLLM_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
tinyllm_configure_target(tinyllm_common)
