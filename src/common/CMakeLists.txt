# tinyllm_common: utilidades compartidas por todas las partes del sistema.
add_library(tinyllm_common STATIC build_info.cpp)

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
