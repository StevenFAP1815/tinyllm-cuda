# =============================================================================
# TinyLLM: tokenizer BPE, motor de inferencia en CPU/CUDA, muestreo y servidor.
#
#   CPU (por defecto):  cmake -S . -B build && cmake --build build -j
#   GPU (Colab T4):     cmake -S . -B build-cuda -DUSE_CUDA=ON && cmake --build build-cuda -j
# =============================================================================
cmake_minimum_required(VERSION 3.18)

project(tinyllm
  VERSION 0.1.0
  DESCRIPTION "Motor de inferencia de un LLM pequeño en C++ y CUDA"
  LANGUAGES CXX)

# --- Opciones -----------------------------------------------------------------
option(USE_CUDA "Compila el motor GPU (requiere nvcc)" OFF)
option(TINYLLM_BUILD_TESTS "Compila las pruebas unitarias e integración" ON)
option(TINYLLM_BUILD_BENCH "Compila el harness y los benchmarks" ON)
option(TINYLLM_WARNINGS_AS_ERRORS "Trata las advertencias como errores" OFF)
set(TINYLLM_SANITIZER "" CACHE STRING "Sanitizer para C++: '', 'address' o 'thread'")
set_property(CACHE TINYLLM_SANITIZER PROPERTY STRINGS "" address thread)

# Release por defecto: los benchmarks no deben correr nunca en Debug por accidente.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Tipo de compilación" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- CUDA (opcional) ------------------------------------------------------------
if(USE_CUDA)
  # Tesla T4 = Turing, compute capability 7.5. Se puede sobrescribir desde la línea de comandos.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  find_package(CUDAToolkit REQUIRED)
endif()

find_package(Threads REQUIRED)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CompilerOptions)
include(CudaSources)

# --- Código -------------------------------------------------------------------------
add_subdirectory(src)
add_subdirectory(apps)
if(TINYLLM_BUILD_BENCH)
  add_subdirectory(bench)
endif()

if(TINYLLM_BUILD_TESTS)
  enable_testing()
  include(Dependencies)
  add_subdirectory(tests)
endif()

# --- Resumen ------------------------------------------------------------------------
message(STATUS "TinyLLM ${PROJECT_VERSION}")
message(STATUS "  Tipo de compilación : ${CMAKE_BUILD_TYPE}")
message(STATUS "  USE_CUDA            : ${USE_CUDA}")
if(USE_CUDA)
  message(STATUS "  Arquitecturas CUDA  : ${CMAKE_CUDA_ARCHITECTURES}")
endif()
message(STATUS "  Pruebas             : ${TINYLLM_BUILD_TESTS}")
message(STATUS "  Benchmarks          : ${TINYLLM_BUILD_BENCH}")
message(STATUS "  Sanitizer           : '${TINYLLM_SANITIZER}'")
