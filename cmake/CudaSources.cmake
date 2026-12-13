# tinyllm_target_cuda_sources(<objetivo> <archivos .cu...>)
#
# Agrega archivos .cu a un objetivo en los dos modos del proyecto:
#   - USE_CUDA=ON : se compilan con nvcc (GPU real).
#   - USE_CUDA=OFF: se compilan como C++ con g++; cuda_compat.h emula CUDA en CPU.
# Así el mismo kernel y la misma prueba corren con y sin GPU.
function(tinyllm_target_cuda_sources target)
  set(sources ${ARGN})
  if(NOT USE_CUDA)
    set_source_files_properties(${sources} TARGET_DIRECTORY ${target} PROPERTIES LANGUAGE CXX)
    # g++ decide el lenguaje por la extensión; -x c++ lo fuerza para los .cu.
    set_source_files_properties(${sources} TARGET_DIRECTORY ${target}
      PROPERTIES COMPILE_OPTIONS "-xc++")
  endif()
  target_sources(${target} PRIVATE ${sources})
endfunction()
