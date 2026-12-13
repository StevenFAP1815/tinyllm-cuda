# Opciones de compilación comunes a todos los objetivos del proyecto.
# Uso: tinyllm_configure_target(<objetivo>)

function(tinyllm_configure_target target)
  # Advertencias de C++ (y del compilador host cuando nvcc compila un .cu).
  set(cxx_warnings -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor)
  if(TINYLLM_WARNINGS_AS_ERRORS)
    list(APPEND cxx_warnings -Werror)
  endif()
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${cxx_warnings}>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
    # lineinfo: permite a Nsight Compute y compute-sanitizer mapear errores a líneas.
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

  if(TINYLLM_SANITIZER)
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=${TINYLLM_SANITIZER} -fno-omit-frame-pointer -g>)
    target_link_options(${target} PRIVATE -fsanitize=${TINYLLM_SANITIZER})
  endif()
endfunction()
