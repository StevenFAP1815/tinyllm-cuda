# tinyllm_add_test(<nombre> <fuentes...> [LIBS <bibliotecas...>])
# Crea un ejecutable de GoogleTest y registra cada TEST en CTest.
# Las fuentes .cu se compilan con nvcc o emuladas en CPU según USE_CUDA.
function(tinyllm_add_test name)
  cmake_parse_arguments(ARG "" "" "LIBS" ${ARGN})
  set(cpp_sources ${ARG_UNPARSED_ARGUMENTS})
  set(cu_sources ${ARG_UNPARSED_ARGUMENTS})
  list(FILTER cpp_sources EXCLUDE REGEX "\\.cu$")
  list(FILTER cu_sources INCLUDE REGEX "\\.cu$")
  add_executable(${name} ${cpp_sources})
  if(cu_sources)
    tinyllm_target_cuda_sources(${name} ${cu_sources})
  endif()
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARG_LIBS})
  tinyllm_configure_target(${name})
  gtest_discover_tests(${name} DISCOVERY_TIMEOUT 30)
endfunction()

add_subdirectory(unit)
