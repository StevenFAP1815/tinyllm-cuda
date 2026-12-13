# tinyllm_add_test(<nombre> <fuentes...> [LIBS <bibliotecas...>])
# Crea un ejecutable de GoogleTest y registra cada TEST en CTest.
function(tinyllm_add_test name)
  cmake_parse_arguments(ARG "" "" "LIBS" ${ARGN})
  add_executable(${name} ${ARG_UNPARSED_ARGUMENTS})
  target_link_libraries(${name} PRIVATE GTest::gtest_main ${ARG_LIBS})
  tinyllm_configure_target(${name})
  gtest_discover_tests(${name} DISCOVERY_TIMEOUT 30)
endfunction()

add_subdirectory(unit)
