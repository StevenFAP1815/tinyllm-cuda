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
  gtest_discover_tests(${name} DISCOVERY_TIMEOUT 30 PROPERTIES TIMEOUT ${TINYLLM_TEST_TIMEOUT})
endfunction()

set(TINYLLM_TEST_TIMEOUT 600 CACHE STRING "Tiempo máximo por prueba de CTest (segundos)")

add_subdirectory(unit)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  add_test(NAME python.prepare_corpus
    COMMAND ${Python3_EXECUTABLE} -m unittest -v test_prepare_corpus
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.reference_integrity
    COMMAND ${Python3_EXECUTABLE} -m unittest -v test_reference_integrity
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.cuda_barriers
    COMMAND ${Python3_EXECUTABLE} -m unittest -v test_cuda_barriers
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  add_test(NAME python.generate_cli
    COMMAND ${Python3_EXECUTABLE} -m unittest -v test_generate_cli
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python)
  set_tests_properties(python.generate_cli PROPERTIES
    ENVIRONMENT "TINYLLM_GENERATE=$<TARGET_FILE:tinyllm_generate>")
  set_tests_properties(python.prepare_corpus python.reference_integrity python.cuda_barriers
    python.generate_cli PROPERTIES TIMEOUT ${TINYLLM_TEST_TIMEOUT})
endif()
