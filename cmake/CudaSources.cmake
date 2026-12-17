function(tinyllm_target_cuda_sources target)
  set(sources ${ARGN})
  if(NOT USE_CUDA)
    set_source_files_properties(${sources} TARGET_DIRECTORY ${target} PROPERTIES LANGUAGE CXX)
    set_source_files_properties(${sources} TARGET_DIRECTORY ${target}
      PROPERTIES COMPILE_OPTIONS "-xc++")
  endif()
  target_sources(${target} PRIVATE ${sources})
endfunction()
