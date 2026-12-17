add_library(tinyllm_tokenizer STATIC
  bpe_trainer.cpp
  bpe_trainer_mt.cpp
  tokenizer.cpp)
tinyllm_target_cuda_sources(tinyllm_tokenizer bpe_trainer_gpu.cu)
target_include_directories(tinyllm_tokenizer PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(tinyllm_tokenizer PUBLIC tinyllm_common PRIVATE tinyllm_cuda_compat)
tinyllm_configure_target(tinyllm_tokenizer)
