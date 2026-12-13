# Ejecutables. Por ahora solo tinyllm_info, que verifica el entorno (CPU y GPU).
add_executable(tinyllm_info tinyllm_info.cpp)
target_link_libraries(tinyllm_info PRIVATE tinyllm_common)
tinyllm_configure_target(tinyllm_info)
