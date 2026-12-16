# Cada parte del sistema es una biblioteca estática con su propia carpeta.
# Las próximas etapas agregan aquí: engine, sampling y server.
add_subdirectory(common)
add_subdirectory(tokenizer)
add_subdirectory(engine)
add_subdirectory(sampling)
add_subdirectory(server)
