#pragma once
// Registro de resultados de benchmarks.
//
//   <nombre>.csv       una fila por medición (formato fijo, fácil de leer con pandas)
//   <nombre>.env.json  el entorno de la corrida: CPU, GPU, versiones de CUDA y del binario
//
// Cada tabla necesita su entorno para poder reproducirse; separarlo del CSV mantiene las filas limpias.

#include <fstream>
#include <string>

#include "tinyllm/bench/stats.h"

namespace tinyllm::bench {

// Una fila del CSV. `config` describe la configuración como "clave=valor;clave=valor".
struct Record {
    std::string benchmark;  // p. ej. "memcpy", "matmul", "prefill"
    std::string impl;       // CPU-seq, CPU-mt, GPU-naive, GPU-opt, ...
    std::string config;
    double size = 0;        // tamaño del problema en la unidad natural del benchmark
    Stats stats;            // tiempos en milisegundos
    double gbps = 0;        // ancho de banda efectivo (0 si no aplica)
    double gflops = 0;      // rendimiento de cómputo (0 si no aplica)
};

class CsvWriter {
public:
    // Crea (o sobrescribe) el archivo y escribe el encabezado. Crea los directorios que falten.
    explicit CsvWriter(const std::string& path);
    void write(const Record& r);
    const std::string& path() const { return path_; }

    static const char* header();

private:
    std::string path_;
    std::ofstream out_;
};

// Describe el entorno actual como JSON (una línea por campo).
std::string environment_json();

// Escribe environment_json() en `path`.
void write_environment(const std::string& path);

// Escapa un campo de texto para CSV (comillas si contiene coma, comillas o salto de línea).
std::string csv_escape(const std::string& field);

}  // namespace tinyllm::bench
