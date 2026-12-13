#pragma once
// Estadísticas de una serie de mediciones. El brief pide la mediana de al menos 10 corridas
// tras un calentamiento, con su dispersión: aquí la dispersión se informa como percentiles 25/75
// (robustos a valores atípicos, típicos en tiempos) además de la desviación estándar.

#include <cstddef>
#include <vector>

namespace tinyllm::bench {

struct Stats {
    std::size_t runs = 0;
    double median = 0.0;
    double p25 = 0.0;
    double p75 = 0.0;
    double mean = 0.0;
    double stddev = 0.0;  // muestral (n - 1)
    double min = 0.0;
    double max = 0.0;
};

// Percentil q en [0, 1] con interpolación lineal entre las dos muestras vecinas.
// `sorted` debe estar ordenado de menor a mayor y no vacío.
double percentile(const std::vector<double>& sorted, double q);

// Calcula todas las estadísticas; lanza std::invalid_argument si no hay muestras.
Stats summarize(std::vector<double> samples);

}  // namespace tinyllm::bench
