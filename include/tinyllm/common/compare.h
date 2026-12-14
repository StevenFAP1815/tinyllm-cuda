#pragma once
// Comparación numérica con tolerancia, usada por todas las pruebas CPU vs GPU y motor vs PyTorch.
//
// Criterio por elemento (el mismo que numpy.allclose):  |a - b| <= atol + rtol * |b|
// donde b es la referencia. Además se informan el error absoluto y el relativo máximos,
// porque el criterio sí/no por sí solo no dice cuánto margen queda.

#include <cstddef>
#include <string>

namespace tinyllm {

struct Tolerance {
    float atol = 1e-5f;
    float rtol = 1e-4f;
};

struct CompareResult {
    bool ok = true;
    std::size_t count = 0;
    std::size_t mismatches = 0;      // elementos fuera de tolerancia (NaN/Inf incluidos)
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;      // relativo a |referencia|, ignorando referencias ~0
    std::size_t worst_index = 0;     // elemento con mayor error absoluto
    // Solo compare_with_bounds: el mayor |a − b| / cota. Es el margen que se usó: 0,1 significa
    // que el peor elemento quedó 10 veces por debajo de su cota; más de 1, fuera.
    bool bounded = false;
    double max_bound_ratio = 0.0;
    std::string summary() const;
};

// Compara `actual` contra `expected` (la referencia) elemento a elemento.
CompareResult compare(const float* actual, const float* expected, std::size_t n, Tolerance tol = {});

// --- Cota por elemento (GPU frente a CPU, ADR-024) -----------------------------------------------
// Dos implementaciones correctas en float pueden diferir porque suman en otro orden o porque una
// usa FMA (multiplicar y sumar con un solo redondeo) y la otra no. Ese error no depende del
// resultado sino del tamaño de los términos sumados: si 100 − 99,99 da 0,01, el redondeo viene de
// 100, no de 0,01. Por eso una tolerancia relativa a |resultado| falla sin motivo cuando hay
// cancelación, y la cota se calcula por elemento a partir de la magnitud de lo que se sumó.

constexpr double kFloatEpsilon = 1.1920928955078125e-7;  // 2⁻²³: distancia relativa entre floats vecinos
constexpr double kRoundingSafety = 8.0;                  // factor de seguridad c (ADR-024)

// c · √k · ε · magnitude: el error típico al sumar k términos cuyas magnitudes suman `magnitude`.
// Cada suma redondea con un error de hasta ε/2 relativo; con signos al azar, los k errores se
// cancelan en parte y crecen como √k (el peor caso, k · ε, casi nunca ocurre). k < 1 cuenta como 1.
double rounding_bound(int k, double magnitude, double safety = kRoundingSafety);

// |actual[i] − expected[i]| <= bounds[i] para cada i. Una cota 0 exige igualdad exacta.
CompareResult compare_with_bounds(const float* actual, const float* expected, const float* bounds, std::size_t n);

}  // namespace tinyllm
