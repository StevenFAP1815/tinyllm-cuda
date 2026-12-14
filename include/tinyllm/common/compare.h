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
    std::string summary() const;
};

// Compara `actual` contra `expected` (la referencia) elemento a elemento.
CompareResult compare(const float* actual, const float* expected, std::size_t n, Tolerance tol = {});

}  // namespace tinyllm
