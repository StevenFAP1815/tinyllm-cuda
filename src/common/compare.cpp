#include "tinyllm/common/compare.h"

#include <cmath>
#include <sstream>

namespace tinyllm {

CompareResult compare(const float* actual, const float* expected, std::size_t n, Tolerance tol) {
    CompareResult r;
    r.count = n;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = actual[i], b = expected[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            // Dos NaN o dos infinitos iguales no cuentan como iguales: un NaN siempre es un error.
            if (!(std::isinf(a) && std::isinf(b) && a == b)) ++r.mismatches;
            continue;
        }
        const double abs_err = std::fabs(a - b);
        if (abs_err > r.max_abs_error) {
            r.max_abs_error = abs_err;
            r.worst_index = i;
        }
        if (std::fabs(b) > 1e-12) r.max_rel_error = std::fmax(r.max_rel_error, abs_err / std::fabs(b));
        if (abs_err > tol.atol + tol.rtol * std::fabs(b)) ++r.mismatches;
    }
    r.ok = r.mismatches == 0;
    return r;
}

std::string CompareResult::summary() const {
    std::ostringstream os;
    os << (ok ? "OK" : "FALLA") << ": " << mismatches << "/" << count
       << " fuera de tolerancia, max_abs=" << max_abs_error << " max_rel=" << max_rel_error
       << " (peor índice " << worst_index << ")";
    return os.str();
}

}  // namespace tinyllm
