#pragma once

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
    std::size_t mismatches = 0;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    std::size_t worst_index = 0;
    bool bounded = false;
    double max_bound_ratio = 0.0;
    std::string summary() const;
};

CompareResult compare(const float* actual, const float* expected, std::size_t n, Tolerance tol = {});

constexpr double kFloatEpsilon = 1.1920928955078125e-7;
constexpr double kRoundingSafety = 8.0;

double rounding_bound(int k, double magnitude, double safety = kRoundingSafety);

CompareResult compare_with_bounds(const float* actual, const float* expected, const float* bounds, std::size_t n);

}
