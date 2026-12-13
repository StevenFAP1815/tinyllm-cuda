#include "tinyllm/bench/stats.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace tinyllm::bench {

double percentile(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) throw std::invalid_argument("percentile: sin muestras");
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = static_cast<std::size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

Stats summarize(std::vector<double> samples) {
    if (samples.empty()) throw std::invalid_argument("summarize: sin muestras");
    std::sort(samples.begin(), samples.end());

    Stats s;
    s.runs = samples.size();
    s.min = samples.front();
    s.max = samples.back();
    s.median = percentile(samples, 0.5);
    s.p25 = percentile(samples, 0.25);
    s.p75 = percentile(samples, 0.75);
    s.mean = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(s.runs);
    if (s.runs > 1) {
        double ss = 0.0;
        for (double x : samples) ss += (x - s.mean) * (x - s.mean);
        s.stddev = std::sqrt(ss / static_cast<double>(s.runs - 1));
    }
    return s;
}

}  // namespace tinyllm::bench
