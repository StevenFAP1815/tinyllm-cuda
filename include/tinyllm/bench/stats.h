#pragma once

#include <cstddef>
#include <vector>

namespace tinyllm::bench {

struct Stats {
    std::size_t runs = 0;
    double median = 0.0;
    double p25 = 0.0;
    double p75 = 0.0;
    double mean = 0.0;
    double stddev = 0.0;
    double min = 0.0;
    double max = 0.0;
};

double percentile(const std::vector<double>& sorted, double q);

Stats summarize(std::vector<double> samples);

}
