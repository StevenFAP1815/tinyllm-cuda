#pragma once

#include <cstddef>
#include <vector>

#include "tinyllm/bench/measure.h"
#include "tinyllm/bench/results.h"

namespace tinyllm::bench {

bool gpu_is_emulated();

void run_gpu_memory_benchmarks(const std::vector<std::size_t>& sizes, MeasureConfig cfg,
                               CsvWriter& csv);

}
