#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace tinyllm {

struct DeviceInfo {
    int index = 0;
    std::string name;
    int compute_major = 0;
    int compute_minor = 0;
    int sm_count = 0;
    std::size_t global_mem_bytes = 0;
    std::size_t shared_mem_per_block_bytes = 0;
    int memory_bus_width_bits = 0;
    int memory_clock_khz = 0;

    double peak_bandwidth_gbs() const {
        return 2.0 * memory_clock_khz * 1e3 * (memory_bus_width_bits / 8.0) / 1e9;
    }
};

struct CudaVersions {
    int runtime = 0;
    int driver = 0;
};
CudaVersions cuda_versions();

std::vector<DeviceInfo> query_devices();

}
