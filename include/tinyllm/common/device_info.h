#pragma once
// Consulta de las GPU disponibles. Tiene dos implementaciones con la misma interfaz:
//   - device_info.cu      (USE_CUDA=ON): consulta el runtime de CUDA.
//   - device_info_cpu.cpp (USE_CUDA=OFF): no hay GPU, devuelve una lista vacía.
// Así el resto del código no necesita #ifdef para saber si hay GPU.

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

    // Ancho de banda teórico de memoria global en GB/s (DDR: 2 transferencias por ciclo).
    // Es el techo de memoria del roofline. Para la T4 da unos 320 GB/s.
    double peak_bandwidth_gbs() const {
        return 2.0 * memory_clock_khz * 1e3 * (memory_bus_width_bits / 8.0) / 1e9;
    }
};

// Versiones de CUDA en formato 1000*mayor + 10*menor (12040 = 12.4). 0 si no hay CUDA o driver.
struct CudaVersions {
    int runtime = 0;
    int driver = 0;
};
CudaVersions cuda_versions();

// Lista las GPU visibles. Devuelve una lista vacía si no hay GPU o no hay driver;
// nunca lanza excepción por ese motivo, para que las pruebas corran en cualquier máquina.
std::vector<DeviceInfo> query_devices();

}  // namespace tinyllm
