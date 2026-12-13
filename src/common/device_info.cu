// Implementación con CUDA: consulta el runtime para cada GPU visible.
#include <cuda_runtime.h>

#include "tinyllm/common/device_info.h"

namespace tinyllm {

CudaVersions cuda_versions() {
    CudaVersions v;
    if (cudaRuntimeGetVersion(&v.runtime) != cudaSuccess) v.runtime = 0;
    if (cudaDriverGetVersion(&v.driver) != cudaSuccess) v.driver = 0;
    cudaGetLastError();
    return v;
}

std::vector<DeviceInfo> query_devices() {
    int count = 0;
    // Sin GPU o sin driver (por ejemplo, compilar en una máquina sin GPU) no es un error
    // para esta función: simplemente no hay dispositivos.
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();  // limpia el error pegajoso para no contaminar llamadas futuras
        return {};
    }

    std::vector<DeviceInfo> devices;
    devices.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;

        DeviceInfo d;
        d.index = i;
        d.name = prop.name;
        d.compute_major = prop.major;
        d.compute_minor = prop.minor;
        d.sm_count = prop.multiProcessorCount;
        d.global_mem_bytes = prop.totalGlobalMem;
        d.shared_mem_per_block_bytes = prop.sharedMemPerBlock;
        // Atributos en lugar de campos de cudaDeviceProp, que están obsoletos desde CUDA 12.
        cudaDeviceGetAttribute(&d.memory_bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, i);
        cudaDeviceGetAttribute(&d.memory_clock_khz, cudaDevAttrMemoryClockRate, i);
        devices.push_back(d);
    }
    return devices;
}

}  // namespace tinyllm
