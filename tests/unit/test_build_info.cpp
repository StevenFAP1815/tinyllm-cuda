// Prueba de humo de la infraestructura: si esto compila, enlaza y pasa en CPU y en GPU,
// CMake, GoogleTest y CTest están bien conectados.

#include <gtest/gtest.h>

#include "tinyllm/common/build_info.h"
#include "tinyllm/common/device_info.h"

TEST(BuildInfo, VersionIsSet) {
    const auto info = tinyllm::build_info();
    EXPECT_FALSE(info.version.empty());
    EXPECT_FALSE(info.build_type.empty());
}

TEST(BuildInfo, CudaFlagMatchesCompilation) {
#if defined(TINYLLM_USE_CUDA)
    EXPECT_TRUE(tinyllm::build_info().cuda_enabled);
#else
    EXPECT_FALSE(tinyllm::build_info().cuda_enabled);
#endif
}

TEST(DeviceInfo, QueryNeverThrows) {
    // Sin GPU debe devolver una lista vacía; con GPU, datos coherentes.
    std::vector<tinyllm::DeviceInfo> devices;
    ASSERT_NO_THROW(devices = tinyllm::query_devices());
#if !defined(TINYLLM_USE_CUDA)
    EXPECT_TRUE(devices.empty());
#endif
    for (const auto& d : devices) {
        EXPECT_GT(d.sm_count, 0);
        EXPECT_GT(d.global_mem_bytes, 0u);
        EXPECT_GT(d.peak_bandwidth_gbs(), 0.0);
    }
}

TEST(DeviceInfo, PeakBandwidthFormula) {
    // Valores de una Tesla T4: bus de 256 bits, reloj de memoria 5001 MHz -> ~320 GB/s.
    tinyllm::DeviceInfo t4;
    t4.memory_bus_width_bits = 256;
    t4.memory_clock_khz = 5001000;
    EXPECT_NEAR(t4.peak_bandwidth_gbs(), 320.06, 0.1);
}
