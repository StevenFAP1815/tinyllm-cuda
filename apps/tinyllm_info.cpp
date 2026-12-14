// tinyllm_info: imprime cómo se compiló el proyecto y qué GPU ve.
// Es lo primero que se ejecuta en Colab para verificar el entorno, y su salida
// acompaña a cada tabla del informe: un tiempo sin la máquina que lo midió no se puede reproducir.

#include <cstdio>

#include "tinyllm/common/build_info.h"
#include "tinyllm/common/device_info.h"

int main() {
    const tinyllm::BuildInfo build = tinyllm::build_info();
    std::printf("TinyLLM %s (%s, %s)\n", build.version.c_str(), build.build_type.c_str(),
                build.compiler.c_str());
    std::printf("Motor GPU compilado: %s\n", build.cuda_enabled ? "si" : "no");

    const auto devices = tinyllm::query_devices();
    if (devices.empty()) {
        std::printf("GPU visibles: ninguna\n");
        return 0;
    }
    for (const auto& d : devices) {
        std::printf("GPU %d: %s | cc %d.%d | %d SM | %.1f GiB | smem/bloque %zu KiB | %.0f GB/s pico\n",
                    d.index, d.name.c_str(), d.compute_major, d.compute_minor, d.sm_count,
                    static_cast<double>(d.global_mem_bytes) / (1024.0 * 1024.0 * 1024.0),
                    d.shared_mem_per_block_bytes / 1024, d.peak_bandwidth_gbs());
    }
    return 0;
}
