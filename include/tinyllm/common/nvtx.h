#pragma once
// Marcas NVTX para la línea de tiempo de nsys (4.4).
//
// NVTX (NVIDIA Tools Extension) deja rangos con nombre ("prefill", "capa 3", ...) que nsys dibuja
// encima de los kernels: así se ve qué parte del forward lanzó cada kernel. NVTX3 viene con el
// CUDA Toolkit y es solo cabeceras; sin un perfilador conectado, cada marca cuesta unos pocos ns.
//
// Se activa al compilar con CUDA (nvcc, o C++ normal en un build con USE_CUDA=ON, que define
// TINYLLM_USE_CUDA y agrega las cabeceras de CUDA); en la emulación no hace nada y compila igual.
//
// Uso: TINYLLM_NVTX_RANGE("prefill"); abre un rango que se cierra al salir del bloque (RAII: el
// destructor de un objeto local hace el pop, también si hay una excepción).

#if defined(__CUDACC__) || defined(TINYLLM_USE_CUDA)
#include <nvtx3/nvToolsExt.h>

namespace tinyllm {
class NvtxRange {
public:
    explicit NvtxRange(const char* name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;
};
}  // namespace tinyllm

#define TINYLLM_NVTX_CONCAT_INNER(a, b) a##b
#define TINYLLM_NVTX_CONCAT(a, b) TINYLLM_NVTX_CONCAT_INNER(a, b)
#define TINYLLM_NVTX_RANGE(name) ::tinyllm::NvtxRange TINYLLM_NVTX_CONCAT(tinyllm_nvtx_, __LINE__)(name)
#else
#define TINYLLM_NVTX_RANGE(name) static_cast<void>(0)
#endif
