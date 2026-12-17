#pragma once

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
}

#define TINYLLM_NVTX_CONCAT_INNER(a, b) a##b
#define TINYLLM_NVTX_CONCAT(a, b) TINYLLM_NVTX_CONCAT_INNER(a, b)
#define TINYLLM_NVTX_RANGE(name) ::tinyllm::NvtxRange TINYLLM_NVTX_CONCAT(tinyllm_nvtx_, __LINE__)(name)
#else
#define TINYLLM_NVTX_RANGE(name) static_cast<void>(0)
#endif
