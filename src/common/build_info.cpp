#include "tinyllm/common/build_info.h"

namespace tinyllm {

namespace {

std::string compiler_string() {
#if defined(__clang__)
    return "clang " + std::string(__clang_version__);
#elif defined(__GNUC__)
    return "gcc " + std::to_string(__GNUC__) + "." + std::to_string(__GNUC_MINOR__) + "." +
           std::to_string(__GNUC_PATCHLEVEL__);
#else
    return "desconocido";
#endif
}

}  // namespace

BuildInfo build_info() {
    BuildInfo info;
    info.version = TINYLLM_VERSION;
    info.build_type = TINYLLM_BUILD_TYPE;
    info.compiler = compiler_string();
#if defined(TINYLLM_USE_CUDA)
    info.cuda_enabled = true;
#else
    info.cuda_enabled = false;
#endif
    return info;
}

}  // namespace tinyllm
