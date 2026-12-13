// Implementación sin CUDA: no hay GPU que consultar.
#include "tinyllm/common/device_info.h"

namespace tinyllm {

std::vector<DeviceInfo> query_devices() { return {}; }

}  // namespace tinyllm
