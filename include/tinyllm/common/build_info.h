#pragma once

#include <string>

namespace tinyllm {

struct BuildInfo {
    std::string version;
    std::string build_type;
    std::string compiler;
    bool cuda_enabled;
};

BuildInfo build_info();

}
