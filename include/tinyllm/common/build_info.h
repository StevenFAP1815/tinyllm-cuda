#pragma once
// Información de la compilación: versión, tipo de build y si el motor GPU está incluido.
// Sirve para que cada tabla del informe declare con qué binario se midió.

#include <string>

namespace tinyllm {

struct BuildInfo {
    std::string version;     // versión del proyecto (CMake PROJECT_VERSION)
    std::string build_type;  // Release, Debug, ...
    std::string compiler;    // compilador de C++ y su versión
    bool cuda_enabled;       // true si se compiló con -DUSE_CUDA=ON
};

// Devuelve la información fijada en tiempo de compilación.
BuildInfo build_info();

}  // namespace tinyllm
