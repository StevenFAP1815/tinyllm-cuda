#!/usr/bin/env bash
# Compila y ejecuta todas las pruebas.
#   1. Siempre: build CPU (USE_CUDA=OFF): comprueba que todo compila y pasa sin CUDA.
#   2. Si hay nvcc: build GPU (USE_CUDA=ON) y sus pruebas.
#
# Uso: ./run_all_tests.sh [--cpu-only]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOBS="$(nproc 2>/dev/null || echo 2)"
CPU_ONLY=0
[[ "${1:-}" == "--cpu-only" ]] && CPU_ONLY=1

run_suite() {
    local name="$1" dir="$2"; shift 2
    echo "==> [${name}] configurando en ${dir}"
    cmake -S "${ROOT}" -B "${dir}" "$@" > "${dir}.configure.log" 2>&1 \
        || { cat "${dir}.configure.log"; exit 1; }
    echo "==> [${name}] compilando"
    cmake --build "${dir}" -j "${JOBS}"
    # En paralelo: más rápido y destapa pruebas que comparten estado (archivos, carpetas; P-012).
    echo "==> [${name}] ejecutando pruebas (${JOBS} a la vez)"
    ctest --test-dir "${dir}" --output-on-failure -j "${JOBS}"
}

run_suite "CPU" "${ROOT}/build" -DUSE_CUDA=OFF

if [[ ${CPU_ONLY} -eq 0 ]]; then
    if command -v nvcc > /dev/null 2>&1; then
        run_suite "CUDA" "${ROOT}/build-cuda" -DUSE_CUDA=ON
    else
        echo "==> [CUDA] nvcc no encontrado: se omite el build GPU"
    fi
fi

echo "==> Todas las pruebas pasaron"
