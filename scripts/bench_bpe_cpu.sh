#!/usr/bin/env bash
# Mide el BPE CPU-seq contra CPU-mt en una máquina con núcleos físicos reales (la laptop),
# porque la CPU de Colab tiene un solo núcleo físico (EXP-005). La GPU se mide en Colab.
# Medición opcional, solo si alcanza el tiempo: las tablas del informe se miden en Colab (ADR-016).
#
# Uso: scripts/bench_bpe_cpu.sh [train.txt] [hilos...]      (por defecto: 1 2 4 8)
# Compila con g++ directamente (no necesita CMake) y guarda todo en results/raw/<sello>/bpe_cpu_laptop/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORPUS="${1:-${ROOT}/data/corpus/train.txt}"
shift || true
THREADS=("$@")
[[ ${#THREADS[@]} -eq 0 ]] && THREADS=(1 2 4 8)
RUNS="${RUNS:-10}"

[[ -f "${CORPUS}" ]] || { echo "No existe ${CORPUS}: copia train.txt desde Drive (data/corpus)"; exit 1; }
if command -v sha256sum > /dev/null; then
    sha256sum "${CORPUS}" | grep -q '^afcfea76' || { echo "train.txt no coincide con EXP-002"; exit 1; }
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
OUT="${ROOT}/results/raw/${STAMP}/bpe_cpu_laptop"
BIN="${OUT}/tinyllm_bpe_train"
mkdir -p "${OUT}"

echo "==> Compilando (g++ -O3, mismo código que el build de CMake en Release)"
g++ -std=c++17 -O3 -DNDEBUG -pthread -I"${ROOT}/include" \
    "${ROOT}/src/tokenizer/bpe_trainer.cpp" "${ROOT}/src/tokenizer/bpe_trainer_mt.cpp" \
    "${ROOT}/src/tokenizer/tokenizer.cpp" "${ROOT}/src/common/thread_pool.cpp" \
    "${ROOT}/apps/tinyllm_bpe_train.cpp" -o "${BIN}"

{ lscpu 2>/dev/null || true; echo "nproc: $(nproc)"; g++ --version | head -n 1; } > "${OUT}/cpu.txt"
grep -E "Model name|Thread\(s\)|Core\(s\)|Hypervisor|nproc" "${OUT}/cpu.txt" || true

run() {  # $1 = etiqueta, $2 = hilos (0 = CPU-seq)
    "${BIN}" --input "${CORPUS}" --vocab-size 1024 --repeat "${RUNS}" --top 0 \
        --threads "$2" --save "${OUT}/$1.bpe" > "${OUT}/$1.txt"
    grep -o 'mediana [0-9.]* ms' "${OUT}/$1.txt" | awk '{print $2}'
}

echo "==> ${RUNS} corridas por configuración"
SEQ="$(run seq 0)"
printf "%-8s %6s %12s %12s %s\n" impl hilos mediana_ms aceleración idéntico | tee "${OUT}/summary.txt"
printf "%-8s %6s %12s %12s %s\n" CPU-seq 1 "${SEQ}" 1.00 - | tee -a "${OUT}/summary.txt"
for t in "${THREADS[@]}"; do
    MED="$(run "mt${t}" "${t}")"
    SAME="$(cmp -s "${OUT}/seq.bpe" "${OUT}/mt${t}.bpe" && echo sí || echo NO)"
    SPEED="$(awk -v a="${SEQ}" -v b="${MED}" 'BEGIN { printf "%.2f", a / b }')"
    printf "%-8s %6s %12s %12s %s\n" CPU-mt "${t}" "${MED}" "${SPEED}" "${SAME}" | tee -a "${OUT}/summary.txt"
done
echo "==> Resultados en ${OUT}"
