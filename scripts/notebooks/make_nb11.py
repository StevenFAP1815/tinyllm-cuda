"""Genera notebooks/11_server.ipynb (sin salidas).

Uso, desde la raíz del repositorio:

    python scripts/notebooks/make_nb11.py notebooks/11_server.ipynb
"""
import json
import sys

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# TinyLLM · 11 · Servidor con batching continuo (etapa 6)

Comprueba y mide en la T4 el servidor concurrente (ADR-032): un hilo planificador es dueño del motor
y de la GPU, las peticiones llegan de varios hilos por una cola con variable de condición, y en cada
paso de decode todas las secuencias activas avanzan juntas (`GpuEngine::decode_batch`).

| Sección | Qué comprueba |
| --- | --- |
| 1 | pruebas en la GPU real (kernels por filas, `decode_batch`, servidor GPU = servidor CPU) y `compute-sanitizer` |
| 2 | ThreadSanitizer sobre las pruebas del servidor (build CPU) |
| 3 | demo: 4 clientes × 3 peticiones con métricas en vivo |
| 4 | `bench_server`: decode en lote (1/4/16/64), latencia p50/p95 con 1/4/16 clientes, atomic frente a mutex |
| 5 | líneas de tiempo de nsys: 1 petición y un lote de 16 (rangos NVTX tokenize/prefill/decode/sample) |

**Autocontenido.** Entorno con GPU (T4). Unos 15 minutos.
""")

code("""
REPO_URL   = "https://github.com/StevenFAP1815/tinyllm-cuda.git"
BRANCH     = "etapa-6/servidor"   # antes del merge: la rama del PR (P-008)
REPO_DIR   = "/content/tinyllm-cuda"
DRIVE_ROOT = "/content/drive/MyDrive/tinyllm"
EXPORT_DIR = f"{DRIVE_ROOT}/export"

from google.colab import drive
drive.mount("/content/drive")

import os, re, subprocess, datetime
if os.path.isdir(f"{REPO_DIR}/.git"):
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "reset", "--hard", f"origin/{BRANCH}"], check=True)
else:
    subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, REPO_DIR], check=True)
%cd {REPO_DIR}
!git log --oneline -n 1
!nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

TARGETS = "test_server test_server_gpu test_ops_gpu test_engine_gpu tinyllm_server bench_server"
proc = subprocess.run("cmake -S . -B build-cuda -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /tmp/configure.log && "
                      f"cmake --build build-cuda -j --target {TARGETS}", shell=True, capture_output=True, text=True)
if proc.returncode != 0:   # mostrar el error del compilador, no solo el código de salida
    raise RuntimeError(proc.stdout[-4000:] + proc.stderr[-4000:])
B = f"{REPO_DIR}/build-cuda"
STAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
OUT_DIR = f"{DRIVE_ROOT}/results/raw/{STAMP}/server"
os.makedirs(OUT_DIR, exist_ok=True)
TOK = f"{DRIVE_ROOT}/data/tokenizer/quijote-1024.bpe"
W = f"{EXPORT_DIR}/trained/weights.bin"
W_BIG = f"{EXPORT_DIR}/scale_1024x12_c2048/weights.bin"
print("listo ·", OUT_DIR)
""")

md("""
## 1. Pruebas en la GPU y compute-sanitizer

- `OpsGpu.DecodeRowsMatchCpu`: los kernels por filas (embed, convolución, historia, store_kv y la
  atención split-K con una caché y una posición por fila) contra sus gemelos CPU.
- `EngineGpu.DecodeBatch*`: 4 secuencias con prompts de largos distintos avanzan juntas; cada fila
  debe dar los logits de `CpuEngine::decode_step` sobre su propia caché (error ≤ 1e-3).
- `ServerGpu`: el servidor con el motor de la GPU responde lo mismo que con el de la CPU.
- `Server.*`: concurrencia, greedy en lote = generación secuencial, semilla reproducible, cierre.
""")

code("""
runs = [("test_ops_gpu", "*DecodeRows*"), ("test_engine_gpu", "*DecodeBatch*"), ("test_server_gpu", "*"), ("test_server", "*")]
for test, flt in runs:
    r = subprocess.run([f"{B}/tests/unit/{test}", f"--gtest_filter={flt}"], capture_output=True, text=True)
    open(f"{OUT_DIR}/{test}.log", "w").write(r.stdout + r.stderr)
    print(f"{test} ({flt}): código {r.returncode} · {r.stdout.strip().splitlines()[-1]}")
    print("\\n".join(l for l in r.stdout.splitlines() if l.startswith(("[motor]", "[cota]"))))
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-6000:] + r.stderr[-2000:])

for tool in ["memcheck", "racecheck"]:
    for test, flt in [("test_ops_gpu", "*DecodeRows*"), ("test_server_gpu", "*")]:
        r = subprocess.run(["compute-sanitizer", "--tool", tool, "--error-exitcode", "1",
                            f"{B}/tests/unit/{test}", f"--gtest_filter={flt}", "--gtest_brief=1"], capture_output=True, text=True)
        log = r.stdout + r.stderr
        open(f"{OUT_DIR}/{tool}_{test}.txt", "w").write(log)
        summary = [l for l in log.splitlines() if "ERROR SUMMARY" in l or "RACECHECK SUMMARY" in l]
        print(f"{tool:9s} {test}: código {r.returncode} · {summary[-1] if summary else '(sin resumen)'}")
        if r.returncode != 0:
            raise RuntimeError(log[:6000])
""")

md("""
## 2. ThreadSanitizer

Las pruebas del servidor con `-fsanitize=thread` (build CPU, igual que en el notebook 08): detecta
carreras de datos entre los clientes, el planificador y quien lee las métricas, aunque el resultado
salga bien por casualidad. Se repiten 20 veces para variar el orden de los hilos. `setarch -R` y
`PRE_TEST` por P-011.
""")

code("""
TSAN_CFG = ("cmake -S . -B build-tsan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTINYLLM_SANITIZER=thread "
            "-DCMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE=PRE_TEST")
proc = subprocess.run(f"{TSAN_CFG} > /tmp/tsan.log 2>&1 && cmake --build build-tsan -j 2 --target test_server >> /tmp/tsan.log 2>&1",
                      shell=True)
if proc.returncode != 0:
    log = open("/tmp/tsan.log").read()
    relevant = [l for l in log.splitlines() if re.search(r"error|Error|FATAL|ThreadSanitizer|Killed|undefined", l)]
    raise RuntimeError("\\n".join(relevant[-40:]) or log[-4000:])
!gcc --version | head -1; cat /proc/sys/vm/mmap_rnd_bits
# El ThreadSanitizer de GCC aborta ("unexpected memory mapping") si la aleatorización de direcciones
# usa más bits de los que espera (P-011). Tres caminos, en orden: directo; setarch -R (sin
# aleatorización para este proceso; algunas sesiones de Colab no lo permiten); bajar
# vm.mmap_rnd_bits a 28 para toda la máquina virtual (se restaura al final).
TEST = ["build-tsan/tests/unit/test_server", "--gtest_repeat=20", "--gtest_brief=1"]
def run_tsan(prefix):
    return subprocess.run(prefix + TEST, capture_output=True, text=True)
def tsan_broken(r):
    return "unexpected memory mapping" in r.stderr or "failed to set personality" in r.stderr or "FATAL: ThreadSanitizer" in r.stderr
how, r = "directo", run_tsan([])
if tsan_broken(r):
    how, r = "setarch -R", run_tsan(["setarch", "x86_64", "-R"])
if tsan_broken(r):
    old_bits = open("/proc/sys/vm/mmap_rnd_bits").read().strip()
    subprocess.run(["sysctl", "-w", "vm.mmap_rnd_bits=28"], capture_output=True, text=True)
    how, r = f"vm.mmap_rnd_bits=28 (era {old_bits})", run_tsan([])
    subprocess.run(["sysctl", "-w", f"vm.mmap_rnd_bits={old_bits}"], capture_output=True, text=True)
open(f"{OUT_DIR}/tsan_test_server.txt", "w").write(r.stdout + r.stderr)
races = r.stderr.count("WARNING: ThreadSanitizer")
print(f"test_server × 20 con TSan ({how}): código {r.returncode}, avisos de ThreadSanitizer: {races}")
lines = r.stdout.splitlines()
failed = [l for l in lines if l.startswith("[  FAILED  ]") and "listed below" not in l]
print(f"repeticiones con fallos: {len(failed)}")
first = next((i for i, l in enumerate(lines) if "Failure" in l), None)
if first is not None:   # la primera prueba que falló, con su mensaje
    print("\\n".join(lines[first:first + 12]))
print((r.stdout.strip().splitlines() or ["(sin salida)"])[-1])
if races or r.returncode:
    print(r.stderr[-6000:])
""")

md("""
## 3. Demo

4 clientes envían 3 peticiones cada uno a la vez; el servidor (lote máx. 4) las atiende con
batching continuo y otro hilo imprime las métricas cada 50 ms. Al final, una fila por petición
(cola, primer token, total) y la comprobación de que cada petición recibió exactamente una respuesta.
""")

code("""
r = subprocess.run([f"{B}/apps/tinyllm_server", "--weights", W, "--tokenizer", TOK, "--clients", "4", "--requests", "3",
                    "--max-batch", "4", "--tokens", "60", "--metrics-ms", "50"], capture_output=True, text=True)
print(r.stdout)
open(f"{OUT_DIR}/demo.txt", "w").write(r.stdout + r.stderr)
if r.returncode != 0:
    raise RuntimeError(r.stderr)
""")

md("""
## 4. bench_server

**Predicción (escrita antes de medir).** El decode de un token del modelo entrenado cuesta
0,68 ms (EXP-018), casi todo costo fijo: ~90 lanzamientos de kernels y lineales que leen 20 MB de
pesos. En un paso en lote los pesos se leen una vez para todas las filas, así que **los tokens/s
crecen casi en proporción al lote hasta 16** (~1 500 → ~15 000 tokens/s) y menos con 64, cuando la
lineal pasa a estar limitada por cómputo. La CPU no gana nada con el lote (cada fila relee los
pesos): ~100–200 tokens/s con cualquier lote. Con 16 clientes y lote 16, la latencia total de una
petición de 32 tokens debe quedar cerca de la de 1 cliente (~25–40 ms): la GPU apenas tarda más por
paso con 16 filas. Las métricas: un `fetch_add` sin competencia, ~5–20 ns; con 16 hilos sobre 2 vCPU,
el mutex debería costar varias veces más que el atomic.

**Segunda corrida (EXP-022).** La primera mostró que con el 154 M un paso de 4 filas costaba 9,4 ms,
3× el de 1 fila: la lineal con un warp por salida recorría W entera por cada fila, y W (12–17 MB)
no cabe en la L2 de 4 MB. Ahora los warps de una misma salida van juntos y leen la fila de W a la
vez. **Predicción:** el paso de 4 filas del 154 M baja de 9,4 a **3,3–4 ms** (W se lee una vez), y
el del entrenado no cambia (su W ya cabía en L2).
""")

code("""
import pandas as pd
pd.set_option("display.width", 200)
jobs = [("GPU, entrenado", [W, "--device", "gpu"]),
        ("CPU (1 hilo), entrenado", [W, "--device", "cpu", "--steps", "8", "--requests", "5"]),
        ("GPU, 154 M (lote hasta 32: 201 MB de caché KV por lugar)", [W_BIG, "--device", "gpu", "--batches", "1,4,16,32",
                                                                      "--clients", "1,4,16", "--requests", "5", "--runs", "10"])]
for i, (label, args) in enumerate(jobs):
    out = f"{OUT_DIR}/bench_{i}"
    os.makedirs(out, exist_ok=True)
    r = subprocess.run([f"{B}/bench/bench_server", "--weights", *args, "--out", out], capture_output=True, text=True)
    print(f"######## {label}\\n{r.stdout}")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
""")

code("""
# Resumen: tokens/s por lote (GPU frente a CPU, modelo entrenado) y latencias.
def batch_table(i):
    dev = "gpu" if i != 1 else "cpu"
    s = pd.read_csv(f"{OUT_DIR}/bench_{i}/server-{dev}.csv")
    s = s[s.benchmark == "server_batch"].copy()
    s["tokens/s"] = s["size"] * 1000 / s["median_ms"]
    s["KV MB"] = s["config"].str.extract(r"kv_bytes=(\\d+)")[0].astype(float) / 2**20
    return s.set_index("size")[["median_ms", "tokens/s", "KV MB"]]
gpu, cpu, big = batch_table(0), batch_table(1), batch_table(2)
t = pd.DataFrame({"GPU ms/paso": gpu["median_ms"], "GPU tokens/s": gpu["tokens/s"], "CPU tokens/s": cpu["tokens/s"],
                  "GPU / CPU ×": gpu["tokens/s"] / cpu["tokens/s"], "KV MB": gpu["KV MB"]})
t.index.name = "lote"
print("Modelo entrenado\\n" + t.to_string(float_format=lambda v: f"{v:.4g}"))
print("\\n154 M (GPU)\\n" + big.rename_axis("lote").to_string(float_format=lambda v: f"{v:.4g}"))
for i, dev in [(0, "gpu"), (1, "cpu"), (2, "gpu")]:
    print(f"\\nlatencias bench_{i}\\n" + pd.read_csv(f"{OUT_DIR}/bench_{i}/server-{dev}-latency.csv").to_string(index=False))
m = pd.read_csv(f"{OUT_DIR}/bench_0/server-gpu.csv")
m = m[m.benchmark == "metrics_update"].pivot_table(index="size", columns="impl", values="median_ms") * 1e6
print("\\nns por actualización de una métrica (mediana)\\n" + m.rename_axis("hilos").to_string(float_format=lambda v: f"{v:.3g}"))
!nproc
""")

md("""
## 5. Líneas de tiempo con nsys

Dos corridas de la demo bajo `nsys profile --trace cuda,nvtx,osrt`: **1 petición** y **un lote de 16**
(16 clientes con 1 petición cada uno, lote máx. 16). Los rangos NVTX `tokenize`, `prefill`,
`decode`, `capa`, `logits` y `sample` marcan qué parte del camino lanzó cada kernel. Los `.nsys-rep`
quedan en Drive para abrirlos con Nsight Systems; aquí se imprime el resumen de los rangos NVTX y
de los kernels.
""")

code("""
# nsys: como en el notebook 09 (si no viene con el CUDA Toolkit, nsight-systems-cli de NVIDIA).
import glob, shutil
NSYS = shutil.which("nsys") or next(iter(sorted(glob.glob("/usr/local/cuda*/bin/nsys") +
                                                glob.glob("/opt/nvidia/nsight-systems*/bin/nsys"))), None)
if NSYS is None:
    r = subprocess.run(\"\"\"set -e
apt-get install -y -qq gnupg > /dev/null
REL=$(. /etc/lsb-release; echo "$DISTRIB_RELEASE" | tr -d .)
echo "deb [trusted=yes] https://developer.download.nvidia.com/devtools/repos/ubuntu$REL/$(dpkg --print-architecture) /" > /etc/apt/sources.list.d/nvidia-devtools.list
apt-get update -qq > /dev/null
apt-get install -y -qq nsight-systems-cli > /dev/null\"\"\", shell=True, capture_output=True, text=True, executable="/bin/bash")
    if r.returncode != 0:
        raise RuntimeError("no se pudo instalar nsys:\\n" + r.stdout[-3000:] + r.stderr[-3000:])
    NSYS = shutil.which("nsys")
!{NSYS} --version
for name, clients in [("una_peticion", "1"), ("lote_16", "16")]:
    rep = f"{OUT_DIR}/nsys_{name}"
    r = subprocess.run([NSYS, "profile", "--force-overwrite", "true", "--trace", "cuda,nvtx,osrt", "-o", rep,
                        f"{B}/apps/tinyllm_server", "--weights", W, "--tokenizer", TOK, "--clients", clients,
                        "--requests", "1", "--max-batch", "16", "--tokens", "32", "--metrics-ms", "1000"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])
    print(f"################ {name}")
    for report in ["nvtx_sum", "cuda_gpu_kern_sum"]:
        s = subprocess.run([NSYS, "stats", "--report", report, "--format", "table", f"{rep}.nsys-rep"],
                           capture_output=True, text=True)
        lines = [l for l in s.stdout.splitlines() if l.strip()]
        print("\\n".join(lines[:22]))
print("\\n.nsys-rep en", OUT_DIR)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
