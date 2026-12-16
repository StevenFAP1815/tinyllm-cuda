"""Genera notebooks/10_sampling.ipynb (sin salidas).

Uso, desde la raíz del repositorio:

    python scripts/notebooks/make_nb10.py notebooks/10_sampling.ipynb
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
# TinyLLM · 10 · Muestreo (etapa 5)

Comprueba en la T4 el muestreo del siguiente token (greedy, temperatura, top-k y top-p, ADR-031):

| Sección | Qué comprueba |
| --- | --- |
| 1 | pruebas de CPU y GPU (el kernel contra su gemelo CPU) y `compute-sanitizer` sobre el kernel |
| 2 | `bench_sampling`: CPU frente a GPU (solo el kernel, y con las copias), de 1 a 64 filas |
| 3 | PyTorch, escenario S5 del marcador (top-p 0,9, vocabulario 1024, lote 1 y 64) |
| 4 | demo: el mismo texto con la misma semilla en CPU y en GPU |

**Autocontenido.** Entorno con GPU (T4).
""")

code("""
REPO_URL   = "https://github.com/StevenFAP1815/tinyllm-cuda.git"
BRANCH     = "etapa-5/muestreo"   # antes del merge: la rama del PR (P-008)
REPO_DIR   = "/content/tinyllm-cuda"
DRIVE_ROOT = "/content/drive/MyDrive/tinyllm"
EXPORT_DIR = f"{DRIVE_ROOT}/export"

from google.colab import drive
drive.mount("/content/drive")

import os, subprocess, datetime, time
if os.path.isdir(f"{REPO_DIR}/.git"):
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "reset", "--hard", f"origin/{BRANCH}"], check=True)
else:
    subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, REPO_DIR], check=True)
%cd {REPO_DIR}
!git log --oneline -n 1
!nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

TARGETS = "test_sampling test_sampling_gpu bench_sampling tinyllm_generate"
proc = subprocess.run("cmake -S . -B build-cuda -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /tmp/configure.log && "
                      f"cmake --build build-cuda -j --target {TARGETS}", shell=True, capture_output=True, text=True)
if proc.returncode != 0:   # mostrar el error del compilador, no solo el código de salida
    raise RuntimeError(proc.stdout[-4000:] + proc.stderr[-4000:])
B = f"{REPO_DIR}/build-cuda"
STAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
OUT_DIR = f"{DRIVE_ROOT}/results/raw/{STAMP}/sampling"
os.makedirs(OUT_DIR, exist_ok=True)
print("listo ·", OUT_DIR)
""")

md("""
## 1. Pruebas y compute-sanitizer

El kernel debe elegir el mismo token que la CPU; solo se acepta otro si el sorteo cae a menos de un
redondeo de un límite (la GPU suma la masa acumulada por trozos). Cada caso imprime cuántas filas
cayeron en un límite: **predicción, 0** (con 64 filas, la probabilidad de caer a 1e-6 de un límite
es del orden de 1e-4). El orden bitónico y el scan usan memoria compartida con barreras: racecheck y
synccheck lo revisan.
""")

code("""
for test in ["test_sampling", "test_sampling_gpu"]:
    r = subprocess.run([f"{B}/tests/unit/{test}"], capture_output=True, text=True)
    open(f"{OUT_DIR}/{test}.log", "w").write(r.stdout + r.stderr)
    print(f"{test}: código {r.returncode} · {r.stdout.strip().splitlines()[-1]}")
    print("\\n".join(l for l in r.stdout.splitlines() if l.startswith("[sample]")))
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-6000:] + r.stderr[-2000:])

for tool in ["memcheck", "racecheck", "synccheck", "initcheck"]:
    r = subprocess.run(["compute-sanitizer", "--tool", tool, "--error-exitcode", "1",
                        f"{B}/tests/unit/test_sampling_gpu", "--gtest_brief=1"], capture_output=True, text=True)
    log = r.stdout + r.stderr
    open(f"{OUT_DIR}/{tool}.txt", "w").write(log)
    summary = [l for l in log.splitlines() if "ERROR SUMMARY" in l or "RACECHECK SUMMARY" in l]
    print(f"{tool:9s}: código {r.returncode} · {summary[-1] if summary else '(sin resumen)'}")
    if r.returncode != 0:
        raise RuntimeError(log[:6000])
""")

md("""
## 2. CPU frente a GPU

**Predicción (escrita antes de medir).** Con 1024 logits por fila, la CPU ordena ~10 000
comparaciones por fila: ~30–60 µs con top-p, ~1 µs en greedy. La GPU lanza un bloque por fila; con
una sola fila casi todo es costo fijo (lanzar, 55 barreras del orden bitónico): ~20–40 µs, así que
**con 1 fila la GPU apenas gana o pierde, y con 64 filas gana 10× o más** (64 bloques en 40 SM). En
greedy, la CPU gana con pocas filas. Con copias, subir 64 × 1024 floats (256 KB) agrega ~20–40 µs.
""")

code("""
import pandas as pd
pd.set_option("display.width", 200)
r = subprocess.run([f"{B}/bench/bench_sampling", "--out", OUT_DIR, "--rows", "1,4,16,64"], capture_output=True, text=True)
print(r.stdout)
if r.returncode != 0:
    raise RuntimeError(r.stderr)
s = pd.read_csv(f"{OUT_DIR}/sampling.csv")
s["caso"] = s["config"].str.extract(r"case=([^;]+)")[0]
t = s.pivot_table(index=["caso", "size"], columns="impl", values="median_ms", sort=False) * 1e3   # µs
t = t[["CPU-seq", "GPU", "GPU+copia"]]
t["GPU / CPU ×"] = t["CPU-seq"] / t["GPU"]
t["GPU+copia / CPU ×"] = t["CPU-seq"] / t["GPU+copia"]
t.index.names = ["caso", "filas"]
print("Mediana en µs (× > 1: la GPU es más rápida)")
print(t.to_string(float_format=lambda v: f"{v:.3g}"))
t.to_csv(f"{OUT_DIR}/sampling_summary.csv")
""")

md("""
## 3. PyTorch (escenario S5)

`reference/bench_torch.py --only S5`: top-p 0,9 sobre un lote de filas de logits con `torch.sort`,
`cumsum` y `multinomial`, en la GPU (eager y `torch.compile`) y en la CPU con 2 hilos.
""")

code("""
rows = []
for device, extra in [("cuda", []), ("cpu", ["--threads", "2", "--no-compile"])]:
    csv_path = f"{OUT_DIR}/torch_s5_{device}.csv"
    r = subprocess.run(["python", "reference/bench_torch.py", "--only", "S5", "--device", device, "--csv", csv_path, *extra],
                       capture_output=True, text=True)
    print(r.stdout[-2000:])
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    rows.append(pd.read_csv(csv_path).assign(device=device))
torch_s5 = pd.concat(rows)
print(torch_s5.to_string(index=False))
""")

code("""
# Marcador S5: nuestro mejor tiempo (top-p 0,9, solo el kernel) frente a Torch-GPU.
ours = s[(s.caso == "top-p 0.9") & (s.impl == "GPU") & (s["size"].isin([1, 64]))].set_index("size")["median_ms"]
print("nuestro GPU (ms):", ours.to_dict())
print("Comparar con las filas 'eager' y 'compiled' de cuda de la tabla de PyTorch: Torch-GPU / nuestro > 1 = ganamos.")
""")

md("""
## 4. Demo: misma semilla, mismo texto en CPU y en GPU
""")

code("""
TOK = f"{DRIVE_ROOT}/data/tokenizer/quijote-1024.bpe"
W = f"{EXPORT_DIR}/trained/weights.bin"
common = ["--weights", W, "--tokenizer", TOK, "--text", "En un lugar de la Mancha", "--tokens", "60"]
for label, extra in [("greedy", []),
                     ("T 0,8 · top-k 40 · top-p 0,9 · semilla 1, CPU", ["--temperature", "0.8", "--top-k", "40", "--top-p", "0.9", "--seed", "1"]),
                     ("T 0,8 · top-k 40 · top-p 0,9 · semilla 1, GPU", ["--temperature", "0.8", "--top-k", "40", "--top-p", "0.9", "--seed", "1", "--device", "gpu"]),
                     ("T 0,8 · top-k 40 · top-p 0,9 · semilla 2, GPU", ["--temperature", "0.8", "--top-k", "40", "--top-p", "0.9", "--seed", "2", "--device", "gpu"])]:
    r = subprocess.run([f"{B}/apps/tinyllm_generate", *common, *extra], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr)
    print(f"== {label}\\n{r.stdout}")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
