"""Genera notebooks/13_demo.ipynb (sin salidas).

Uso, desde la raíz del repositorio:

    python scripts/notebooks/make_nb13.py notebooks/13_demo.ipynb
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
# TinyLLM · 13 · Demo del servidor

El servidor atiende a varios clientes a la vez con el modelo entrenado en la T4 y muestra sus
métricas mientras trabaja.

- **Clientes:** 8 hilos envían 4 prompts cada uno al mismo tiempo: 32 peticiones que piden entre
  20 y 200 tokens, como usuarios que esperan respuestas de distinto largo.
- **Servidor:** un único hilo planificador es dueño del motor y de la GPU. Admite peticiones de la
  cola entre pasos y, en cada paso de decode, avanza a la vez todas las secuencias activas (lote
  máximo 4). Cuando una petición termina, su lugar se ocupa en el paso siguiente con otra de la
  cola, sin esperar a que terminen las demás del lote: es el *batching continuo* (ADR-032).
- **Métricas en vivo:** otro hilo imprime cada 50 ms las peticiones en cola, en curso y
  terminadas, los tokens generados y el **lote medio**, es decir, cuántas peticiones comparten
  cada paso de decode. Un lote medio cercano a 4 indica que la GPU atiende 4 peticiones por paso,
  no una detrás de otra.
- **Al final:** el texto de cada petición, una tabla con la espera en cola, el primer token y el
  tiempo total de cada una, los tokens/s y la comprobación de que cada petición recibió
  exactamente una respuesta.

La sección 2 repite la misma carga con el motor de la CPU, para comparar.

**Autocontenido.** Entorno con GPU (T4). Unos 3 minutos, casi todo de compilación.
""")

code("""
REPO_URL   = "https://github.com/StevenFAP1815/tinyllm-cuda.git"
BRANCH     = "main"
REPO_DIR   = "/content/tinyllm-cuda"
DRIVE_ROOT = "/content/drive/MyDrive/tinyllm"

from google.colab import drive
drive.mount("/content/drive")

import os, subprocess
if os.path.isdir(f"{REPO_DIR}/.git"):
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "reset", "--hard", f"origin/{BRANCH}"], check=True)
else:
    subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, REPO_DIR], check=True)
%cd {REPO_DIR}
!git log --oneline -n 1
!nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

proc = subprocess.run("cmake -S . -B build-cuda -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /tmp/configure.log && "
                      "cmake --build build-cuda -j --target tinyllm_server", shell=True, capture_output=True, text=True)
if proc.returncode != 0:   # mostrar el error del compilador, no solo el código de salida
    raise RuntimeError(proc.stdout[-4000:] + proc.stderr[-4000:])
SERVER = f"{REPO_DIR}/build-cuda/apps/tinyllm_server"
WEIGHTS = f"{DRIVE_ROOT}/export/trained/weights.bin"
TOKENIZER = f"{DRIVE_ROOT}/data/tokenizer/quijote-1024.bpe"


def run_live(*args):
    \"\"\"Ejecuta el servidor e imprime cada línea en cuanto sale, para ver las métricas en vivo.\"\"\"
    cmd = ["stdbuf", "-oL", SERVER, "--weights", WEIGHTS, "--tokenizer", TOKENIZER, *args]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
    if p.returncode != 0:
        raise RuntimeError(f"tinyllm_server terminó con código {p.returncode}")


print("listo")
""")

md("""
## 1. Servidor en la GPU

Al principio hay 28 peticiones en cola y 4 en curso. En la tabla final, la columna `cola ms` de cada
petición coincide con el `total ms` de la que dejó libre su lugar: las cortas terminan antes y las
nuevas entran mientras las largas siguen generando. Al final quedan menos de 4 activas, y el lote
medio baja un poco de 4.
""")

code("""
run_live("--device", "gpu", "--clients", "8", "--requests", "4", "--max-batch", "4",
         "--tokens-min", "20", "--tokens", "200", "--metrics-ms", "50")
""")

md("""
## 2. La misma carga en la CPU

El mismo servidor con el motor de la CPU (1 hilo). El código del servidor no cambia: solo el motor
que recibe cada paso del lote.
""")

code("""
run_live("--device", "cpu", "--clients", "8", "--requests", "4", "--max-batch", "4",
         "--tokens-min", "20", "--tokens", "200", "--metrics-ms", "1000")
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
