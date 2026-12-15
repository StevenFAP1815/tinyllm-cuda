"""Genera notebooks/09_engine_gpu.ipynb (sin salidas).

El notebook se edita aquí y se regenera; así los cambios se revisan como código Python y no como
JSON. Uso, desde la raíz del repositorio:

    python scripts/notebooks/make_nb09.py notebooks/09_engine_gpu.ipynb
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
# TinyLLM · 09 · Motor en GPU

Comprueba en la T4 las operaciones del motor en GPU. Crece con la etapa 4:

| Sección | Subetapa | Qué comprueba |
| --- | --- | --- |
| 1 | 4.1 | cada kernel naive contra su gemelo CPU, con la cota por elemento de ADR-024, en tamaños pequeños y en los del modelo (d = 1024, contexto 2048, K = 4096) |
| 2 | 4.1 | `compute-sanitizer` sobre las mismas pruebas: accesos fuera de rango, carreras en memoria compartida, barreras y lecturas sin inicializar |
| 3 | 4.2 | el motor completo (`GpuEngine`) contra `CpuEngine` en modelos diminutos, y `compute-sanitizer` sobre él |
| 4 | 4.2 | el motor GPU contra PyTorch con las 5 exportaciones: logits y 50 tokens greedy |
| 5 | 4.2, 4.3a, 4.3b | `bench_engine_gpu`: kernels naive frente a optimizados (4 versiones de la lineal de 1 a 256 filas, prefill y decode) |
| 6 | 4.3a, 4.3b | ncu: contadores de la lineal (coalescencia, DRAM, conflictos de banco, uso de las unidades FMA) y tiempo por kernel del prefill y el decode |

**Autocontenido.** Necesita un entorno con GPU (Entorno de ejecución → T4). Compila con
`-DUSE_CUDA=ON` y solo los objetivos que usa.
""")

code("""
REPO_URL   = "https://github.com/StevenFAP1815/tinyllm-cuda.git"
BRANCH     = "main"          # antes del merge: la rama del PR (P-008)
REPO_DIR   = "/content/tinyllm-cuda"
DRIVE_ROOT = "/content/drive/MyDrive/tinyllm"
EXPORT_DIR = f"{DRIVE_ROOT}/export"
NAMES = ["trained", "scale_512x6_c512", "scale_512x6_c512_w128", "scale_768x12_c1024", "scale_1024x12_c2048"]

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
!git config core.hooksPath .githooks
!git log --oneline -n 1
!nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
!nvcc --version | tail -n 2
""")

code("""
# Compilación con CUDA (Release, sm_75): las pruebas de los kernels y del motor en GPU, las de
# cuda_compat y del BPE en GPU (usan DeviceBuffer), tinyllm_generate y bench_engine_gpu.
TARGETS = "test_ops_gpu test_engine_gpu test_cuda_compat test_bpe_trainer tinyllm_generate bench_engine_gpu"
proc = subprocess.run("cmake -S . -B build-cuda -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /tmp/configure.log && "
                      f"cmake --build build-cuda -j --target {TARGETS}", shell=True, capture_output=True, text=True)
if proc.returncode != 0:   # mostrar el error del compilador, no solo el código de salida
    raise RuntimeError(proc.stdout[-4000:] + proc.stderr[-4000:])
TESTS = f"{REPO_DIR}/build-cuda/tests/unit"
GENERATE_APP = f"{REPO_DIR}/build-cuda/apps/tinyllm_generate"
BENCH_APP = f"{REPO_DIR}/build-cuda/bench/bench_engine_gpu"
print("listo:", TESTS)
""")

md("""
## 1. Kernels naive contra la CPU (4.1)

Cada prueba ejecuta un kernel y su gemelo de `ops_cpu.cpp` con las mismas entradas y exige, elemento
a elemento, |GPU − CPU| ≤ c · √k · ε · magnitud (ADR-024): k es el largo de la reducción
(`in` en la lineal, `d` en LayerNorm, `head_dim` + claves visibles en la atención), ε = 2⁻²³,
c = 8, y la magnitud es el tamaño de lo que se sumó (Σ|x·w| en la lineal), no el del resultado.
`embed` y `add` deben dar **exactamente** lo mismo (una sola suma por elemento en los dos lados).

Las diferencias vienen del orden de las sumas (reducciones en árbol en LayerNorm y la atención) y de
la FMA: nvcc convierte `acc += a * b` en una multiplicación y suma con un solo redondeo, que g++ no
usa. **Predicción:** errores de 1e-7 a 1e-5 en valor absoluto, y un margen error/cota de 0,001 a
0,1: el error real crece como √k con signos al azar y la cota ya lleva un factor 8.

Cada prueba imprime una línea `[cota]` con el error máximo y el cociente error/cota; la tabla las
reúne y se guarda en `results/raw/<sello>/ops_gpu/`.
""")

code("""
import datetime, re, time
import pandas as pd

STAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
OUT_DIR = f"{DRIVE_ROOT}/results/raw/{STAMP}/ops_gpu"
os.makedirs(OUT_DIR, exist_ok=True)
!nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee {OUT_DIR}/env.txt
!git log --oneline -n 1 | tee -a {OUT_DIR}/env.txt

proc = subprocess.run([f"{TESTS}/test_ops_gpu"], capture_output=True, text=True)
open(f"{OUT_DIR}/test_ops_gpu.log", "w").write(proc.stdout + proc.stderr)
print(proc.stdout.strip().splitlines()[-1])
if proc.returncode != 0:   # mostrar las pruebas que fallaron y su salida
    raise RuntimeError(proc.stdout[-6000:] + proc.stderr[-2000:])

pattern = re.compile(r"\\[cota\\] (.+?)\\s+(OK|FALLA): (\\d+)/(\\d+) .*max_abs=(\\S+) max_rel=(\\S+) .*error/cota máx=(\\S+)")
rows = [{"caso": m[1], "resultado": m[2], "fuera": int(m[3]), "elementos": int(m[4]),
         "error abs. máx.": float(m[5]), "error/cota máx.": float(m[7])}
        for m in pattern.finditer(proc.stdout)]
margins = pd.DataFrame(rows)
margins.to_csv(f"{OUT_DIR}/margins.csv", index=False)
pd.set_option("display.width", 200)
print(margins.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
assert (margins["resultado"] == "OK").all()
""")

md("""
Peor margen por operación: cuánto sobró de la cota en el caso más exigente. Un valor cercano a 1
diría que la cota está justa; uno de 0,01 deja 100 veces de holgura.
""")

code("""
margins["operación"] = margins["caso"].str.split().str[0]
summary = margins.groupby("operación", sort=False).agg(
    casos=("caso", "count"), error_abs_max=("error abs. máx.", "max"), error_sobre_cota_max=("error/cota máx.", "max"))
print(summary.to_string(float_format=lambda v: f"{v:.3g}"))
""")

code("""
# DeviceBuffer se movió a common/ en la 4.1: sus pruebas y las del BPE en GPU (que lo usa), en la T4.
for test, flt in [("test_cuda_compat", "*"), ("test_bpe_trainer", "*Gpu*")]:
    r = subprocess.run([f"{TESTS}/{test}", f"--gtest_filter={flt}"], capture_output=True, text=True)
    print(f"{test}: código {r.returncode} · {r.stdout.strip().splitlines()[-1]}")
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-4000:] + r.stderr[-2000:])
""")

md("""
## 2. compute-sanitizer (4.1)

Que las salidas coincidan no prueba que el kernel sea correcto: puede leer fuera de un arreglo y
tener suerte, o depender de que un warp termine antes que otro. `compute-sanitizer` instrumenta los
kernels reales y lo detecta. Cuatro herramientas:

| Herramienta | Qué busca | Por qué aquí |
| --- | --- | --- |
| `memcheck` | lecturas y escrituras fuera de rango o desalineadas | índices de fila, ventana y caché; el último bloque parcial |
| `racecheck` | carreras en memoria compartida (dos hilos, misma dirección, sin barrera entre medio) | las reducciones en árbol y las puntuaciones de la atención |
| `synccheck` | `__syncthreads` en código divergente | la regla de ADR-019: ningún hilo retorna antes de una barrera |
| `initcheck` | lecturas de memoria global nunca escrita | que cada kernel escriba todas sus salidas |

`memcheck` corre todas las pruebas, también las de tamaño real; las otras tres, solo las pequeñas
(`OpsGpu.*`), porque multiplican el tiempo de cada kernel por 10 a 100. Con `--error-exitcode 1`,
cualquier error hace fallar la celda.
""")

code("""
SANITIZER_RUNS = [("memcheck", "*"), ("racecheck", "OpsGpu.*"), ("synccheck", "OpsGpu.*"), ("initcheck", "OpsGpu.*")]
for tool, flt in SANITIZER_RUNS:
    t0 = time.perf_counter()
    r = subprocess.run(["compute-sanitizer", "--tool", tool, "--error-exitcode", "1", f"{TESTS}/test_ops_gpu",
                        f"--gtest_filter={flt}", "--gtest_brief=1"], capture_output=True, text=True)
    log = r.stdout + r.stderr
    open(f"{OUT_DIR}/{tool}.txt", "w").write(log)
    summary = [l for l in log.splitlines() if "ERROR SUMMARY" in l or "RACECHECK SUMMARY" in l]
    print(f"{tool:9s} ({flt}): código {r.returncode} · {time.perf_counter() - t0:.0f} s · {summary[-1] if summary else '(sin resumen)'}")
    if r.returncode != 0:   # mostrar los primeros errores, que dicen kernel, hilo y dirección
        raise RuntimeError(log[:6000])
""")

md("""
## 3. El motor completo contra la CPU (4.2)

`GpuEngine` encadena los kernels de la sección 1 en el forward completo, con los pesos y la caché KV
en la memoria de la GPU (ADR-025). `test_engine_gpu` lo compara con `CpuEngine` en modelos diminutos
con pesos aleatorios: prefill de varios largos y luego decode hasta llenar el contexto, con y sin
ventana. En cada paso los dos motores reciben **el mismo token** (el greedy de la CPU, *teacher
forcing*), para comparar logits y no depender de un casi empate. Tolerancia: 1e-3 absoluto, el
criterio de la validación contra PyTorch. Cada caso imprime una línea `[motor]` con su peor error.

Después, `memcheck` e `initcheck` sobre el motor: la caché K/V no se borra entre secuencias (solo se
leen las posiciones ya escritas), y `initcheck` confirma que ningún kernel lee una posición sin
escribir.
""")

code("""
r = subprocess.run([f"{TESTS}/test_engine_gpu"], capture_output=True, text=True)
open(f"{OUT_DIR}/test_engine_gpu.log", "w").write(r.stdout + r.stderr)
print("\\n".join(l for l in r.stdout.splitlines() if l.startswith("[motor]")))
print(r.stdout.strip().splitlines()[-1])
if r.returncode != 0:
    raise RuntimeError(r.stdout[-6000:] + r.stderr[-2000:])
for tool in ["memcheck", "initcheck"]:
    t0 = time.perf_counter()
    s = subprocess.run(["compute-sanitizer", "--tool", tool, "--error-exitcode", "1", f"{TESTS}/test_engine_gpu",
                        "--gtest_brief=1"], capture_output=True, text=True)
    log = s.stdout + s.stderr
    open(f"{OUT_DIR}/engine_{tool}.txt", "w").write(log)
    summary = [l for l in log.splitlines() if "ERROR SUMMARY" in l]
    print(f"{tool:9s} (motor): código {s.returncode} · {time.perf_counter() - t0:.0f} s · {summary[-1] if summary else '(sin resumen)'}")
    if s.returncode != 0:
        raise RuntimeError(log[:6000])
""")

md("""
## 4. Validación contra PyTorch (4.2)

La misma validación que la sección 2 del notebook 08, ahora con `tinyllm_generate --device gpu`:
para cada prompt de `reference.json` (1, 8, 32 y 128 tokens y el contexto completo), los logits de la
última posición y 50 tokens greedy con la caché KV en la GPU. Criterios:

- **Logits:** error absoluto máximo ≤ **1e-3**.
- **Greedy:** los mismos tokens que PyTorch; si difieren, se recalcula con PyTorch la diferencia entre
  los dos mejores logits en ese paso, y si es menor que la tolerancia es un casi empate, no un error.

**Predicción:** errores del mismo orden que la CPU en EXP-011 (peor 1,05e-5): la GPU suma en otro
orden y usa FMA, pero los dos están igual de cerca de PyTorch, que también suma en su propio orden.
Los tiempos de esta tabla son de una sola corrida (orientativos); los de la sección 5 son la medición.
""")

code("""
import json, sys
import numpy as np, torch
sys.path.insert(0, f"{REPO_DIR}/reference")
from model import Config, TinyLLM

TOLERANCE = 1e-3
VAL_DIR = f"{DRIVE_ROOT}/results/raw/{STAMP}/engine_gpu"
os.makedirs(VAL_DIR, exist_ok=True)

def parse_generate(path):
    lines, entries = open(path).read().splitlines(), []
    for i in range(0, len(lines), 4):
        head, logits, greedy, t = (l.split() for l in lines[i:i + 4])
        entries.append({"logits": np.array(logits[1:], dtype=np.float32), "greedy": [int(x) for x in greedy[1:]],
                        "prefill_ms": float(t[1]), "decode_ms": float(t[2])})
    return entries

def top2_margin(model, ids):
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]))
    top = torch.topk(logits[0, -1], 2).values
    return float(top[0] - top[1])

rows, outputs = [], {}
for name in NAMES:
    ref = json.load(open(f"{EXPORT_DIR}/{name}/reference.json"))
    prompts_file, out_file = f"/tmp/{name}.prompts", f"{VAL_DIR}/{name}.out"
    with open(prompts_file, "w") as f:
        for e in ref["entries"]:
            f.write(" ".join(map(str, e["prompt"])) + "\\n")
    t0 = time.perf_counter()
    proc = subprocess.run([GENERATE_APP, "--device", "gpu", "--weights", f"{EXPORT_DIR}/{name}/weights.bin",
                           "--prompts", prompts_file, "--out", out_file, "--tokens", "50"], capture_output=True, text=True)
    if proc.returncode != 0:   # mostrar el error del programa, no solo el código de salida
        raise RuntimeError(f"tinyllm_generate falló con {name} (código {proc.returncode}):\\n{proc.stderr}")
    print(f"{name}: {time.perf_counter() - t0:.0f} s")
    got = parse_generate(out_file)
    outputs[name] = got
    model = None
    for e, g in zip(ref["entries"], got):
        want = np.array(e["last_logits"], dtype=np.float32)
        abs_err = float(np.max(np.abs(g["logits"] - want)))
        same = next((i for i, (a, b) in enumerate(zip(g["greedy"], e["greedy"])) if a != b), None)
        margin = None
        if same is not None or len(g["greedy"]) != len(e["greedy"]):
            if model is None:
                ckpt = torch.load(f"{EXPORT_DIR}/{name}/model.pt", map_location="cpu")
                model = TinyLLM(Config(**ckpt["config"])).eval()
                model.load_state_dict(ckpt["model"])
            step = same if same is not None else min(len(g["greedy"]), len(e["greedy"]))
            margin = top2_margin(model, e["prompt"] + e["greedy"][:step])
        rows.append({"exportación": name, "prompt": len(e["prompt"]), "error abs. máx.": abs_err,
                     "error rel. (máx |logit|)": abs_err / float(np.max(np.abs(want))),
                     "greedy iguales": f"{same if same is not None else len(e['greedy'])}/{len(e['greedy'])}",
                     "primera diferencia": same, "margen top-2 (PyTorch)": margin,
                     "prefill ms": g["prefill_ms"], "decode ms/token": g["decode_ms"]})

df = pd.DataFrame(rows)
df.to_csv(f"{VAL_DIR}/validation.csv", index=False)
print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
logits_ok = df["error abs. máx."] <= TOLERANCE
greedy_ok = df["primera diferencia"].isna() | (df["margen top-2 (PyTorch)"] <= TOLERANCE)
print(f"\\nlogits dentro de {TOLERANCE:g}: {logits_ok.sum()}/{len(df)} · greedy igual o casi empate: {greedy_ok.sum()}/{len(df)}")
print(f"peor error absoluto: {df['error abs. máx.'].max():.3g} · peor relativo: {df['error rel. (máx |logit|)'].max():.3g}")
assert logits_ok.all() and greedy_ok.all(), df[~(logits_ok & greedy_ok)].to_string()
""")

code("""
# La demo en la GPU: texto libre con el tokenizer.
!{GENERATE_APP} --device gpu --weights {EXPORT_DIR}/trained/weights.bin \\
    --tokenizer {DRIVE_ROOT}/data/tokenizer/quijote-1024.bpe --text "En un lugar de la Mancha" --tokens 60
""")

md("""
## 5. Medición: kernels naive frente a optimizados (4.2, 4.3a, 4.3b)

`bench_engine_gpu` mide con eventos CUDA (mediana de 10 corridas tras 3 de calentamiento), todas
las versiones en la misma sesión:

- **la lineal aislada** con las formas de `bench_engine_cpu` y de 1 a 256 filas, solo el kernel:
  naive (un hilo por salida, 4.1), warp por salida (4.3a), mosaicos de 32 × 32 (`tiled`) y
  mosaicos de 64 × 64 con 4 × 4 salidas por hilo (`tiled4x4`, 4.3b);
- **prefill y decode de punta a punta** con el motor naive (`GPU-naive`) y el optimizado
  (`GPU-opt`): el modelo entrenado (prefill de 256; decode de 32 pasos tras 128 tokens) y el de
  154 M (prefill de 64; decode de 8 pasos tras 128), las formas de EXP-012, EXP-014 y EXP-016.

**Predicción de los mosaicos (escrita antes de medir, ADR-028).** EXP-017 mostró que, con 256
filas y d = 1024, el warp por salida lee W 295 veces desde la DRAM (W no cabe en L2) y rinde
135 GFLOP/s. Un mosaico de 64 filas lee W 256 / 64 = 4 veces, y cada valor en memoria compartida
sirve a 32 o 64 salidas.
- *qkv de d = 1024, 256 filas:* de 12,0 ms (warp) a **3–5 ms** con `tiled` y **0,8–1,6 ms** con
  `tiled4x4` (1–2 TFLOP/s, 12–25 % del pico de 8,1).
- *Desde cuántas filas ganan los mosaicos al warp:* **8–16**; con 1 fila, un mosaico de 64 filas
  desperdicia 63 de cada 64 cálculos.
- *Prefill del entrenado (256 tokens):* de 9,82 a **5–7 ms**; la atención (~4 ms) pasa a mandar.
- *Prefill del 154 M (64 tokens):* de 138 a **12–25 ms**. Riesgo: un solo mosaico de filas, y la
  fc2 de d = 1024 lanza solo 16 bloques para 40 SM.
- *Decode:* sin cambios (1 fila: sigue el warp por salida).

""")

code("""
BENCH_DIR = f"{DRIVE_ROOT}/results/raw/{STAMP}/engine_gpu_bench"
cmd = [BENCH_APP, "--out", BENCH_DIR,
       "--weights", f"{EXPORT_DIR}/trained/weights.bin", "--name", "trained",
       "--prefill", "256", "--decode-from", "128", "--decode", "32",
       "--weights", f"{EXPORT_DIR}/scale_1024x12_c2048/weights.bin", "--name", "scale_1024x12_c2048",
       "--prefill", "64", "--decode-from", "128", "--decode", "8"]
proc = subprocess.run(cmd, capture_output=True, text=True)
open(f"{BENCH_DIR}/stdout.txt", "w").write(proc.stdout) if os.path.isdir(BENCH_DIR) else None
if proc.returncode != 0:   # mostrar el error del programa, no solo el código de salida
    raise RuntimeError(f"bench_engine_gpu falló (código {proc.returncode}):\\n{proc.stderr}")
print(next((l for l in proc.stdout.splitlines() if l.startswith("caché L2")), "caché L2: (no informada)"))
b = pd.read_csv(f"{BENCH_DIR}/engine_gpu.csv")
b["caso"] = b["config"].str.replace(r";runs=\\d+", "", regex=True)

lin = b[b.benchmark == "linear"].pivot_table(index="caso", columns="impl", values="median_ms", sort=False)
versions = [c for c in ["GPU-naive", "GPU-warp", "GPU-tiled", "GPU-tiled4x4"] if c in lin]
lin["mejor"] = lin[versions].idxmin(axis=1).str.replace("GPU-", "")
lin["mejor / warp ×"] = lin["GPU-warp"] / lin[versions].min(axis=1)
print("Lineal aislada (ms; mejor / warp × = cuántas veces más rápida que el warp por salida es la mejor):")
print(lin.to_string(float_format=lambda v: f"{v:.4g}"))

e2e = b[b.benchmark != "linear"].pivot_table(index=["benchmark", "caso"], columns="impl", values="median_ms", sort=False)
e2e["opt ×"] = e2e["GPU-naive"] / e2e["GPU-opt"]
print("\\nDe punta a punta (ms; decode por token):")
print(e2e.to_string(float_format=lambda v: f"{v:.4g}"))
lin.to_csv(f"{BENCH_DIR}/linear_summary.csv")   # las tablas impresas, para el informe
e2e.to_csv(f"{BENCH_DIR}/end_to_end_summary.csv")
print("\\nresultados en", BENCH_DIR)
""")

md("""
**Mosaicos frente al warp por salida, según las filas.** Una línea por forma: por encima de 1,
`tiled4x4` gana al warp por salida. Donde las líneas cruzan el 1 está el umbral de `gpu::linear`
(`linear_uses_tiles`: 16 filas si W no cabe en la L2 y 128 si cabe, ADR-028).
""")

code("""
import matplotlib.pyplot as plt
lin2 = b[b.benchmark == "linear"].copy()
lin2["forma"] = lin2["config"].str.split(";").str[0]
pv = lin2.pivot_table(index=["forma", "size"], columns="impl", values="median_ms").reset_index()
pv["x"] = pv["GPU-warp"] / pv["GPU-tiled4x4"]
fig, ax = plt.subplots(figsize=(7, 4))
for forma, g in pv.groupby("forma", sort=False):
    ax.plot(g["size"], g["x"], marker="o", label=forma)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.axhline(1, color="gray", lw=1, ls="--")
ax.set_xlabel("filas"); ax.set_ylabel("warp / tiled4x4 (×)"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{BENCH_DIR}/linear_tiled_vs_warp.png", dpi=150); plt.show()
cross = pv[pv["x"] > 1].groupby("forma", sort=False)["size"].min()
print("menos filas con las que tiled4x4 gana al warp, por forma:"); print(cross.to_string())
""")

md("""
## 6. ncu: qué limita a cada kernel (4.3a, 4.3b)

Los tiempos dicen cuánto; **ncu** (Nsight Compute) dice por qué: lee los contadores de hardware de
cada kernel. Dos preguntas:

**6.1 La lineal por dentro**, las 4 versiones con 1 y 256 filas (una ejecución de cada una).
Métricas:

| Métrica | Qué dice |
| --- | --- |
| `gpu__time_duration.sum` | duración del kernel |
| `sm__cycles_active.avg` / `sm__cycles_elapsed.avg` | fracción del tiempo en que un SM promedio tuvo trabajo |
| `sm__warps_active.avg.pct_of_peak_sustained_active` | ocupación lograda: warps activos sobre el máximo (32) |
| `l1tex__t_sectors…ld.sum` / `l1tex__t_requests…ld.sum` | sectores por pedido de un warp (4 = coalescente con floats) |
| `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct` | bytes usados de cada sector traído |
| `dram__bytes_read.sum`, `dram__throughput…pct` | bytes leídos de la DRAM y su % del pico |
| `lts__t_sector_hit_rate.pct` | aciertos en la caché L2 |
| `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` | lecturas de memoria compartida repetidas por conflictos de banco |
| `sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active` | % del tiempo en que las unidades FMA trabajan (cerca del pico = limitado por cálculo) |

GFLOP/s se calcula con la duración: 2 · filas · in · out operaciones.

**Hipótesis de la 4.3b (escritas antes de medir).** Naive y warp ya se midieron en EXP-017.
- *tiled4x4, qkv de d = 1024, 256 filas:* DRAM de 3,7 GB (warp) a **~50–100 MB**, y las unidades FMA
  pasan de casi nada a **más del 30 %** del tiempo.
- *tiled frente a tiled4x4:* tiled hace 2 lecturas de memoria compartida por FMA y tiled4x4 media
  (8 por 16): tiled4x4 más rápida con FMA más ocupadas.
- *Conflictos de banco:* cerca de 0 en las dos, por el relleno de las matrices compartidas.
- *Con 1 fila:* los mosaicos pierden contra el warp (calculan 63 filas vacías de cada 64).

ncu repite cada kernel varias veces para leer todos los contadores, así que sus duraciones no son
las del bench; `--clock-control none` deja los relojes como en el bench (por defecto ncu los fija
en su frecuencia base).
""")

code("""
NCU_DIR = f"{DRIVE_ROOT}/results/raw/{STAMP}/ncu"
os.makedirs(NCU_DIR, exist_ok=True)
!ncu --version | tail -n 1 | tee {NCU_DIR}/ncu_version.txt

METRICS = ["gpu__time_duration.sum", "sm__cycles_active.avg", "sm__cycles_elapsed.avg",
           "sm__warps_active.avg.pct_of_peak_sustained_active",
           "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
           "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct",
           "dram__bytes_read.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed",
           "lts__t_sector_hit_rate.pct", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
           "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"]

def run_ncu(metrics, args, extra=()):
    # Si una métrica no existe en esta versión de ncu, se informa, se quita y se reintenta.
    metrics = list(metrics)
    while True:
        cmd = ["ncu", "--csv", "--clock-control", "none", "--metrics", ",".join(metrics), *extra, BENCH_APP, *args]
        r = subprocess.run(cmd, capture_output=True, text=True)
        errors = [l for l in (r.stdout + r.stderr).splitlines() if "==ERROR==" in l]
        missing = [m for m in metrics if any(m in l for l in errors)]
        if r.returncode == 0 or not missing:
            break
        print("métrica no disponible, se quita:", missing[0]); metrics.remove(missing[0])
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-4000:] + r.stderr[-4000:])
    lines = r.stdout.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith('"ID"'))
    import io
    return pd.read_csv(io.StringIO("\\n".join(lines[start:])))

# Una corrida por (forma, filas, versión), en el orden en que bench_engine_gpu las lanza.
SHAPES = {"qkv d256": (256, 768), "fc1 d256": (256, 1024), "fc2 d256": (1024, 256),
          "qkv d1024": (1024, 3072), "fc2 d1024": (4096, 1024), "o d1024": (1024, 1024)}   # (in, out)
ROWS, VERSIONS = [1, 256], ["naive", "warp", "tiled", "tiled4x4"]
raw = run_ncu(METRICS, ["--out", "/tmp/ncu_lin", "--warmup", "0", "--runs", "1", "--rows", "1,256"],
              extra=["--kernel-name", "regex:linear"])
raw.to_csv(f"{NCU_DIR}/linear_raw.csv", index=False)
labels = [(s, r, v) for s in SHAPES for r in ROWS for v in VERSIONS]
ids = sorted(raw["ID"].unique())
assert len(ids) == len(labels), (len(ids), len(labels))
val = raw.assign(Metric_Value=pd.to_numeric(raw["Metric Value"].astype(str).str.replace(",", ""), errors="coerce"))
wide = val.pivot_table(index="ID", columns="Metric Name", values="Metric_Value")
wide.index = pd.MultiIndex.from_tuples([labels[ids.index(i)] for i in wide.index], names=["forma", "filas", "versión"])
t = pd.DataFrame(index=wide.index)
col = lambda m: wide[m] if m in wide else float("nan")
t["µs"] = col("gpu__time_duration.sum") / 1e3
t["SM activo %"] = 100 * col("sm__cycles_active.avg") / col("sm__cycles_elapsed.avg")
t["ocupación %"] = col("sm__warps_active.avg.pct_of_peak_sustained_active")
t["sectores/pedido"] = col("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum") / col("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")
t["B útiles/sector %"] = col("smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct")
t["DRAM MB"] = col("dram__bytes_read.sum") / 1e6
t["DRAM % pico"] = col("dram__throughput.avg.pct_of_peak_sustained_elapsed")
t["L2 aciertos %"] = col("lts__t_sector_hit_rate.pct")
t["conflictos de banco"] = col("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum")
t["FMA % activo"] = col("sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active")
flops = [2.0 * r * SHAPES[s][0] * SHAPES[s][1] for s, r, v in t.index]
t["GFLOP/s"] = [f / (us * 1e3) for f, us in zip(flops, t["µs"])]
t.to_csv(f"{NCU_DIR}/linear_metrics.csv")
pd.set_option("display.width", 250)
print(t.to_string(float_format=lambda v: f"{v:.3g}"))
""")

md("""
**6.2 Tiempo por kernel** del prefill y del decode, con los kernels naive y los optimizados:
`bench_engine_gpu --profile` deja una sola corrida de la fase entre `cudaProfilerStart` y
`cudaProfilerStop`, y `ncu --profile-from-start off` mide solo esa región, con una sola métrica
(la duración) para que cada kernel se ejecute una vez, y `--cache-control none`: por defecto ncu vacía
las cachés antes de cada kernel, y en la cadena del motor cada kernel lee lo que el anterior dejó en
L2 (P-013). La suma por tipo de kernel dice qué
optimizar después; la diferencia con el tiempo del bench es lo que no es kernel (lanzar, copiar,
el argmax en el host).

Casos: el modelo entrenado (prefill de 256, decode de 32 pasos tras 128), el de 154 M (prefill de
64, decode de 8 tras 128) y el de 154 M con un prefill largo (1024 tokens), donde la atención crece
con el cuadrado del largo: decide si la atención fusionada (4.3c) vale la pena.
""")

code("""
import re
CASES = [("trained", "trained", ["--prefill", "256", "--decode-from", "128", "--decode", "32"], ["prefill", "decode"]),
         ("154M", "scale_1024x12_c2048", ["--prefill", "64", "--decode-from", "128", "--decode", "8"], ["prefill", "decode"]),
         ("154M largo", "scale_1024x12_c2048", ["--prefill", "1024"], ["prefill"])]
STEPS = {"trained": 32, "154M": 8}   # pasos de decode de cada caso
CLOCK = "gpc__cycles_elapsed.avg.per_second"   # reloj durante cada kernel (P-013)

def to_mhz(value, unit):
    unit = str(unit).lower()
    scale = {"ghz": 1e3, "cycle/nsecond": 1e3, "mhz": 1.0, "cycle/usecond": 1.0, "khz": 1e-3,
             "hz": 1e-6, "cycle/second": 1e-6}
    return value * scale.get(unit, float("nan"))

rows, clocks = [], []
for label, export, opts, phases in CASES:
    for phase in phases:
        for kernels in ["naive", "optimized"]:
            args = ["--out", "/tmp/ncu_prof", "--profile", phase, "--kernels", kernels,
                    "--weights", f"{EXPORT_DIR}/{export}/weights.bin", "--name", label, *opts]
            t0 = time.perf_counter()
            raw = run_ncu(["gpu__time_duration.sum", CLOCK], args,
                          extra=["--profile-from-start", "off", "--cache-control", "none"])
            raw.to_csv(f"{NCU_DIR}/kernels_{label.replace(' ', '_')}_{phase}_{kernels}.csv", index=False)
            value = pd.to_numeric(raw["Metric Value"].astype(str).str.replace(",", ""), errors="coerce")
            clk = raw[raw["Metric Name"] == CLOCK]
            if len(clk):
                mhz = [to_mhz(v, u) for v, u in zip(value[clk.index], clk["Metric Unit"])]
                clocks.append({"caso": label, "fase": phase, "kernels": kernels,
                               "reloj mediano MHz": pd.Series(mhz).median(), "reloj mínimo MHz": min(mhz)})
            raw = raw[raw["Metric Name"] == "gpu__time_duration.sum"]
            value = value[raw.index]
            name = raw["Kernel Name"].str.replace(r"\\(.*", "", regex=True).str.split("::").str[-1]
            dur = value / 1e6
            for k, ms in dur.groupby(name).sum().items():
                rows.append({"caso": label, "fase": phase, "kernels": kernels, "kernel": k, "ms": ms,
                             "lanzamientos": int((name == k).sum())})
            print(f"{label} {phase} {kernels}: {len(raw)} kernels · {time.perf_counter() - t0:.0f} s")
per_kernel = pd.DataFrame(rows)
summary = []
if clocks:   # P-013: reloj de la GPU mientras ncu mide (la T4 llega a 1590 MHz)
    clock_table = pd.DataFrame(clocks)
    clock_table.to_csv(f"{NCU_DIR}/ncu_clocks.csv", index=False)
    print("\\nReloj durante los kernels medidos por ncu (P-013):")
    print(clock_table.to_string(index=False, float_format=lambda v: f"{v:.0f}"))
per_kernel.to_csv(f"{NCU_DIR}/per_kernel.csv", index=False)
for (label, phase), g in per_kernel.groupby(["caso", "fase"], sort=False):
    pv = g.pivot_table(index="kernel", columns="kernels", values="ms", aggfunc="sum").fillna(0)
    for k in ["naive", "optimized"]:
        pv[f"% {k}"] = 100 * pv[k] / pv[k].sum()
    pv = pv.sort_values("naive", ascending=False)
    print(f"\\n== {label}, {phase} (ms de kernel, suma de la corrida; el decode suma todos sus pasos)")
    print(pv.to_string(float_format=lambda v: f"{v:.3g}"))
    print("total:", {k: round(pv[k].sum(), 3) for k in ["naive", "optimized"]})
    summary.append(f"== {label}, {phase}\\n" + pv.to_string(float_format=lambda v: f"{v:.3g}"))
with open(f"{NCU_DIR}/per_kernel_summary.txt", "w") as f:   # con `with`: sin imprimir el número de caracteres
    f.write("\\n\\n".join(summary))
""")

md("""
**¿Cuadran ncu y el bench?** El tiempo de los kernels de una fase no puede superar al de la fase
entera medida por el bench (sección 5), que además incluye las copias y el costo de lanzar. Si la
suma lo supera, ncu está midiendo otra cosa que el bench (P-013) y las proporciones de arriba no
son confiables. El caso de 1024 tokens no tiene medición del bench y no se compara.
""")

code("""
bench = pd.read_csv(f"{BENCH_DIR}/engine_gpu.csv")
bench["caso"] = bench["config"].str.replace(r";runs=\\d+", "", regex=True)
BENCH_CASE = {("trained", "prefill"): "model=trained;tokens=256",
              ("trained", "decode"): "model=trained;from=128;steps=32",
              ("154M", "prefill"): "model=scale_1024x12_c2048;tokens=64",
              ("154M", "decode"): "model=scale_1024x12_c2048;from=128;steps=8"}
IMPL = {"naive": "GPU-naive", "optimized": "GPU-opt"}
checks = []
for (label, phase, kernels), g in per_kernel.groupby(["caso", "fase", "kernels"], sort=False):
    key = BENCH_CASE.get((label, phase))
    row = bench[(bench.benchmark == phase) & (bench.caso == key) & (bench.impl == IMPL[kernels])]
    if key is None or row.empty:
        continue
    kernels_ms = g["ms"].sum() / (STEPS[label] if phase == "decode" else 1)   # el bench da el decode por token
    bench_ms = row["median_ms"].iloc[0]
    checks.append({"caso": label, "fase": phase, "kernels": kernels, "kernels ms": kernels_ms,
                   "bench ms": bench_ms, "kernels / bench %": 100 * kernels_ms / bench_ms})
chk = pd.DataFrame(checks)
chk.to_csv(f"{NCU_DIR}/ncu_vs_bench.csv", index=False)
print(chk.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
over = chk[chk["kernels / bench %"] > 100]
if over.empty:
    print("\\nOK: en todas las fases, la suma de los kernels cabe en el tiempo del bench.")
else:
    print(f"\\nAVISO: en {len(over)} fase(s) la suma de los kernels supera al bench: "
          "ncu no mide lo mismo que el bench (P-013); no usar estas proporciones.")
""")
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
