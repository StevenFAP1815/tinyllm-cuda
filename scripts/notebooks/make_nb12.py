"""Genera notebooks/12_benchmarks.ipynb (sin salidas).

Uso, desde la raíz del repositorio:

    python scripts/notebooks/make_nb12.py notebooks/12_benchmarks.ipynb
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
# TinyLLM · 12 · Benchmarks del informe (etapa 7)

Todas las mediciones del informe en **una sola sesión de Colab** (CPU y GPU en la misma máquina,
ADR-016): así las tablas se pueden comparar entre sí. Cada número es la mediana de 10 corridas tras
un calentamiento (los casos más lentos de CPU-seq usan menos corridas y lo dicen en el CSV); la GPU
se mide con eventos CUDA y la CPU con `steady_clock` (ADR-009).

| Sección | Qué mide |
| --- | --- |
| 0 | entorno (GPU, driver, CUDA, CPU) |
| 1 | corrección en esta misma sesión: motor GPU contra PyTorch y encode CPU-mt/GPU |
| 2 | cada operación por separado, de 1 a 2048 filas: CPU-seq, CPU-mt, GPU y GPU con copias (punto de cruce) |
| 3 | la lineal: dónde conviene pasar del warp por salida a los mosaicos (recalibra ADR-028) |
| 4 | prefill de 32 a 2048 tokens y decode según el contexto, con y sin caché, con y sin ventana |
| 5 | tokenizer: entrenar 256/512/768 fusiones y codificar el corpus (CPU-seq, CPU-mt, GPU, Hugging Face) |
| 6 | servidor: lotes 1/4/16/64, latencia con 1/4/16 clientes, atomic frente a mutex |
| 7 | marcador S1–S7 contra PyTorch (eager y `torch.compile`) |
| 8 | perfilado con nsys (P-013, línea de tiempo del servidor) y roofline |
| 9 | gráficas para el informe |

**Autocontenido.** Entorno con GPU (T4). Unos 45–60 minutos; los resultados quedan en Drive
(`results/raw/<sello>/bench`) a medida que se miden.
""")

code("""
REPO_URL   = "https://github.com/StevenFAP1815/tinyllm-cuda.git"
BRANCH     = "etapa-7/benchmarking"   # antes del merge: la rama del PR (P-008)
REPO_DIR   = "/content/tinyllm-cuda"
DRIVE_ROOT = "/content/drive/MyDrive/tinyllm"
EXPORT_DIR = f"{DRIVE_ROOT}/export"

from google.colab import drive
drive.mount("/content/drive")

import os, re, io, subprocess, datetime, json, time
if os.path.isdir(f"{REPO_DIR}/.git"):
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "checkout", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "reset", "--hard", f"origin/{BRANCH}"], check=True)
else:
    subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, REPO_DIR], check=True)
%cd {REPO_DIR}
!git log --oneline -n 1

TARGETS = ("bench_ops bench_tokenizer bench_engine_cpu bench_engine_gpu bench_sampling bench_server "
           "tinyllm_generate tinyllm_server test_tokenizer")
proc = subprocess.run("cmake -S . -B build-cuda -DUSE_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /tmp/configure.log && "
                      f"cmake --build build-cuda -j --target {TARGETS}", shell=True, capture_output=True, text=True)
if proc.returncode != 0:   # mostrar el error del compilador, no solo el código de salida
    raise RuntimeError(proc.stdout[-4000:] + proc.stderr[-4000:])
B = f"{REPO_DIR}/build-cuda"
STAMP = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
OUT = f"{DRIVE_ROOT}/results/raw/{STAMP}/bench"
FIG = f"{OUT}/figures"
os.makedirs(FIG, exist_ok=True)
W = {name: f"{EXPORT_DIR}/{name}/weights.bin" for name in
     ["trained", "scale_512x6_c512", "scale_512x6_c512_w128", "scale_1024x12_c2048"]}
TOK = f"{DRIVE_ROOT}/data/tokenizer/quijote-1024.bpe"
CORPUS = f"{DRIVE_ROOT}/data/corpus/train.txt"

import pandas as pd
pd.set_option("display.width", 250)
fmt = lambda v: f"{v:.4g}"

def run(args, name):
    \"\"\"Ejecuta un programa, guarda su salida en OUT/<name>.log y muestra stderr si falla.\"\"\"
    t0 = time.perf_counter()
    r = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    open(f"{OUT}/{name}.log", "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"{name}: código {r.returncode}\\n{r.stdout[-3000:]}\\n{r.stderr[-3000:]}")
    print(f"[{name}: {time.perf_counter() - t0:.0f} s]")
    return r.stdout

def cfg(series, key, cast=int):
    \"\"\"Extrae key=valor de la columna config de los CSV.\"\"\"
    return series.str.extract(rf"(?:^|;){key}=([^;]+)")[0].map(cast)
print("listo ·", OUT)
""")

md("""
## 0. Entorno

Cada tabla del informe va con la máquina en la que se midió. Además, cada programa deja su
`*.env.json` junto a su CSV.
""")

code("""
env = subprocess.run(\"\"\"nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,clocks.max.mem --format=csv,noheader
nvcc --version | tail -2
lscpu | grep -E 'Model name|^CPU\\\\(s\\\\)|Thread|Core|L3'
nproc
python -c "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda)"
\"\"\", shell=True, capture_output=True, text=True).stdout
open(f"{OUT}/environment.txt", "w").write(env)
print(env)
try:
    import tokenizers
except ImportError:   # Hugging Face tokenizers: solo como referencia del escenario S6
    !pip install -q tokenizers
    import tokenizers
print("tokenizers", tokenizers.__version__)
""")

md("""
## 1. Corrección en esta sesión

Una comparación de tiempos solo vale si las dos partes calculan lo mismo. Antes de medir:

- **Motor GPU contra PyTorch** (como la sección 4 del notebook 09) con el modelo entrenado y el de
  154 M: logits de la última posición con error ≤ 1e-3 y los mismos 50 tokens greedy (o un casi
  empate en el primer token distinto).
- **encode CPU-mt y GPU** contra `encode` en la GPU real (las pruebas `*Encode*`).
""")

code("""
r = subprocess.run([f"{B}/tests/unit/test_tokenizer", "--gtest_filter=*Encode*"], capture_output=True, text=True)
print(r.stdout.strip().splitlines()[-1])
if r.returncode != 0:
    raise RuntimeError(r.stdout[-4000:] + r.stderr[-2000:])

import sys, numpy as np, torch
sys.path.insert(0, f"{REPO_DIR}/reference")
from model import Config, TinyLLM

def parse_generate(path):
    lines, entries = open(path).read().splitlines(), []
    for i in range(0, len(lines), 4):
        head, logits, greedy, t = (l.split() for l in lines[i:i + 4])
        entries.append({"logits": np.array(logits[1:], dtype=np.float32), "greedy": [int(x) for x in greedy[1:]]})
    return entries

def top2_margin(model, ids):
    with torch.no_grad():
        logits, _ = model(torch.tensor([ids]))
    top = torch.topk(logits[0, -1], 2).values
    return float(top[0] - top[1])

rows = []
for name in ["trained", "scale_1024x12_c2048"]:
    ref = json.load(open(f"{EXPORT_DIR}/{name}/reference.json"))
    prompts, out = f"/tmp/{name}.prompts", f"{OUT}/validation_{name}.out"
    with open(prompts, "w") as f:
        for e in ref["entries"]:
            f.write(" ".join(map(str, e["prompt"])) + "\\n")
    run([f"{B}/apps/tinyllm_generate", "--device", "gpu", "--weights", W[name], "--prompts", prompts, "--out", out,
         "--tokens", "50"], f"validation_{name}")
    model = None
    for e, g in zip(ref["entries"], parse_generate(out)):
        err = float(np.max(np.abs(g["logits"] - np.array(e["last_logits"], dtype=np.float32))))
        diff = next((i for i, (a, b) in enumerate(zip(g["greedy"], e["greedy"])) if a != b), None)
        margin = None
        if diff is not None:
            if model is None:
                ckpt = torch.load(f"{EXPORT_DIR}/{name}/model.pt", map_location="cpu")
                model = TinyLLM(Config(**ckpt["config"])).eval()
                model.load_state_dict(ckpt["model"])
            margin = top2_margin(model, e["prompt"] + e["greedy"][:diff])
        rows.append({"modelo": name, "prompt": len(e["prompt"]), "error abs. máx.": err,
                     "primer greedy distinto": diff, "margen top-2": margin})
val = pd.DataFrame(rows)
val.to_csv(f"{OUT}/validation.csv", index=False)
print(val.to_string(index=False, float_format=fmt))
ok = (val["error abs. máx."] <= 1e-3) & (val["primer greedy distinto"].isna() | (val["margen top-2"] <= 1e-3))
print(f"\\nOK {ok.sum()}/{len(val)} · peor error {val['error abs. máx.'].max():.3g}")
assert ok.all()
""")

md("""
## 2. Cada operación por separado (medición 1)

`bench_ops` mide cada operación con las formas del modelo de 154 M (d = 1024, 16 cabezas de 64)
para 1, 16, 64, 256, 512, 1024 y 2048 filas (1 = un paso de decode, 2048 = un prefill de todo el
contexto): CPU-seq, CPU-mt (2 hilos; solo la lineal y la atención tienen versión multihilo), el
kernel solo y el kernel con las copias por PCIe de las activaciones (los pesos ya están en la GPU,
como en el motor). `bench_sampling` hace lo mismo con el muestreo.

**Predicción (escrita antes de medir).**
- *LayerNorm, GELU y convolución* hacen ~10 operaciones por dato: con 1 fila la CPU tarda ~1–5 µs
  y la GPU con copias ~20–30 µs (dos copias de ~10 µs de latencia). **Con copias, la GPU cruza a
  la CPU entre 64 y 256 filas**; sin copias, desde 16.
- *Lineal:* aun con 1 fila hay 12–16 MB de pesos que leer: la CPU tarda ~2–5 ms y la GPU
  ~60–80 µs. **La GPU gana desde 1 fila, también con copias** (las activaciones son pocos KB).
- *Atención:* con pocas filas hay muy poco trabajo (la CPU gana); **cruce entre 16 y 64 filas**.
  Con 2048 filas, la ventana de 128 hace ~8× menos trabajo que la causal completa (128 frente a
  ~1024 claves por consulta en promedio): **5–8× más rápida**.
""")

code("""
print(run([f"{B}/bench/bench_ops", "--out", f"{OUT}/ops", "--threads", "2"], "bench_ops"))
print(run([f"{B}/bench/bench_sampling", "--out", f"{OUT}/sampling", "--rows", "1,4,16,64,256"], "bench_sampling")[-1500:])
""")

code("""
ops = pd.read_csv(f"{OUT}/ops/ops.csv")
sam = pd.read_csv(f"{OUT}/sampling/sampling.csv")
sam = sam[sam.config.str.contains("case=top-p 0.9;")].assign(benchmark="sampling_top-p")
both = pd.concat([ops, sam])
t = both.pivot_table(index=["benchmark", "size"], columns="impl", values="median_ms")
t = t[[c for c in ["CPU-seq", "CPU-mt", "GPU", "GPU+copia"] if c in t.columns]]
t.to_csv(f"{OUT}/ops_table.csv")
print("ms (mediana)\\n" + t.to_string(float_format=fmt))

def crossing(g, col):
    cpu = g[["CPU-seq", "CPU-mt"]].min(axis=1) if "CPU-mt" in g and g["CPU-mt"].notna().any() else g["CPU-seq"]
    wins = (g[col] < cpu).values
    sizes = g.index.get_level_values("size")
    for i in range(len(wins)):   # el primer tamaño desde el que la GPU gana siempre
        if wins[i:].all():
            return int(sizes[i])
    return None
cross = pd.DataFrame({op: {"GPU (kernel) gana desde": crossing(g, "GPU"), "GPU+copia gana desde": crossing(g, "GPU+copia"),
                           "CPU / GPU con 1 fila": g["CPU-seq"].iloc[0] / g["GPU"].iloc[0],
                           "mejor CPU / GPU, máx. filas": g[["CPU-seq", "CPU-mt"]].min(axis=1).iloc[-1] / g["GPU"].iloc[-1]
                                                          if "CPU-mt" in g else g["CPU-seq"].iloc[-1] / g["GPU"].iloc[-1]}
                      for op, g in t.groupby(level=0)}).T
cross.to_csv(f"{OUT}/ops_crossing.csv")
print("\\nPuntos de cruce (filas)\\n" + cross.to_string(float_format=fmt))
""")

md("""
## 3. La lineal: ¿dónde conviene pasar a los mosaicos? (recalibra ADR-028)

Desde EXP-022 la lineal por warp agrupa los warps de una misma salida: lee W una sola vez para
todas las filas. La regla de ADR-028 (mosaicos desde 16 filas si W no cabe en la mitad de la L2,
desde 128 si cabe) se midió con el orden anterior, que releía W por cada fila. En el servidor, el
paso de 16 filas del 154 M costaba 4,5× el de 4 justo cuando entran los mosaicos.

**Predicción.** Ahora el warp cuesta casi lo mismo con 1 que con 16–32 filas (limitado por leer W),
así que **el cruce con `tiled4x4` sube de 16 a 32–64 filas** en las formas de d = 1024. En el
servidor, el paso de 16 filas del 154 M debería costar ~1,5× el de 4, no 4,5×.
""")

code("""
print(run([f"{B}/bench/bench_engine_gpu", "--out", f"{OUT}/linear", "--linear", "warp,tiled4x4",
           "--rows", "1,2,4,8,12,16,24,32,48,64,96,128,192,256"], "linear_sweep")[-600:])
lin = pd.read_csv(f"{OUT}/linear/engine_gpu.csv")
lin = lin[lin.benchmark == "linear"].copy()
lin["forma"] = lin.config.str.split(";").str[0]
lt = lin.pivot_table(index=["forma", "size"], columns="impl", values="median_ms")
lt["warp / tiled4x4"] = lt["GPU-warp"] / lt["GPU-tiled4x4"]
lt.to_csv(f"{OUT}/linear_table.csv")
print(lt.to_string(float_format=fmt))
print("\\nMosaicos más rápidos desde (filas):")
for forma, g in lt.groupby(level=0):
    faster = g["warp / tiled4x4"].values > 1
    sizes = g.index.get_level_values("size")
    first = next((int(sizes[i]) for i in range(len(faster)) if faster[i:].all()), None)
    print(f"  {forma:10s} {first}")

print(run([f"{B}/bench/bench_server", "--weights", W["scale_1024x12_c2048"], "--out", f"{OUT}/server_154M",
           "--sections", "batch", "--batches", "1,4,8,16,32"], "server_154M_batch"))
""")

md("""
## 4. Prefill y decode (mediciones 2 y 3)

- **GPU** (`bench_engine_gpu`, naive y optimizado): el entrenado (prefill 32/128/256; decode tras
  1/32/128/224 tokens), los dos modelos de 512 × 6 con y sin ventana de 128 (prefill 32/128/512;
  decode tras 1/128/256/480) y el de 154 M (prefill 32/128/512/2048; decode tras 1/512/1024/2040).
- **CPU** (`bench_engine_cpu`, 1 y 2 hilos): el entrenado y el de 154 M hasta 512 tokens (un prefill
  de 2048 tokens del 154 M en CPU-seq tarda minutos; con 3 corridas).
- **Sin caché KV**, generar el token n+1 exige recalcular el prompt entero: cuesta un prefill de n
  tokens por token. Esa columna sale de las mismas mediciones de prefill.

**Predicción.** Decode con caché casi plano con el contexto en el entrenado (~0,43 ms), y en el
154 M de ~3,2 ms con 1 token de contexto a ~4,3 ms con 2040 (la atención split-K crece poco). Sin
caché, el costo por token crece con n: con 2048 tokens del 154 M, **~100× más** que con caché. La
ventana de 128 no cambia el decode con menos de 128 tokens y lo abarata poco después (en el 512 × 6
la atención es una parte chica del paso).
""")

code("""
gpu_models = ["--weights", W["trained"], "--name", "trained", "--prefill", "32,128,256", "--decode-from", "1,32,128,224", "--decode", "32",
              "--weights", W["scale_512x6_c512"], "--name", "512x6", "--prefill", "32,128,512", "--decode-from", "1,128,256,480", "--decode", "32",
              "--weights", W["scale_512x6_c512_w128"], "--name", "512x6-w128", "--prefill", "32,128,512", "--decode-from", "1,128,256,480", "--decode", "32",
              "--weights", W["scale_1024x12_c2048"], "--name", "154M", "--prefill", "32,128,512,2048", "--decode-from", "1,512,1024,2040", "--decode", "8"]
print(run([f"{B}/bench/bench_engine_gpu", "--out", f"{OUT}/engine_gpu", "--skip-linear", "1", *gpu_models], "engine_gpu"))
""")

code("""
cpu_models = ["--weights", W["trained"], "--name", "trained", "--prefill", "32,128,256", "--decode-from", "1,128,224", "--decode", "16",
              "--weights", W["scale_1024x12_c2048"], "--name", "154M", "--prefill", "32,128,512", "--decode-from", "1,128", "--decode", "4",
              "--warmup", "1", "--runs", "3"]
print(run([f"{B}/bench/bench_engine_cpu", "--out", f"{OUT}/engine_cpu", "--skip-linear", "1", "--threads", "1,2", *cpu_models], "engine_cpu"))
""")

code("""
eng = pd.concat([pd.read_csv(f"{OUT}/engine_gpu/engine_gpu.csv"), pd.read_csv(f"{OUT}/engine_cpu/engine_cpu.csv")])
eng["modelo"] = cfg(eng.config, "model", str)
pre = eng[eng.benchmark == "prefill"].assign(tokens=lambda d: cfg(d.config, "tokens"))
dec = eng[eng.benchmark == "decode"].assign(contexto=lambda d: cfg(d.config, "from"))
pt = pre.pivot_table(index=["modelo", "tokens"], columns="impl", values="median_ms")
pt = pt[[c for c in ["CPU-seq", "CPU-mt", "GPU-naive", "GPU-opt"] if c in pt]]
pt["CPU-mt / GPU-opt"] = pt["CPU-mt"] / pt["GPU-opt"]
pt.to_csv(f"{OUT}/prefill_table.csv")
print("Prefill (ms hasta el primer token)\\n" + pt.to_string(float_format=fmt))
dt = dec.pivot_table(index=["modelo", "contexto"], columns="impl", values="median_ms")
dt = dt[[c for c in ["CPU-seq", "CPU-mt", "GPU-naive", "GPU-opt"] if c in dt]]
dt.to_csv(f"{OUT}/decode_table.csv")
print("\\nDecode con caché KV (ms por token, según el contexto)\\n" + dt.to_string(float_format=fmt))

# Sin caché: el token n+1 cuesta un prefill de n tokens (GPU-opt).
nc = pre[pre.impl == "GPU-opt"].set_index(["modelo", "tokens"])["median_ms"].rename("sin caché (prefill de n)")
withc = dec[dec.impl == "GPU-opt"].set_index(["modelo", "contexto"])["median_ms"]
rows = []
for (m, n), v in nc.items():
    near = withc.loc[m] if m in withc.index.get_level_values(0) else None
    if near is None:
        continue
    ctx = min(near.index, key=lambda c: abs(c - n))   # el contexto medido más cercano
    rows.append({"modelo": m, "n": n, "con caché (ms/token)": near[ctx], "contexto usado": ctx,
                 "sin caché (ms/token)": v, "sin / con": v / near[ctx]})
kv = pd.DataFrame(rows)
kv.to_csv(f"{OUT}/kv_cache_table.csv", index=False)
print("\\nCon y sin caché KV (GPU-opt)\\n" + kv.to_string(index=False, float_format=fmt))
""")

md("""
## 5. Tokenizer (medición 5 y escenario S6)

`bench_tokenizer`: entrenar 256, 512 y 768 fusiones sobre todo el corpus (CPU-seq con 3 corridas)
y codificar los primeros 16 KB, 128 KB, 1 MB y todo el corpus con el tokenizer de 768 fusiones.
`encode_mt` parte el texto donde ninguna fusión puede cruzar y `encode_gpu` aplica las fusiones en
orden de rango con los kernels del entrenamiento (ADR-033). Referencia: los tokenizers de Hugging
Face (BPE en Rust, multihilo, con pretokenización por bytes) vía `bench_torch.py --only S6`.

**Predicción.** Entrenar: la GPU ~30–40× más rápida que CPU-seq con 768 fusiones (EXP-006: 147 ms
frente a 5,3 s). Codificar: el montículo de CPU-seq hace O(n log n) y la GPU O(fusiones · n) en
paralelo; con todo el corpus (1,9 MB, 768 fusiones) la GPU hace ~1 500 M de comprobaciones en
~3 000 lanzamientos: **~40–80 ms, del orden de CPU-seq** (~100–300 ms) y sin ventaja clara; con
16 KB la GPU pierde por los lanzamientos. CPU-mt con 2 vCPU (1 núcleo físico): ~1×.
""")

code("""
print(run([f"{B}/bench/bench_tokenizer", "--corpus", CORPUS, "--out", f"{OUT}/tokenizer", "--threads", "2"], "bench_tokenizer"))
print(run(["python", "reference/bench_torch.py", "--only", "S6", "--device", "cpu", "--corpus", CORPUS,
           "--csv", f"{OUT}/torch_s6.csv"], "torch_s6"))
tk = pd.read_csv(f"{OUT}/tokenizer/tokenizer.csv")
tt = tk.pivot_table(index=["benchmark", "size"], columns="impl", values="median_ms")
tt["CPU-seq / GPU"] = tt["CPU-seq"] / tt["GPU"]
tt.to_csv(f"{OUT}/tokenizer_table.csv")
print(tt.to_string(float_format=fmt))
""")

md("""
## 6. Servidor (mediciones 4 y 6)

Como en el notebook 11, ahora en la misma sesión que el resto: decode en lote (1/4/16/64) en GPU
y CPU-mt (2 hilos), latencia p50/p95 con 1/4/16 clientes y atomic frente a mutex.

**Predicción.** Los números del notebook 11 (EXP-022) con ±10 %: entrenado GPU ~2 100 tokens/s con
lote 1 y ~32 000 con 64; 16 clientes ~37 ms por petición de 32 tokens.
""")

code("""
print(run([f"{B}/bench/bench_server", "--weights", W["trained"], "--out", f"{OUT}/server_gpu", "--device", "gpu"], "server_gpu"))
print(run([f"{B}/bench/bench_server", "--weights", W["trained"], "--out", f"{OUT}/server_cpu", "--device", "cpu",
           "--threads", "2", "--steps", "8", "--requests", "3", "--sections", "batch,clients"], "server_cpu"))
srv = []
for dev in ["gpu", "cpu"]:
    s = pd.read_csv(f"{OUT}/server_{dev}/server-{dev}.csv")
    s = s[s.benchmark == "server_batch"].copy()
    s["tokens/s"] = s["size"] * 1000 / s["median_ms"]
    s["KV MB"] = cfg(s.config, "kv_bytes", float) / 2**20
    srv.append(s.assign(device=dev))
srv = pd.concat(srv)
print(srv.pivot_table(index="size", columns="device", values=["median_ms", "tokens/s", "KV MB"]).to_string(float_format=fmt))
lat = pd.concat([pd.read_csv(f"{OUT}/server_{d}/server-{d}-latency.csv") for d in ["gpu", "cpu"]])
print("\\n" + lat.to_string(index=False, float_format=fmt))
m = pd.read_csv(f"{OUT}/server_gpu/server-gpu.csv")
m = m[m.benchmark == "metrics_update"].pivot_table(index="size", columns="impl", values="median_ms") * 1e6
print("\\nns por actualización de una métrica\\n" + m.rename_axis("hilos").to_string(float_format=fmt))
""")

md("""
## 7. Marcador S1–S7 contra PyTorch

Mismo modelo, mismos pesos, FP32 y la misma T4. Lo nuestro:

| Escenario | De dónde sale |
| --- | --- |
| S1 decode del entrenado (lote 1, contexto 32 y 256, con muestreo) | `bench_server --sections batch`: un paso de `BatchEngine::decode` con top-k 40 + top-p 0,9, prompts de 24 y 240 tokens + 16 pasos |
| S2 decode del 154 M (lote 1 y 16, contexto 2048) | igual, prompt de 2040 tokens + 8 pasos |
| S3 prefill del 154 M (512 y 2048 tokens) | sección 4 |
| S4 atención sola (N = 512–2048, causal y ventana 128) | sección 2 (`attention`, `attention_w128`) |
| S5 top-p 0,9 (lote 1 y 64) | sección 2 (`bench_sampling`) |
| S6 entrenar 768 fusiones | sección 5 |
| S7 16 clientes, prompt 64, 64 tokens | `bench_server --sections clients` (tokens/s) |

PyTorch: `reference/bench_torch.py` en la GPU (eager y `torch.compile`) y en la CPU con 2 hilos
(solo S1, S4, S5 y S7: S2 y S3 del 154 M tardarían horas en CPU). **Cociente = Torch-GPU / nuestro**
(> 1: el nuestro es más rápido; en S7, tokens/s nuestro / Torch).

**Predicción.** Ganamos donde PyTorch paga el despacho desde Python por cada kernel con poco trabajo:
**S1 (2–4×), S5 (5–7×, EXP-021) y S7**. Perdemos donde manda cuBLAS/FlashAttention con mucho
trabajo: **S3 (0,3–0,6×) y S4 causal**. S2 con lote 16 depende de la lineal en lote (sección 3).
""")

code("""
S1 = [("s1_ctx32", ["--prompt", "24", "--steps", "16"]), ("s1_ctx256", ["--prompt", "240", "--steps", "16"])]
for name, extra in S1:
    run([f"{B}/bench/bench_server", "--weights", W["trained"], "--out", f"{OUT}/{name}", "--sections", "batch",
         "--batches", "1", *extra], name)
run([f"{B}/bench/bench_server", "--weights", W["scale_1024x12_c2048"], "--out", f"{OUT}/s2", "--sections", "batch",
     "--batches", "1,16", "--prompt", "2040", "--steps", "8", "--warmup", "1"], "s2")
run([f"{B}/bench/bench_server", "--weights", W["trained"], "--out", f"{OUT}/s7", "--sections", "clients",
     "--clients", "16", "--prompt", "64", "--tokens", "64", "--requests", "4"], "s7")

TORCH = ["python", "reference/bench_torch.py", "--trained", f"{EXPORT_DIR}/trained/model.pt"]
print(run([*TORCH, "--scale", f"{EXPORT_DIR}/scale_1024x12_c2048/model.pt", "--device", "cuda",
           "--csv", f"{OUT}/torch_gpu.csv"], "torch_gpu"))
print(run([*TORCH, "--device", "cpu", "--threads", "2", "--no-compile", "--only", "S1,S4,S5,S7", "--runs", "5",
           "--csv", f"{OUT}/torch_cpu.csv"], "torch_cpu"))
""")

code("""
def batch_ms(path, size):
    s = pd.read_csv(path)
    return s[(s.benchmark == "server_batch") & (s["size"] == size)]["median_ms"].iloc[0]
def get(df, bench, impl, **keys):
    d = df[(df.benchmark == bench) & (df.impl == impl)]
    for k, v in keys.items():
        d = d[cfg(d.config, k, type(v)) == v] if k != "size" else d[d["size"] == v]
    return d["median_ms"].iloc[0]
eng_gpu = pd.read_csv(f"{OUT}/engine_gpu/engine_gpu.csv")
s7 = pd.read_csv(f"{OUT}/s7/server-gpu-latency.csv")["tokens_per_s"].iloc[0]
ours = {("S1", "batch 1, context 32"): batch_ms(f"{OUT}/s1_ctx32/server-gpu.csv", 1),
        ("S1", "batch 1, context 256"): batch_ms(f"{OUT}/s1_ctx256/server-gpu.csv", 1),
        ("S2", "batch 1, context 2048"): batch_ms(f"{OUT}/s2/server-gpu.csv", 1),
        ("S2", "batch 16, context 2048"): batch_ms(f"{OUT}/s2/server-gpu.csv", 16),
        ("S3", "prompt 512"): get(eng_gpu, "prefill", "GPU-opt", model="154M", tokens=512),
        ("S3", "prompt 2048"): get(eng_gpu, "prefill", "GPU-opt", model="154M", tokens=2048),
        ("S6", "HF tokenizers BPE, vocab 1024"): get(tk, "train", "GPU", size=768),
        ("S7", "16 clients, prompt 64, 64 new tokens"): s7}
for n in [512, 1024, 2048]:
    ours[("S4", f"N {n}, full causal")] = get(ops, "attention", "GPU", size=n)
    ours[("S4", f"N {n}, window 128")] = get(ops, "attention_w128", "GPU", size=n)
samp = pd.read_csv(f"{OUT}/sampling/sampling.csv")
for b in [1, 64]:
    ours[("S5", f"top-p 0.9, vocab 1024, batch {b}")] = get(samp[samp.config.str.contains("case=top-p 0.9;")], "sampling", "GPU", size=b)

torch_rows = pd.concat([pd.read_csv(f"{OUT}/torch_gpu.csv").assign(dev="GPU"), pd.read_csv(f"{OUT}/torch_cpu.csv").assign(dev="CPU"),
                        pd.read_csv(f"{OUT}/torch_s6.csv").assign(dev="CPU")])
torch_rows["col"] = "Torch-" + torch_rows["dev"] + "-" + torch_rows["mode"]
torch_rows["key"] = torch_rows["case"].str.replace(r", [0-9.]+ MB$", "", regex=True)
tp = torch_rows.pivot_table(index=["scenario", "key"], columns="col", values="median", aggfunc="first")
board = pd.DataFrame([{"escenario": s, "caso": c, "nuestro (GPU)": v} for (s, c), v in ours.items()]).set_index(["escenario", "caso"])
board = board.join(tp.rename_axis(["escenario", "caso"]))
higher_better = board.index.get_level_values(0) == "S7"
for col, label in [("Torch-GPU-eager", "Torch-GPU / nuestro"), ("Torch-GPU-compiled", "Torch-compiled / nuestro"),
                   ("Torch-CPU-cpu", "Torch-CPU / nuestro"), ("Torch-CPU-eager", "Torch-CPU / nuestro")]:
    if col in board:
        ratio = board[col] / board["nuestro (GPU)"]
        board[label] = ratio.where(~higher_better, 1 / ratio).combine_first(board.get(label, ratio))
board.to_csv(f"{OUT}/scoreboard.csv")
print("Marcador (ms; S7 en tokens/s). Cociente > 1: el nuestro es más rápido.\\n")
print(board.to_string(float_format=fmt))
""")

md("""
## 8. Perfilado

**a) ¿Cuadran nsys y el bench? (cierra P-013).** Desde EXP-020, `--profile` calienta 0,5 s antes de
la región perfilada, para que la T4 ya tenga el reloj alto. Se perfila el prefill y el decode del
entrenado y del 154 M (kernels optimizados) y se compara la suma de los kernels con el bench de la
sección 4. **Predicción:** ≤ 100 % en todas las fases.

**b) Línea de tiempo del servidor:** 1 petición y un lote de 16, con la proporción del tiempo de la
GPU en kernels, copias y huecos (sin trabajo). **Predicción:** con 1 petición, huecos ~40–60 % (la
GPU espera al host entre pasos: muestreo, bajar el token, lanzar ~90 kernels); con 16, menos huecos.

**c) Roofline** con los datos de la sección 2: intensidad aritmética = FLOP / bytes mínimos, frente a
los techos de la T4 (8,1 TFLOP/s FP32; 320 GB/s teóricos, ~230 medidos en EXP-001).
""")

code("""
import glob, shutil
NSYS = shutil.which("nsys") or next(iter(sorted(glob.glob("/usr/local/cuda*/bin/nsys") +
                                                glob.glob("/opt/nvidia/nsight-systems*/bin/nsys"))), None)
if NSYS is None:   # nsight-systems-cli del repositorio de NVIDIA (método de su documentación)
    r = subprocess.run(\"\"\"set -e
apt-get install -y -qq gnupg > /dev/null
REL=$(. /etc/lsb-release; echo "$DISTRIB_RELEASE" | tr -d .)
echo "deb [trusted=yes] https://developer.download.nvidia.com/devtools/repos/ubuntu$REL/$(dpkg --print-architecture) /" > /etc/apt/sources.list.d/nvidia-devtools.list
apt-get update -qq > /dev/null
apt-get install -y -qq nsight-systems-cli > /dev/null\"\"\", shell=True, capture_output=True, text=True, executable="/bin/bash")
    if r.returncode != 0:
        raise RuntimeError("no se pudo instalar nsys:\\n" + r.stdout[-3000:] + r.stderr[-3000:])
    NSYS = shutil.which("nsys")
NSYS_DIR = f"{OUT}/nsys"
os.makedirs(NSYS_DIR, exist_ok=True)
print(subprocess.run([NSYS, "--version"], capture_output=True, text=True).stdout.strip())

def nsys_report(rep, names):
    # --force-export: en Drive, la base SQLite de un informe anterior puede parecer más vieja que el
    # .nsys-rep y nsys se niega a usarla. El nombre del informe cambió entre versiones de nsys.
    for name in names:
        r = subprocess.run([NSYS, "stats", "--force-export=true", "--report", name, "--format", "csv", "--output", "-", rep],
                           capture_output=True, text=True)
        lines = r.stdout.splitlines()
        start = next((i for i, l in enumerate(lines) if l.startswith(('"Time', 'Time', '"Start', 'Start'))), None)
        if r.returncode == 0 and start is not None:
            return pd.read_csv(io.StringIO("\\n".join(lines[start:])))
    raise RuntimeError(f"nsys stats {names} falló:\\n{r.stdout[-2000:]}{r.stderr[-2000:]}")

CASES = [("trained", W["trained"], ["--prefill", "256", "--decode-from", "128", "--decode", "32"], 32,
          {"prefill": "model=trained;tokens=256", "decode": "model=trained;from=128;steps=32"}),
         ("154M", W["scale_1024x12_c2048"], ["--prefill", "512", "--decode-from", "1024", "--decode", "8"], 8,
          {"prefill": "model=154M;tokens=512", "decode": "model=154M;from=1024;steps=8"})]
bench = eng_gpu[eng_gpu.impl == "GPU-opt"].copy()
bench["caso"] = bench.config.str.replace(r";runs=\\d+", "", regex=True)
checks = []
for label, weights, opts, steps, keys in CASES:
    for phase in ["prefill", "decode"]:
        rep = f"{NSYS_DIR}/{label}_{phase}"
        r = subprocess.run([NSYS, "profile", "--trace=cuda,nvtx", "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                            "--force-overwrite=true", "-o", rep, f"{B}/bench/bench_engine_gpu", "--out", "/tmp/prof",
                            "--profile", phase, "--kernels", "optimized", "--weights", weights, "--name", label, *opts],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])
        k = nsys_report(f"{rep}.nsys-rep", ["cuda_gpu_kern_sum", "gpukernsum"])
        total = k[next(c for c in k.columns if c.startswith("Total Time"))].sum() / 1e6
        kernels_ms = total / (steps if phase == "decode" else 1)
        bench_ms = bench[(bench.benchmark == phase) & (bench.caso == keys[phase])]["median_ms"].iloc[0]
        checks.append({"caso": label, "fase": phase, "kernels ms": kernels_ms, "bench ms": bench_ms,
                       "kernels / bench %": 100 * kernels_ms / bench_ms})
chk = pd.DataFrame(checks)
chk.to_csv(f"{NSYS_DIR}/nsys_vs_bench.csv", index=False)
print(chk.to_string(index=False, float_format=fmt))
print("\\nOK: los kernels caben en el bench (P-013 cerrado)." if (chk["kernels / bench %"] <= 100).all()
      else "\\nAVISO: alguna fase supera al bench.")
""")

code("""
# b) Servidor: kernels, copias y huecos de la GPU entre el primer y el último trabajo.
tl = []
for name, clients in [("una_peticion", "1"), ("lote_16", "16")]:
    rep = f"{NSYS_DIR}/server_{name}"
    r = subprocess.run([NSYS, "profile", "--force-overwrite", "true", "--trace", "cuda,nvtx,osrt", "-o", rep,
                        f"{B}/apps/tinyllm_server", "--weights", W["trained"], "--tokenizer", TOK, "--clients", clients,
                        "--requests", "1", "--max-batch", "16", "--tokens", "32", "--metrics-ms", "1000"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])
    g = nsys_report(f"{rep}.nsys-rep", ["cuda_gpu_trace", "gputrace"])
    start, dur = g["Start (ns)"], g["Duration (ns)"]
    is_copy = g["Name"].astype(str).str.contains(r"\\[CUDA mem", regex=True)
    span = (start + dur).max() - start.min()
    k_ns, c_ns = dur[~is_copy].sum(), dur[is_copy].sum()
    tl.append({"caso": name, "ventana ms": span / 1e6, "kernels %": 100 * k_ns / span, "copias %": 100 * c_ns / span,
               "huecos %": 100 * (span - k_ns - c_ns) / span, "kernels": int((~is_copy).sum()), "copias": int(is_copy.sum())})
    nv = nsys_report(f"{rep}.nsys-rep", ["nvtx_sum"])
    nv.to_csv(f"{rep}_nvtx.csv", index=False)
tl = pd.DataFrame(tl)
tl.to_csv(f"{NSYS_DIR}/server_timeline.csv", index=False)
print(tl.to_string(index=False, float_format=fmt))
print("\\n.nsys-rep en", NSYS_DIR)
""")

md("""
## 9. Gráficas

Escalas logarítmicas (los tamaños abarcan órdenes de magnitud), barras de p25–p75 para la
dispersión y un color fijo por implementación en todas las figuras. Quedan en `FIG` como PNG.
""")

code("""
import matplotlib.pyplot as plt
import numpy as np
COLORS = {"CPU-seq": "#257de0", "CPU-mt": "#f47230", "GPU": "#00b894", "GPU-opt": "#00b894", "GPU+copia": "#f2a600",
          "GPU-naive": "#ee7fac", "GPU-warp": "#257de0", "GPU-tiled4x4": "#6a4ce2", "Torch": "#6a4ce2"}
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 5})

def lines(ax, df, x, impls, ylabel):
    for impl in impls:
        d = df[df.impl == impl].sort_values(x)
        if d.empty:
            continue
        ax.errorbar(d[x], d["median_ms"], yerr=[d["median_ms"] - d["p25_ms"], d["p75_ms"] - d["median_ms"]],
                    marker="o", color=COLORS[impl], label=impl, capsize=2)
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_ylabel(ylabel)

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{FIG}/{name}.png", dpi=150); plt.show()

# 1. Cada operación: tiempo según las filas.
names = ["layernorm", "gelu", "conv1d", "linear_qkv", "linear_fc2", "attention", "attention_w128"]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, op in zip(axes.flat, names):
    lines(ax, ops[ops.benchmark == op], "size", ["CPU-seq", "CPU-mt", "GPU", "GPU+copia"], "ms")
    ax.set_title(op); ax.set_xlabel("filas")
s = sam.copy()
lines(axes.flat[7], s, "size", ["CPU-seq", "GPU", "GPU+copia"], "ms"); axes.flat[7].set_title("muestreo top-p 0,9 (V = 1024)")
axes.flat[7].set_xlabel("filas")
axes.flat[0].legend()
fig.suptitle("Cada operación por separado (d = 1024): CPU frente a GPU, con y sin copias")
save(fig, "01_ops_crossing")

# 2. Prefill según los tokens.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, m in zip(axes, ["trained", "154M"]):
    lines(ax, pre[pre.modelo == m], "tokens", ["CPU-seq", "CPU-mt", "GPU-naive", "GPU-opt"], "ms hasta el primer token")
    ax.set_title(f"Prefill · {m}"); ax.set_xlabel("tokens del prompt")
axes[0].legend(); save(fig, "02_prefill")

# 3. Decode según el contexto, con y sin caché; con y sin ventana.
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, m in zip(axes[:2], ["trained", "154M"]):
    d = dec[(dec.modelo == m) & (dec.impl == "GPU-opt")].sort_values("contexto")
    ax.plot(d.contexto.clip(lower=1), d.median_ms, "o-", color=COLORS["GPU-opt"], label="con caché KV")
    p = pre[(pre.modelo == m) & (pre.impl == "GPU-opt")].sort_values("tokens")
    ax.plot(p.tokens, p.median_ms, "s--", color=COLORS["GPU+copia"], label="sin caché (prefill de n)")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(f"Decode · {m} (GPU-opt)")
    ax.set_xlabel("contexto (tokens)"); ax.set_ylabel("ms por token")
axes[0].legend()
for m, style in [("512x6", "o-"), ("512x6-w128", "s--")]:
    d = dec[(dec.modelo == m) & (dec.impl == "GPU-opt")].sort_values("contexto")
    axes[2].plot(d.contexto.clip(lower=1), d.median_ms, style, label=m)
axes[2].set_xscale("log", base=2); axes[2].set_title("Decode 512 × 6: sin ventana y con ventana 128")
axes[2].set_xlabel("contexto (tokens)"); axes[2].set_ylabel("ms por token"); axes[2].legend()
save(fig, "03_decode_context")

# 4. Lotes y 5. latencia.
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for dev, color in [("gpu", COLORS["GPU"]), ("cpu", COLORS["CPU-mt"])]:
    d = srv[srv.device == dev].sort_values("size")
    axes[0].plot(d["size"], d["tokens/s"], "o-", color=color, label=f"{dev.upper()} (entrenado)")
axes[0].set_xscale("log", base=2); axes[0].set_yscale("log"); axes[0].set_xlabel("lote"); axes[0].set_ylabel("tokens/s")
axes[0].set_title("Decode en lote"); axes[0].legend()
d = srv[srv.device == "gpu"].sort_values("size")
axes[1].bar([str(v) for v in d["size"]], d["KV MB"], color=COLORS["GPU"]); axes[1].set_xlabel("lote")
axes[1].set_ylabel("MB"); axes[1].set_title("Memoria de la caché KV (entrenado)")
for impl, g in lat.groupby("impl"):
    color = COLORS["GPU"] if impl == "GPU" else COLORS["CPU-mt"]
    axes[2].errorbar(g["clients"], g["total_p50_ms"], yerr=[np.zeros(len(g)), g["total_p95_ms"] - g["total_p50_ms"]],
                     marker="o", capsize=3, label=f"{impl}: p50 (barra hasta p95)", color=color)
axes[2].set_xscale("log", base=2); axes[2].set_yscale("log"); axes[2].set_xlabel("clientes")
axes[2].set_ylabel("ms por petición (32 tokens)"); axes[2].set_title("Latencia del servidor"); axes[2].legend()
save(fig, "04_server")

# 6. Tokenizer.
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
lines(axes[0], tk[tk.benchmark == "train"], "size", ["CPU-seq", "CPU-mt", "GPU"], "ms")
hf = pd.read_csv(f"{OUT}/torch_s6.csv")["median"].iloc[0]
axes[0].axhline(hf, color=COLORS["Torch"], ls=":", label="Hugging Face (768)")
axes[0].set_xlabel("fusiones"); axes[0].set_title("Entrenar el BPE"); axes[0].legend()
lines(axes[1], tk[tk.benchmark == "encode"], "size", ["CPU-seq", "CPU-mt", "GPU"], "ms")
axes[1].set_xlabel("bytes del texto"); axes[1].set_title("Codificar (768 fusiones)")
save(fig, "05_tokenizer")

# 7. Lineal: warp frente a mosaicos.
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, forma in zip(axes, ["qkv d1024", "fc2 d1024", "o d1024"]):
    lines(ax, lin[lin.forma == forma], "size", ["GPU-warp", "GPU-tiled4x4"], "ms")
    ax.set_title(f"Lineal {forma}"); ax.set_xlabel("filas")
axes[0].legend(); save(fig, "06_linear_threshold")

# 8. Roofline.
fig, ax = plt.subplots(figsize=(8, 5.5))
g = ops[(ops.impl == "GPU") & (ops["size"].isin([1, 256, 2048]))].copy()
g["ai"] = g["gflops"] / g["gbps"]
x = np.logspace(-2, 3, 100)
for bw, ls, label in [(320, "-", "320 GB/s (teórico)"), (230, "--", "230 GB/s (medido, EXP-001)")]:
    ax.plot(x, np.minimum(8100, bw * x), "k" + ls, lw=1, label=label)
markers = {1: "o", 256: "s", 2048: "^"}
for i, (op, d) in enumerate(g.groupby("benchmark")):
    color = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"][i % 7]
    for _, row in d.iterrows():
        ax.scatter(row.ai, row.gflops, color=color, marker=markers[row["size"]], s=50,
                   label=op if row["size"] == 2048 else None, edgecolor="white", linewidth=1.5)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("intensidad aritmética (FLOP / byte mínimo)")
ax.set_ylabel("GFLOP/s"); ax.set_title("Roofline de la T4 (círculo: 1 fila, cuadrado: 256, triángulo: 2048)")
ax.legend(fontsize=8, loc="lower right"); save(fig, "07_roofline")

# 9. Marcador.
fig, ax = plt.subplots(figsize=(10, 6))
col = "Torch-GPU / nuestro"
b = board[col].dropna()
labels = [f"{s} · {c}" for s, c in b.index]
ax.barh(labels, b.values, color=[COLORS["GPU"] if v >= 1 else COLORS["CPU-mt"] for v in b.values])
ax.axvline(1, color="k", lw=1); ax.set_xscale("log"); ax.invert_yaxis()
ax.set_xlabel("Torch-GPU (eager) / nuestro  (> 1: el nuestro es más rápido)"); ax.set_title("Marcador S1–S7 en la T4")
save(fig, "08_scoreboard")
print("figuras en", FIG)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
