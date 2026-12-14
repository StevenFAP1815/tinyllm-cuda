"""Pruebas de mutación del motor: introduce cada error de mutants.py y comprueba que alguna prueba falla.

    python scripts/mutation/run.py --build-dir build            # todos los objetivos
    python scripts/mutation/run.py --build-dir build engine     # solo uno

Por cada mutante: modifica el archivo, compila la prueba con CMake, la ejecuta y restaura el
archivo original (también si algo falla o se interrumpe). Sale con 1 si algún mutante no se detecta
o ya no se encuentra en el código. No va en CTest: modifica fuentes y recompila, así que tarda
minutos; se corre a mano al cambiar el motor.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mutants import TARGETS  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def write(path: Path, data: bytes) -> None:
    # En Windows, un antivirus o el indexador pueden bloquear el archivo un instante.
    for _ in range(50):
        try:
            path.write_bytes(data)
            return
        except PermissionError:
            time.sleep(0.2)
    raise RuntimeError(f"no se pudo escribir {path}")


def find_test(build: Path, name: str) -> Path:
    for candidate in (build / "tests" / "unit" / name, build / "tests" / "unit" / f"{name}.exe"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no está {name} en {build}/tests/unit: compilar antes una vez")


def build_test(build: Path, test: str) -> subprocess.CompletedProcess:
    return subprocess.run(["cmake", "--build", str(build), "--target", test], capture_output=True, text=True)


def run_target(name: str, target: dict, build: Path) -> int:
    source = REPO / target["source"]
    original = source.read_bytes()
    text = original.decode("utf-8")
    problems = 0
    print(f"== {name}: {target['source']} -> {target['test']}")
    try:
        for label, old, new in target["mutants"]:
            if text.count(old) != 1:
                print(f"  DESACTUALIZADO · {label}: el texto aparece {text.count(old)} veces")
                problems += 1
                continue
            write(source, text.replace(old, new).encode("utf-8"))
            b = build_test(build, target["test"])
            if b.returncode != 0:
                print(f"  NO COMPILA · {label}\n{b.stdout[-800:]}")
                problems += 1
                continue
            t = subprocess.run([str(find_test(build, target["test"])), "--gtest_brief=1"],
                               capture_output=True, text=True, timeout=600)
            # Línea de GoogleTest: "[  FAILED  ] Suite.Prueba (3 ms)".
            failed = sorted({line[len("[  FAILED  ]"):].split()[0] for line in t.stdout.splitlines()
                             if line.startswith("[  FAILED  ] ") and "." in line[len("[  FAILED  ]"):].split()[0]})
            if t.returncode != 0:
                print(f"  DETECTADO · {label}: {', '.join(failed) or 'la prueba falló'}")
            else:
                print(f"  NO DETECTADO · {label}")
                problems += 1
    finally:
        write(source, original)
        build_test(build, target["test"])
    return problems


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build-dir", default="build")
    p.add_argument("targets", nargs="*", help=f"objetivos: {', '.join(TARGETS)} (por defecto, todos)")
    args = p.parse_args()
    build = (REPO / args.build_dir).resolve()
    names = args.targets or list(TARGETS)
    unknown = [n for n in names if n not in TARGETS]
    if unknown:
        p.error(f"objetivo desconocido: {', '.join(unknown)}")
    problems = sum(run_target(n, TARGETS[n], build) for n in names)
    total = sum(len(TARGETS[n]["mutants"]) for n in names)
    print(f"\n{total - problems} de {total} mutantes detectados")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
