"""Revisión estática de los .cu: ningún `return` antes de una barrera de bloque.

Con la emulación provista, un hilo que retorna antes de un __syncthreads deja bloqueado al resto del
bloque para siempre; en la GPU, una barrera en código divergente es comportamiento no definido
(ADR-019, regla 4 de include/tinyllm/common/cuda_compat.h). Esa falla no se ve como un error sino
como una prueba colgada, así que se busca antes de compilar.

La revisión es textual y conservadora: dentro de cada función de un .cu, una "barrera" es una
llamada a __syncthreads o a otra función del mismo archivo que contenga una barrera (por ejemplo
block_exclusive_scan), y ningún `return` puede aparecer antes de la última barrera de la función.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CU_DIRS = ["src", "tests", "bench", "apps"]

FUNCTION_HEAD = re.compile(r"\b(\w+)\s*\([^;{}]*\)\s*(?:const\s*)?\{")
RETURN = re.compile(r"\breturn\b")


def strip_comments_and_strings(code: str) -> str:
    """Quita comentarios y literales (dejando su largo) para no confundir texto con código."""
    def blank(match: re.Match) -> str:
        return re.sub(r"[^\n]", " ", match.group(0))
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', blank, code, flags=re.S)


def functions(code: str) -> dict[str, str]:
    """Nombre -> cuerpo de cada función definida en el archivo (llaves balanceadas)."""
    found = {}
    for head in FUNCTION_HEAD.finditer(code):
        name = head.group(1)
        if name in {"if", "for", "while", "switch", "catch"}:
            continue
        depth, i = 0, head.end() - 1
        while i < len(code):
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            if depth == 0:
                break
            i += 1
        found.setdefault(name, code[head.end():i])
    return found


def violations(code: str) -> list[str]:
    bodies = functions(strip_comments_and_strings(code))
    # Funciones con barrera, directa o a través de otras funciones del archivo (punto fijo).
    with_barrier = {n for n, b in bodies.items() if "__syncthreads" in b}
    changed = True
    while changed:
        changed = False
        for name, body in bodies.items():
            if name not in with_barrier and any(re.search(rf"\b{f}\s*\(", body) for f in with_barrier):
                with_barrier.add(name)
                changed = True
    barrier = re.compile(r"\b(?:" + "|".join(["__syncthreads", *sorted(with_barrier)]) + r")\s*\(")

    problems = []
    for name, body in bodies.items():
        calls = [m.start() for m in barrier.finditer(body)]
        if not calls:
            continue
        for ret in RETURN.finditer(body):
            if ret.start() < calls[-1]:
                problems.append(f"{name}: `return` antes de una barrera de bloque")
                break
    return problems


class CudaBarrierRule(unittest.TestCase):
    def test_detects_early_return_before_barrier(self):
        bad = """
        __device__ int helper(int v) { __syncthreads(); return v; }
        __global__ void k(int* out, int n) {
            if (threadIdx.x >= n) return;   // retorno temprano
            out[0] = helper(1);
        }
        """
        self.assertEqual(violations(bad), ["k: `return` antes de una barrera de bloque"])

    def test_accepts_guards_and_return_after_last_barrier(self):
        good = """
        __device__ int helper(int v) { __syncthreads(); return v; }  // el return va después
        __global__ void k(int* out, int n) {
            // return dentro de un comentario: no cuenta
            if (threadIdx.x < n) out[threadIdx.x] = helper(1);
        }
        """
        self.assertEqual(violations(good), [])

    def test_project_kernels_follow_the_rule(self):
        files = [p for d in CU_DIRS for p in (REPO / d).rglob("*.cu")]
        self.assertTrue(files, "no se encontraron archivos .cu")
        problems = [f"{p.relative_to(REPO)}: {v}" for p in files
                    for v in violations(p.read_text(encoding="utf-8"))]
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
