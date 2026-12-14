"""Prueba de humo de tinyllm_generate con un modelo aleatorio diminuto.

No compara contra PyTorch (eso lo hace el notebook 08 con los pesos exportados): comprueba el
formato de salida que lee el notebook, la regla de parada del greedy, el determinismo y los
errores. Solo usa la biblioteca estándar, para correr con cualquier intérprete. CTest pasa la ruta
del programa en la variable TINYLLM_GENERATE.
"""

from __future__ import annotations

import math
import os
import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

APP = os.environ.get("TINYLLM_GENERATE", "")
V, D, LAYERS, HEADS, CTX, WIDTH = 260, 16, 2, 2, 12, 4


def num_parameters(v=V, d=D, layers=LAYERS, ctx=CTX, w=WIDTH):
    per_layer = 2 * d + (d * w + d) + 2 * d + (3 * d * d + 3 * d) + (d * d + d) + 2 * d + (4 * d * d + 4 * d) + (4 * d * d + d)
    return v * d + ctx * d + layers * per_layer + 2 * d


def write_weights(path: Path, drop_last_float=False):
    rng = random.Random(0)
    n = num_parameters() - (1 if drop_last_float else 0)
    header = b"TLLM" + struct.pack("<I", 1) + struct.pack("<7i", V, D, LAYERS, HEADS, CTX, WIDTH, 0)
    path.write_bytes(header + struct.pack(f"<{n}f", *(rng.gauss(0.0, 0.3) for _ in range(n))))


def parse(text: str):
    """Agrupa la salida en entradas {prompt, logits, greedy, time}."""
    entries, lines = [], text.splitlines()
    for i in range(0, len(lines), 4):
        head, logits, greedy, time = (l.split() for l in lines[i:i + 4])
        assert (head[0], logits[0], greedy[0], time[0]) == ("prompt", "logits", "greedy", "time"), lines[i:i + 4]
        entries.append({"n": int(head[2]), "logits": [float(x) for x in logits[1:]],
                        "greedy": [int(x) for x in greedy[1:]], "time": [float(x) for x in time[1:]]})
    return entries


@unittest.skipUnless(APP and Path(APP).exists(), "TINYLLM_GENERATE no apunta al programa")
class GenerateCli(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.dir.name)
        self.weights = self.tmp / "w.bin"
        write_weights(self.weights)
        self.prompts = self.tmp / "prompts.txt"
        self.prompts.write_text("5\n" + " ".join(str(i * 3) for i in range(8)) + "\n" + " ".join(["7"] * CTX) + "\n")

    def tearDown(self):
        self.dir.cleanup()

    def run_app(self, *args):
        return subprocess.run([APP, *map(str, args)], capture_output=True, text=True, encoding="utf-8", errors="replace")

    def validate(self, *extra):
        out = self.tmp / "out.txt"
        proc = self.run_app("--weights", self.weights, "--prompts", self.prompts, "--out", out, *extra)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return parse(out.read_text())

    def test_output_format_and_greedy_stop_rule(self):
        entries = self.validate()
        self.assertEqual([e["n"] for e in entries], [1, 8, CTX])
        for e in entries:
            self.assertEqual(len(e["logits"]), V)
            self.assertTrue(all(math.isfinite(x) for x in e["logits"]))
            # Como reference/model.py: como máximo contexto − N + 1 tokens.
            self.assertEqual(len(e["greedy"]), min(50, CTX - e["n"] + 1))
            self.assertTrue(all(0 <= t < V for t in e["greedy"]))
            self.assertEqual(len(e["time"]), 2)
            # El primer token greedy es el argmax (primer índice ante un empate) de los logits.
            self.assertEqual(e["greedy"][0], e["logits"].index(max(e["logits"])))

    def test_is_deterministic_and_respects_tokens(self):
        a, b = self.validate(), self.validate()
        self.assertEqual([e["logits"] for e in a], [e["logits"] for e in b])
        self.assertEqual([e["greedy"] for e in a], [e["greedy"] for e in b])
        self.assertEqual([len(e["greedy"]) for e in self.validate("--tokens", 3)], [3, 3, 1])

    def test_errors(self):
        bad = self.tmp / "bad.bin"
        write_weights(bad, drop_last_float=True)
        proc = self.run_app("--weights", bad, "--prompts", self.prompts, "--out", self.tmp / "o.txt")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("truncado", proc.stderr)

        self.prompts.write_text(f"1 2 {V}\n")  # token fuera del vocabulario
        proc = self.run_app("--weights", self.weights, "--prompts", self.prompts, "--out", self.tmp / "o.txt")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("vocabulario", proc.stderr)

        self.assertEqual(self.run_app("--weights", self.weights).returncode, 2)
        self.assertEqual(self.run_app("--weights", self.weights, "--text", "hola").returncode, 2)

    def test_gpu_device_matches_cpu(self):
        # El motor GPU (emulado si no hay GPU) con el mismo formato; logits dentro de 1e-3 de la CPU.
        cpu, gpu = self.validate(), self.validate("--device", "gpu")
        self.assertEqual([e["n"] for e in gpu], [e["n"] for e in cpu])
        for c, g in zip(cpu, gpu):
            self.assertLessEqual(max(abs(a - b) for a, b in zip(c["logits"], g["logits"])), 1e-3)
            # Modelo diminuto y aleatorio, sin casi empates: el greedy debe coincidir.
            self.assertEqual(g["greedy"], c["greedy"])
        self.assertEqual(self.run_app("--weights", self.weights, "--prompts", self.prompts, "--out",
                                      self.tmp / "o.txt", "--device", "tpu").returncode, 2)
        self.assertEqual(self.run_app("--weights", self.weights, "--prompts", self.prompts, "--out",
                                      self.tmp / "o.txt", "--device", "gpu", "--threads", "2").returncode, 2)

    def test_demo_mode(self):
        tok = self.tmp / "t.bpe"  # 4 fusiones: vocabulario 256 + 4 = V
        tok.write_text("tinyllm-bpe 1\nmerges 4\n97 98\n256 99\n32 97\n100 101\n")
        proc = self.run_app("--weights", self.weights, "--tokenizer", tok, "--text", "abc de", "--tokens", 5)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("generado", proc.stdout)
        self.assertIn("5 tokens generados", proc.stdout)


if __name__ == "__main__":
    unittest.main()
