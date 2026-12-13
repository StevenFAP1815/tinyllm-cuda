"""Los materiales de referencia siguen idénticos al original (ADR-001).

Cada carpeta copiada sin modificar tiene un SHA256SUMS con el formato de `sha256sum`
("<hash>  <archivo>"). La prueba recalcula los hashes con hashlib, así corre igual en Linux,
Colab y Windows, sin depender de la herramienta `sha256sum`.
"""

import hashlib
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FOLDERS = ("reference", "server_example", "external/course/ec2/common")


def read_sums(folder):
    entries = []
    for line in (folder / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            entries.append((digest, name.lstrip("*")))
    return entries


class ReferenceIntegrityTest(unittest.TestCase):
    def test_every_listed_file_matches_its_hash(self):
        for rel in FOLDERS:
            folder = REPO / rel
            entries = read_sums(folder)
            self.assertTrue(entries, f"{rel}/SHA256SUMS está vacío")
            for digest, name in entries:
                with self.subTest(file=f"{rel}/{name}"):
                    actual = hashlib.sha256((folder / name).read_bytes()).hexdigest()
                    self.assertEqual(actual, digest, f"{rel}/{name} cambió respecto del original")

    def test_no_unlisted_files(self):
        # Un archivo nuevo dentro de una carpeta de referencia rompería la regla de "sin modificar".
        own = {"SHA256SUMS", "SOURCE.md"}
        for rel in FOLDERS:
            folder = REPO / rel
            listed = {name for _, name in read_sums(folder)}
            present = {p.name for p in folder.iterdir() if p.is_file()} - own
            with self.subTest(folder=rel):
                self.assertEqual(present, listed)


if __name__ == "__main__":
    unittest.main()
