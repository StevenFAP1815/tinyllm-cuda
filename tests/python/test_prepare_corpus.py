"""Pruebas de scripts/prepare_corpus.py con un texto sintético con formato de Gutenberg."""

import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import prepare_corpus as pc  # noqa: E402

HEADER = "The Project Gutenberg eBook of Don Quijote\r\nLicencia...\r\n*** START OF THE PROJECT GUTENBERG EBOOK DON QUIJOTE ***\r\n"
FOOTER = "\r\n*** END OF THE PROJECT GUTENBERG EBOOK DON QUIJOTE ***\r\nMás licencia.\r\n"


def gutenberg(body: str) -> str:
    return "﻿" + HEADER + body + FOOTER


class StripTest(unittest.TestCase):
    def test_removes_header_and_footer(self):
        body = pc.strip_gutenberg_boilerplate(pc.normalize(gutenberg("En un lugar de la Mancha")))
        self.assertEqual(body.strip(), "En un lugar de la Mancha")

    def test_missing_markers_raise(self):
        with self.assertRaises(ValueError):
            pc.strip_gutenberg_boilerplate("texto sin marcas")


class NormalizeTest(unittest.TestCase):
    def test_bom_crlf_and_nfc(self):
        nfd = unicodedata.normalize("NFD", "﻿canción\r\nañadió\rfin")
        out = pc.normalize(nfd)
        self.assertEqual(out, "canción\nañadió\nfin")
        self.assertTrue(unicodedata.is_normalized("NFC", out))
        self.assertEqual(len("ó".encode("utf-8")), 2)  # un solo código, dos bytes UTF-8


class UnwrapTest(unittest.TestCase):
    def test_joins_wrapped_lines_and_keeps_paragraphs(self):
        text = "En un lugar de la Mancha,\nde cuyo nombre no quiero\nacordarme.\n\n\n  Capítulo   I  \n"
        self.assertEqual(pc.unwrap_paragraphs(text),
                         ["En un lugar de la Mancha, de cuyo nombre no quiero acordarme.", "Capítulo I"])


class SplitTest(unittest.TestCase):
    def test_contiguous_split_at_paragraph_boundary(self):
        paragraphs = [f"párrafo {i:03d}" for i in range(100)]
        train, val = pc.split_train_val(paragraphs, 0.1)
        self.assertEqual(train + val, paragraphs)  # nada se pierde ni se reordena
        self.assertEqual(len(val), 10)
        self.assertEqual(val[0], "párrafo 090")

    def test_invalid_fraction(self):
        with self.assertRaises(ValueError):
            pc.split_train_val(["a", "b"], 1.5)


class EndToEndTest(unittest.TestCase):
    def test_main_writes_files_and_stats(self):
        body = "\r\n\r\n".join(f"Línea {i} del capítulo,\r\ncontinuación {i}." for i in range(50))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "pg.txt"
            src.write_text(gutenberg(body), encoding="utf-8", newline="")
            out = Path(tmp) / "corpus"
            self.assertEqual(pc.main(["--input", str(src), "--out-dir", str(out), "--min-bytes", "0"]), 0)

            train = (out / "train.txt").read_text(encoding="utf-8")
            val = (out / "val.txt").read_text(encoding="utf-8")
            stats = json.loads((out / "corpus_stats.json").read_text(encoding="utf-8"))

            self.assertNotIn("\r", train + val)
            self.assertNotIn("GUTENBERG", train + val)
            self.assertIn("Línea 0 del capítulo, continuación 0.", train)
            self.assertEqual(stats["train"]["paragraphs"] + stats["val"]["paragraphs"], 50)
            self.assertEqual(stats["total_bytes"], len((train + val).encode("utf-8")))
            self.assertEqual(len(stats["train"]["sha256"]), 64)

    def test_rejects_small_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "pg.txt"
            src.write_text(gutenberg("muy corto"), encoding="utf-8")
            self.assertEqual(pc.main(["--input", str(src), "--out-dir", str(Path(tmp) / "c")]), 1)

    def test_is_deterministic(self):
        raw = gutenberg("Uno.\r\n\r\nDos.\r\n\r\nTres.")
        self.assertEqual(pc.prepare(raw, 0.1, "x"), pc.prepare(raw, 0.1, "x"))


if __name__ == "__main__":
    unittest.main()
