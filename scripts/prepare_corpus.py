#!/usr/bin/env python3
"""Prepara el corpus de entrenamiento: El Quijote (Proyecto Gutenberg #2000).

Pasos, en este orden:
  1. Obtener el texto: descargarlo de Gutenberg o leer un archivo local (--input).
  2. Quitar la cabecera y el pie de licencia de Gutenberg (marcas "*** START OF" / "*** END OF").
  3. Normalizar: quitar BOM, finales de línea a LF, Unicode NFC.
  4. Deshacer el corte de líneas a ~70 columnas: un párrafo por línea.
  5. Dividir en entrenamiento y validación (90/10, contiguo, en un límite de párrafo).
  6. Escribir train.txt, val.txt y corpus_stats.json (tamaños y huellas SHA-256).

Uso:
  python3 scripts/prepare_corpus.py                      # descarga y escribe en data/corpus/
  python3 scripts/prepare_corpus.py --input pg2000.txt   # usa un archivo ya descargado

Solo usa la biblioteca estándar, para correr igual en Colab y en cualquier máquina.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import unicodedata
import urllib.request
from pathlib import Path

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/2000/pg2000.txt"
MIN_CORPUS_BYTES = 1_000_000  # piso de tamaño: con 1,9 MB el modelo ya sobreajusta (EXP-007)

_START_RE = re.compile(r"^\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE)
_END_RE = re.compile(r"^\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.MULTILINE)


def download(url: str) -> str:
    """Descarga el texto como UTF-8."""
    request = urllib.request.Request(url, headers={"User-Agent": "tinyllm-corpus/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def strip_gutenberg_boilerplate(text: str) -> str:
    """Devuelve solo el cuerpo del libro, entre las marcas START y END de Gutenberg."""
    start = _START_RE.search(text)
    end = _END_RE.search(text)
    if start is None or end is None or end.start() <= start.end():
        raise ValueError("no se encontraron las marcas START/END de Gutenberg")
    return text[start.end():end.start()]


def normalize(text: str) -> str:
    """BOM fuera, finales de línea LF y Unicode NFC.

    NFC importa para un BPE a nivel de bytes: con NFD, "á" serían dos códigos
    ("a" + acento combinante) y el tokenizer aprendería fusiones distintas para el mismo texto.
    """
    text = text.lstrip("﻿")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)


def unwrap_paragraphs(text: str) -> list[str]:
    """Une las líneas cortadas de cada párrafo; los párrafos se separan por líneas en blanco.

    Gutenberg corta las líneas a ~70 columnas: esos saltos no son parte del texto y le
    enseñarían al modelo a emitir saltos de línea arbitrarios.
    """
    paragraphs = []
    for block in re.split(r"\n\s*\n", text):
        joined = " ".join(line.strip() for line in block.split("\n"))
        joined = re.sub(r"[ \t]+", " ", joined).strip()
        if joined:
            paragraphs.append(joined)
    return paragraphs


def split_train_val(paragraphs: list[str], val_fraction: float) -> tuple[list[str], list[str]]:
    """División contigua: el último ~val_fraction de los bytes va a validación.

    Contigua (no aleatoria) para que ningún párrafo de validación tenga vecinos en
    entrenamiento: una división aleatoria filtraría contexto y subestimaría la pérdida.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction debe estar en (0, 1)")
    sizes = [len(p.encode("utf-8")) + 1 for p in paragraphs]  # +1 por el salto de línea
    target = (1.0 - val_fraction) * sum(sizes)
    acc = 0
    for i, size in enumerate(sizes):
        if acc + size > target:
            return paragraphs[:i], paragraphs[i:]
        acc += size
    return paragraphs[:-1], paragraphs[-1:]


def join(paragraphs: list[str]) -> str:
    return "\n".join(paragraphs) + "\n"


def describe(name: str, text: str) -> dict:
    data = text.encode("utf-8")
    return {
        "file": name,
        "bytes": len(data),
        "chars": len(text),
        "paragraphs": text.count("\n"),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def corpus_stats(train: str, val: str, source: str) -> dict:
    full = train + val
    non_ascii = collections.Counter(c for c in full if ord(c) > 127)
    return {
        "source": source,
        "train": describe("train.txt", train),
        "val": describe("val.txt", val),
        "total_bytes": len(full.encode("utf-8")),
        "unique_chars": len(set(full)),
        "unique_bytes": len(set(full.encode("utf-8"))),
        "top_non_ascii": [[c, n] for c, n in non_ascii.most_common(15)],
    }


def prepare(raw: str, val_fraction: float, source: str) -> tuple[str, str, dict]:
    body = strip_gutenberg_boilerplate(normalize(raw))
    train_p, val_p = split_train_val(unwrap_paragraphs(body), val_fraction)
    train, val = join(train_p), join(val_p)
    return train, val, corpus_stats(train, val, source)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="archivo de Gutenberg ya descargado")
    parser.add_argument("--url", default=GUTENBERG_URL, help="URL de descarga")
    parser.add_argument("--out-dir", type=Path, default=Path("data/corpus"))
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--min-bytes", type=int, default=MIN_CORPUS_BYTES)
    args = parser.parse_args(argv)

    if args.input:
        raw, source = args.input.read_text(encoding="utf-8"), str(args.input)
    else:
        raw, source = download(args.url), args.url

    train, val, stats = prepare(raw, args.val_fraction, source)
    if stats["total_bytes"] < args.min_bytes:
        print(f"error: el corpus tiene {stats['total_bytes']} bytes (< {args.min_bytes})", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "train.txt").write_text(train, encoding="utf-8")
    (args.out_dir / "val.txt").write_text(val, encoding="utf-8")
    (args.out_dir / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"train: {stats['train']['bytes']:>9,} bytes  {stats['train']['paragraphs']:>6,} párrafos")
    print(f"val:   {stats['val']['bytes']:>9,} bytes  {stats['val']['paragraphs']:>6,} párrafos")
    print(f"bytes distintos: {stats['unique_bytes']}  caracteres distintos: {stats['unique_chars']}")
    print(f"escrito en {args.out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
