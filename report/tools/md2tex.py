"""Convierte los registros de docs/*.md (experimentos, problemas, decisiones) a LaTeX.

Los registros se escriben y se mantienen en Markdown; el informe los incluye completos.
Este conversor cubre solo el subconjunto de Markdown que usan esos archivos:
títulos, párrafos, listas anidadas, tablas, bloques de código, negrita, cursiva,
código en línea y enlaces. Así hay una sola fuente de verdad y el capítulo se regenera
cuando cambia un registro.

Uso:
    python report/tools/md2tex.py            # regenera report/generated/*.tex
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "generated"

# (archivo de origen, archivo de salida, nivel LaTeX del "## ", texto que marca el inicio)
SOURCES = [
    ("docs/experiments.md", "experiments.tex", "section", "## EXP-001"),
    ("docs/journal.md", "journal.tex", "subsection", "## P-001"),
    ("docs/design-decisions.md", "decisions.tex", "subsection", "## ADR-001"),
]

# Símbolos que pdfLaTeX con inputenc no conoce: se escriben en modo matemático o con un comando.
UNICODE = {
    "→": r"\ensuremath{\rightarrow}", "←": r"\ensuremath{\leftarrow}",
    "×": r"\ensuremath{\times}", "≤": r"\ensuremath{\le}", "≥": r"\ensuremath{\ge}",
    "·": r"\ensuremath{\cdot}", "√": r"\ensuremath{\surd}", "ε": r"\ensuremath{\varepsilon}",
    "Σ": r"\ensuremath{\Sigma}", "≈": r"\ensuremath{\approx}", "−": r"\ensuremath{-}",
    "µ": r"\ensuremath{\mu}", "μ": r"\ensuremath{\mu}", "±": r"\ensuremath{\pm}",
    "∞": r"\ensuremath{\infty}", "≠": r"\ensuremath{\neq}", "∈": r"\ensuremath{\in}",
    "⌈": r"\ensuremath{\lceil}", "⌉": r"\ensuremath{\rceil}", "⌊": r"\ensuremath{\lfloor}",
    "⌋": r"\ensuremath{\rfloor}", "α": r"\ensuremath{\alpha}", "β": r"\ensuremath{\beta}",
    "²": r"\textsuperscript{2}", "³": r"\textsuperscript{3}", "⁶": r"\textsuperscript{6}",
    "⁻": r"\textsuperscript{\ensuremath{-}}", "¹": r"\textsuperscript{1}",
    "⁴": r"\textsuperscript{4}", "⁵": r"\textsuperscript{5}", "⁰": r"\textsuperscript{0}",
    "⁷": r"\textsuperscript{7}", "⁸": r"\textsuperscript{8}", "⁹": r"\textsuperscript{9}",
    "…": r"\ldots{}", "✓": r"\ensuremath{\checkmark}", "≡": r"\ensuremath{\equiv}",
    "⊕": r"\ensuremath{\oplus}", "∑": r"\ensuremath{\Sigma}", "↔": r"\ensuremath{\leftrightarrow}",
    "⇒": r"\ensuremath{\Rightarrow}", "‖": r"\ensuremath{\|}", "∝": r"\ensuremath{\propto}",
    "ᵀ": r"\textsuperscript{T}", " ": "~", " ": r"\,", " ": r"\,",
    "…": r"\ldots{}", "✗": "x", "⚠": "(!)",
}

SPECIALS = {
    "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&",
    "#": r"\#", "^": r"\textasciicircum{}", "_": r"\_", "%": r"\%", "~": r"\textasciitilde{}",
    "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}",
}


def escape(text: str, code: bool = False) -> str:
    out = []
    for ch in text:
        if ch == "̂" and out:  # acento circunflejo combinado: x̂
            out[-1] = r"\ensuremath{\hat{" + out[-1] + "}}"
        elif ch in SPECIALS:
            rep = SPECIALS[ch]
            # En el código, permitir el corte de línea tras "_", "/", "." y "," (identificadores largos en tablas).
            out.append(rep + (r"\allowbreak{}" if code and ch == "_" else ""))
        elif ch in UNICODE:
            out.append(UNICODE[ch])
        elif code and ch in "/.,:":
            out.append(ch + r"\allowbreak{}")
        else:
            out.append(ch)
    return "".join(out)


def inline(text: str) -> str:
    """Convierte el formato en línea: `código`, **negrita**, *cursiva* y [enlaces](url).

    El código en línea se aparta primero (marcadores \\x00N\\x00) para que una negrita que
    contiene código se reconozca entera, y se repone al final ya escapado.
    """
    codes: list[str] = []

    def keep(m: re.Match) -> str:
        codes.append(m.group(1))
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", keep, text)
    # Enlaces: se conserva solo el texto (los anclajes de docs/ no existen en el PDF).
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    tex = emphasis(text)
    return re.sub("\x00(\\d+)\x00", lambda m: r"\texttt{" + escape(codes[int(m.group(1))], code=True) + "}", tex)


def emphasis(text: str) -> str:
    out = []
    chunks = re.split(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*)", text)
    for chunk in chunks:
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            out.append(r"\textbf{" + emphasis(chunk[2:-2]) + "}")
        elif chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2:
            out.append(r"\emph{" + emphasis(chunk[1:-1]) + "}")
        else:
            out.append(escape(chunk))
    return "".join(out)


def table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], [r for r in cells[2:]]
    n = len(header)
    spec = "".join(r">{\raggedright\arraybackslash}X" for _ in range(n))
    # Tablas anchas (7 o más columnas): letra más chica y menos separación, para que quepan.
    size = r"\scriptsize\setlength{\tabcolsep}{2.5pt}" if n >= 7 else r"\footnotesize"
    lines = [r"\begin{center}" + size, r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule"]
    # \hspace{0pt} permite partir con guion la primera palabra de una celda angosta.
    lines.append(" & ".join(r"\hspace{0pt}\textbf{" + inline(h).replace("/", r"/\allowbreak{}") + "}" for h in header) + r" \\")
    lines.append(r"\midrule")
    for r in body:
        r = (r + [""] * n)[:n]
        lines.append(" & ".join(r"\hspace{0pt}" + inline(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{center}"]
    return "\n".join(lines)


def code_block(lines: list[str]) -> str:
    body = "\\\\\n".join(escape(l, code=False).replace(" ", "~") or "~" for l in lines)
    return "\\begin{flushleft}\\ttfamily\\footnotesize\n" + body + "\n\\end{flushleft}"


def convert(md: str, level: str, start: str) -> str:
    md = md[md.index(start):]
    sub = {"section": "subsection", "subsection": "subsubsection"}[level]
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    list_stack: list[tuple[int, str]] = []  # (sangría, entorno)
    para: list[str] = []

    def flush_para():
        if para:
            out.append(inline(" ".join(s.strip() for s in para)))
            out.append("")
            para.clear()

    def close_lists(to_indent: int = -1):
        while list_stack and list_stack[-1][0] > to_indent:
            out.append(r"\end{" + list_stack.pop()[1] + "}")

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_para()
            j = i + 1
            block = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                block.append(lines[j].rstrip())
                j += 1
            out.append(code_block(block))
            i = j + 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\s*\|[\s:|-]+\|\s*$", lines[i + 1]):
            flush_para()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            if list_stack:
                out.append(r"\item[]")
            out.append(table(rows))
            continue
        m = re.match(r"^(#{2,4})\s+(.*)$", line)
        if m:
            flush_para()
            close_lists()
            depth = len(m.group(1))
            cmd = {2: level, 3: sub, 4: "paragraph"}[depth]
            if depth > 2 and level == "subsection":
                cmd = {3: "subsubsection", 4: "paragraph"}[depth]
            title = inline(m.group(2))
            out.append(f"\\{cmd}{{{title}}}")
            i += 1
            continue
        if stripped == "---":
            flush_para()
            close_lists()
            i += 1
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", line)
        if m:
            flush_para()
            indent = len(m.group(1))
            env = "enumerate" if m.group(2)[0].isdigit() else "itemize"
            if not list_stack or indent > list_stack[-1][0]:
                out.append(r"\begin{" + env + "}")
                list_stack.append((indent, env))
            else:
                close_lists(indent)
                if not list_stack or list_stack[-1][0] < indent:
                    out.append(r"\begin{" + env + "}")
                    list_stack.append((indent, env))
            text = [m.group(3)]
            # Continuación del ítem: líneas siguientes más sangradas que no son ítems ni tablas.
            while i + 1 < len(lines):
                nxt = lines[i + 1]
                if nxt.strip() and not re.match(r"^\s*([-*]|\d+\.)\s+", nxt) \
                        and not nxt.strip().startswith(("|", "```", "#")) \
                        and len(nxt) - len(nxt.lstrip()) > indent:
                    text.append(nxt.strip())
                    i += 1
                else:
                    break
            out.append(r"\item " + inline(" ".join(text)))
            i += 1
            continue
        if not stripped:
            flush_para()
            # Una línea vacía no cierra la lista si sigue un ítem o una tabla sangrada.
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            if list_stack and not (nxt.startswith(" ") or re.match(r"^\s*([-*]|\d+\.)\s+", nxt)):
                close_lists()
            i += 1
            continue
        if list_stack and line.startswith(" "):
            out.append(inline(stripped))
            i += 1
            continue
        close_lists()
        para.append(line)
        i += 1
    flush_para()
    close_lists()
    return "\n".join(out) + "\n"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    unknown: set[str] = set()
    for src, dst, level, start in SOURCES:
        md = (ROOT / src).read_text(encoding="utf-8")
        tex = convert(md, level, start)
        header = f"% Generado por report/tools/md2tex.py desde {src}. No editar a mano.\n"
        (OUT / dst).write_text(header + tex, encoding="utf-8")
        unknown |= {ch for ch in tex if ord(ch) > 0xFF and ch not in "—–“”‘’¿¡"}
        print(f"{src} -> report/generated/{dst} ({len(tex.splitlines())} líneas)")
    if unknown:
        print("Caracteres sin traducir:", " ".join(sorted(unknown)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
