"""Ingesta y fragmentación de documentos para el RAG.

Estrategias de chunking:
- Documentos con reglas numeradas (como la política de reembolsos): un fragmento
  por regla. Son reglas cortas e independientes; partir por tamaño fijo mezclaría
  reglas distintas y no permitiría citar la regla exacta.
- Otros documentos (.md / .txt cargados por el operador): un fragmento por
  sección/párrafo, agrupando párrafos hasta ~700 caracteres y conservando el
  encabezado de la sección como contexto.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

RULE_RE = re.compile(r"^(\d+)\.\s+(.*)$")
MAX_CHARS = 700
SUPPORTED_SUFFIXES = {".md", ".markdown", ".txt"}


@dataclass(frozen=True)
class DocChunk:
    chunk_id: str
    text: str
    rule: int | None
    section: str


def _rule_chunks(lines: list[str]) -> list[DocChunk]:
    title, extra, chunks = "", [], []
    for line in lines:
        if line.startswith("#"):
            title = line.lstrip("# ").strip()
            continue
        match = RULE_RE.match(line)
        if match:
            n = int(match.group(1))
            chunks.append(DocChunk(f"rule-{n}", f"Regla {n}: {match.group(2)}", n, title))
        else:
            extra.append(line)
    if extra:
        chunks.append(DocChunk("note-1", " ".join(extra), None, title))
    return chunks


def _section_chunks(text: str) -> list[DocChunk]:
    chunks: list[DocChunk] = []
    section, buffer = "", ""

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            prefix = f"{section}: " if section else ""
            chunks.append(DocChunk(f"part-{len(chunks) + 1}", prefix + buffer.strip(), None, section))
        buffer = ""

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if block.startswith("#"):
            flush()
            first, _, rest = block.partition("\n")
            section = first.lstrip("# ").strip()
            block = rest.strip()
            if not block:
                continue
        if len(buffer) + len(block) > MAX_CHARS:
            flush()
        while len(block) > MAX_CHARS:  # párrafos muy largos: corte por frases
            cut = block.rfind(". ", 0, MAX_CHARS)
            cut = cut + 1 if cut > 0 else MAX_CHARS
            buffer = block[:cut]
            flush()
            block = block[cut:].strip()
        buffer = f"{buffer} {block}".strip()
    flush()
    return chunks


def chunk_document(text: str) -> list[DocChunk]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if sum(bool(RULE_RE.match(ln)) for ln in lines) >= 2:
        return _rule_chunks(lines)
    return _section_chunks(text)


# Compatibilidad: nombre usado por la política.
chunk_policy = chunk_document


def read_document(path: Path) -> str:
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Formato no soportado: {path.suffix}. Usa {', '.join(sorted(SUPPORTED_SUFFIXES))}.")
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("El archivo está vacío.")
    return text


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
