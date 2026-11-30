"""Recuperación de fragmentos de política con Chroma + reordenamiento léxico.

1. Chroma (embeddings por defecto, distancia coseno) devuelve candidatos.
2. Se reordenan con una puntuación híbrida: 0.7 * similitud semántica +
   0.3 * cobertura léxica (fracción de términos de la pregunta presentes en el
   fragmento, con normalización de acentos y raíz de 5 letras).
3. Reconocimiento de información no disponible: si la pregunta no comparte
   ningún término con la política o la puntuación híbrida no supera el umbral,
   se responde que la política no cubre la pregunta.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path

import chromadb

from shopflow.rag.ingest import chunk_document, content_hash

COLLECTION = "shopflow_knowledge"
POLICY_SOURCE = "refund_policy.md"
SEMANTIC_WEIGHT = 0.7
LEXICAL_WEIGHT = 0.3

STOPWORDS = {
    "que", "cual", "cuales", "como", "cuando", "donde", "cuanto", "cuantos", "cuantas", "para", "por",
    "con", "sin", "los", "las", "del", "una", "uno", "unos", "unas", "este", "esta", "esto", "ese", "esa",
    "hay", "son", "ser", "esta", "estan", "puedo", "puede", "pueden", "tengo", "tiene", "tienen", "hacer",
    "hacen", "despues", "antes", "sobre", "pasa", "mas", "menos", "muy", "mis", "sus", "nos", "les",
    "pedir", "quiero", "saber", "dime", "explica", "segun", "politica", "shopflow", "algun", "alguna",
}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


# Sinónimos del dominio que el vocabulario de la política expresa de otra forma.
SYNONYMS = {
    "dolar": "usd", "dolares": "usd", "mayor": "superiores", "mayores": "superiores", "supera": "superiores",
    "devolucion": "reembolso", "devoluciones": "reembolso", "devolver": "reembolso", "plazo": "dias",
    "enviado": "transito", "camino": "transito", "parcial": "previos", "parciales": "previos",
    "requisito": "elegibles", "requisitos": "elegibles", "condiciones": "elegibles",
}
# Raíces presentes en casi cualquier pregunta del dominio: por sí solas no prueban que la
# política cubra la pregunta ("¿permite reembolsar gastos legales?" no es una regla).
GENERIC_STEMS = {"reemb", "pedid", "permi", "tambi", "solic", "adema", "recib", "adici", "pasa"}


def _stems(text: str) -> set[str]:
    words = (SYNONYMS.get(w, w) for w in re.findall(r"[a-z0-9]+", _normalize(text)))
    return {w[:5] for w in words if (len(w) >= 3 or w.isdigit()) and w not in STOPWORDS}


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    source: str
    rule: int | None
    text: str
    score: float  # puntuación híbrida
    semantic: float
    lexical: float


@dataclass(frozen=True)
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    found: bool
    best_score: float


class PolicyRetriever:
    def __init__(self, persist_dir: Path | None = None, *, top_k: int = 3, min_score: float = 0.35) -> None:
        if persist_dir:
            self.client = chromadb.PersistentClient(path=str(persist_dir))
            name = COLLECTION
        else:
            # Los EphemeralClient comparten memoria en el proceso: colección única por instancia.
            self.client = chromadb.EphemeralClient()
            name = f"{COLLECTION}_{uuid.uuid4().hex[:8]}"
        self.collection = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
        self.top_k = top_k
        self.min_score = min_score

    def ingest(self, text: str, source: str = POLICY_SOURCE) -> int:
        """Indexa un documento. Si su contenido cambió, reemplaza solo los fragmentos de esa fuente."""
        digest = content_hash(text)
        existing = self.collection.get(where={"source": source}, include=["metadatas"])
        if existing["ids"] and all((m or {}).get("hash") == digest for m in existing["metadatas"]):
            return len(existing["ids"])
        if existing["ids"]:
            self.collection.delete(ids=existing["ids"])
        chunks = chunk_document(text)
        if not chunks:
            raise ValueError("El documento no produjo fragmentos indexables.")
        self.collection.add(
            ids=[f"{source}::{c.chunk_id}" for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[{"source": source, "rule": c.rule if c.rule is not None else -1,
                        "section": c.section, "hash": digest} for c in chunks],
        )
        return len(chunks)

    def sources(self) -> dict[str, int]:
        """Documentos indexados y número de fragmentos de cada uno."""
        counts: dict[str, int] = {}
        for meta in self.collection.get(include=["metadatas"])["metadatas"]:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return counts

    def remove(self, source: str) -> int:
        ids = self.collection.get(where={"source": source})["ids"]
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def rules(self, source: str = POLICY_SOURCE) -> list[RetrievedChunk]:
        """Todas las reglas numeradas de un documento, en orden (resumen de la política)."""
        got = self.collection.get(where={"source": source}, include=["documents", "metadatas"])
        chunks = [
            RetrievedChunk(chunk_id=cid, source=source, rule=meta["rule"], text=doc, score=1.0, semantic=1.0, lexical=1.0)
            for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]) if meta.get("rule", -1) >= 0
        ]
        return sorted(chunks, key=lambda c: c.rule)

    def search(self, query: str, k: int | None = None) -> RetrievalResult:
        k = k or self.top_k
        total = self.collection.count()
        if total == 0:
            return RetrievalResult(query=query, chunks=[], found=False, best_score=0.0)
        res = self.collection.query(query_texts=[query], n_results=total)
        q_stems = _stems(query)
        ranked: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            semantic = max(0.0, 1 - dist)
            lexical = len(q_stems & _stems(doc)) / len(q_stems) if q_stems else 0.0
            ranked.append(
                RetrievedChunk(
                    chunk_id=cid,
                    source=meta.get("source", POLICY_SOURCE),
                    rule=meta["rule"] if meta["rule"] >= 0 else None,
                    text=doc,
                    score=round(SEMANTIC_WEIGHT * semantic + LEXICAL_WEIGHT * lexical, 4),
                    semantic=round(semantic, 4),
                    lexical=round(lexical, 4),
                )
            )
        ranked.sort(key=lambda c: c.score, reverse=True)
        top = ranked[:k]
        best = top[0].score if top else 0.0
        specific = q_stems - GENERIC_STEMS
        relevant = [
            c for c in top
            if c.score >= self.min_score and c.lexical > 0
            and (not specific or specific & _stems(c.text))
        ]
        return RetrievalResult(query=query, chunks=relevant, found=bool(relevant), best_score=best)
