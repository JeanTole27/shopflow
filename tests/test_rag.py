"""Ingesta, chunking y recuperación (Chroma en memoria)."""

import pytest

from shopflow.config import get_settings
from shopflow.rag.ingest import chunk_document, chunk_policy, read_document
from shopflow.rag.retriever import PolicyRetriever

POLICY = (get_settings().data_dir / "refund_policy.md").read_text(encoding="utf-8")


def test_chunking_and_ingest(tmp_path):
    chunks = chunk_policy(POLICY)
    assert [c.rule for c in chunks if c.rule is not None] == list(range(1, 11))
    assert chunks[0].text.startswith("Regla 1:") and any(c.rule is None for c in chunks)

    generic = chunk_document("# Envíos\n\nLos envíos nacionales tardan 3 días.\n\n# Pagos\n\n" + ("Aceptamos tarjeta. " * 60))
    assert generic[0].text.startswith("Envíos: ")
    assert all(len(c.text) <= 720 for c in generic) and len(generic) >= 3

    r = PolicyRetriever(None, top_k=3, min_score=0.35)
    r.ingest(POLICY)
    assert r.ingest(POLICY) == r.collection.count() == 11  # idempotente

    bad = tmp_path / "datos.pdf"
    bad.write_bytes(b"%PDF")
    with pytest.raises(ValueError):
        read_document(bad)


def test_retrieval_and_unknown_questions():
    r = PolicyRetriever(None, top_k=3, min_score=0.35)
    r.ingest(POLICY)
    for query, rule in [
        ("¿Cuántos días tengo para pedir un reembolso después de la entrega?", 1),
        ("¿Se puede reembolsar un pedido en tránsito?", 2),
        ("¿Qué pasa si el reembolso es mayor a 50 dólares?", 6),
        ("¿Cómo se calcula el saldo reembolsable?", 4),
        ("¿Puedo pedir más dinero del saldo disponible?", 3),
    ]:
        res = r.search(query)
        assert res.found and res.chunks[0].rule == rule, query
    for query in ["¿Cuál es el horario de atención telefónica?", "¿Qué métodos de pago aceptan?",
                  "¿Hacen envíos internacionales a Japón?"]:
        assert not r.search(query).found, query

    # Varias fuentes: se cita el documento añadido y se puede quitar.
    r.ingest("# Pagos\n\nAceptamos tarjeta de crédito, débito y transferencia como métodos de pago.", "pagos.md")
    assert r.sources() == {"refund_policy.md": 11, "pagos.md": 1}
    res = r.search("¿Qué métodos de pago aceptan?")
    assert res.found and res.chunks[0].source == "pagos.md"
    assert r.remove("pagos.md") == 1 and not r.search("¿Qué métodos de pago aceptan?").found
