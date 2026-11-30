"""Agente de políticas: recupera fragmentos relevantes de la política (RAG)."""

from __future__ import annotations

import asyncio
from typing import Any

from shopflow.graph.state import SupportState, trace_event
from shopflow.rag.retriever import PolicyRetriever

ACTOR = "policy_agent"


def contextual_query(state: SupportState, base: str) -> str:
    """Enriquece la consulta con el contexto del pedido ya recuperado."""
    order = state.get("order") or {}
    amount = (state.get("intent") or {}).get("amount")
    parts = [base]
    if order:
        if order.get("status") != "delivered":
            parts.append("pedido en tránsito o en preparación no elegible")
        else:
            parts.append("pedido entregado plazo 30 días después de la entrega")
        parts.append("saldo reembolsable importe")
    if amount is not None:
        parts.append("importe superior a USD 50 aprobación" if amount > 50 else "USD 50 o menos automáticamente")
    return " ".join(parts)


def build_policy_agent(retriever: PolicyRetriever):
    async def policy_agent(state: SupportState) -> dict[str, Any]:
        task = state["current_task"]
        if task.get("action") == "overview":
            rules = await asyncio.to_thread(retriever.rules)
            policy = {"query": "overview", "found": bool(rules), "best_score": 1.0 if rules else 0.0, "overview": True,
                      "chunks": [{"source": c.source, "rule": c.rule, "text": c.text, "score": c.score} for c in rules]}
            return {"policy": policy,
                    "trace": trace_event(state, ACTOR, "rag_overview", rules=[c.rule for c in rules])}
        query = task["args"]["query"]
        if task["args"].get("contextual"):
            query = contextual_query(state, query)
        result = await asyncio.to_thread(retriever.search, query)
        policy = {
            "query": query,
            "found": result.found,
            "best_score": result.best_score,
            "chunks": [{"source": c.source, "rule": c.rule, "text": c.text, "score": c.score} for c in result.chunks],
        }
        return {
            "policy": policy,
            "trace": trace_event(state, ACTOR, "rag_retrieve", query=query, found=result.found,
                                 rules=[c.rule for c in result.chunks],
                                 sources=sorted({c.source for c in result.chunks})),
        }

    return policy_agent
