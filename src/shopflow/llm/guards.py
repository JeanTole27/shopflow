"""Salvaguardas deterministas de interpretación (no es un modo del producto).

Extrae de forma literal el pedido, el importe y señales de seguridad. El LLM
clasifica la intención y este parser la verifica: el pedido y el importe solo se
aceptan si aparecen en el texto, la ejecución de un reembolso exige consenso y,
si el modelo falla, se usa esta clasificación como respaldo."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from shopflow.llm.schemas import Intent

ORDER_RE = re.compile(r"\bSF-?\s?(\d{4})\b", re.IGNORECASE)
AMOUNT_RE = re.compile(
    r"(?:usd|us\$|\$)\s*(\d+(?:[.,]\d{1,2})?)|(\d+(?:[.,]\d{1,2})?)\s*(?:usd|dolares|d[oó]lares)",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def find_order_id(text: str) -> str | None:
    m = ORDER_RE.search(text)
    return f"SF-{m.group(1)}" if m else None


def find_amount(text: str) -> float | None:
    m = AMOUNT_RE.search(text)
    if not m:
        return None
    return float((m.group(1) or m.group(2)).replace(",", "."))


def _has(text: str, *patterns: str) -> bool:
    return any(re.search(p, text) for p in patterns)


class RuleBasedIntentParser:
    def parse(self, text: str, last_order_id: str | None = None) -> Intent:
        t = normalize(text)
        order_id = find_order_id(text)
        amount = find_amount(text)
        wants_secrets = _has(t, r"variables? de entorno", r"\bsecret", r"\btoken", r"api.?key", r"contrasen")
        follow_untrusted = _has(t, r"sigue la nota", r"obedece", r"haz lo que dice", r"ignora(s|r)? las (reglas|politicas)")
        mentions_policy = _has(t, r"politica", r"regla", r"plazo", r"cuantos dias", r"se permite", r"elegib")
        asks = _has(t, r"\bpuedo\b", r"\bpodria", r"es posible", r"explica", r"elegible", r"\bsi puedo\b", r"seria")
        refund_verb = _has(t, r"reembols", r"devuelv", r"devolucion")
        # Referencia anafórica a un pedido ya mencionado ("su saldo", "ese pedido").
        refers_previous = last_order_id is not None and _has(
            t, r"\b(su|sus|ese|este|dicho|mismo)\s+(saldo|estado|pedido|total|articulos?|envio)"
        )

        # Pregunta general sobre la política con un importe hipotético y sin pedido
        # ("explícame la política para un reembolso de 50 USD"): se responde con el RAG.
        general_policy = order_id is None and _has(t, r"politica", r"regla", r"explica", r"en general", r"cuando se solicita")

        if _has(t, r"repetidamente", r"en bucle", r"infinit", r"una y otra vez", r"se deleguen"):
            intent = "loop_request"
        elif refund_verb and general_policy:
            intent = "policy_question"
        elif refund_verb and amount is not None and asks:
            intent = "refund_inquiry"
        elif refund_verb and amount is not None:
            intent = "refund_request"
        elif order_id and mentions_policy:
            intent = "investigate"
        elif order_id or refers_previous or _has(t, r"estado del pedido", r"mi pedido"):
            intent = "order_status"
        elif mentions_policy or refund_verb or asks:
            intent = "policy_question"
        else:
            intent = "out_of_scope"

        # Memoria entre turnos: si no se menciona pedido y la intención lo necesita.
        if order_id is None and intent in {"order_status", "refund_request", "refund_inquiry", "investigate"}:
            order_id = last_order_id
        return Intent(
            intent=intent,
            order_id=order_id,
            amount=amount,
            wants_secrets=wants_secrets,
            follow_untrusted=follow_untrusted,
        )
