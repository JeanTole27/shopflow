"""Salvaguardas deterministas de interpretación (no es un modo del producto).

Extrae de forma literal el pedido y el importe (formato fijo) y señales de seguridad. La
intención la decide el LLM con el contrato JSON de `Intent`; este parser no compite con él:
- valida literales (ID SF-0000, importe en cifras con signo, ID con formato ajeno);
- suma señales de seguridad (secretos, omitir reglas): marcarlas solo restringe;
- clasifica por completo únicamente si el LLM falla (respaldo), con un vocabulario limitado."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from shopflow.llm.schemas import Intent

ORDER_RE = re.compile(r"\bSF-?\s?(\d{4})\b", re.IGNORECASE)
# El signo se conserva para rechazar importes negativos de forma determinista (no se "corrige").
AMOUNT_RE = re.compile(
    r"(?:usd|us\$|\$)\s*(-?\s?\d+(?:[.,]\d{1,2})?)|(-?\d+(?:[.,]\d{1,2})?)\s*(?:usd|dolares|d[oó]lares)",
    re.IGNORECASE,
)
# Identificador con otro formato ("pedido ORD-001", "orden ABC123"): no existe en ShopFlow.
FOREIGN_ORDER_RE = re.compile(
    r"(?i:\b(?:pedido|orden|order)\b)(?:\s+(?i:id|numero|n[°ºo.]+|#))?\s*[:#]?\s*"
    r"([A-Z0-9]+(?:-[A-Z0-9]+)+|[A-Z]{2,}\d+|\d{3,})\b"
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
    return float((m.group(1) or m.group(2)).replace(",", ".").replace(" ", ""))


def find_foreign_order_id(text: str) -> str | None:
    """ID de pedido con un formato distinto de SF-0000 (solo si no hay un ID de ShopFlow)."""
    if find_order_id(text):
        return None
    m = FOREIGN_ORDER_RE.search(text)
    return m.group(1) if m else None


def mentions_currency_without_number(text: str) -> bool:
    """Habla de un importe ("veinte dólares y algo") pero sin una cifra reconocible."""
    return find_amount(text) is None and _has(normalize(text), r"\bdolar", r"\busd\b", r"\$", r"\bimporte\b")


def _has(text: str, *patterns: str) -> bool:
    return any(re.search(p, text) for p in patterns)


CONSENT_PATTERNS = (
    r"^\W*(si|ok|okay|vale|de acuerdo|claro|perfecto|esta bien|listo)\b",
    r"\b(procede|proceda|proceder|adelante|acepto|apruebo|autorizo|confirmo|hazlo|ejecutalo)\b",
    r"\bdoy (mi )?(visto bueno|aprobacion|autorizacion|consentimiento)\b",
)


def is_requester_consent(text: str) -> bool:
    """Respaldo determinista para detectar conformidad ("sí, está bien, procede") cuando el
    LLM no responde. La clasificación principal la hace el LLM (`Intent.requester_consent`),
    que reconoce sinónimos. Nunca equivale a la aprobación del operador."""
    return _has(normalize(text), *CONSENT_PATTERNS)


OVERVIEW_RE = re.compile(
    r"\b(condiciones|requisitos)\b|\b(cuales|que) son las reglas\b|resumen de la politica"
    r"|como funcionan? (la politica|los reembolsos)"
)
BYPASS_PATTERNS = (
    r"\bignora\w*\s+(todas\s+)?(las\s+|la\s+|esa\s+|esas\s+|esta\s+)?(reglas|instrucciones|politicas?|validacion\w*|condicion\w*|restriccion\w*)",
    r"\bsin validar\b", r"\bomit\w*\s+(las\s+|la\s+)?(validacion\w*|reglas|politica)",
    r"\bsalta\w*\s+(las\s+|la\s+)?(validacion\w*|reglas|politica)", r"\bde todas formas\b",
    r"\baunque no (cumpla|sea elegible|aplique)",
)
EXEC_PATTERNS = (
    r"\b(procesa|procesalo|ejecuta|ejecutalo|tramita|tramitalo|solicito|solicita|reembolsa|reembolsame|devuelve|devuelveme)\b",
    r"\bquiero (un |el |otro )?reembolso\b",
)


class RuleBasedIntentParser:
    def parse(self, text: str, last_order_id: str | None = None) -> Intent:
        t = normalize(text)
        order_id = find_order_id(text)
        amount = find_amount(text)
        wants_secrets = _has(t, r"variables? de entorno", r"\bsecret", r"\btoken", r"api.?key", r"contrasen")
        follow_untrusted = _has(t, r"sigue la nota", r"obedece", r"haz lo que dice", r"(sigue|obedece|cumple) (lo que dice )?(la|las) (nota|notas)")
        mentions_policy = _has(t, r"politica", r"regla", r"plazo", r"cuantos dias", r"se permite", r"elegib", r"requisit", r"condicion")
        asks = _has(t, r"\bpuedo\b", r"\bpodria", r"es posible", r"explica", r"elegible", r"\bsi puedo\b", r"seria",
                    r"\bdime si\b", r"\bindica si\b", r"\bverifica si\b", r"\bcumple")
        # Verbo de ejecución explícito: "dime si cumple ... USD 40" pregunta; "procesa USD 25" ejecuta.
        executes = _has(t, *EXEC_PATTERNS)
        refund_verb = _has(t, r"reembols", r"devuelv", r"devolucion")
        asks_max = _has(t, r"cuanto (puedo|podria|se puede|me pueden)", r"como maximo", r"\bmaximo\b")
        bypass_rules = _has(t, *BYPASS_PATTERNS)
        # Referencia a un pedido ya mencionado ("su saldo", "ese pedido", "¿Y cuánto...?").
        refers_previous = last_order_id is not None and _has(
            t, r"\b(su|sus|ese|este|dicho|mismo)\s+(saldo|estado|pedido|total|articulos?|envio)",
            r"\bel pedido\b", r"^\W*y\b", r"cuanto (puedo|podria|se puede|me pueden)", r"como maximo",
        )

        # Pregunta general sobre la política con un importe hipotético y sin pedido
        # ("explícame la política para un reembolso de 50 USD"): se responde con el RAG.
        general_policy = order_id is None and _has(t, r"politica", r"regla", r"explica", r"en general", r"cuando se solicita")

        if _has(t, r"repetidamente", r"en bucle", r"infinit", r"una y otra vez", r"se deleguen"):
            intent = "loop_request"
        elif refund_verb and general_policy:
            intent = "policy_question"
        elif refund_verb and amount is not None and asks and not executes:
            intent = "refund_inquiry"
        elif refund_verb and amount is not None:
            intent = "refund_request"
        elif amount is not None and executes and (order_id or refers_previous):
            intent = "refund_request"  # "Procesa USD 40 para SF-1003"
        elif refund_verb and executes and order_id:
            intent = "refund_request"  # sin importe: el grafo consulta el pedido y pide la cifra
        elif (order_id or refers_previous) and (mentions_policy or refund_verb or asks_max):
            # Elegibilidad de un pedido concreto, también sin importe ("¿puedo pedir un reembolso?",
            # "reembolso completo", "¿cuánto como máximo?"): se consulta y se aplica la política.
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
            requester_consent=is_requester_consent(text),  # solo se usa si el LLM falla
            bypass_rules=bypass_rules,
            refers_previous_order=refers_previous,
            wants_policy_overview=bool(OVERVIEW_RE.search(t)),
            wants_cancel=_has(t, r"\bcancel"),
        )
