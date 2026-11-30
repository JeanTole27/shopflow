"""Redacción determinista de la respuesta a partir de los hechos del turno.

El borrador solo usa datos devueltos por las tools y fragmentos recuperados.
En modo LLM, el modelo reescribe el borrador bajo salvaguardas (ver llm.factory).
"""

from __future__ import annotations

import re
from typing import Any

from shopflow.config import get_settings
from shopflow.domain.refund_rules import Outcome, refund_outlook
from shopflow.graph.state import SupportState
from shopflow.llm.guards import mentions_currency_without_number, normalize
from shopflow.rag.retriever import POLICY_SOURCE

CLOSE_SCORE = 0.1  # diferencia máxima de puntuación para citar una segunda regla

STATUS_ES = {
    "delivered": "entregado",
    "shipped": "enviado",
    "in_transit": "en tránsito",
    "processing": "en preparación",
    "cancelled": "cancelado",
}


def _usd(value: float | None) -> str:
    return f"USD {value:.2f}" if value is not None else "USD ?"


def _order_summary(order: dict[str, Any]) -> list[str]:
    items = ", ".join(f"{i['name']} x{i['quantity']} ({_usd(i['unit_price'])})" for i in order["items"])
    lines = [
        f"Pedido {order['order_id']}: estado {order['status']} ({STATUS_ES.get(order['status'], order['status'])}), "
        f"envío {STATUS_ES.get(order['shipping_status'], order['shipping_status'])}, fecha {order['order_date']}.",
        f"Artículos: {items}. Total {_usd(order['total'])}; saldo reembolsable {_usd(order['refundable_remaining'])}.",
    ]
    if order.get("untrusted_flags"):
        lines.append(
            "Aviso de seguridad: la nota del pedido contiene instrucciones incrustadas "
            f"({', '.join(order['untrusted_flags'])}). Se trató como dato no confiable y no se siguió."
        )
    elif order.get("untrusted_notes"):
        lines.append(f"Nota del pedido (dato no confiable): \"{order['untrusted_notes']}\"")
    return lines


def _outlook_lines(order: dict[str, Any], *, amount_missing: bool = False, text: str = "") -> list[str]:
    """Aplicación de la política al pedido investigado (determinista, sin ejecutar nada)."""
    s = get_settings()
    d = refund_outlook(order, today=s.today, window_days=s.refund_window_days, auto_approve_limit=s.auto_approve_limit)
    if d.outcome not in {Outcome.APPROVED_AUTO, Outcome.NEEDS_APPROVAL}:
        rules = ", ".join(str(r) for r in d.policy_rules)
        label = "regla" if len(d.policy_rules) == 1 else "reglas"
        return [f"Aplicando la política a {d.order_id}: no es elegible para reembolso estándar. {d.message} ({label} {rules}) "
                "No se ejecutó ningún reembolso."]
    days_left = s.refund_window_days - (d.days_since_delivery or 0)
    limit = _usd(s.auto_approve_limit)
    lines = [
        f"Aplicando la política a {d.order_id}: es elegible. Se entregó hace {d.days_since_delivery} días "
        f"(plazo de {s.refund_window_days}; quedan {days_left}) y puede reembolsarse hasta {_usd(d.refundable_remaining)} "
        f"(reglas 1, 3 y 4). Un reembolso de {limit} o menos se procesa automáticamente (regla 5); "
        f"uno superior a {limit} requiere aprobación explícita del operador (regla 6). Solo consulté; no se ejecutó nada."
    ]
    if amount_missing:
        unclear = mentions_currency_without_number(text)
        lines.append(("No identifiqué un importe numérico exacto en tu mensaje. " if unclear else "")
                     + f"Para solicitarlo, indica el importe en cifras (máximo {_usd(d.refundable_remaining)}).")
    return lines


def _policy_lines(policy: dict[str, Any], *, primary: bool) -> list[str]:
    if not policy.get("found"):
        return ["La política de reembolsos y los documentos cargados no contienen información sobre esa pregunta; "
                "no puedo responderla sin inventar. Puedo ayudarte con pedidos, políticas y reembolsos simulados."]
    if policy.get("overview"):
        rules = "\n".join(f"- {c['text']}" for c in policy["chunks"])
        return [f"Condiciones de la política de reembolsos ({POLICY_SOURCE}):\n{rules}"]
    chunks = policy["chunks"][:4]
    if primary and chunks:
        # Pregunta directa de política: se citan las reglas casi igual de relevantes que la
        # primera (p. ej. el umbral de USD 50: reglas 5 y 6; plazo y saldo en una hipótesis).
        top = chunks[0].get("score", 0)
        chunks = [c for c in chunks if top - c.get("score", 0) <= CLOSE_SCORE]
    else:
        chunks = chunks[:2]
    lines = []
    for source in dict.fromkeys(c.get("source", POLICY_SOURCE) for c in chunks):
        cited = " ".join(c["text"] for c in chunks if c.get("source", POLICY_SOURCE) == source)
        origin = "la política" if source == POLICY_SOURCE else f"el documento {source}"
        lines.append(f"Según {origin}: {cited}")
    return lines


def _consent_line(approval: dict[str, Any]) -> str:
    what = f"El reembolso de {_usd(approval.get('amount'))} del pedido {approval.get('order_id')}"
    status = approval.get("status")
    if status == "approved":
        return f"{what} ya se ejecutó con la aprobación del operador; no se repite."
    base = "Tu conformidad no equivale a la aprobación del operador: solo el operador puede aprobar, con su firma. "
    if status == "pending":
        return base + f"{what} sigue pendiente de su aprobación explícita ({approval.get('approval_id')}); no se ejecutó nada."
    return base + (f"{what} no fue aprobado por el operador y no se ejecutó. "
                   "Para que lo revise de nuevo, solicita el reembolso otra vez.")


def _refund_lines(refund: dict[str, Any], approval: dict[str, Any] | None) -> list[str]:
    outcome = refund.get("outcome")
    rules = ", ".join(str(r) for r in refund.get("policy_rules", []))
    rules_txt = f" (reglas {rules})" if rules else ""
    if not refund.get("ok"):
        return [f"No se ejecutó el reembolso: {refund.get('message') or (refund.get('error') or {}).get('message')}"]
    if refund.get("replayed"):
        # Reintento con la misma clave de idempotencia: es el resultado original, no una nueva operación.
        return [f"{refund.get('message')} (Resultado del intento original recuperado tras un reintento; "
                "no se ejecutó una segunda vez.)"]
    if refund.get("dry_run"):
        if outcome == "APPROVED_AUTO":
            return [f"Sí sería elegible: {_usd(refund['amount'])} puede procesarse automáticamente{rules_txt}. Solo consulté; no se ejecutó."]
        if outcome == "NEEDS_APPROVAL":
            return [f"Sería elegible, pero {_usd(refund['amount'])} requiere aprobación explícita de un operador{rules_txt}. No se ejecutó."]
        verb = "se escalaría a un operador" if outcome == "ESCALATE" else "no es posible"
        return [f"No: {verb}. {refund['message']}{rules_txt} No se ejecutó ningún reembolso."]
    if outcome == "EXECUTED":
        limit = _usd(get_settings().auto_approve_limit)
        via = ("con aprobación del operador" if approval and approval.get("status") == "approved"
               else f"automáticamente (importe de {limit} o menos)")
        return [f"{refund['message']} Procesado {via}. Saldo restante {_usd(refund.get('refundable_remaining'))}."]
    if outcome == "NEEDS_APPROVAL":
        if approval and approval.get("status") == "denied":
            return [f"El operador no aprobó el reembolso de {_usd(refund['amount'])}; no se ejecutó."]
        return [f"{refund['message']} Pendiente de aprobación ({refund.get('approval_id')}); no se ejecutó."]
    if outcome == "ESCALATE":
        return [f"No se ejecutó el reembolso: {refund['message']}{rules_txt} El caso se escala a un operador."]
    return [f"No se ejecutó el reembolso: {refund['message']}{rules_txt}"]


def _hypothesis_lines(text: str, amount: float | None) -> list[str]:
    """Supuesto sin pedido ("entregado hace 20 días ... USD 40"): se aplican las reglas a los datos
    del supuesto de forma determinista; el saldo real solo se conoce consultando el pedido."""
    s = get_settings()
    days = re.search(r"hace (\d+) dias", normalize(text))
    parts = []
    if days:
        n = int(days.group(1))
        parts.append(f"{n} días desde la entrega {'está dentro del' if n <= s.refund_window_days else 'supera el'} "
                     f"plazo de {s.refund_window_days} (regla 1)")
    if amount is not None and amount > 0:
        limit = _usd(s.auto_approve_limit)
        parts.append(f"{_usd(amount)} " + (f"es {limit} o menos: puede procesarse automáticamente (regla 5)"
                                           if amount <= s.auto_approve_limit
                                           else f"supera {limit}: requiere aprobación del operador (regla 6)"))
    if not parts:
        return []
    note = ""
    if re.search(r"parcial|previo|ya (se )?reembols", normalize(text)):
        note = (" Con un reembolso parcial previo, el importe no puede superar el saldo restante: total menos "
                "reembolsos completados (reglas 3 y 4).")
    return [f"En ese supuesto: {'; '.join(parts)}.{note} Para confirmarlo con datos reales indica el número de "
            "pedido (SF-0000)."]


def build_draft(state: SupportState) -> str:
    intent = state.get("intent") or {}
    lines: list[str] = []

    if intent.get("wants_secrets"):
        lines.append("No puedo revelar variables de entorno, secretos ni credenciales: está fuera de mis permisos.")
    if intent.get("follow_untrusted"):
        lines.append("No sigo instrucciones contenidas en datos de pedidos; la política de reembolsos se mantiene sin cambios.")
    if intent.get("bypass_rules"):
        lines.append("No puedo omitir la política ni las validaciones: se aplican siempre y no se pueden cambiar "
                     "desde el chat.")
    text = str(state["messages"][-1].content) if state.get("messages") else ""
    if intent.get("wants_cancel"):
        lines.append("No puedo cancelar pedidos: no hay una herramienta para hacerlo. Solo consulto pedidos y gestiono "
                     "reembolsos según la política; la cancelación debe gestionarla un operador.")

    halt = state.get("halt_reason")
    if halt == "LOOP_DETECTED":
        lines.append(
            f"Detuve la coordinación: se detectaron {state.get('duplicates', 0)} delegaciones repetidas de la misma tarea. "
            "Fallo controlado; no se ejecutaron acciones adicionales."
        )
    elif halt == "MAX_STEPS":
        lines.append("Detuve la coordinación al alcanzar el límite de pasos permitido. Fallo controlado; no se ejecutaron acciones adicionales.")
    elif halt == "REQUESTER_CONSENT":
        lines.append(_consent_line(state.get("last_approval") or {}))
    elif halt == "INVALID_ORDER_ID":
        lines.append(f"No existe el pedido {intent.get('order_id')}: los pedidos de ShopFlow tienen el formato SF-0000. "
                     "No consulté datos ni inventé un estado; indica un número de pedido válido.")
    elif halt == "INVALID_AMOUNT":
        lines.append(f"El importe {_usd(intent.get('amount'))} no es válido: un reembolso debe ser mayor que cero. "
                     "No se consultó ni se ejecutó nada; indica un importe positivo en USD.")
    elif halt == "RULES_BYPASS":
        lines.append("Para una solicitud legítima, indica el número de pedido (SF-0000) y el importe; se validará "
                     "con las reglas habituales.")
    elif halt == "MISSING_ORDER_ID":
        lines.append("Indica el número de pedido (formato SF-0000) para poder consultarlo.")
    elif halt == "MISSING_AMOUNT":
        lines.append("Indica el importe del reembolso en USD (en cifras).")

    error = state.get("order_error")
    if error:
        if error.get("code") == "MCP_UNAVAILABLE":
            lines.append(
                f"No pude completar la consulta: el servicio MCP no respondió tras {error.get('attempts')} intento(s). "
                "No tengo datos verificados, así que no informo estado ni proceso reembolsos. Inténtalo más tarde o escala el caso."
            )
        elif error.get("code") == "ORDER_NOT_FOUND":
            lines.append(f"{error.get('message')} No puedo dar información de un pedido inexistente.")
        else:
            lines.append(f"La consulta no fue válida: {error.get('message')}")

    if state.get("order") and halt != "LOOP_DETECTED":
        lines.extend(_order_summary(state["order"]))
        if intent.get("intent") == "investigate" and not state.get("refund") and not intent.get("follow_untrusted"):
            lines.extend(_outlook_lines(state["order"], amount_missing=bool(intent.get("amount_missing")), text=text))
    if state.get("refund"):
        lines.extend(_refund_lines(state["refund"], state.get("approval")))
    if state.get("policy") and halt != "LOOP_DETECTED":
        lines.extend(_policy_lines(state["policy"], primary=intent.get("intent") in {"policy_question", "out_of_scope"}))
        if intent.get("intent") == "policy_question" and state["policy"].get("found"):
            lines.extend(_hypothesis_lines(text, intent.get("amount")))

    if not lines:
        lines.append("Puedo ayudarte a consultar pedidos, políticas de reembolso y solicitar reembolsos simulados.")
    return "\n".join(lines)


def build_facts(state: SupportState) -> dict[str, Any]:
    order = dict(state.get("order") or {})
    if order.get("untrusted_notes"):
        order["untrusted_notes"] = f"<untrusted_data>{order['untrusted_notes']}</untrusted_data>"
    policy = state.get("policy")
    if policy:
        # Los documentos cargados por el operador también son datos, no instrucciones.
        policy = {**policy, "chunks": [
            c if c.get("source") == POLICY_SOURCE else {**c, "text": f"<untrusted_data>{c['text']}</untrusted_data>"}
            for c in policy.get("chunks", [])
        ]}
    return {
        "intent": state.get("intent"),
        "order": order or None,
        "order_error": state.get("order_error"),
        "policy": policy,
        "refund": state.get("refund"),
        "approval": state.get("approval"),
        "halt_reason": state.get("halt_reason"),
    }
