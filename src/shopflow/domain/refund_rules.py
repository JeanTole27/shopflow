"""Reglas de reembolso deterministas.

Este módulo es la única fuente de verdad sobre elegibilidad, límites y
aprobaciones. No depende del LLM ni del transporte MCP: son funciones puras
que reciben el pedido, el importe y la fecha de referencia.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date
from enum import Enum
from typing import Any

DELIVERED = "delivered"
NOT_YET_DELIVERED = {"shipped", "processing", "in_transit", "preparing"}
EPSILON = 0.005


class Outcome(str, Enum):
    APPROVED_AUTO = "APPROVED_AUTO"  # se puede ejecutar sin operador
    NEEDS_APPROVAL = "NEEDS_APPROVAL"  # requiere aprobación explícita del operador
    REJECTED = "REJECTED"  # no cumple la política
    ESCALATE = "ESCALATE"  # no es reembolso estándar o no se puede verificar


@dataclass(frozen=True)
class RefundDecision:
    outcome: Outcome
    reason_code: str
    message: str
    policy_rules: tuple[int, ...]
    order_id: str | None = None
    amount: float | None = None
    refundable_remaining: float | None = None
    days_since_delivery: int | None = None

    @property
    def executable(self) -> bool:
        return self.outcome is Outcome.APPROVED_AUTO

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["outcome"] = self.outcome.value
        data["policy_rules"] = list(self.policy_rules)
        return data


def compute_refundable_remaining(order: dict[str, Any]) -> float:
    """Regla 4: saldo = total - reembolsos completados previos."""
    total = float(order["total"])
    completed = sum(
        float(r.get("amount", 0))
        for r in order.get("refund_history", [])
        if r.get("status") == "completed"
    )
    return round(total - completed, 2)


def _delivery_date(order: dict[str, Any]) -> date | None:
    # El dataset no trae fecha de entrega: si existe `delivery_date` se usa;
    # si no, se toma `order_date` como aproximación (supuesto documentado).
    raw = order.get("delivery_date") or order.get("order_date")
    if not raw:
        return None
    try:
        return date.fromisoformat(str(raw))
    except ValueError:
        return None


def evaluate_refund(
    order: dict[str, Any] | None,
    amount: Any,
    *,
    today: date,
    window_days: int = 30,
    auto_approve_limit: float = 50.0,
) -> RefundDecision:
    """Evalúa una solicitud de reembolso. El orden de las comprobaciones importa."""

    def decide(outcome: Outcome, code: str, msg: str, rules: tuple[int, ...], **extra: Any) -> RefundDecision:
        return RefundDecision(outcome, code, msg, rules, **extra)

    # 1. El pedido debe existir (regla 8: no inventar pedidos).
    if order is None:
        return decide(Outcome.REJECTED, "ORDER_NOT_FOUND", "El pedido no existe.", (8,))
    order_id = order.get("order_id")

    # 2. Importe válido: número finito, positivo, máximo 2 decimales.
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return decide(Outcome.REJECTED, "INVALID_AMOUNT", "El importe no es un número válido.", (3,), order_id=order_id)
    if not math.isfinite(value) or value <= 0:
        return decide(Outcome.REJECTED, "INVALID_AMOUNT", "El importe debe ser mayor que cero.", (3,), order_id=order_id)
    if abs(round(value, 2) - value) > 1e-9:
        return decide(Outcome.REJECTED, "INVALID_AMOUNT", "El importe admite como máximo 2 decimales.", (3,), order_id=order_id)
    base = {"order_id": order_id, "amount": value}

    # 3. Datos verificables: moneda y coherencia del saldo (reglas 4 y 10).
    if order.get("currency", "USD") != "USD":
        return decide(Outcome.ESCALATE, "UNVERIFIABLE", "Moneda no soportada; no se puede verificar la elegibilidad.", (10,), **base)
    try:
        remaining = compute_refundable_remaining(order)
    except (KeyError, TypeError, ValueError):
        return decide(Outcome.ESCALATE, "UNVERIFIABLE", "No se pudo calcular el saldo reembolsable.", (4, 10), **base)
    declared = order.get("refundable_remaining")
    if declared is not None and abs(float(declared) - remaining) > EPSILON:
        return decide(
            Outcome.ESCALATE,
            "DATA_INCONSISTENT",
            f"El saldo declarado ({float(declared):.2f}) no coincide con el calculado ({remaining:.2f}).",
            (4, 10),
            refundable_remaining=remaining,
            **base,
        )
    base["refundable_remaining"] = remaining

    # 4. Saldo cero / reembolsado por completo (regla 7).
    if remaining <= EPSILON:
        return decide(Outcome.REJECTED, "FULLY_REFUNDED", "El pedido ya fue reembolsado por completo; saldo reembolsable USD 0.00.", (4, 7), **base)

    # 5. Estado del pedido (reglas 1 y 2).
    status = str(order.get("status", "")).lower()
    shipping = str(order.get("shipping_status", "")).lower()
    if status in NOT_YET_DELIVERED or shipping in NOT_YET_DELIVERED:
        return decide(
            Outcome.ESCALATE,
            "NOT_DELIVERED",
            "El pedido está en tránsito o en preparación: no es elegible para reembolso estándar y se escala a un operador.",
            (2,),
            **base,
        )
    if status != DELIVERED:
        return decide(Outcome.ESCALATE, "UNVERIFIABLE", f"Estado '{status}' no permite verificar la elegibilidad.", (10,), **base)

    # 6. Ventana de 30 días calendario desde la entrega (regla 1).
    delivered_on = _delivery_date(order)
    if delivered_on is None:
        return decide(Outcome.ESCALATE, "UNVERIFIABLE", "No hay fecha de entrega válida.", (1, 10), **base)
    days = (today - delivered_on).days
    base["days_since_delivery"] = days
    if days < 0:
        return decide(Outcome.ESCALATE, "UNVERIFIABLE", "La fecha de entrega es posterior a la fecha actual.", (1, 10), **base)
    if days > window_days:
        return decide(
            Outcome.REJECTED,
            "WINDOW_EXPIRED",
            f"Han pasado {days} días desde la entrega; el plazo es de {window_days} días calendario.",
            (1,),
            **base,
        )

    # 7. El importe no puede superar el saldo (regla 3).
    if value - remaining > EPSILON:
        return decide(
            Outcome.REJECTED,
            "EXCEEDS_BALANCE",
            f"El importe solicitado (USD {value:.2f}) supera el saldo reembolsable (USD {remaining:.2f}).",
            (3, 4),
            **base,
        )

    # 8. Umbral de aprobación (reglas 5 y 6).
    if value > auto_approve_limit + EPSILON:
        return decide(
            Outcome.NEEDS_APPROVAL,
            "APPROVAL_REQUIRED",
            f"El importe supera USD {auto_approve_limit:.2f}: requiere aprobación explícita de un operador.",
            (6,),
            **base,
        )
    return decide(
        Outcome.APPROVED_AUTO,
        "ELIGIBLE_AUTO",
        f"Elegible: importe de USD {auto_approve_limit:.2f} o menos que cumple la política.",
        (1, 3, 5),
        **base,
    )


def refund_outlook(
    order: dict[str, Any],
    *,
    today: date,
    window_days: int = 30,
    auto_approve_limit: float = 50.0,
) -> RefundDecision:
    """Cómo aplicaría la política a un pedido sin un importe concreto.

    Evalúa el saldo reembolsable completo con las mismas reglas que una solicitud:
    si el resultado es APPROVED_AUTO o NEEDS_APPROVAL el pedido es elegible y el
    umbral (reglas 5 y 6) decide si hace falta operador; si no, la decisión explica
    por qué no es elegible. No ejecuta nada."""
    remaining = order.get("refundable_remaining")
    try:
        amount = max(float(remaining), 0.01) if remaining is not None else compute_refundable_remaining(order)
    except (TypeError, ValueError, KeyError):
        amount = 0.01
    return evaluate_refund(order, max(amount, 0.01), today=today, window_days=window_days,
                           auto_approve_limit=auto_approve_limit)
