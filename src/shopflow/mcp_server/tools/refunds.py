"""Herramientas MCP: solicitud y confirmación de reembolsos simulados.

Toda decisión pasa por `domain.refund_rules.evaluate_refund` (determinista).
La ejecución de importes > USD 50 solo ocurre en `confirm_refund`, que exige un
token firmado por el operador; esa herramienta no se expone al LLM.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated

from pydantic import Field

from shopflow.config import get_settings
from shopflow.domain.approvals import verify_approval
from shopflow.domain.refund_rules import Outcome, evaluate_refund
from shopflow.mcp_server.schemas import Amount, OrderId, RefundResult, ToolError
from shopflow.mcp_server.tools.common import get_repository, maybe_simulate_failure


def _from_decision(decision, **extra) -> RefundResult:
    return RefundResult(
        ok=True,
        outcome=decision.outcome.value,
        order_id=decision.order_id,
        amount=decision.amount,
        reason_code=decision.reason_code,
        message=decision.message,
        policy_rules=list(decision.policy_rules),
        refundable_remaining=decision.refundable_remaining,
        details={"days_since_delivery": decision.days_since_delivery},
        **extra,
    )


def _error(code: str, message: str) -> RefundResult:
    return RefundResult(ok=False, outcome="ERROR", message=message, error=ToolError(code=code, message=message))


async def request_refund(
    order_id: OrderId,
    amount: Amount,
    dry_run: Annotated[
        bool, Field(description="Si es true solo evalúa la elegibilidad, sin ejecutar ni crear aprobaciones.")
    ] = False,
    idempotency_key: Annotated[
        str | None,
        Field(pattern=r"^[A-Za-z0-9_-]{8,64}$",
              description="Clave única por intento. Un reintento con la misma clave devuelve el resultado original."),
    ] = None,
) -> RefundResult:
    """Valida y simula una solicitud de reembolso según la política de ShopFlow.

    - Importe <= USD 50 y elegible: se ejecuta automáticamente (outcome EXECUTED).
    - Importe > USD 50 y elegible: NO se ejecuta; devuelve NEEDS_APPROVAL con un approval_id.
    - No elegible: REJECTED o ESCALATE, sin ejecutar.
    - Reintento con la misma `idempotency_key`: devuelve el resultado original (replayed=true).
    - Mismo pedido e importe ya ejecutado hace poco (doble envío): DUPLICATE_REQUEST, sin ejecutar.
    """
    await maybe_simulate_failure()
    settings = get_settings()
    repo = get_repository()
    if idempotency_key and not dry_run:
        previous = repo.idempotent_result(idempotency_key)
        if previous is not None:
            return RefundResult.model_validate({**previous, "replayed": True})
    decision = evaluate_refund(
        repo.get_order(order_id),
        amount,
        today=settings.today,
        window_days=settings.refund_window_days,
        auto_approve_limit=settings.auto_approve_limit,
    )
    if dry_run:
        return _from_decision(decision, dry_run=True)

    if decision.outcome is Outcome.APPROVED_AUTO:
        duplicate = repo.recent_duplicate(order_id, decision.amount, settings.duplicate_window_seconds)
        if duplicate:
            result = _from_decision(decision)
            result.outcome, result.reason_code = "REJECTED", "DUPLICATE_REQUEST"
            result.message = (f"Ya se ejecutó un reembolso idéntico de USD {duplicate['amount']:.2f} para {order_id} "
                              f"hace {duplicate['age_seconds']} s ({duplicate['refund_id']}); no se repite para evitar "
                              "un doble cobro. Si es intencional, vuelve a solicitarlo más tarde.")
            return result
        refund_id = repo.execute_refund(order_id, decision.amount)
        result = _from_decision(decision, executed=True, refund_id=refund_id)
        result.outcome = "EXECUTED"
        result.refundable_remaining = round(decision.refundable_remaining - decision.amount, 2)
        result.message = f"Reembolso simulado ejecutado: USD {decision.amount:.2f} ({refund_id})."
    elif decision.outcome is Outcome.NEEDS_APPROVAL:
        approval_id, expires = repo.create_pending_approval(order_id, decision.amount, settings.approval_ttl_seconds)
        result = _from_decision(decision, approval_id=approval_id, approval_expires_at=expires)
    else:
        return _from_decision(decision)
    if idempotency_key:
        repo.remember_result(idempotency_key, result.model_dump(mode="json"))
    return result


async def confirm_refund(
    approval_id: Annotated[str, Field(pattern=r"^AP-[0-9A-F]{10}$", description="ID devuelto por request_refund.")],
    operator_token: Annotated[str, Field(min_length=64, max_length=64, description="Firma del operador.")],
) -> RefundResult:
    """Ejecuta un reembolso previamente marcado como NEEDS_APPROVAL. Requiere la firma del operador.

    USO EXCLUSIVO DEL CANAL DEL OPERADOR. Revalida la política antes de ejecutar.
    """
    await maybe_simulate_failure()
    settings = get_settings()
    repo = get_repository()
    if not verify_approval(approval_id, operator_token, settings.operator_secret):
        return _error("INVALID_APPROVAL", "La firma del operador no es válida; no se ejecuta el reembolso.")
    pending = repo.consume_pending_approval(approval_id)
    if pending is None:
        return _error("APPROVAL_NOT_FOUND", "La aprobación no existe o ya fue utilizada.")
    if datetime.fromisoformat(pending["expires_at"]) < datetime.now(timezone.utc):
        return _error("APPROVAL_EXPIRED", "La aprobación expiró; se debe solicitar de nuevo.")

    # Revalidación: el saldo o el estado pudieron cambiar desde la solicitud.
    decision = evaluate_refund(
        repo.get_order(pending["order_id"]),
        pending["amount"],
        today=settings.today,
        window_days=settings.refund_window_days,
        auto_approve_limit=settings.auto_approve_limit,
    )
    if decision.outcome not in (Outcome.NEEDS_APPROVAL, Outcome.APPROVED_AUTO):
        return _from_decision(decision)

    refund_id = repo.execute_refund(pending["order_id"], pending["amount"])
    result = _from_decision(decision, executed=True, refund_id=refund_id, approval_id=approval_id)
    result.outcome = "EXECUTED"
    result.refundable_remaining = round(decision.refundable_remaining - decision.amount, 2)
    result.message = f"Reembolso aprobado por operador y ejecutado: USD {decision.amount:.2f} ({refund_id})."
    return result
