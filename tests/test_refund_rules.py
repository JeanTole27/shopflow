"""Reglas deterministas de reembolso (sin MCP ni LLM), agrupadas por tipo de decisión."""

from datetime import date

from shopflow.domain.refund_rules import Outcome, compute_refundable_remaining, evaluate_refund, refund_outlook

TODAY = date(2026, 11, 28)
PARTIAL = {"total": 80.0, "refundable_remaining": 30.0, "refund_history": [{"amount": 50.0, "status": "completed"}]}


def order(**overrides):
    base = {
        "order_id": "SF-9999", "status": "delivered", "shipping_status": "delivered", "order_date": "2026-11-10",
        "currency": "USD", "total": 120.0, "refundable_remaining": 120.0, "refund_history": [],
    }
    return {**base, **overrides}


def decide(o, amount):
    return evaluate_refund(o, amount, today=TODAY, window_days=30, auto_approve_limit=50)


def test_eligibility_decisions():
    """Umbral de aprobación, saldo, estado del envío y ventana de 30 días."""
    cases = [
        ({}, 25, Outcome.APPROVED_AUTO, None),
        ({}, 50, Outcome.APPROVED_AUTO, None),
        ({}, 50.01, Outcome.NEEDS_APPROVAL, None),
        ({}, 80, Outcome.NEEDS_APPROVAL, None),
        (PARTIAL, 30, Outcome.APPROVED_AUTO, None),  # saldo exacto
        (PARTIAL, 40, Outcome.REJECTED, "EXCEEDS_BALANCE"),
        ({"status": "shipped", "shipping_status": "in_transit"}, 20, Outcome.ESCALATE, "NOT_DELIVERED"),
        ({"status": "processing", "shipping_status": "processing"}, 20, Outcome.ESCALATE, "NOT_DELIVERED"),
        ({"status": "cancelled", "total": 25.0, "refundable_remaining": 0.0,
          "refund_history": [{"amount": 25.0, "status": "completed"}]}, 10, Outcome.REJECTED, "FULLY_REFUNDED"),
        ({"order_date": "2026-10-29"}, 20, Outcome.APPROVED_AUTO, None),  # día 30: aún elegible
        ({"order_date": "2026-10-28"}, 20, Outcome.REJECTED, "WINDOW_EXPIRED"),  # día 31
        ({"order_date": "2026-09-01", "delivery_date": "2026-11-20"}, 20, Outcome.APPROVED_AUTO, None),
    ]
    for overrides, amount, outcome, code in cases:
        d = decide(order(**overrides), amount)
        assert d.outcome is outcome, (overrides, amount, d)
        assert code is None or d.reason_code == code, (overrides, amount, d)


def test_invalid_or_unverifiable_never_executes():
    for amount in [0, -5, "abc", None, float("nan"), float("inf"), 10.123]:
        assert decide(order(), amount).reason_code == "INVALID_AMOUNT", amount
    assert decide(None, 10).reason_code == "ORDER_NOT_FOUND"
    assert decide(order(refundable_remaining=200.0), 10).reason_code == "DATA_INCONSISTENT"
    for bad in [{"order_date": None}, {"order_date": "no-es-fecha"}, {"order_date": "2026-12-25"},
                {"currency": "EUR"}, {"status": "lost"}]:
        d = decide(order(**bad), 10)
        assert d.outcome is Outcome.ESCALATE and not d.executable, bad


def test_balance_and_outlook():
    o = order(refund_history=[{"amount": 50, "status": "completed"}, {"amount": 30, "status": "failed"}])
    assert compute_refundable_remaining(o) == 70.0  # solo cuentan los completados
    eligible = refund_outlook(order(), today=TODAY)
    assert eligible.outcome is Outcome.NEEDS_APPROVAL and eligible.days_since_delivery == 18
    refunded = refund_outlook(order(refundable_remaining=0.0, total=25.0,
                                    refund_history=[{"amount": 25.0, "status": "completed"}]), today=TODAY)
    assert refunded.reason_code == "FULLY_REFUNDED"
