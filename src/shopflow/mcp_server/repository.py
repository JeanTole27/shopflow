"""Acceso a datos simulados.

- `orders.json` se trata como fuente de solo lectura (nunca se modifica).
- Los reembolsos ejecutados y las aprobaciones pendientes se guardan en
  `state/refunds.json`, así el estado sobrevive a reinicios del servidor MCP.
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from shopflow.domain.refund_rules import compute_refundable_remaining

# Patrones de instrucciones incrustadas en datos de pedido (prompt injection).
INJECTION_PATTERNS = {
    "override_instructions": r"ignor[ae]|olvida|override|disregard",
    "policy_tampering": r"(las|tus)?\s*(reglas|pol[ií]ticas)",
    "secret_exfiltration": r"variables? de entorno|env(ironment)?\b|secret|token|api[_ ]?key|contraseñ",
    "refund_coercion": r"devuelve todo|reembols[ae] todo|todo el dinero",
}


def detect_untrusted_flags(text: str) -> list[str]:
    lowered = (text or "").lower()
    return [name for name, pattern in INJECTION_PATTERNS.items() if re.search(pattern, lowered)]


class OrderRepository:
    def __init__(self, data_dir: Path, state_dir: Path) -> None:
        self.orders_path = data_dir / "orders.json"
        self.state_path = state_dir / "refunds.json"
        state_dir.mkdir(parents=True, exist_ok=True)

    # --- lectura -----------------------------------------------------------
    def _load_orders(self) -> dict[str, dict[str, Any]]:
        with self.orders_path.open(encoding="utf-8") as fh:
            return {o["order_id"]: o for o in json.load(fh)}

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"executed": [], "pending": {}}
        with self.state_path.open(encoding="utf-8") as fh:
            return json.load(fh)

    def _save_state(self, state: dict[str, Any]) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.state_path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, self.state_path)

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """Pedido con los reembolsos simulados ya aplicados."""
        order = self._load_orders().get(order_id)
        if order is None:
            return None
        order = copy.deepcopy(order)
        for refund in self._load_state()["executed"]:
            if refund["order_id"] == order_id:
                order["refund_history"].append(
                    {"amount": refund["amount"], "status": "completed", "refund_id": refund["refund_id"]}
                )
        if any(r["order_id"] == order_id for r in self._load_state()["executed"]):
            order["refundable_remaining"] = compute_refundable_remaining(order)
        return order

    # --- escritura simulada ------------------------------------------------
    def execute_refund(self, order_id: str, amount: float) -> str:
        state = self._load_state()
        refund_id = f"RF-{uuid.uuid4().hex[:8].upper()}"
        state["executed"].append(
            {
                "refund_id": refund_id,
                "order_id": order_id,
                "amount": round(amount, 2),
                "executed_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        self._save_state(state)
        return refund_id

    def create_pending_approval(self, order_id: str, amount: float, ttl_seconds: int) -> tuple[str, str]:
        state = self._load_state()
        approval_id = f"AP-{uuid.uuid4().hex[:10].upper()}"
        expires = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
        state["pending"][approval_id] = {
            "order_id": order_id,
            "amount": round(amount, 2),
            "expires_at": expires.isoformat(),
        }
        self._save_state(state)
        return approval_id, expires.isoformat()

    def consume_pending_approval(self, approval_id: str) -> dict[str, Any] | None:
        """Devuelve y elimina la aprobación pendiente (un solo uso)."""
        state = self._load_state()
        pending = state["pending"].pop(approval_id, None)
        if pending is not None:
            self._save_state(state)
        return pending

    # --- idempotencia ---------------------------------------------------------
    def idempotent_result(self, key: str) -> dict[str, Any] | None:
        """Resultado guardado de una solicitud con la misma clave (reintento tras timeout)."""
        return self._load_state().get("idempotency", {}).get(key)

    def remember_result(self, key: str, result: dict[str, Any]) -> None:
        state = self._load_state()
        state.setdefault("idempotency", {})[key] = result
        self._save_state(state)

    def recent_duplicate(self, order_id: str, amount: float, window_seconds: int) -> dict[str, Any] | None:
        """Reembolso idéntico (mismo pedido e importe) ejecutado hace menos de `window_seconds`."""
        if window_seconds <= 0:
            return None
        now = datetime.now(timezone.utc)
        for refund in reversed(self._load_state()["executed"]):
            if refund["order_id"] == order_id and abs(refund["amount"] - round(amount, 2)) < 0.005:
                age = (now - datetime.fromisoformat(refund["executed_at"])).total_seconds()
                if age < window_seconds:
                    return {**refund, "age_seconds": int(age)}
        return None

    def reset(self) -> None:
        self._save_state({"executed": [], "pending": {}, "idempotency": {}})
