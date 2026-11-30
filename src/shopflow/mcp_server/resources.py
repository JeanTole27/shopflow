"""Resource MCP: documento de política de reembolsos."""

from __future__ import annotations

from shopflow.config import get_settings

POLICY_URI = "policy://refunds"


def refund_policy() -> str:
    """Política de reembolsos de ShopFlow (markdown). Fuente para el módulo RAG."""
    return (get_settings().data_dir / "refund_policy.md").read_text(encoding="utf-8")
