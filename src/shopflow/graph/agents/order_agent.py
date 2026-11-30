"""Agente de pedidos: único componente que invoca las tools MCP de pedidos y reembolsos."""

from __future__ import annotations

from typing import Any

from shopflow.graph.state import SupportState, trace_event
from shopflow.mcp_client import MCPGateway, ToolUnavailable

ACTOR = "order_agent"


def build_order_agent(gateway: MCPGateway):
    async def order_agent(state: SupportState) -> dict[str, Any]:
        task = state["current_task"]
        action, args = task["action"], task["args"]
        updates: dict[str, Any] = {}

        if action == "lookup":
            tool, tool_args = "get_order_status", {"order_id": args["order_id"]}
        elif action == "refund_check":
            tool, tool_args = "request_refund", {"order_id": args["order_id"], "amount": args["amount"], "dry_run": True}
        elif action == "refund_request":
            tool, tool_args = "request_refund", {"order_id": args["order_id"], "amount": args["amount"]}
        else:  # pragma: no cover - el coordinador solo genera acciones conocidas
            raise ValueError(f"Acción desconocida: {action}")

        try:
            result, attempts = await gateway.call(tool, tool_args)
        except ToolUnavailable as exc:
            return {
                "order_error": {"code": "MCP_UNAVAILABLE", "message": str(exc), "attempts": exc.attempts, "tool": tool},
                "plan": [],  # sin datos verificados no se continúa el flujo (regla 10)
                "trace": trace_event(state, ACTOR, "tool_failed", tool=tool, args=tool_args, attempts=exc.attempts, error=exc.last_error),
            }

        trace = trace_event(state, ACTOR, "tool_call", tool=tool, args=tool_args, attempts=attempts,
                            ok=result.get("ok"), outcome=result.get("outcome"))
        if action == "lookup":
            if result.get("ok"):
                updates["order"] = result["order"]
                updates["last_order_id"] = result["order"]["order_id"]
            else:
                updates["order_error"] = result.get("error")
                updates["plan"] = []
        else:
            updates["refund"] = result
            if result.get("outcome") == "NEEDS_APPROVAL" and result.get("approval_id"):
                updates["approval"] = {"status": "pending", "approval_id": result["approval_id"],
                                       "order_id": result["order_id"], "amount": result["amount"]}
        updates["trace"] = trace
        return updates

    return order_agent
