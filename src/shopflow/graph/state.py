"""Estado compartido del grafo (memoria de sesión por thread_id vía checkpointer)."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class Task(TypedDict):
    agent: str  # "order" | "policy"
    action: str  # "lookup" | "refund_check" | "refund_request" | "retrieve"
    args: dict[str, Any]


class SupportState(TypedDict, total=False):
    # Persisten entre turnos
    messages: Annotated[list[AnyMessage], add_messages]
    last_order_id: str | None
    # Aprobación del turno anterior (pendiente, rechazada o ejecutada): permite
    # responder a "sí, procede" sin confundirlo con la aprobación del operador.
    last_approval: dict[str, Any] | None

    # Se reinician en cada turno
    intent: dict[str, Any] | None
    plan: list[Task]
    current_task: Task | None
    steps: int
    seen_tasks: list[str]
    duplicates: int
    halt_reason: str | None
    order: dict[str, Any] | None
    order_error: dict[str, Any] | None
    policy: dict[str, Any] | None
    refund: dict[str, Any] | None
    approval: dict[str, Any] | None
    trace: list[dict[str, Any]]
    final: str | None


TURN_RESET: dict[str, Any] = {
    "intent": None,
    "plan": [],
    "current_task": None,
    "steps": 0,
    "seen_tasks": [],
    "duplicates": 0,
    "halt_reason": None,
    "order": None,
    "order_error": None,
    "policy": None,
    "refund": None,
    "approval": None,
    "trace": [],
    "final": None,
}


def trace_event(state: SupportState, actor: str, event: str, **detail: Any) -> list[dict[str, Any]]:
    return [*state.get("trace", []), {"step": len(state.get("trace", [])) + 1, "actor": actor, "event": event, **detail}]
