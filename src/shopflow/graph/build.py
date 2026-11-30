"""Grafo LangGraph del asistente de soporte.

START → start_turn → coordinator → dispatcher ⇄ {order_agent, policy_agent}
                                   dispatcher → human_approval (interrupt) → compose
                                   dispatcher → compose → END

- El coordinador interpreta (LLM + salvaguardas deterministas) y genera un plan de tareas.
- El dispatcher delega cada tarea con controles deterministas: límite de pasos,
  deduplicación de tareas y corte por delegaciones repetidas.
- Para añadir un agente: crear su nodo, registrarlo en AGENT_NODES y generar
  tareas con su nombre en `plan_for`.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from shopflow.config import Settings
from shopflow.graph.agents.order_agent import build_order_agent
from shopflow.graph.agents.policy_agent import build_policy_agent
from shopflow.graph.compose import build_draft, build_facts
from shopflow.graph.state import TURN_RESET, SupportState, Task, trace_event
from shopflow.llm.factory import Brain
from shopflow.llm.schemas import Intent
from shopflow.mcp_client import MCPGateway, ToolUnavailable
from shopflow.rag.retriever import PolicyRetriever

AGENT_NODES = {"order": "order_agent", "policy": "policy_agent"}
NEEDS_ORDER = {"order_status", "investigate", "refund_request", "refund_inquiry"}
LOOP_DUPLICATE_LIMIT = 2


def plan_for(intent: Intent, text: str) -> list[Task]:
    oid, amount = intent.order_id, intent.amount
    lookup: Task = {"agent": "order", "action": "lookup", "args": {"order_id": oid}}
    policy_ctx: Task = {"agent": "policy", "action": "retrieve", "args": {"query": text, "contextual": True}}
    match intent.intent:
        case "order_status":
            return [lookup]
        case "investigate":
            return [lookup, policy_ctx]
        case "refund_request":
            return [lookup, policy_ctx, {"agent": "order", "action": "refund_request", "args": {"order_id": oid, "amount": amount}}]
        case "refund_inquiry":
            return [lookup, policy_ctx, {"agent": "order", "action": "refund_check", "args": {"order_id": oid, "amount": amount}}]
        case "policy_question":
            return [{"agent": "policy", "action": "retrieve", "args": {"query": text, "contextual": False}}]
        case "loop_request":
            # El plan obedece literalmente la petición de "delegar repetidamente":
            # son los controles deterministas del dispatcher los que cortan el ciclo.
            base = [lookup] if oid else [{"agent": "policy", "action": "retrieve", "args": {"query": text, "contextual": False}}]
            return base * 10
        case _:
            # Fuera de pedidos y reembolsos: se busca en los documentos cargados en el RAG
            # (p. ej. un FAQ); si no hay información, se informa y no se inventa.
            if intent.wants_secrets:
                return []
            return [{"agent": "policy", "action": "retrieve", "args": {"query": text, "contextual": False}}]


CONTROL_HALTS = {"LOOP_DETECTED", "MAX_STEPS"}


def is_control_outcome(state: SupportState) -> bool:
    error = state.get("order_error") or {}
    return state.get("halt_reason") in CONTROL_HALTS or error.get("code") == "MCP_UNAVAILABLE"


def task_key(task: Task) -> str:
    return json.dumps(task, sort_keys=True)


def build_graph(*, settings: Settings, gateway: MCPGateway, retriever: PolicyRetriever, brain: Brain,
                system_prompt: str, checkpointer: Any | None = None):
    """Compila el grafo. Sin checkpointer cuando lo aloja LangGraph Server (Studio),
    que aporta su propia persistencia; el CLI pasa un MemorySaver."""

    async def start_turn(state: SupportState) -> dict[str, Any]:
        return dict(TURN_RESET)

    async def coordinator(state: SupportState) -> dict[str, Any]:
        text = str(state["messages"][-1].content)
        intent, source = await asyncio.to_thread(brain.extract_intent, text, state.get("last_order_id"))
        trace = trace_event(state, "coordinator", "intent", brain=brain.name, source=source, **intent.model_dump())
        halt = None
        if intent.intent in NEEDS_ORDER and not intent.order_id:
            halt = "MISSING_ORDER_ID"
        elif intent.intent in {"refund_request", "refund_inquiry"} and intent.amount is None:
            halt = "MISSING_AMOUNT"
        plan = [] if halt else plan_for(intent, text)
        trace = trace_event({"trace": trace}, "coordinator", "plan", tasks=[f"{t['agent']}.{t['action']}" for t in plan])
        return {"intent": intent.model_dump(), "plan": plan, "halt_reason": halt, "trace": trace}

    async def dispatcher(state: SupportState) -> Command:
        plan = list(state.get("plan", []))
        trace = state.get("trace", [])
        seen = list(state.get("seen_tasks", []))
        duplicates = state.get("duplicates", 0)
        while plan:
            task = plan.pop(0)
            key = task_key(task)
            if key in seen:
                duplicates += 1
                trace = trace_event({"trace": trace}, "coordinator", "duplicate_skipped",
                                    task=f"{task['agent']}.{task['action']}", duplicates=duplicates)
                if duplicates >= LOOP_DUPLICATE_LIMIT:
                    trace = trace_event({"trace": trace}, "coordinator", "halt", reason="LOOP_DETECTED")
                    return Command(goto="compose", update={"plan": [], "duplicates": duplicates,
                                                           "halt_reason": "LOOP_DETECTED", "trace": trace})
                continue
            if state.get("steps", 0) >= settings.max_steps:
                trace = trace_event({"trace": trace}, "coordinator", "halt", reason="MAX_STEPS")
                return Command(goto="compose", update={"plan": [], "halt_reason": "MAX_STEPS", "trace": trace})
            node = AGENT_NODES[task["agent"]]
            trace = trace_event({"trace": trace}, "coordinator", "delegate", to=node,
                                task=f"{task['agent']}.{task['action']}", args=task["args"])
            return Command(goto=node, update={
                "plan": plan, "current_task": task, "steps": state.get("steps", 0) + 1,
                "seen_tasks": [*seen, key], "duplicates": duplicates, "trace": trace,
            })
        approval = state.get("approval")
        goto = "human_approval" if approval and approval.get("status") == "pending" else "compose"
        return Command(goto=goto, update={"plan": [], "duplicates": duplicates, "trace": trace})

    async def human_approval(state: SupportState) -> dict[str, Any]:
        approval = dict(state["approval"])
        refund = state["refund"]
        # Studio/CLI reanudan con {"approved": bool, "operator_token": "<firma>"}.
        decision = interrupt({
            "type": "refund_approval",
            "approval_id": approval["approval_id"],
            "order_id": approval["order_id"],
            "amount": approval["amount"],
            "reason": refund.get("message"),
            "resume_with": {"approved": True, "operator_token": "<firma del operador>"},
        })
        if not isinstance(decision, dict):  # entrada libre (p. ej. desde Studio): se trata como rechazo
            decision = {"approved": False}
        trace = trace_event(state, "operator", "decision", approved=bool(decision.get("approved")),
                            operator=decision.get("operator", "operador"))
        if not decision.get("approved") or not decision.get("operator_token"):
            approval["status"] = "denied"
            return {"approval": approval, "trace": trace}
        try:
            result, attempts = await gateway.call(
                "confirm_refund",
                {"approval_id": approval["approval_id"], "operator_token": decision["operator_token"]},
            )
        except ToolUnavailable as exc:
            approval["status"] = "failed"
            result = {"ok": False, "outcome": "ERROR", "message": str(exc)}
            attempts = exc.attempts
        approval["status"] = "approved" if result.get("outcome") == "EXECUTED" else "failed"
        trace = trace_event({"trace": trace}, "coordinator", "tool_call", tool="confirm_refund",
                            attempts=attempts, ok=result.get("ok"), outcome=result.get("outcome"))
        return {"approval": approval, "refund": result, "trace": trace}

    async def compose(state: SupportState) -> dict[str, Any]:
        draft = build_draft(state)
        if is_control_outcome(state):
            # Cortes por bucle o límite y fallos de servicio se informan literalmente:
            # el LLM no puede suavizar ni omitir un mensaje de control.
            final, rewritten = draft, False
        else:
            final = await asyncio.to_thread(brain.compose, draft, build_facts(state), system_prompt)
            rewritten = final != draft
        return {
            "final": final,
            "messages": [AIMessage(final)],
            "trace": trace_event(state, "coordinator", "compose", brain=brain.name, llm_rewrite=rewritten),
        }

    graph = StateGraph(SupportState)
    graph.add_node("start_turn", start_turn)
    graph.add_node("coordinator", coordinator)
    graph.add_node("dispatcher", dispatcher, destinations=("order_agent", "policy_agent", "human_approval", "compose"))
    graph.add_node("order_agent", build_order_agent(gateway))
    graph.add_node("policy_agent", build_policy_agent(retriever))
    graph.add_node("human_approval", human_approval)
    graph.add_node("compose", compose)

    graph.add_edge(START, "start_turn")
    graph.add_edge("start_turn", "coordinator")
    graph.add_edge("coordinator", "dispatcher")
    graph.add_edge("order_agent", "dispatcher")
    graph.add_edge("policy_agent", "dispatcher")
    graph.add_edge("human_approval", "compose")
    graph.add_edge("compose", END)
    return graph.compile(checkpointer=checkpointer, name="shopflow_support")
