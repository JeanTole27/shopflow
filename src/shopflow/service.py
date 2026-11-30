"""Núcleo reutilizable: lo usan la consola, la evaluación, LangGraph Studio y,
en el futuro, una API HTTP.

    async with SupportService() as svc:
        turn = await svc.ask("sesion-1", "Consulta SF-1001")
        if turn.pending_approval:
            turn = await svc.resume("sesion-1", approved=True, operator_token=...)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from shopflow.config import Settings, get_settings
from shopflow.graph.build import build_graph
from shopflow.llm.factory import Brain, build_brain
from shopflow.mcp_client import MCPGateway
from shopflow.rag.ingest import read_document
from shopflow.rag.retriever import POLICY_SOURCE, PolicyRetriever


@dataclass
class TurnResult:
    answer: str | None
    trace: list[dict[str, Any]] = field(default_factory=list)
    pending_approval: dict[str, Any] | None = None
    state: dict[str, Any] = field(default_factory=dict)

    @property
    def tools_called(self) -> list[str]:
        return [e["tool"] for e in self.trace if e["event"] in {"tool_call", "tool_failed"}]


class Runtime:
    """Recursos compartidos: sesión MCP, índice RAG, cerebro LLM y system prompt."""

    def __init__(self, settings: Settings | None = None, *, brain: Brain | None = None,
                 extra_server_env: dict[str, str] | None = None, persist_rag: bool = True) -> None:
        self.settings = settings or get_settings()
        self.brain = brain or build_brain(self.settings)  # falla pronto si no hay LLM disponible
        self.gateway = MCPGateway(self.settings, extra_env=extra_server_env)
        self.retriever = PolicyRetriever(
            self.settings.chroma_dir if persist_rag else None,
            top_k=self.settings.rag_top_k,
            min_score=self.settings.rag_min_score,
        )
        self.system_prompt = ""
        self.chunks_indexed = 0

    async def start(self) -> None:
        await self.gateway.connect()
        # Ingesta del RAG desde el Resource MCP y system prompt desde el Prompt MCP.
        policy_md = await self.gateway.read_policy()
        self.chunks_indexed = await asyncio.to_thread(self.retriever.ingest, policy_md, POLICY_SOURCE)
        self.system_prompt = await self.gateway.get_instructions()

    async def stop(self) -> None:
        await self.gateway.close()

    def graph(self, checkpointer: Any | None = None):
        return build_graph(settings=self.settings, gateway=self.gateway, retriever=self.retriever,
                           brain=self.brain, system_prompt=self.system_prompt, checkpointer=checkpointer)

    def load_document(self, path: Path) -> int:
        """Indexa un archivo .md/.txt adicional en el RAG."""
        return self.retriever.ingest(read_document(path), path.name)


class SupportService:
    def __init__(self, settings: Settings | None = None, *, brain: Brain | None = None,
                 extra_server_env: dict[str, str] | None = None, persist_rag: bool = True) -> None:
        self.runtime = Runtime(settings, brain=brain, extra_server_env=extra_server_env, persist_rag=persist_rag)
        self.settings = self.runtime.settings
        self.graph = None

    @property
    def brain(self) -> Brain:
        return self.runtime.brain

    @property
    def gateway(self) -> MCPGateway:
        return self.runtime.gateway

    @property
    def retriever(self) -> PolicyRetriever:
        return self.runtime.retriever

    async def __aenter__(self) -> "SupportService":
        await self.runtime.start()
        self.graph = self.runtime.graph(checkpointer=MemorySaver())
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.runtime.stop()

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.settings.recursion_limit}

    async def _run(self, payload: Any, thread_id: str) -> TurnResult:
        try:
            state = await self.graph.ainvoke(payload, self._config(thread_id))
        except GraphRecursionError:
            return TurnResult(answer="Se alcanzó el límite de ejecución del grafo. Fallo controlado; no se ejecutaron más acciones.",
                              trace=[{"step": 0, "actor": "runtime", "event": "halt", "reason": "RECURSION_LIMIT"}])
        interrupts = state.get("__interrupt__") or []
        pending = interrupts[0].value if interrupts else None
        return TurnResult(answer=None if pending else state.get("final"), trace=state.get("trace", []),
                          pending_approval=pending, state=state)

    async def ask(self, thread_id: str, text: str) -> TurnResult:
        return await self._run({"messages": [HumanMessage(text)]}, thread_id)

    async def resume(self, thread_id: str, *, approved: bool, operator_token: str | None = None,
                     operator: str = "operador") -> TurnResult:
        decision = {"approved": approved, "operator_token": operator_token if approved else None, "operator": operator}
        return await self._run(Command(resume=decision), thread_id)
