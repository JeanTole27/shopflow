"""Cliente MCP basado en langchain-mcp-adapters.

- Lanza el servidor como subproceso stdio y mantiene UNA sesión persistente
  (el modo por defecto de MultiServerMCPClient abre una sesión por llamada).
- Convierte las tools MCP en tools de LangChain (`load_mcp_tools`).
- Aplica timeout por llamada y reintentos limitados con reconexión.
- Nunca fabrica resultados: si se agotan los intentos lanza `ToolUnavailable`.
"""

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.prompts import load_mcp_prompt
from langchain_mcp_adapters.resources import load_mcp_resources
from langchain_mcp_adapters.tools import load_mcp_tools

from shopflow.config import PROJECT_ROOT, Settings, server_env
from shopflow.mcp_server.prompts import PROMPT_NAME
from shopflow.mcp_server.resources import POLICY_URI

SERVER_NAME = "shopflow"
# Herramientas que nunca deben ofrecerse a un LLM (solo canal del operador).
OPERATOR_ONLY_TOOLS = {"confirm_refund"}


class ToolUnavailable(Exception):
    def __init__(self, tool: str, attempts: int, last_error: str) -> None:
        super().__init__(f"La herramienta {tool} no respondió tras {attempts} intento(s): {last_error}")
        self.tool = tool
        self.attempts = attempts
        self.last_error = last_error


def connection_config(extra_env: dict[str, str] | None = None) -> dict[str, Any]:
    return {
        SERVER_NAME: {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "shopflow.mcp_server"],
            "env": {**server_env(), **(extra_env or {}), "PYTHONIOENCODING": "utf-8"},
            "cwd": str(PROJECT_ROOT),
        }
    }


class MCPGateway:
    def __init__(self, settings: Settings, extra_env: dict[str, str] | None = None) -> None:
        self.settings = settings
        self.client = MultiServerMCPClient(connection_config(extra_env))
        self._owner: asyncio.Task | None = None
        self._stop: asyncio.Event | None = None
        self.session = None
        self.tools: dict[str, Any] = {}

    async def _own_session(self, ready: asyncio.Future) -> None:
        # La sesión se abre y se cierra en esta misma tarea (requisito de anyio),
        # así cualquier nodo del grafo puede pedir una reconexión sin conflictos.
        try:
            async with AsyncExitStack() as stack:
                session = await stack.enter_async_context(self.client.session(SERVER_NAME))
                tools = await load_mcp_tools(session, server_name=SERVER_NAME)
                self.session, self.tools = session, {t.name: t for t in tools}
                ready.set_result(True)
                await self._stop.wait()
        except BaseException as exc:  # noqa: BLE001
            if not ready.done():
                ready.set_exception(exc if isinstance(exc, Exception) else RuntimeError(str(exc)))
        finally:
            self.session = None

    async def connect(self) -> None:
        self._stop = asyncio.Event()
        ready: asyncio.Future = asyncio.get_running_loop().create_future()
        self._owner = asyncio.create_task(self._own_session(ready))
        await asyncio.wait_for(ready, timeout=max(30, self.settings.mcp_timeout_seconds))

    async def close(self) -> None:
        owner, self._owner = self._owner, None
        if owner is None:
            return
        self._stop.set()
        try:
            await asyncio.wait_for(owner, timeout=10)
        except Exception:  # noqa: BLE001 - el cierre nunca debe tumbar la app
            owner.cancel()
        self.session = None

    async def __aenter__(self) -> "MCPGateway":
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    @property
    def llm_tools(self) -> list[Any]:
        """Tools aptas para vincular a un LLM (excluye las del operador)."""
        return [t for name, t in self.tools.items() if name not in OPERATOR_ONLY_TOOLS]

    async def read_policy(self) -> str:
        blobs = await load_mcp_resources(self.session, uris=POLICY_URI)
        return "\n".join(b.as_string() for b in blobs)

    async def get_instructions(self) -> str:
        messages = await load_mcp_prompt(self.session, PROMPT_NAME)
        return "\n".join(str(m.content) for m in messages)

    async def call(self, name: str, args: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Invoca una tool. Devuelve (resultado estructurado, intentos)."""
        attempts = self.settings.mcp_retries + 1
        last_error = ""
        for attempt in range(1, attempts + 1):
            try:
                if self.session is None:
                    await self.connect()
                tool = self.tools[name]
                call = {"type": "tool_call", "id": f"call-{uuid.uuid4().hex[:8]}", "name": name, "args": args}
                msg: ToolMessage = await asyncio.wait_for(tool.ainvoke(call), timeout=self.settings.mcp_timeout_seconds)
                return _parse_tool_message(msg), attempt
            except KeyError:
                raise
            except asyncio.TimeoutError:
                last_error = f"timeout de {self.settings.mcp_timeout_seconds:.0f}s"
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
            # Reconexión antes del siguiente intento (el subproceso puede estar colgado).
            await self.close()
            if attempt < attempts:
                await asyncio.sleep(min(0.5 * attempt, 2))
        raise ToolUnavailable(name, attempts, last_error)


def _parse_tool_message(msg: ToolMessage) -> dict[str, Any]:
    text = msg.content if isinstance(msg.content, str) else "".join(
        b.get("text", "") for b in msg.content if isinstance(b, dict)
    )
    if getattr(msg, "status", "success") == "error":
        if "Error executing tool" in text or "validation error" in text:
            return {"ok": False, "error": {"code": "INVALID_INPUT", "message": text}}
        raise RuntimeError(text)  # fallo interno del servidor -> se reintenta
    artifact = getattr(msg, "artifact", None)
    structured = artifact.get("structured_content") if isinstance(artifact, dict) else None
    if structured is None and artifact is not None:
        structured = getattr(artifact, "structured_content", None)
    if structured is not None:
        return structured.get("result", structured) if set(structured) == {"result"} else structured
    return json.loads(text)
