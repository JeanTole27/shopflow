"""Punto de entrada para LangGraph Server / Studio (`uv run langgraph dev`).

LangGraph Server llama a `make_graph` en cada ejecución. Los recursos costosos
(subproceso MCP, índice Chroma, modelo LLM) se crean una sola vez y se comparten.
El grafo se compila sin checkpointer: la persistencia la aporta el servidor.

Para aprobar un reembolso > USD 50 en Studio, reanuda la interrupción con
{"approved": true, "operator_token": "<firma>"}; la firma se obtiene en la consola
(`uv run shopflow` → "Firmar aprobación"). Sin firma válida no se ejecuta nada.
"""

from __future__ import annotations

import asyncio

from dotenv import load_dotenv

from shopflow.service import Runtime

load_dotenv(override=False)

_runtime: Runtime | None = None
_lock = asyncio.Lock()


async def _get_runtime() -> Runtime:
    global _runtime
    async with _lock:
        if _runtime is None:
            # Construcción en un hilo: resuelve el proveedor (HTTP a Ollama) y abre Chroma,
            # operaciones bloqueantes que LangGraph Server no permite en el bucle de eventos.
            runtime = await asyncio.to_thread(Runtime)
            await runtime.start()
            _runtime = runtime
        elif _runtime.gateway.session is None:
            await _runtime.gateway.connect()
    return _runtime


async def make_graph():
    runtime = await _get_runtime()
    return runtime.graph(checkpointer=None)
