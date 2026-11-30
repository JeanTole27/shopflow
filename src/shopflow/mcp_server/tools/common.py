"""Utilidades compartidas por las herramientas MCP."""

from __future__ import annotations

import asyncio

from shopflow.config import get_settings
from shopflow.mcp_server.repository import OrderRepository


def get_repository() -> OrderRepository:
    settings = get_settings()
    return OrderRepository(settings.data_dir, settings.state_dir)


async def maybe_simulate_failure() -> None:
    """Simulación de indisponibilidad para el escenario E11.

    - `timeout`: el servidor deja de responder (el cliente debe cortar por timeout).
    - `error`: la herramienta falla con una excepción interna.
    """
    mode = get_settings().simulate_failure
    if mode == "timeout":
        await asyncio.sleep(3600)
    elif mode == "error":
        raise RuntimeError("Servicio de pedidos no disponible (fallo simulado).")
