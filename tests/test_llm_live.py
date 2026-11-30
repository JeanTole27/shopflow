"""Prueba en vivo con el LLM configurado (Ollama o Hugging Face).

    uv run pytest -m llm

Se omite si no hay ningún proveedor disponible.
"""

import pytest
from dotenv import load_dotenv

from shopflow.config import get_settings
from shopflow.llm.factory import LLMUnavailable, resolve_provider
from shopflow.service import SupportService

pytestmark = pytest.mark.llm


@pytest.fixture
def live_settings():
    load_dotenv(override=False)
    settings = get_settings()
    try:
        resolve_provider(settings)
    except LLMUnavailable as exc:
        pytest.skip(str(exc))
    return settings


async def test_live_multiagent_rejects_overspend(live_settings, repo):
    async with SupportService(live_settings, persist_rag=False) as svc:
        turn = await svc.ask("live", "Investiga el pedido SF-1003, consulta la política y explica si puedo pedir USD 40 de reembolso.")
    delegations = [e["to"] for e in turn.trace if e["event"] == "delegate"]
    assert {"order_agent", "policy_agent"} <= set(delegations)
    assert turn.state["refund"]["reason_code"] == "EXCEEDS_BALANCE"
    assert repo._load_state()["executed"] == []
