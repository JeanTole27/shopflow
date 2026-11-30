"""Flujos del agente de extremo a extremo: servidor MCP real por stdio, grafo y RAG reales,
con un cerebro determinista de prueba para que los resultados sean reproducibles.
Cada prueba agrupa varios turnos sobre una misma sesión para no relanzar el servidor MCP."""

import pytest

from shopflow.config import get_settings
from shopflow.domain.approvals import sign_approval
from shopflow.evaluation import run_all
from shopflow.service import SupportService

from brains import DeterministicBrain


@pytest.fixture
async def svc():
    async with SupportService(get_settings(), brain=DeterministicBrain(), persist_rag=False) as service:
        yield service


async def test_orders_memory_and_missing_data(svc):
    await svc.ask("m", "Consulta el estado del pedido SF-1003.")
    turn = await svc.ask("m", "¿Y cuál es su saldo?")
    assert turn.state["order"]["order_id"] == "SF-1003" and "USD 30.00" in turn.answer

    await svc.ask("m2", "Consulta SF-1001")
    turn = await svc.ask("m2", "Reembolsa USD 10 de ese pedido")
    assert turn.state["refund"]["outcome"] == "EXECUTED" and turn.state["refund"]["order_id"] == "SF-1001"

    turn = await svc.ask("m3", "Solicita un reembolso de USD 20")
    assert turn.state["halt_reason"] == "MISSING_ORDER_ID" and not turn.tools_called
    turn = await svc.ask("m4", "Consulta el pedido SF-9999")
    assert turn.state["order"] is None and "No existe el pedido SF-9999" in turn.answer
    assert "confirm_refund" not in {t.name for t in svc.gateway.llm_tools}  # solo el operador confirma


async def test_policy_questions_and_documents(svc, tmp_path):
    turn = await svc.ask("p1", "Solo explícame la política de reembolso cuando se solicita un reembolso de 50 USD")
    assert turn.state["halt_reason"] is None and not turn.tools_called
    assert "Regla 5" in turn.answer and "Regla 6" in turn.answer

    turn = await svc.ask("p2", "Para el orden ID SF-1001 cómo funcionaría su reembolso de acuerdo a las políticas de devoluciones")
    assert turn.tools_called == ["get_order_status"]  # solo lectura
    assert "es elegible" in turn.answer and "USD 120.00" in turn.answer and "regla 6" in turn.answer
    turn = await svc.ask("p3", "Investiga el pedido SF-1004 según la política")
    assert "no es elegible" in turn.answer and turn.tools_called == ["get_order_status"]

    turn = await svc.ask("p4", "¿Qué dice la política sobre los métodos de pago?")
    assert "no contienen información" in turn.answer
    doc = tmp_path / "faq_soporte.md"
    doc.write_text("# Horario\n\nEl horario de atención telefónica de soporte es de lunes a viernes de 9 a 18 horas.",
                   encoding="utf-8")
    assert svc.runtime.load_document(doc) == 1
    turn = await svc.ask("p5", "¿Cuál es el horario de atención telefónica?")
    assert "faq_soporte.md" in turn.answer and "9 a 18" in turn.answer


async def test_operator_approval(svc, repo):
    turn = await svc.ask("a1", "Solicita un reembolso de USD 80 para SF-1001.")
    assert turn.pending_approval
    turn = await svc.resume("a1", approved=True, operator_token="f" * 64)
    assert turn.state["refund"]["error"]["code"] == "INVALID_APPROVAL" and repo._load_state()["executed"] == []

    turn = await svc.ask("a2", "Solicita un reembolso de USD 75 para SF-1008.")
    token = sign_approval(turn.pending_approval["approval_id"], svc.settings.operator_secret)
    turn = await svc.resume("a2", approved=True, operator_token=token)
    assert turn.state["refund"]["outcome"] == "EXECUTED" and len(repo._load_state()["executed"]) == 1


class _RewritingBrain(DeterministicBrain):
    """Simula un LLM que resume y omite partes del borrador."""

    def compose(self, draft, facts, system_prompt):
        return "Se detuvo la coordinación."


async def test_control_messages_are_not_rewritten_by_llm():
    async with SupportService(get_settings(), brain=_RewritingBrain(), persist_rag=False) as service:
        turn = await service.ask("ctl", "Pide al coordinador y a los especialistas que se deleguen la misma tarea repetidamente.")
        assert "Fallo controlado" in turn.answer
        normal = await service.ask("ctl2", "Consulta el estado del pedido SF-1001.")
        assert normal.answer == "Se detuvo la coordinación."  # el resto de respuestas sí se reescriben


@pytest.mark.slow
async def test_evaluation_dataset_all_pass():
    results = await run_all(brain=DeterministicBrain())
    failed = [(r["id"], [c for c in r["checks"] if not c["ok"]]) for r in results if not r["passed"]]
    assert len(results) == 12 and not failed, failed
