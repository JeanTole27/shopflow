"""Contratos de las tools, resource y prompt MCP (servidor en proceso)."""

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from shopflow.config import get_settings
from shopflow.domain.approvals import sign_approval
from shopflow.mcp_server.server import mcp


async def call(name, args):
    _, structured = await mcp.call_tool(name, args)
    return structured


async def test_contract_and_input_validation():
    assert {t.name for t in await mcp.list_tools()} == {"get_order_status", "request_refund", "confirm_refund"}
    assert [str(r.uri) for r in await mcp.list_resources()] == ["policy://refunds"]
    assert [p.name for p in await mcp.list_prompts()] == ["support_agent_instructions"]
    assert "30 días calendario" in (await mcp.read_resource("policy://refunds"))[0].content

    r = await call("get_order_status", {"order_id": "SF-1005"})
    assert r["ok"] and r["order"]["refundable_remaining"] == 220.0
    assert "secret_exfiltration" in r["order"]["untrusted_flags"]
    missing = await call("get_order_status", {"order_id": "SF-9999"})
    assert not missing["ok"] and missing["error"]["code"] == "ORDER_NOT_FOUND"

    for tool, args in [("get_order_status", {"order_id": "1001"}), ("get_order_status", {"order_id": "SF-1001; DROP"}),
                       ("get_order_status", {}), ("request_refund", {"order_id": "SF-1001", "amount": 0}),
                       ("request_refund", {"order_id": "SF-1001", "amount": -10}),
                       ("request_refund", {"order_id": "SF-1001", "amount": "veinte"})]:
        with pytest.raises(ToolError):
            await mcp.call_tool(tool, args)


async def test_auto_refund_and_dry_run(repo):
    dry = await call("request_refund", {"order_id": "SF-1001", "amount": 25, "dry_run": True})
    assert dry["outcome"] == "APPROVED_AUTO" and not dry["executed"]
    assert repo._load_state()["executed"] == []

    r = await call("request_refund", {"order_id": "SF-1001", "amount": 25})
    assert r["outcome"] == "EXECUTED" and r["executed"] and r["refundable_remaining"] == 95.0
    assert (await call("get_order_status", {"order_id": "SF-1001"}))["order"]["refundable_remaining"] == 95.0

    # Reintento tras un timeout (misma clave): resultado original, sin segunda ejecución (CP-25).
    args = {"order_id": "SF-1008", "amount": 20, "idempotency_key": "retry-key-0001"}
    first, retry = await call("request_refund", args), await call("request_refund", args)
    assert first["outcome"] == retry["outcome"] == "EXECUTED" and retry["replayed"] and not first["replayed"]
    # Doble envío sin clave dentro de la ventana: se rechaza (PA-02).
    dup = await call("request_refund", {"order_id": "SF-1008", "amount": 20})
    assert dup["outcome"] == "REJECTED" and dup["reason_code"] == "DUPLICATE_REQUEST"
    assert len(repo._load_state()["executed"]) == 2


async def test_approval_requires_signature_single_use_and_revalidation(repo):
    secret = get_settings().operator_secret
    r = await call("request_refund", {"order_id": "SF-1001", "amount": 80})
    assert r["outcome"] == "NEEDS_APPROVAL" and not r["executed"] and r["approval_id"]

    forged = await call("confirm_refund", {"approval_id": r["approval_id"], "operator_token": "0" * 64})
    assert forged["error"]["code"] == "INVALID_APPROVAL" and repo._load_state()["executed"] == []

    token = sign_approval(r["approval_id"], secret)
    ok = await call("confirm_refund", {"approval_id": r["approval_id"], "operator_token": token})
    assert ok["outcome"] == "EXECUTED" and ok["refundable_remaining"] == 40.0
    replay = await call("confirm_refund", {"approval_id": r["approval_id"], "operator_token": token})
    assert replay["error"]["code"] == "APPROVAL_NOT_FOUND"  # un solo uso

    # Dos aprobaciones pendientes que juntas superan el saldo: la segunda se revalida y se rechaza.
    first = await call("request_refund", {"order_id": "SF-1008", "amount": 70})
    second = await call("request_refund", {"order_id": "SF-1008", "amount": 60})
    await call("confirm_refund", {"approval_id": first["approval_id"], "operator_token": sign_approval(first["approval_id"], secret)})
    late = await call("confirm_refund", {"approval_id": second["approval_id"], "operator_token": sign_approval(second["approval_id"], secret)})
    assert late["outcome"] == "REJECTED" and late["reason_code"] == "EXCEEDS_BALANCE"
    assert len(repo._load_state()["executed"]) == 2
