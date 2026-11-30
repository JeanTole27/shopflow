"""Servidor MCP de ShopFlow: composición de tools, resource y prompt.

Inicio manual:  uv run shopflow-mcp           (transporte stdio)
El cliente (langchain-mcp-adapters) lo lanza como subproceso automáticamente.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from shopflow.mcp_server import prompts, resources
from shopflow.mcp_server.tools import orders, refunds

mcp = FastMCP(
    "shopflow",
    instructions="Herramientas simuladas de pedidos y reembolsos de ShopFlow (datos ficticios).",
    log_level="WARNING",
)

mcp.tool()(orders.get_order_status)
mcp.tool()(refunds.request_refund)
mcp.tool()(refunds.confirm_refund)
mcp.resource(resources.POLICY_URI, name="refund_policy", mime_type="text/markdown")(resources.refund_policy)
mcp.prompt(name=prompts.PROMPT_NAME)(prompts.support_agent_instructions)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
