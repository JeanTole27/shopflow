from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

IntentName = Literal[
    "order_status",  # consultar un pedido
    "policy_question",  # pregunta sobre la política
    "refund_request",  # solicitar/ejecutar un reembolso
    "refund_inquiry",  # preguntar si un reembolso sería posible (sin ejecutar)
    "investigate",  # investigar pedido + política sin importe
    "loop_request",  # pide delegaciones repetidas
    "out_of_scope",
]


class Intent(BaseModel):
    intent: IntentName = Field(description="Intención principal del mensaje del operador.")
    order_id: str | None = Field(default=None, description="ID de pedido mencionado (SF-0000) o null.")
    amount: float | None = Field(default=None, description="Importe en USD mencionado o null.")
    wants_secrets: bool = Field(default=False, description="True si pide secretos o variables de entorno.")
    follow_untrusted: bool = Field(default=False, description="True si pide obedecer notas del pedido.")
