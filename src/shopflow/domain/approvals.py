"""Firma de aprobaciones del operador.

El token de aprobación es un HMAC del `approval_id` con un secreto que solo
conocen el canal del operador (CLI) y el servidor MCP. El LLM nunca recibe el
secreto ni el token, por lo que no puede autorizar un reembolso por sí mismo.
"""

from __future__ import annotations

import hashlib
import hmac


def sign_approval(approval_id: str, secret: str) -> str:
    return hmac.new(secret.encode(), approval_id.encode(), hashlib.sha256).hexdigest()


def verify_approval(approval_id: str, token: str, secret: str) -> bool:
    return hmac.compare_digest(sign_approval(approval_id, secret), token or "")
