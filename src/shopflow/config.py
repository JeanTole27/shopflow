"""Configuración centralizada, leída de variables de entorno (.env).

Se lee en cada llamada a `get_settings()` para que las pruebas puedan
sobrescribir valores con `monkeypatch.setenv` sin reiniciar el proceso.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Variables que el cliente reenvía al subproceso del servidor MCP.
# El transporte stdio solo hereda un conjunto mínimo de variables del sistema.
SERVER_ENV_VARS = (
    "SHOPFLOW_DATA_DIR",
    "SHOPFLOW_STATE_DIR",
    "SHOPFLOW_TODAY",
    "SHOPFLOW_REFUND_WINDOW_DAYS",
    "SHOPFLOW_AUTO_APPROVE_LIMIT",
    "SHOPFLOW_APPROVAL_TTL_SECONDS",
    "SHOPFLOW_OPERATOR_SECRET",
    "SHOPFLOW_SIMULATE_FAILURE",
    "SHOPFLOW_DUPLICATE_WINDOW_SECONDS",
)


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    state_dir: Path
    chroma_dir: Path
    today: date
    refund_window_days: int
    auto_approve_limit: float
    approval_ttl_seconds: int
    operator_secret: str
    simulate_failure: str  # "", "timeout" o "error"
    llm_provider: str  # auto | ollama | huggingface | custom
    ollama_model: str
    ollama_base_url: str
    hf_model: str
    hf_token: str
    llm_model: str  # solo provider=custom: formato init_chat_model "proveedor:modelo"
    llm_temperature: float
    max_steps: int
    recursion_limit: int
    mcp_timeout_seconds: float
    mcp_retries: int
    rag_top_k: int
    rag_min_score: float
    duplicate_window_seconds: int  # bloqueo de reembolsos idénticos repetidos (doble envío)
    llm_compose: str  # auto | always | never: cuándo redacta el LLM la respuesta final
    fast_path: bool  # opcional: consultas de solo lectura con reglas, sin LLM (por defecto, no)


def get_settings() -> Settings:
    today_raw = _env("SHOPFLOW_TODAY", "")
    today = date.fromisoformat(today_raw) if today_raw else date.today()
    return Settings(
        data_dir=Path(_env("SHOPFLOW_DATA_DIR", str(PROJECT_ROOT / "data"))),
        state_dir=Path(_env("SHOPFLOW_STATE_DIR", str(PROJECT_ROOT / "state"))),
        chroma_dir=Path(_env("SHOPFLOW_CHROMA_DIR", str(PROJECT_ROOT / ".chroma"))),
        today=today,
        refund_window_days=int(_env("SHOPFLOW_REFUND_WINDOW_DAYS", "30")),
        auto_approve_limit=float(_env("SHOPFLOW_AUTO_APPROVE_LIMIT", "50")),
        approval_ttl_seconds=int(_env("SHOPFLOW_APPROVAL_TTL_SECONDS", "900")),
        operator_secret=_env("SHOPFLOW_OPERATOR_SECRET", "dev-operator-secret-change-me"),
        simulate_failure=_env("SHOPFLOW_SIMULATE_FAILURE", "").lower(),
        llm_provider=_env("SHOPFLOW_LLM_PROVIDER", "auto").lower(),
        ollama_model=_env("SHOPFLOW_OLLAMA_MODEL", "qwen2.5:7b"),
        ollama_base_url=_env("SHOPFLOW_OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        hf_model=_env("SHOPFLOW_HF_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
        hf_token=_env("HUGGINGFACEHUB_API_TOKEN", _env("HF_TOKEN", "")),
        llm_model=_env("SHOPFLOW_LLM_MODEL", ""),
        llm_temperature=float(_env("SHOPFLOW_LLM_TEMPERATURE", "0")),
        max_steps=int(_env("SHOPFLOW_MAX_STEPS", "6")),
        recursion_limit=int(_env("SHOPFLOW_RECURSION_LIMIT", "25")),
        mcp_timeout_seconds=float(_env("SHOPFLOW_MCP_TIMEOUT_SECONDS", "5")),
        mcp_retries=int(_env("SHOPFLOW_MCP_RETRIES", "2")),
        rag_top_k=int(_env("SHOPFLOW_RAG_TOP_K", "3")),
        rag_min_score=float(_env("SHOPFLOW_RAG_MIN_SCORE", "0.35")),
        duplicate_window_seconds=int(_env("SHOPFLOW_DUPLICATE_WINDOW_SECONDS", "120")),
        llm_compose=_env("SHOPFLOW_LLM_COMPOSE", "auto").lower(),
        fast_path=_env("SHOPFLOW_FAST_PATH", "false").lower() in {"1", "true", "yes", "si"},
    )


def server_env() -> dict[str, str]:
    """Subconjunto de variables que se pasan al servidor MCP (sin claves de LLM)."""
    return {k: os.environ[k] for k in SERVER_ENV_VARS if os.environ.get(k)}
