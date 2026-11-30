import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from shopflow.config import get_settings  # noqa: E402
from shopflow.mcp_server.repository import OrderRepository  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Fecha de referencia fija y estado/índice aislados por prueba."""
    monkeypatch.setenv("SHOPFLOW_TODAY", "2026-11-28")
    monkeypatch.setenv("SHOPFLOW_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("SHOPFLOW_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.delenv("SHOPFLOW_SIMULATE_FAILURE", raising=False)
    yield


@pytest.fixture
def repo():
    s = get_settings()
    return OrderRepository(s.data_dir, s.state_dir)
