import pytest
from fastapi.testclient import TestClient
from backend.main import app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("REQUIRE_AZURE_AUTH", raising=False)
    with TestClient(app) as browser:
        yield browser
