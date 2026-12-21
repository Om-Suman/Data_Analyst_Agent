import sys
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from backend.main import app
from backend.services.cleaning_service import calculate
from modules.executor import execute_code, validate_code
from modules.query_engine import build_context


def test_session_isolation_and_reset(client):
    headers = {"X-Session-ID": "shared"}
    response = client.post("/api/config", headers=headers, json={"groq_api_key": "private-example"})
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "private-example" not in response.text
    assert client.get("/api/config").json()["has_api_key"]
    with TestClient(app) as other:
        assert not other.get("/api/config", headers=headers).json()["has_api_key"]
    client.post("/api/session/reset")
    assert not client.get("/api/config").json()["has_api_key"]


def test_managed_secret_and_auth(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "managed-example")
    monkeypatch.setenv("REQUIRE_AZURE_AUTH", "1")
    assert client.get("/api/config").status_code == 401
    result = client.get("/api/config", headers={"x-ms-client-principal-id": "user"})
    assert result.json()["api_key_masked"] == "Server managed"
    assert "Secure" in result.headers["set-cookie"]


def test_bad_input(client, monkeypatch):
    result = client.post("/api/config", json={"groq_api_key": "private\nexample"})
    assert result.status_code == 422 and "private" not in result.text
    url = "/api/datasets/upload"
    assert client.post(url, files={"files": ("a.pdf", b"plain text")}).status_code == 400
    assert client.post(url, files=[("files", ("f.txt", b"a"))] * 11).status_code == 413
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "1")
    assert client.post(url, files={"files": ("f.txt", b"a" * 1048577)}).status_code == 413


def test_expression_and_prompt():
    frame = pd.DataFrame({"x": [4], "note": ["untrusted-sample-text"]})
    assert calculate("np.sqrt(x) + df['x']", frame).iloc[0] == 6
    with pytest.raises(ValueError):
        calculate("df.info()", frame)
    assert "untrusted-sample-text" not in build_context(frame, "count")
    assert not validate_code("df.to_csv('output.csv')")[0]


def test_worker_failure_has_no_fallback(monkeypatch):
    def unavailable(*args):
        raise RuntimeError("internal detail")
    monkeypatch.setattr("modules.jobs.run_job", unavailable)
    result = execute_code("print(42)", pd.DataFrame())
    assert not result.success and not result.stdout and "internal detail" not in result.error


def test_isolated_analysis():
    result = execute_code("result = df.head(1)\nprint(df.x.sum())\nfig = px.bar(df, y='x')",
                          pd.DataFrame({"x": [1, 2]}))
    assert result.success, result.error
    assert result.stdout.strip() == "3"
    assert len(result.figures) == 1 and len(result.dataframes["result"]) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="Linux production worker")
def test_kernel_permissions(tmp_path):
    import subprocess
    from pathlib import Path
    script = """
import socket
from pathlib import Path
from modules.isolation import restrict
restrict(True)
for attempt in (socket.socket, lambda: Path('/proc/self/environ').read_bytes(),
                lambda: Path('test').write_text('x')):
    try:
        attempt()
    except PermissionError:
        continue
    raise AssertionError('worker permission was not denied')
"""
    subprocess.run([sys.executable, "-c", script], cwd=tmp_path,
                   env={"PYTHONPATH": str(Path(__file__).resolve().parents[2])}, check=True)
