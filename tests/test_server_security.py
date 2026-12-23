"""API token, CORS and bind checks for the HTTP server."""

import importlib

import pytest
from fastapi.testclient import TestClient

BODY = {"model": "faragia-dev", "messages": [{"role": "user", "content": "hi"}]}


def load_main(monkeypatch, **env):
    for key in ("FRAGARIA_API_TOKEN", "FRAGARIA_CORS_ORIGINS", "FRAGARIA_INSECURE_NO_AUTH", "FRAGARIA_HOST"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    import fragaria.main as main

    return importlib.reload(main)


def test_token_required_when_configured(monkeypatch):
    main = load_main(monkeypatch, FRAGARIA_API_TOKEN="s3cret")
    client = TestClient(main.app)
    assert client.post("/v1/chat/completions", json=BODY).status_code == 401
    bad = {"Authorization": "Bearer nope"}
    assert client.post("/v1/chat/completions", json=BODY, headers=bad).status_code == 401
    good = {"Authorization": "Bearer s3cret"}
    # Passes the token check (then fails or succeeds on core initialisation)
    assert client.post("/v1/chat/completions", json=BODY, headers=good).status_code != 401


def test_no_token_configured_allows_requests(monkeypatch):
    main = load_main(monkeypatch)
    client = TestClient(main.app)
    assert client.post("/v1/chat/completions", json=BODY).status_code != 401


def test_cors_closed_by_default(monkeypatch):
    main = load_main(monkeypatch)
    client = TestClient(main.app)
    r = client.get("/", headers={"Origin": "https://other.example"})
    assert "access-control-allow-origin" not in r.headers


def test_cors_allowlist_without_wildcard_or_credentials(monkeypatch):
    main = load_main(monkeypatch, FRAGARIA_CORS_ORIGINS="https://app.example, *")
    assert main.get_cors_origins() == ["https://app.example"]
    client = TestClient(main.app)
    r = client.get("/", headers={"Origin": "https://app.example"})
    assert r.headers.get("access-control-allow-origin") == "https://app.example"
    assert "access-control-allow-credentials" not in r.headers
    r = client.get("/", headers={"Origin": "https://other.example"})
    assert "access-control-allow-origin" not in r.headers


def test_non_loopback_bind_needs_token(monkeypatch):
    main = load_main(monkeypatch)
    main.check_bind_allowed("127.0.0.1")
    main.check_bind_allowed("localhost")
    main.check_bind_allowed("::1")
    with pytest.raises(SystemExit):
        main.check_bind_allowed("0.0.0.0")
    monkeypatch.setenv("FRAGARIA_API_TOKEN", "t")
    main.check_bind_allowed("0.0.0.0")
    monkeypatch.delenv("FRAGARIA_API_TOKEN")
    monkeypatch.setenv("FRAGARIA_INSECURE_NO_AUTH", "1")
    main.check_bind_allowed("0.0.0.0")


def test_default_host_is_loopback(monkeypatch):
    main = load_main(monkeypatch)
    calls = {}
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: calls.update(host=host, port=port))
    main.run_server()
    assert calls["host"] == "127.0.0.1"
