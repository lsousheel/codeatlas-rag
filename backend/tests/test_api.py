from fastapi.testclient import TestClient
from app.main import create_app
from app.providers import Gemini

HEADERS = {"Origin": "http://localhost:8000", "X-CodeAtlas": "1"}


def test_auth_csrf_and_limits(cfg, provider):
    cfg.app_password = "test-password"
    app = create_app(cfg, provider)
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/api/status").status_code == 401
        assert client.post("/api/chat", headers=HEADERS, json={"question": "hi"}).status_code == 401
        assert client.post("/api/import", headers=HEADERS, json={"url": "https://github.com/a/b"}).status_code == 401
        assert client.post("/api/login", json={"password": "test-password"}).status_code == 403
        assert client.post("/api/login", headers=HEADERS, json={"password": "wrong"}).status_code == 401
        response = client.post("/api/login", headers=HEADERS, json={"password": "test-password"})
        assert response.status_code == 200 and "HttpOnly" in response.headers["set-cookie"]
        assert client.get("/api/status").status_code == 200
        assert client.post("/api/chat", headers={**HEADERS, "Origin": "https://evil.com"}, json={"question": "hi"}).status_code == 403
        assert client.post("/api/chat", headers=HEADERS, content='x'*17000).status_code == 413
        assert client.post("/api/chat", headers=HEADERS, json={"question": "hi"}).status_code == 400
        assert client.post("/api/update").status_code == 401
        assert client.delete("/api/index", headers=HEADERS).status_code == 200
        client.post("/api/logout", headers=HEADERS)
        assert client.get("/api/status").status_code == 401


def test_missing_key_endpoint(cfg, monkeypatch):
    monkeypatch.setattr("app.indexing.IndexStore.start", lambda *args: None)
    with TestClient(create_app(cfg, Gemini(cfg))) as client:
        response = client.post("/api/import", headers=HEADERS, json={"url": "https://github.com/a/b"})
        assert response.status_code == 202


def test_production_fails_closed(cfg, provider):
    import pytest
    cfg.production = True
    with pytest.raises(RuntimeError, match="Production requires"):
        create_app(cfg, provider)


def test_update_token_and_body_without_length(cfg, provider):
    cfg.update_secret = "testing-only-token"
    with TestClient(create_app(cfg, provider)) as client:
        assert client.post("/api/update", headers={"Authorization": "Bearer testing-only-token"}).status_code == 409
        assert client.post("/api/chat", headers=HEADERS, content=iter([b"x"*9000, b"y"*9000])).status_code == 413


def test_login_throttle(cfg, provider):
    cfg.app_password = "test-password"
    with TestClient(create_app(cfg, provider)) as client:
        for _ in range(10):
            assert client.post("/api/login", headers=HEADERS, json={"password": "wrong"}).status_code == 401
        assert client.post("/api/login", headers=HEADERS, json={"password": "wrong"}).status_code == 429


def test_public_access_keeps_csrf_and_update_protection(cfg, provider):
    cfg.production = True
    cfg.public_access = True
    cfg.public_origin = "https://example.com"
    with TestClient(create_app(cfg, provider)) as client:
        assert client.get("/api/session").json() == {"authenticated": True, "password_required": False}
        assert client.get("/api/status").status_code == 200
        assert client.post("/api/chat", json={"question": "hello"}).status_code == 403
        assert client.post("/api/update").status_code == 401
