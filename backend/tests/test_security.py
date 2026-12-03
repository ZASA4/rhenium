"""Security: token auth, Host/Origin, traversal, CSP, sealed internals, sanitized errors."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from .conftest import BASE, TOKEN


def test_unauthenticated_requests_rejected(anon):
    for path in ["/api/health", "/api/conversations", "/api/models", "/api/projects", "/api/personalize/profile", "/api/media/vault"]:
        assert anon.get(path).status_code in (401, 403), path
    assert anon.post("/api/memory", json={"content": "x"}).status_code in (401, 403)


def test_wrong_token_rejected(anon):
    assert anon.get("/api/health", headers={"X-Rhenium-Token": "wrong" * 9}).status_code == 401
    assert anon.get("/api/health", headers={"X-Rhenium-Token": ""}).status_code == 401


def test_valid_token_ok(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["name"] == "RHENIUM v1.0"


def test_host_and_origin_validation(client):
    assert client.get("/api/health", headers={"Host": "evil.example.com"}).status_code == 403
    assert client.get("/api/health", headers={"Host": "127.0.0.1:9999"}).status_code == 403  # wrong port (DNS-rebinding guard)
    assert client.get("/api/health", headers={"Origin": "https://evil.example.com"}).status_code == 403
    assert client.get("/api/health", headers={"Origin": "null"}).status_code == 403
    assert client.get("/api/health", headers={"Origin": BASE}).status_code == 200


def test_security_headers_and_csp(client):
    r = client.get("/api/health")
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "object-src 'none'" in csp and "frame-ancestors 'none'" in csp
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in r.headers  # no CORS


def test_token_is_256_bit():
    from backend.app import security
    assert len(TOKEN) >= 43  # 32 bytes urlsafe-base64
    assert len(security._new_token()) >= 43 and security._new_token() != security._new_token()


def test_path_traversal_rejected(client):
    for p in ["/api/media/file/..%2f..%2fetc%2fpasswd", "/api/exports/file/%2e%2e%2fsecret",
              "/api/uploads/file/..%5c..%5cx", "/api/media/file/%00"]:
        assert client.get(p).status_code == 403, p
    assert client.get("/api/media/file/.hidden").status_code == 403
    normalized = client.get("/api/media/file/../../etc/passwd")  # client collapses ../ before sending
    assert normalized.status_code == 404 and "root:" not in normalized.text
    assert client.get("/api/media/file/nope.mp4").status_code == 404


def test_internal_file_endpoints_deleted(client):
    for p in ["/api/self-edit/file?path=backend/app/main.py", "/api/self-edit/topology", "/api/self-edit/doctor", "/api/replicas",
              "/api/replicas/diff", "/api/core/benchmarks", "/api/labs/repo-xray", "/api/labs/privacy-audit"]:
        assert client.get(p).status_code in (404, 405), p
    for p in ["/api/self-edit/apply", "/api/self-edit/quarantine", "/api/labs/repo-xray", "/api/replicas/create", "/api/core/benchmarks/run"]:
        r = client.post(p, json={"relative_path": "backend/app/main.py", "content": "x"})
        assert r.status_code in (404, 405), p


def test_no_route_or_module_exposes_source(client):
    from backend.app.main import app
    joined = " ".join(getattr(r, "path", "") for r in app.routes)
    for banned in ("self-edit", "self_edit", "repo-xray", "replicas", "/file?path", "labs"):
        assert banned not in joined
    app_dir = Path(__file__).resolve().parents[1] / "app"
    assert not (app_dir / "self_edit.py").exists() and not (app_dir / "labs.py").exists()
    assert importlib.util.find_spec("backend.app.self_edit") is None


def test_errors_are_sanitized(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app import db
    from backend.app.main import app

    def boom():
        raise RuntimeError("/Users/x/RHENIUM/backend/app/secret.py rhenium.db _quarantine Traceback")

    monkeypatch.setattr(db, "list_memory", boom)
    with TestClient(app, base_url=BASE, headers={"X-Rhenium-Token": TOKEN}, raise_server_exceptions=False) as tc:
        r = tc.get("/api/memory")
    assert r.status_code == 500
    body = r.text
    for leak in ("/Users", "backend", "secret.py", "rhenium.db", "_quarantine", "Traceback", "RuntimeError"):
        assert leak not in body
    with TestClient(app, base_url=BASE, headers={"X-Rhenium-Token": TOKEN}, raise_server_exceptions=False) as tc:
        assert "pydantic" not in tc.post("/api/memory", json={"wrong": 1}).text.lower()


def test_engine_metrics_have_no_internal_paths(client):
    r = client.get("/api/system/engine-metrics")
    assert r.status_code == 200
    for leak in ("/Users/", "backend/", "web_studio", "rhenium.db", "_quarantine", "[redacted]"):
        assert leak not in r.text
    payload = r.json()
    assert payload["block2"]["available"] is True
    assert payload["block3"]["available"] is True
    gemv = payload["block2"]["data"]["gemv_benchmarks"]
    assert len(gemv) >= 2 and gemv[0]["lut_v2_0pct_ms"] > 0 and gemv[0]["v2_determinism_100_runs_bit_exact"] is True
    tcb = payload["block3"]["data"]["rhen_verify_tcb"]
    assert 0 < tcb["tcb_loc"] < 1500 and tcb["cryptographic_integrity_valid"] is True and tcb["mathematical_correctness_valid"] is True


def test_static_shell_has_csp(anon):
    r = anon.get("/")
    assert "content-security-policy" in r.headers
