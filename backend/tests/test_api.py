"""Comprehensive pytest suite for RHENIUM v1.0 FastAPI backend."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    data_dir = tmp_path_factory.mktemp("rhenium_test_data")
    os.environ["RHENIUM_DATA_DIR"] = str(data_dir)
    from backend.app import db, paths
    paths.DATA_DIR = Path(data_dir)
    paths.MEDIA_DIR = paths.DATA_DIR / "media_vault"
    paths.UPLOAD_DIR = paths.DATA_DIR / "uploads"
    paths.EXPORT_DIR = paths.DATA_DIR / "exports"
    paths.LOG_DIR = paths.DATA_DIR / "logs"
    paths.DB_PATH = paths.DATA_DIR / "rhenium.db"
    paths.ensure_dirs()
    db.init_db()

    from backend.app.main import app
    with TestClient(app) as tc:
        yield tc


def test_health_and_telemetry(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["name"] == "RHENIUM v1.0"

    t = client.get("/api/system/telemetry")
    assert t.status_code == 200
    body = t.json()
    assert body["ram_total_gb"] > 0
    assert "chip" in body


def test_models_catalog(client: TestClient) -> None:
    r = client.get("/api/models")
    assert r.status_code == 200
    ids = {m["id"] for m in r.json()["models"]}
    assert "rhenium-1-core" in ids
    assert "ltx-video-2b" in ids
    assert "wan2.1-t2v-1.3b" in ids


def test_conversations_skills_memory_crud(client: TestClient) -> None:
    c = client.post("/api/conversations", json={"title": "Architecture Review", "tree": {"messages": []}})
    assert c.status_code == 200
    cid = c.json()["id"]

    got = client.get(f"/api/conversations/{cid}")
    assert got.status_code == 200
    assert got.json()["title"] == "Architecture Review"

    sk = client.post("/api/skills", json={"name": "Concise Mode", "instruction": "Be crisp.", "enabled": True})
    assert sk.status_code == 200
    sid = sk.json()["id"]
    assert any(s["id"] == sid for s in client.get("/api/skills").json()["skills"])

    mem = client.post("/api/memory", json={"content": "User prefers CSS logical properties."})
    assert mem.status_code == 200
    mid = mem.json()["id"]
    assert any(m["id"] == mid for m in client.get("/api/memory").json()["memory"])

    assert client.delete(f"/api/skills/{sid}").status_code == 200
    assert client.delete(f"/api/memory/{mid}").status_code == 200
    assert client.delete(f"/api/conversations/{cid}").status_code == 200


def test_chat_stream_and_steered_thinking(client: TestClient) -> None:
    r = client.post(
        "/api/chat/stream",
        json={
            "prompt": "Explain local architecture",
            "model_id": "rhenium-1-core",
            "effort": "high",
            "cited_research": True,
            "edited_thinking": "Focus strictly on Apple Silicon unified memory constraints.",
        },
    )
    assert r.status_code == 200
    text = r.text
    assert "event: thinking_start" in text
    assert "event: thinking_delta" in text
    assert "event: content_delta" in text
    assert "Steered Response" in text
    assert "event: done" in text


def test_video_generate_stream_extend_export_and_vault(client: TestClient) -> None:
    gen = client.post(
        "/api/video/generate",
        json={"prompt": "Minimalist glass studio at dawn", "aspect": "16:9", "camera": "orbit", "duration_sec": 2.0},
    )
    assert gen.status_code == 200
    job_id = gen.json()["job_id"]

    stream = client.get(f"/api/video/stream/{job_id}")
    assert stream.status_code == 200
    assert "event: progress" in stream.text
    assert "event: done" in stream.text

    vault = client.get("/api/media/vault").json()["items"]
    assert len(vault) >= 1
    vid = vault[0]
    assert vid["kind"] == "video"

    ext = client.post("/api/video/extend", json={"media_id": vid["id"], "extra_seconds": 1.0})
    assert ext.status_code == 200
    assert ext.json()["media"]["meta"]["duration_sec"] == 3.0

    exp = client.post("/api/video/export", json={"media_id": vid["id"], "resolution": "480p"})
    assert exp.status_code == 200
    assert exp.json()["ok"] is True


def test_forensic_labs_and_doctor(client: TestClient) -> None:
    xr = client.post("/api/labs/repo-xray", json={"subpath": "backend"})
    assert xr.status_code == 200
    assert xr.json()["total_files"] > 0

    pc = client.post("/api/labs/prompt-compiler", json={"prompt": "Be brief and concise. Give exhaustive detailed output. Only JSON. Never output JSON."})
    assert pc.status_code == 200
    assert len(pc.json()["contradictions"]) >= 2

    ds = client.post("/api/labs/data-shadow", json={"target_path": "does_not_exist_12345.txt"})
    assert ds.status_code == 200
    assert ds.json()["verdicts"][0]["verdict"] == "VERIFIED_DELETED"

    au = client.post("/api/labs/agent-autopsy", json={})
    assert au.status_code == 200

    md = client.post("/api/labs/model-diff", json={"prompt": "Compare designs", "model_a": "rhenium-1-core", "model_b": "rhenium-1-reason"})
    assert md.status_code == 200
    assert md.json()["divergence_score"] >= 0

    doc = client.get("/api/self-edit/doctor")
    assert doc.status_code == 200
    assert doc.json()["version"] == "RHENIUM v1.0"

    rep = client.get("/api/replicas")
    assert rep.status_code == 200
    assert len(rep.json()["slots"]) == 5
