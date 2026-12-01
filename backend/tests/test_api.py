"""Comprehensive pytest suite for RHENIUM v1.0 FastAPI backend (Radical Honesty + Self-Heal Rollback)."""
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


def test_health_telemetry_and_honest_models(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["name"] == "RHENIUM v1.0"

    t = client.get("/api/system/telemetry")
    assert t.status_code == 200
    assert t.json()["ram_total_gb"] > 0

    m = client.get("/api/models")
    assert m.status_code == 200
    body = m.json()
    assert "any_live_llm" in body
    # Zero fake RHENIUM-1 models
    ids = {item["id"] for item in body["models"]}
    assert "rhenium-1-core" not in ids
    assert "ltx-video-2b" in ids


def test_conversations_skills_memory_crud(client: TestClient) -> None:
    c = client.post("/api/conversations", json={"title": "Architecture Review", "tree": {"messages": []}})
    assert c.status_code == 200
    cid = c.json()["id"]

    sk = client.post("/api/skills", json={"name": "Concise Mode", "instruction": "Be crisp.", "enabled": True})
    assert sk.status_code == 200
    sid = sk.json()["id"]

    mem = client.post("/api/memory", json={"content": "User prefers CSS logical properties."})
    assert mem.status_code == 200
    mid = mem.json()["id"]

    assert client.delete(f"/api/skills/{sid}").status_code == 200
    assert client.delete(f"/api/memory/{mid}").status_code == 200
    assert client.delete(f"/api/conversations/{cid}").status_code == 200


def test_honest_chat_stream_no_canned_fallback(client: TestClient) -> None:
    r = client.post(
        "/api/chat/stream",
        json={
            "prompt": "Hello",
            "model_id": "",
            "effort": "medium",
            "edited_thinking_prefix": "Verify local runtime honestly.",
            "steering_constraints": ["Never fabricate output."],
        },
    )
    assert r.status_code == 200
    # Either streams from a real live Ollama/MLX runtime OR emits honest offline event
    assert ("event: offline" in r.text) or ("event: content_delta" in r.text)
    assert "event: done" in r.text


def test_video_procedural_honest_label_and_export(client: TestClient) -> None:
    gen = client.post(
        "/api/video/generate",
        json={"prompt": "Minimalist glass studio at dawn", "aspect": "16:9", "camera": "orbit", "duration_sec": 2.0},
    )
    assert gen.status_code == 200
    job_id = gen.json()["job_id"]

    stream = client.get(f"/api/video/stream/{job_id}")
    assert stream.status_code == 200
    assert "event: done" in stream.text

    vault = client.get("/api/media/vault").json()["items"]
    assert len(vault) >= 1
    vid = vault[0]
    assert vid["meta"]["is_neural"] is False
    assert "PROCEDURAL TEST CLIP" in vid["meta"]["render_mode"]

    exp = client.post("/api/video/export", json={"media_id": vid["id"], "resolution": "480p"})
    assert exp.status_code == 200
    assert exp.json()["ok"] is True


def test_honest_engineering_labs(client: TestClient) -> None:
    xr = client.post("/api/labs/repo-xray", json={"subpath": "backend"})
    assert xr.status_code == 200
    assert xr.json()["total_files"] > 0
    assert "hotspots" in xr.json()
    assert "graph" in xr.json()

    pc = client.post(
        "/api/labs/prompt-compiler",
        json={"prompt": "Be brief and concise. Give exhaustive detailed output. Always allow. Never allow."},
    )
    assert pc.status_code == 200
    assert len(pc.json()["contradictions"]) >= 2

    pa = client.post("/api/labs/privacy-audit", json={"target_path": "nonexistent_verify_12345.txt"})
    assert pa.status_code == 200
    assert pa.json()["verdicts"][0]["verdict"] == "VERIFIED_DELETED"

    au = client.post("/api/labs/agent-autopsy", json={})
    assert au.status_code == 200
    assert au.json()["empty"] is True

    md = client.post("/api/labs/model-diff", json={"prompt": "Compare designs"})
    assert md.status_code == 200
    assert "offline" in md.json()


def test_self_edit_topology_and_rhen_doctor_auto_rollback(client: TestClient) -> None:
    topo = client.get("/api/self-edit/topology")
    assert topo.status_code == 200
    mods = {m["id"]: m for m in topo.json()["modules"]}
    assert mods["rhen_core"]["editable"] is False
    assert mods["backend"]["editable"] is True

    # Chaos drill: write broken Python syntax into a scratch module and verify rhen-doctor auto-rolls back!
    probe_rel = "backend/app/_self_heal_probe_tmp.py"
    good = client.post(
        "/api/self-edit/apply",
        json={"relative_path": probe_rel, "content": "X = 42\n", "reason": "seed", "auto_heal": True},
    )
    assert good.status_code == 200
    assert good.json()["ok"] is True

    bad = client.post(
        "/api/self-edit/apply",
        json={"relative_path": probe_rel, "content": "def broken(:\n    pass\n", "reason": "chaos", "auto_heal": True},
    )
    assert bad.status_code == 200
    assert bad.json()["ok"] is False
    assert bad.json()["rolled_back"] is True

    # Verify original valid content was restored!
    restored = client.get(f"/api/self-edit/file?path={probe_rel}")
    assert restored.status_code == 200
    assert restored.json()["content"] == "X = 42\n"

    # Safely quarantine the probe file so workspace stays spotless
    q = client.post("/api/self-edit/quarantine", json={"relative_path": probe_rel})
    assert q.status_code == 200
    assert q.json()["ok"] is True

    # Verify core benchmarks endpoint responds cleanly
    bm = client.get("/api/core/benchmarks")
    assert bm.status_code == 200
