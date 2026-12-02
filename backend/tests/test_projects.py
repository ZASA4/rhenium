"""Projects: external-only imports, blocked internals, BM25 citations, insights."""
from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture
def folder(tmp_path):
    root = tmp_path / "my_notes"
    (root / "sub").mkdir(parents=True)
    (root / "node_modules").mkdir()
    (root / ".secret").mkdir()
    (root / "notes.md").write_text("# Cache design\n\nThe LRU cache evicts the least recently used entry when capacity is exceeded.\n\n"
                                   "Thread safety is achieved with a single mutex around the hash map.", encoding="utf-8")
    (root / "sub" / "arabic.txt").write_text("نظام التشفير يستخدم مفتاحاً محلياً مخزناً في سلسلة المفاتيح.\n\nالمفتاح لا يغادر الجهاز أبداً.", encoding="utf-8")
    (root / "sub" / "code.py").write_text("def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)\n", encoding="utf-8")
    (root / "node_modules" / "junk.js").write_text("module.exports = 'junk-module'", encoding="utf-8")
    (root / ".secret" / "token.txt").write_text("hidden-token-123", encoding="utf-8")
    (root / ".env").write_text("API_KEY=hidden-env-456", encoding="utf-8")
    (root / "binary.txt").write_bytes(b"\x00\x01\x02binary")
    return root


@pytest.fixture
def pid(client):
    p = client.post("/api/projects", json={"name": "Research", "instructions": "Be concise. Also give detailed exhaustive answers."}).json()["id"]
    yield p
    client.delete(f"/api/projects/{p}")


def test_import_external_folder_and_skip_rules(client, pid, folder):
    r = client.post(f"/api/projects/{pid}/import", json={"paths": [str(folder)]})
    assert r.status_code == 200
    names = {f["name"] for f in r.json()["imported"]}
    assert names == {"notes.md", "arabic.txt", "code.py"}  # no node_modules, no hidden dirs/files, no binary
    reasons = {s["name"]: s["reason"] for s in r.json()["skipped"]}
    assert reasons.get("binary.txt") == "unsupported_or_empty"
    assert "junk.js" not in reasons and "token.txt" not in reasons
    again = client.post(f"/api/projects/{pid}/import", json={"paths": [str(folder / "notes.md")]}).json()
    assert again["imported"] == [] and again["skipped"][0]["reason"] == "duplicate"


def test_internal_and_system_paths_hard_blocked(client, pid):
    from backend.app import paths
    root = paths.WORKSPACE_ROOT
    for blocked in [str(root), str(root / "backend"), str(root / "rhen_core"), str(root / "web_studio" / "src"), str(root / "BUILD_STATE.json"),
                    "/etc", "/etc/passwd", "/System/Library", "/usr/bin", "/private/etc/hosts", "~/.ssh", "~/.aws", "~/Library", "/dev"]:
        r = client.post(f"/api/projects/{pid}/import", json={"paths": [blocked]})
        assert r.status_code == 403, blocked
        assert "backend" not in r.text and "/Users" not in r.text
    r = client.post("/api/projects/prj_missing/import", json={"paths": ["/tmp"]})
    assert r.status_code == 404


def test_symlink_into_blocked_location_not_followed(client, pid, tmp_path):
    root = tmp_path / "linky"
    root.mkdir()
    (root / "ok.txt").write_text("fine content here", encoding="utf-8")
    os.symlink("/etc/hosts", root / "hosts.txt")
    from backend.app import paths
    os.symlink(paths.WORKSPACE_ROOT / "README.md", root / "readme_link.md")
    r = client.post(f"/api/projects/{pid}/import", json={"paths": [str(root)]})
    assert r.status_code == 200
    assert {f["name"] for f in r.json()["imported"]} == {"ok.txt"}
    assert {s["reason"] for s in r.json()["skipped"] if s["name"] in {"hosts.txt", "readme_link.md"}} <= {"blocked", "symlink"}
    # a symlinked ROOT pointing inside the app is also refused
    os.symlink(paths.WORKSPACE_ROOT / "backend", tmp_path / "evil_link")
    assert client.post(f"/api/projects/{pid}/import", json={"paths": [str(tmp_path / "evil_link")]}).status_code == 403


def test_search_returns_numbered_cited_snippets(client, pid, folder):
    client.post(f"/api/projects/{pid}/import", json={"paths": [str(folder)]})
    res = client.post(f"/api/projects/{pid}/search", json={"query": "LRU cache eviction capacity", "k": 3}).json()["results"]
    assert res and res[0]["n"] == 1 and res[0]["file"] == "notes.md"
    assert "LRU" in res[0]["snippet"] and [r["n"] for r in res] == list(range(1, len(res) + 1))
    assert "text" not in res[0]
    ar = client.post(f"/api/projects/{pid}/search", json={"query": "مفتاح التشفير"}).json()["results"]
    assert ar and ar[0]["file"] == "arabic.txt"
    assert client.post(f"/api/projects/{pid}/search", json={"query": "zzzqqq-nothing"}).json()["results"] == []
    hidden = client.post(f"/api/projects/{pid}/search", json={"query": "hidden-token hidden-env junk-module"}).json()["results"]
    assert hidden == []


def test_insights_and_policy_conflicts(client, pid, folder):
    client.post(f"/api/projects/{pid}/import", json={"paths": [str(folder)]})
    ins = client.get(f"/api/projects/{pid}/insights").json()
    assert ins["files"] == 3 and ins["chunks"] >= 3 and {t["type"] for t in ins["by_type"]} == {".md", ".txt", ".py"}
    assert {"a": r"\b(concise|brief|short)\b", "b": r"\b(detailed|exhaustive|comprehensive|verbose)\b"} in ins["policy_conflicts"]
    assert "policy_conflicts" not in client.get(f"/api/projects/{pid}/insights?policy_check=false").json()


def test_project_crud_and_file_delete(client, pid, folder):
    assert client.put(f"/api/projects/{pid}", json={"name": "Renamed"}).json()["name"] == "Renamed"
    imported = client.post(f"/api/projects/{pid}/import", json={"paths": [str(folder / "notes.md")]}).json()["imported"][0]
    assert client.get(f"/api/projects/{pid}").json()["files"][0]["name"] == "notes.md"
    client.delete(f"/api/projects/{pid}/files/{imported['id']}")
    assert client.get(f"/api/projects/{pid}").json()["files"] == []
    assert client.get("/api/projects/prj_none").status_code == 404


def test_chat_uses_project_context_with_citations(client, pid, folder, monkeypatch):
    import json
    from backend.app import chat
    client.post(f"/api/projects/{pid}/import", json={"paths": [str(folder)]})
    captured = {}
    monkeypatch.setattr(chat, "list_all_models", lambda: {"chat_models": [{"id": "ollama:qwen3:8b", "status": "live"}]})

    async def fake(model, messages, effort):
        captured["system"] = messages[0]["content"]
        yield ("content", "ok [1]")
    monkeypatch.setattr(chat, "_stream_ollama_live", fake)
    r = client.post("/api/chat/stream", json={"prompt": "How does the LRU cache evict entries?", "project_id": pid})
    cit = [json.loads(b.splitlines()[1][6:]) for b in r.text.strip().split("\n\n") if b.startswith("event: citations")][0]["citations"]
    assert cit[0]["n"] == 1 and cit[0]["file"] == "notes.md" and "[1] (notes.md)" in captured["system"]
    assert "Project instructions" in captured["system"]


def test_bm25_and_chunker_units():
    from backend.app import projects as pr
    chunks = pr.chunk_text("para one.\n\n" + ("word " * 600) + "\n\nlast para")
    assert len(chunks) >= 3 and all(len(c) <= pr.CHUNK_CHARS * 1.3 for c in chunks)
    scores = pr.bm25_rank("alpha beta", ["alpha beta gamma", "gamma delta", "alpha"], ["a.txt", "b.txt", "c.txt"])
    assert scores[0] > scores[2] > scores[1] == 0
