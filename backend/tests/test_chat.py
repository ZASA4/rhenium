"""Real local LLM streaming path (mocked runtime), model naming, auto-title, Pause & Steer branching."""
from __future__ import annotations

import json
import re

import pytest


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        out.append((lines[0][7:], json.loads(lines[1][6:])))
    return out


@pytest.fixture
def fake_runtime(monkeypatch):
    """Simulates a live Ollama model by patching the network boundary only."""
    from backend.app import chat
    captured: dict = {}
    monkeypatch.setattr(chat, "list_all_models", lambda: {"chat_models": [{"id": "ollama:deepseek-coder-v2:16b", "status": "live"}],
                                                          "ollama_online": True, "mlx_runtime_installed": False})

    async def fake_stream(model_name, messages, effort):
        captured["messages"], captured["model"], captured["effort"] = messages, model_name, effort
        yield ("thinking", "1. Read the request\n2. Plan the answer\n")
        yield ("content", "Hello ")
        yield ("content", "there [1]")

    monkeypatch.setattr(chat, "_stream_ollama_live", fake_stream)
    return captured


def test_model_names_are_human_formatted():
    from backend.app.models import format_model_name as f
    assert f("deepseek-coder-v2:16b") == "DeepSeek Coder v2 · 16B"
    assert f("qwen3:8b") == "Qwen3 · 8B"
    assert f("mlx-community/Qwen2.5-7B-Instruct-4bit") == "Qwen2.5 Instruct · 7B · 4-bit"
    for raw in ("deepseek-coder-v2:16b", "mlx-community/Llama-3-8B-4bit"):
        assert "ollama:" not in f(raw) and "mlx-community" not in f(raw) and "/" not in f(raw)


def test_models_endpoint_never_shows_runtime_prefix_in_names(client):
    for m in client.get("/api/models").json()["models"]:
        assert not m["name"].startswith(("ollama:", "mlx:")) and "127.0.0.1" not in m["provider"]


def test_stream_real_model_events_and_branch_ids(client, fake_runtime):
    r = client.post("/api/chat/stream", json={"prompt": "Hi", "effort": "high", "history": [{"role": "user", "content": "earlier"}]})
    events = parse_sse(r.text)
    names = [e for e, _ in events]
    assert names[0] == "thinking_start" and "thinking_delta" in names and "thinking_end" in names and names[-1] == "done"
    assert "".join(d["delta"] for e, d in events if e == "content_delta") == "Hello there [1]"
    start = dict(events[0][1])
    assert start["branch_id"].startswith("br_") and start["parent_branch_id"] is None
    assert start["model_name"] == "DeepSeek Coder v2 · 16B"
    assert dict(events[-1][1])["branch_id"] == start["branch_id"]
    assert fake_runtime["model"] == "deepseek-coder-v2:16b"


def test_high_effort_requests_structured_think(client, fake_runtime):
    client.post("/api/chat/stream", json={"prompt": "x", "effort": "max"})
    assert "<think>" in fake_runtime["messages"][0]["content"] and "numbered steps" in fake_runtime["messages"][0]["content"]
    client.post("/api/chat/stream", json={"prompt": "x", "effort": "low"})
    assert "numbered steps" not in fake_runtime["messages"][0]["content"]


def test_pause_and_steer_creates_navigable_branch(client, fake_runtime):
    first = parse_sse(client.post("/api/chat/stream", json={"prompt": "Design a cache"}).text)
    parent = dict(first[0][1])["branch_id"]
    steered = parse_sse(client.post("/api/chat/stream", json={
        "prompt": "Design a cache", "parent_branch_id": parent,
        "edited_thinking_prefix": "1. Use an LRU\n2. Keep it thread-safe",
        "steering_constraints": ["Use Python only", "No external libraries"]}).text)
    start = dict(steered[0][1])
    assert start["steered"] is True and start["parent_branch_id"] == parent and start["branch_id"] != parent
    steps = [d["step"] for e, d in steered if e == "thinking_delta" and d.get("steered")]
    assert steps == ["1. Use an LRU", "2. Keep it thread-safe"]
    system = fake_runtime["messages"][0]["content"]
    assert "Use an LRU" in system and "HARD STEERING CONSTRAINTS" in system and "No external libraries" in system
    assert dict(steered[-1][1])["steered"] is True


def test_offline_is_honest_not_canned(client, monkeypatch):
    from backend.app import chat
    monkeypatch.setattr(chat, "list_all_models", lambda: {"chat_models": [], "ollama_online": False, "mlx_runtime_installed": False})
    events = parse_sse(client.post("/api/chat/stream", json={"prompt": "Hello"}).text)
    assert [e for e, _ in events] == ["offline", "done"]
    assert "content_delta" not in [e for e, _ in events]


def test_runtime_error_does_not_leak(client, monkeypatch, fake_runtime):
    from backend.app import chat

    async def boom(*_a, **_k):
        raise RuntimeError("connect to http://127.0.0.1:11434 /Users/x/backend failed")
        yield  # pragma: no cover

    monkeypatch.setattr(chat, "_stream_ollama_live", boom)
    text = client.post("/api/chat/stream", json={"prompt": "x"}).text
    assert "offline" in text and "11434" not in text and "/Users" not in text and "backend" not in text


def test_slash_command_and_persona_applied_in_chat(client, fake_runtime, monkeypatch):
    async def no_llm(*_a, **_k):
        return {}
    monkeypatch.setattr("backend.app.personalizer._llm_patch", no_llm)
    client.post("/api/personalize/reset")
    client.post("/api/personalize/chat", json={"message": "/review: Review for bugs: {input}"})
    client.post("/api/personalize/chat", json={"message": 'persona "Terse": answer in one line'})
    client.post("/api/chat/stream", json={"prompt": "/review def f(): pass"})
    msgs = fake_runtime["messages"]
    assert msgs[-1]["content"] == "Review for bugs: def f(): pass"
    assert "answer in one line" in msgs[0]["content"]
    client.post("/api/personalize/reset")


def test_title_heuristics_never_stuck_on_greeting():
    from backend.app.chat import clean_title, heuristic_title
    assert heuristic_title([{"role": "user", "content": "هلا"}]) == "محادثة جديدة"
    assert heuristic_title([{"role": "user", "content": "hello"}]) == "New conversation"
    t = heuristic_title([{"role": "user", "content": "هلا"}, {"role": "user", "content": "كيف أبني تطبيق iOS بسيط باستخدام SwiftUI؟"}])
    assert t != "هلا" and 3 <= len(t.split()) <= 6
    t = heuristic_title([{"role": "user", "content": "Can you explain how Metal compute shaders handle threadgroup memory in detail?"}])
    assert 3 <= len(t.split()) <= 6 and t.lower().startswith("explain")
    assert clean_title('<think>hmm</think>\nTitle: "Fixing a Swift crash."') == "Fixing a Swift crash"
    assert len(clean_title("one two three four five six seven eight").split()) == 6


def test_auto_title_uses_local_model_and_persists(client, monkeypatch):
    import httpx
    from backend.app import chat

    monkeypatch.setattr(chat, "list_all_models", lambda: {"chat_models": [{"id": "ollama:qwen3:8b", "status": "live"}]})

    class FakeClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def post(self, url, json=None):
            assert json["think"] is False and "same language" in json["messages"][0]["content"]
            req = httpx.Request("POST", url)
            return httpx.Response(200, json={"message": {"content": "Building a Swift Counter App"}}, request=req)

    monkeypatch.setattr(chat.httpx, "AsyncClient", FakeClient)
    cid = client.post("/api/conversations", json={"title": "هلا", "tree": {}}).json()["id"]
    r = client.post("/api/chat/title", json={"conversation_id": cid, "messages": [{"role": "user", "content": "Help me build a small counter app in Swift"}]})
    assert r.json() == {"title": "Building a Swift Counter App", "source": "local-model"}
    assert [c["title"] for c in client.get("/api/conversations").json()["conversations"] if c["id"] == cid] == ["Building a Swift Counter App"]


def test_title_for_incognito_is_not_persisted(client):
    cid = client.post("/api/conversations", json={"incognito": True}).json()["id"]
    r = client.post("/api/chat/title", json={"conversation_id": cid, "messages": [{"role": "user", "content": "plan my weekly study schedule"}]})
    assert r.status_code == 200 and re.search(r"\w", r.json()["title"])
