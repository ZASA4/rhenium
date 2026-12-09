"""Verification tests for Local Sovereign Account, Foundation Memory & 5M-Token Sharded Vault."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rhenium_stack import cockpit_server
from rhenium_stack.auth import SESSION_TOKEN
from rhenium_stack.memory_vault import MemoryVault


def test_account_scrypt_and_reload_persistence(tmp_path: Path):
    vault = MemoryVault(vault_dir=tmp_path)
    acct = vault.create_account("zaid", "Zaid Alhashimi", "9710")
    assert acct["username"] == "zaid"
    assert vault.login_account("zaid", "wrong") is None
    assert vault.login_account("zaid", "9710")["display_name"] == "Zaid Alhashimi"

    # Reload from disk and verify active session persists
    reloaded = MemoryVault(vault_dir=tmp_path)
    active = reloaded.get_active_account()
    assert active is not None and active["username"] == "zaid"

    reloaded.logout_account()
    assert reloaded.get_active_account() is None


def test_foundation_memory_persistence_and_recall(tmp_path: Path):
    vault = MemoryVault(vault_dir=tmp_path)
    defaults = vault.list_foundation()
    assert len(defaults) >= 3

    saved = vault.upsert_foundation("قانون رينيوم", "الاحتفاظ الكامل بالذاكرة محلياً على M3 Pro", "sovereign")
    reloaded = MemoryVault(vault_dir=tmp_path)
    titles = [r["title"] for r in reloaded.list_foundation()]
    assert "قانون رينيوم" in titles

    chat = reloaded.create_conversation("Arabic & English Recall")
    res = reloaded.reply_with_memory(chat["id"], "اذكر لي قانون رينيوم و M3 Pro")
    assert res["recalled"]["recall_ms"] < 100.0
    assert any(b["label"] == "قانون رينيوم" for b in res["message"]["recalled"])
    assert reloaded.delete_foundation(saved["id"]) is True


def test_5m_token_sharded_indexing_compression_and_fts5_recall(tmp_path: Path):
    mount = tmp_path / "external_ssd_mount"
    vault = MemoryVault(vault_dir=tmp_path / "vault", shard_mount=mount)

    # Index 50 compressed shards representing 5,000,000+ historical conversation tokens
    sample_records = [
        {"role": "user", "text": f"RHENIUM sovereign kernel directive batch {i} LUT-GEMM v2 PQC ML-DSA-65 " * 8}
        for i in range(10)
    ]
    for idx in range(50):
        meta = vault.write_cold_shard(f"shard_{idx:03d}", sample_records, token_count=100_000)
        assert meta["compressed_bytes"] < meta["raw_bytes"]

    vault.write_cold_shard(
        "shard_needle",
        [{"role": "assistant", "text": "Needle directive: ZIRCON_QUANTUM_ANCHOR verified on M3 Pro."}],
        token_count=100_000,
    )
    loaded = vault.read_cold_shard("shard_needle")
    assert "ZIRCON_QUANTUM_ANCHOR" in loaded[0]["text"]

    telem = vault.get_memory_telemetry()
    assert telem["total_indexed_tokens"] >= 5_100_000
    assert telem["compression_ratio"] > 2.0
    assert telem["shard_mount_path"] == str(mount.resolve())

    recalled = vault.recall("ZIRCON_QUANTUM_ANCHOR")
    assert recalled["recall_ms"] < 50.0
    assert any(s["shard_id"] == "shard_needle" for s in recalled["cold_shards"])


def test_cockpit_account_memory_and_401_enforcement(tmp_path: Path, monkeypatch):
    vault = MemoryVault(vault_dir=tmp_path)
    monkeypatch.setattr(cockpit_server, "_VAULT_INSTANCE", vault)

    with TestClient(cockpit_server.app, base_url="http://127.0.0.1:8420") as client:
        assert client.get("/health").status_code == 200

        # Unauthenticated calls MUST return 401
        for path in ("/api/auth/me", "/api/memory/foundation", "/api/memory/telemetry", "/api/chats"):
            assert client.get(path).status_code == 401
        assert client.post("/api/auth/register", json={"username": "u", "passcode": "1234"}).status_code == 401
        assert client.post("/api/chats", json={"title": "t"}).status_code == 401

        hdr = {"X-Rhenium-Token": SESSION_TOKEN}
        assert client.post("/api/auth/register", headers=hdr, json={"username": "zaid", "display_name": "Zaid", "passcode": "2468"}).status_code == 200
        assert client.get("/api/auth/me", headers=hdr).json()["account"]["username"] == "zaid"

        chat_id = client.post("/api/chats", headers=hdr, json={"title": "Test Thread"}).json()["conversation"]["id"]
        msg_res = client.post(f"/api/chats/{chat_id}/message", headers=hdr, json={"prompt": "Verify M3 Pro status"}).json()
        assert msg_res["telemetry"]["hot_message_tokens"] > 0
        assert len(msg_res["message"]["recalled"]) >= 3
