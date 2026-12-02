"""AES-256-GCM at rest: zero plaintext in SQLite, key hygiene, legacy migration, RAM-only incognito."""
from __future__ import annotations

import os
import sqlite3
import stat

import pytest

from .conftest import raw_db_bytes

MARK = "ZEBRA-PLAINTEXT-MARKER-91827"
MARK_AR = "علامة-سرية-٤٢٤٢"


def test_aes_gcm_roundtrip_and_tamper():
    from backend.app import crypto_store as cs
    ct = cs.encrypt_text("hello", "a:b:c")
    assert ct.startswith("enc:v1:") and "hello" not in ct
    assert cs.decrypt_text(ct, "a:b:c") == "hello"
    assert cs.encrypt_text("hello", "a:b:c") != ct  # random nonce each time
    with pytest.raises(cs.CryptoError):
        cs.decrypt_text(ct, "a:b:OTHER")  # bound to table/column/row
    import base64
    blob = bytearray(base64.b64decode(ct[len("enc:v1:"):]))
    blob[-1] ^= 1
    with pytest.raises(cs.CryptoError):
        cs.decrypt_text("enc:v1:" + base64.b64encode(bytes(blob)).decode(), "a:b:c")


def test_key_is_256_bit_and_keyfile_is_0600(data_dir):
    from backend.app import crypto_store as cs
    assert len(cs.get_key()) == 32
    st = cs.status()
    assert st["cipher"] == "AES-256-GCM" and st["key_bits"] == 256 and st["key_store"] == "key-file-0600"
    kf = data_dir / ".rhenium_data_key"
    assert stat.S_IMODE(os.stat(kf).st_mode) == 0o600


def test_zero_plaintext_in_sqlite(client, data_dir):
    client.post("/api/conversations", json={"title": f"Title {MARK}", "tree": {"messages": [{"role": "user", "content": f"secret {MARK}"},
                                                                                           {"role": "assistant", "content": MARK_AR}],
                                                                              "branches": [{"thinking": f"reasoning {MARK}"}]}})
    client.post("/api/memory", json={"content": f"memory {MARK}"})
    client.post("/api/skills", json={"name": f"skill {MARK}", "instruction": f"do {MARK}"})
    client.put("/api/prefs", json={"theme_note": f"pref {MARK}"})
    client.post("/api/projects", json={"name": f"proj {MARK}", "instructions": f"inst {MARK}"})
    client.post("/api/personalize/chat", json={"message": f"/review: please review {MARK} carefully"})
    client.post("/api/personalize/chat", json={"message": f'persona "Zed": answer only about {MARK}'})
    blob = raw_db_bytes(data_dir)
    assert len(blob) > 0
    for needle in (MARK, MARK_AR, "Title ZEBRA", "secret ZEBRA"):
        assert needle.encode("utf-8") not in blob, needle
    # and the values are really readable through the API (encryption is transparent)
    titles = [c["title"] for c in client.get("/api/conversations").json()["conversations"]]
    assert f"Title {MARK}" in titles
    assert any(MARK in m["content"] for m in client.get("/api/memory").json()["memory"])


def test_sensitive_columns_hold_ciphertext(client, data_dir):
    con = sqlite3.connect(data_dir / "rhenium.db")
    for table, cols in {"conversations": ("title", "tree_json"), "memory": ("content",), "skills": ("name", "instruction"),
                        "projects": ("name", "instructions"), "prefs": ("value_json",)}.items():
        for row in con.execute(f"SELECT {', '.join(cols)} FROM {table}").fetchall():
            for v in row:
                assert str(v).startswith("enc:v1:"), (table, str(v)[:30])
    con.close()


def test_legacy_plaintext_is_migrated(data_dir):
    from backend.app import db
    con = sqlite3.connect(data_dir / "rhenium.db")
    con.execute("INSERT INTO memory (id, content, source, created_at) VALUES ('mem_legacy', 'LEGACY-PLAINTEXT-777', 'manual', 1)")
    con.commit()
    con.close()
    assert b"LEGACY-PLAINTEXT-777" in raw_db_bytes(data_dir)
    db.init_db()
    assert b"LEGACY-PLAINTEXT-777" not in raw_db_bytes(data_dir)
    assert any(m["content"] == "LEGACY-PLAINTEXT-777" for m in db.list_memory())
    db.delete_memory("mem_legacy")


def test_incognito_writes_zero_rows_and_zero_bytes(client, data_dir):
    def counts():
        con = sqlite3.connect(data_dir / "rhenium.db")
        n = con.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        con.close()
        return n
    before, size_before = counts(), len(raw_db_bytes(data_dir))
    r = client.post("/api/conversations", json={"incognito": True, "title": "INCOGNITO-TITLE-5551", "tree": {"m": "INCOGNITO-BODY-5551"}})
    cid = r.json()["id"]
    assert cid.startswith("tmp_") and r.json()["incognito"] is True
    client.put(f"/api/conversations/{cid}", json={"title": "INCOGNITO-TITLE-5551", "tree": {"m": "INCOGNITO-BODY-5552"}, "incognito": True})
    assert client.get(f"/api/conversations/{cid}").json()["tree"]["m"] == "INCOGNITO-BODY-5552"
    assert counts() == before
    assert cid not in [c["id"] for c in client.get("/api/conversations").json()["conversations"]]
    blob = raw_db_bytes(data_dir)
    assert b"INCOGNITO" not in blob and len(blob) == size_before
    assert client.delete(f"/api/conversations/{cid}").status_code == 200
    assert client.get(f"/api/conversations/{cid}").status_code == 404


def test_incognito_wipe_zeroes_buffer():
    from backend.app import incognito
    incognito.upsert("tmp_x", "t", {"k": "v"})
    buf = incognito._store["tmp_x"]["payload"]
    assert any(buf)
    incognito.wipe_all()
    assert not any(buf) and incognito.get("tmp_x") is None


def test_incognito_chat_never_persists(client, data_dir):
    before = len(raw_db_bytes(data_dir))
    r = client.post("/api/chat/stream", json={"prompt": "INCOGNITO-PROMPT-8812", "incognito": True})
    assert r.status_code == 200
    assert b"INCOGNITO-PROMPT-8812" not in raw_db_bytes(data_dir)
    assert len(raw_db_bytes(data_dir)) == before


def test_privacy_status_and_verifiable_erasure(client):
    st = client.get("/api/privacy/status").json()
    assert st["encryption"]["cipher"] == "AES-256-GCM" and st["air_gap"]["bind"] == "127.0.0.1"
    mid = client.post("/api/memory", json={"content": "erase me"}).json()["id"]
    assert client.post("/api/privacy/verify", json={"kind": "memory", "id": mid}).json()["status"] == "PRESENT"
    assert client.post("/api/privacy/erase", json={"kind": "memory", "id": mid}).json()["status"] == "VERIFIED_DELETED"
    assert client.post("/api/privacy/erase", json={"kind": "memory", "id": mid}).json()["status"] == "NOT_FOUND"
    assert client.post("/api/privacy/verify", json={"kind": "memory", "id": mid}).json()["status"] == "VERIFIED_DELETED"
    assert client.post("/api/privacy/verify", json={"kind": "memory", "id": "mem_never"}).json()["status"] == "NOT_FOUND"
    assert client.post("/api/privacy/erase", json={"kind": "bogus", "id": "x"}).status_code == 400
    inc = client.post("/api/conversations", json={"incognito": True}).json()["id"]
    assert client.post("/api/privacy/erase", json={"kind": "incognito", "id": inc}).json()["status"] == "VERIFIED_DELETED"
