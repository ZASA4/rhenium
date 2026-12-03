"""Ephemeral Private Chat sessions. Nothing here ever touches SQLite or disk.

Each Private Chat session is encrypted in active memory under its own ephemeral
NIST Post-Quantum (`X25519 + ML-KEM-768`) sub-key and wiped on close via `memset_s`
plus Quantum-Safe Crypto-Shredding.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any

from . import pqc_crypto

PREFIX = "tmp_"
_store: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


def new_id() -> str:
    return f"{PREFIX}{uuid.uuid4().hex[:12]}"


def is_incognito_id(cid: str) -> bool:
    return cid.startswith(PREFIX)


def _shred_key_id(cid: str) -> str:
    return f"private_chat:{cid}"


def _zero(buf: bytearray) -> None:
    pqc_crypto.secure_zero_buffer(buf)


def upsert(cid: str, title: str, tree: dict[str, Any]) -> dict[str, Any]:
    raw_bytes = bytearray(json.dumps({"title": title[:120], "tree": tree}, ensure_ascii=False).encode("utf-8"))
    key_id = _shred_key_id(cid)
    try:
        encrypted_payload = pqc_crypto.shred_vault.encrypt(key_id, bytes(raw_bytes), aad=cid.encode("utf-8"))
    finally:
        _zero(raw_bytes)
    now = time.time()
    with _lock:
        old = _store.get(cid)
        if old:
            _zero(old["payload"])
        _store[cid] = {
            "payload": encrypted_payload,
            "key_id": key_id,
            "created_at": old["created_at"] if old else now,
            "updated_at": now,
        }
    return {
        "id": cid,
        "title": title[:120],
        "pinned": 0,
        "created_at": _store[cid]["created_at"],
        "updated_at": now,
        "incognito": True,
    }


def get(cid: str) -> dict[str, Any] | None:
    with _lock:
        entry = _store.get(cid)
        if not entry:
            return None
        cipher_copy = bytes(entry["payload"])
        key_id = str(entry["key_id"])
        created_at = entry["created_at"]
        updated_at = entry["updated_at"]
    try:
        plain = pqc_crypto.shred_vault.decrypt(key_id, cipher_copy, aad=cid.encode("utf-8"))
    except pqc_crypto.PQCError:
        return None
    data = json.loads(plain.decode("utf-8"))
    return {
        "id": cid,
        "pinned": 0,
        "created_at": created_at,
        "updated_at": updated_at,
        "title": data["title"],
        "tree": data["tree"],
        "incognito": True,
    }


def wipe(cid: str) -> bool:
    with _lock:
        entry = _store.pop(cid, None)
    if entry:
        pqc_crypto.shred_vault.shred_key(entry["key_id"])
        _zero(entry["payload"])
    return entry is not None


def wipe_all() -> int:
    with _lock:
        entries = list(_store.values())
        _store.clear()
    for e in entries:
        pqc_crypto.shred_vault.shred_key(e["key_id"])
        _zero(e["payload"])
    return len(entries)


def count() -> int:
    with _lock:
        return len(_store)
