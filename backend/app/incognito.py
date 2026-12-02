"""RAM-only Incognito sessions. Nothing here ever touches SQLite or disk.

Payloads are held as mutable bytearrays so they can be genuinely zeroed on close/wipe.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from typing import Any

PREFIX = "tmp_"
_store: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


def new_id() -> str:
    return f"{PREFIX}{uuid.uuid4().hex[:12]}"


def is_incognito_id(cid: str) -> bool:
    return cid.startswith(PREFIX)


def _zero(buf: bytearray) -> None:
    for i in range(len(buf)):
        buf[i] = 0


def upsert(cid: str, title: str, tree: dict[str, Any]) -> dict[str, Any]:
    payload = bytearray(json.dumps({"title": title[:120], "tree": tree}, ensure_ascii=False).encode("utf-8"))
    now = time.time()
    with _lock:
        old = _store.get(cid)
        if old:
            _zero(old["payload"])
        _store[cid] = {"payload": payload, "created_at": old["created_at"] if old else now, "updated_at": now}
    return {"id": cid, "title": title[:120], "pinned": 0, "created_at": _store[cid]["created_at"], "updated_at": now, "incognito": True}


def get(cid: str) -> dict[str, Any] | None:
    with _lock:
        entry = _store.get(cid)
        if not entry:
            return None
        data = json.loads(bytes(entry["payload"]).decode("utf-8"))
    return {"id": cid, "pinned": 0, "created_at": entry["created_at"], "updated_at": entry["updated_at"],
            "title": data["title"], "tree": data["tree"], "incognito": True}


def wipe(cid: str) -> bool:
    with _lock:
        entry = _store.pop(cid, None)
    if entry:
        _zero(entry["payload"])
    return entry is not None


def wipe_all() -> int:
    with _lock:
        entries = list(_store.values())
        _store.clear()
    for e in entries:
        _zero(e["payload"])
    return len(entries)


def count() -> int:
    with _lock:
        return len(_store)
