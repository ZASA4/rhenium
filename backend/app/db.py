"""SQLite persistence: conversations (with full branch trees), skills, memory, media, preferences."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from . import paths

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    tree_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS skills (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    instruction TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS memory (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS media (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    file_name TEXT NOT NULL,
    prompt TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '{}',
    conversation_id TEXT,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS prefs (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL
);
"""


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    paths.ensure_dirs()
    with _lock:
        conn = sqlite3.connect(paths.DB_PATH)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def init_db() -> None:
    with connect() as c:
        c.executescript(SCHEMA)


def rows(sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    with connect() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def execute(sql: str, args: tuple = ()) -> None:
    with connect() as c:
        c.execute(sql, args)


# ---- conversations -------------------------------------------------------

def list_conversations() -> list[dict[str, Any]]:
    return rows("SELECT id, title, pinned, created_at, updated_at FROM conversations ORDER BY pinned DESC, updated_at DESC")


def get_conversation(cid: str) -> dict[str, Any] | None:
    found = rows("SELECT * FROM conversations WHERE id = ?", (cid,))
    if not found:
        return None
    conv = found[0]
    conv["tree"] = json.loads(conv.pop("tree_json") or "{}")
    return conv


def upsert_conversation(cid: str, title: str, tree: dict[str, Any], pinned: bool = False) -> dict[str, Any]:
    now = time.time()
    existing = rows("SELECT created_at FROM conversations WHERE id = ?", (cid,))
    created = existing[0]["created_at"] if existing else now
    execute(
        "INSERT OR REPLACE INTO conversations (id, title, pinned, created_at, updated_at, tree_json) VALUES (?,?,?,?,?,?)",
        (cid, title[:120] or "Untitled", int(pinned), created, now, json.dumps(tree)),
    )
    return {"id": cid, "title": title, "pinned": int(pinned), "created_at": created, "updated_at": now}


def delete_conversation(cid: str) -> None:
    execute("DELETE FROM conversations WHERE id = ?", (cid,))


# ---- skills & memory -----------------------------------------------------

def list_skills() -> list[dict[str, Any]]:
    return rows("SELECT * FROM skills ORDER BY created_at DESC")


def upsert_skill(sid: str | None, name: str, instruction: str, enabled: bool = True) -> dict[str, Any]:
    skill_id = sid or new_id("skl")
    now = time.time()
    existing = rows("SELECT created_at FROM skills WHERE id = ?", (skill_id,))
    created = existing[0]["created_at"] if existing else now
    execute(
        "INSERT OR REPLACE INTO skills (id, name, instruction, enabled, created_at) VALUES (?,?,?,?,?)",
        (skill_id, name.strip() or "Untitled Skill", instruction, int(enabled), created),
    )
    return {"id": skill_id, "name": name.strip() or "Untitled Skill", "instruction": instruction, "enabled": int(enabled), "created_at": created}


def delete_skill(sid: str) -> None:
    execute("DELETE FROM skills WHERE id = ?", (sid,))


def list_memory() -> list[dict[str, Any]]:
    return rows("SELECT * FROM memory ORDER BY created_at DESC")


def add_memory(content: str, source: str = "manual") -> dict[str, Any]:
    mid = new_id("mem")
    now = time.time()
    execute(
        "INSERT INTO memory (id, content, source, created_at) VALUES (?,?,?,?)",
        (mid, content.strip(), source, now),
    )
    return {"id": mid, "content": content.strip(), "source": source, "created_at": now}


def delete_memory(mid: str) -> None:
    execute("DELETE FROM memory WHERE id = ?", (mid,))


# ---- preferences ---------------------------------------------------------

def get_prefs() -> dict[str, Any]:
    return {r["key"]: json.loads(r["value_json"]) for r in rows("SELECT key, value_json FROM prefs")}


def set_prefs(values: dict[str, Any]) -> dict[str, Any]:
    with connect() as c:
        for k, v in values.items():
            c.execute("INSERT OR REPLACE INTO prefs (key, value_json) VALUES (?, ?)", (k, json.dumps(v)))
    return get_prefs()


# ---- media ---------------------------------------------------------------

def add_media(kind: str, file_name: str, prompt: str, meta: dict[str, Any], conversation_id: str | None = None) -> dict[str, Any]:
    mid = new_id("med")
    now = time.time()
    execute(
        "INSERT INTO media (id, kind, file_name, prompt, meta_json, conversation_id, created_at) VALUES (?,?,?,?,?,?,?)",
        (mid, kind, file_name, prompt, json.dumps(meta), conversation_id, now),
    )
    return media_item(mid)  # type: ignore[return-value]


def media_item(mid: str) -> dict[str, Any] | None:
    found = rows("SELECT * FROM media WHERE id = ?", (mid,))
    if not found:
        return None
    return _media_public(found[0])


def list_media(kind: str | None = None) -> list[dict[str, Any]]:
    if kind:
        items = rows("SELECT * FROM media WHERE kind = ? ORDER BY created_at DESC", (kind,))
    else:
        items = rows("SELECT * FROM media ORDER BY created_at DESC")
    return [_media_public(r) for r in items]


def delete_media(mid: str) -> None:
    execute("DELETE FROM media WHERE id = ?", (mid,))


def _media_public(r: dict[str, Any]) -> dict[str, Any]:
    meta = json.loads(r.get("meta_json") or "{}")
    return {
        "id": r["id"],
        "kind": r["kind"],
        "file_name": r["file_name"],
        "url": f"/media/{r['file_name']}",
        "prompt": r["prompt"],
        "meta": meta,
        "conversation_id": r.get("conversation_id"),
        "created_at": r["created_at"],
    }
