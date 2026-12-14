"""SQLite persistence with AES-256-GCM encryption at rest.

Sensitive columns (titles, conversation trees, memories, skills, prompts, profiles, project text)
are stored only as `enc:v1:` ciphertext, bound to table/column/row via AEAD associated data.
Only opaque ids and timestamps stay in plaintext.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import urllib.parse
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from . import crypto_store as cs
from . import library, paths

_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, pinned INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL, updated_at REAL NOT NULL, tree_json TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS skills (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, instruction TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS memory (
    id TEXT PRIMARY KEY, content TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'manual', created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS media (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, file_name TEXT NOT NULL, prompt TEXT NOT NULL,
    meta_json TEXT NOT NULL DEFAULT '', conversation_id TEXT, favorite INTEGER NOT NULL DEFAULT 0,
    content_sha256 TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS prefs (key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, instructions TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS project_files (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, display_name TEXT NOT NULL, sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL, chunk_count INTEGER NOT NULL, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS project_chunks (
    id TEXT PRIMARY KEY, project_id TEXT NOT NULL, file_id TEXT NOT NULL, idx INTEGER NOT NULL, text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_project ON project_chunks(project_id);
CREATE TABLE IF NOT EXISTS erasures (kind TEXT NOT NULL, id_hash TEXT NOT NULL, erased_at REAL NOT NULL, PRIMARY KEY(kind, id_hash));
"""

# table -> (columns that are encrypted)
ENCRYPTED_COLUMNS: dict[str, tuple[str, ...]] = {
    "conversations": ("title", "tree_json"),
    "skills": ("name", "instruction"),
    "memory": ("content",),
    "media": ("prompt", "meta_json"),
    "projects": ("name", "instructions"),
    "project_files": ("display_name",),
    "project_chunks": ("text",),
}
ROW_KEY = {"prefs": "key"}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _aad(table: str, column: str, row_id: str) -> str:
    return f"{table}:{column}:{row_id}"


def enc(table: str, column: str, row_id: str, value: str) -> str:
    return cs.encrypt_text(value, _aad(table, column, row_id))


def dec(table: str, column: str, row_id: str, value: str) -> str:
    return cs.decrypt_text(value, _aad(table, column, row_id)) if value else value


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    paths.ensure_dirs()
    with _lock:
        conn = sqlite3.connect(paths.DB_PATH, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA secure_delete = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def checkpoint() -> None:
    """Flushes SQLite WAL to main DB file cleanly (e.g., on macOS Cmd+Q SIGTERM)."""
    if not paths.DB_PATH.exists():
        return
    with _lock:
        conn = sqlite3.connect(paths.DB_PATH, timeout=10.0)
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        finally:
            conn.close()


def rows(sql: str, args: tuple = ()) -> list[dict[str, Any]]:
    with connect() as c:
        return [dict(r) for r in c.execute(sql, args).fetchall()]


def execute(sql: str, args: tuple = ()) -> None:
    with connect() as c:
        c.execute(sql, args)


def init_db() -> None:
    with connect() as c:
        c.executescript(SCHEMA)
        cols = [r[1] for r in c.execute("PRAGMA table_info(media)")]
        if "favorite" not in cols:
            c.execute("ALTER TABLE media ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0")
        if "content_sha256" not in cols:
            c.execute("ALTER TABLE media ADD COLUMN content_sha256 TEXT NOT NULL DEFAULT ''")
    migrate_plaintext()
    migrate_media_domains()
    backfill_media_content_hashes()
    purge_procedural_media()
    sanitize_corrupted_titles()
    sanitize_dirty_media_prompts()


def sanitize_dirty_media_prompts() -> int:
    """Strips internal [SYSTEM / SCENE DIRECTIVE] wrappers from existing media rows."""
    from rhenium_stack.precision_gate import strip_internal_directive_wrappers

    fixed = 0
    for r in rows("SELECT id, prompt, meta_json FROM media"):
        raw_prompt = dec("media", "prompt", r["id"], r["prompt"])
        meta = json.loads(dec("media", "meta_json", r["id"], r["meta_json"]) or "{}")
        clean_p = strip_internal_directive_wrappers(raw_prompt)
        raw_up = str(meta.get("user_prompt") or raw_prompt)
        clean_up = strip_internal_directive_wrappers(raw_up)
        if clean_p != raw_prompt or clean_up != raw_up or not meta.get("user_prompt"):
            meta["user_prompt"] = clean_up or clean_p
            meta["title"] = clean_p[:120]
            execute(
                "UPDATE media SET prompt = ?, meta_json = ? WHERE id = ?",
                (enc("media", "prompt", r["id"], clean_p), enc("media", "meta_json", r["id"], json.dumps(meta, ensure_ascii=False)), r["id"]),
            )
            fixed += 1
    return fixed


def sanitize_corrupted_titles() -> int:
    """Strips unrequested CJK characters from existing stored conversation titles."""
    from rhenium_stack.precision_gate import has_cjk, sanitize_title

    fixed = 0
    for r in rows("SELECT id, title, tree_json FROM conversations"):
        title = dec("conversations", "title", r["id"], r["title"])
        if has_cjk(title):
            fallback = ""
            try:
                tree = json.loads(dec("conversations", "tree_json", r["id"], r["tree_json"]) or "{}")
                msgs = tree.get("messages") or []
                first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
                fallback = str(first_user)
            except Exception:
                fallback = ""
            cleaned = sanitize_title(title, fallback)
            set_conversation_title(r["id"], cleaned)
            fixed += 1
    return fixed


def migrate_plaintext() -> int:
    """Re-encrypt any legacy plaintext rows, then VACUUM so old plaintext pages are rewritten."""
    migrated = 0
    with connect() as c:
        for table, columns in ENCRYPTED_COLUMNS.items():
            for r in c.execute(f"SELECT id, {', '.join(columns)} FROM {table}").fetchall():
                updates = {col: enc(table, col, r["id"], r[col] or "") for col in columns if r[col] and not cs.is_encrypted(r[col])}
                if updates:
                    sets = ", ".join(f"{k} = ?" for k in updates)
                    c.execute(f"UPDATE {table} SET {sets} WHERE id = ?", (*updates.values(), r["id"]))
                    migrated += 1
        for r in c.execute("SELECT key, value_json FROM prefs").fetchall():
            if not cs.is_encrypted(r["value_json"]):
                c.execute("UPDATE prefs SET value_json = ? WHERE key = ?", (enc("prefs", "value", r["key"], r["value_json"]), r["key"]))
                migrated += 1
    if migrated:
        vacuum()
    return migrated


def vacuum() -> None:
    with _lock:
        conn = sqlite3.connect(paths.DB_PATH)
        try:
            conn.execute("VACUUM")
        finally:
            conn.close()


# ---- conversations -------------------------------------------------------

def list_conversations() -> list[dict[str, Any]]:
    out = rows("SELECT id, title, pinned, created_at, updated_at FROM conversations ORDER BY pinned DESC, updated_at DESC")
    for r in out:
        r["title"] = dec("conversations", "title", r["id"], r["title"])
    return out


def get_conversation(cid: str) -> dict[str, Any] | None:
    found = rows("SELECT * FROM conversations WHERE id = ?", (cid,))
    if not found:
        return None
    conv = found[0]
    conv["title"] = dec("conversations", "title", cid, conv["title"])
    conv["tree"] = json.loads(dec("conversations", "tree_json", cid, conv.pop("tree_json")) or "{}")
    return conv


def upsert_conversation(cid: str, title: str, tree: dict[str, Any], pinned: bool = False) -> dict[str, Any]:
    now = time.time()
    existing = rows("SELECT created_at FROM conversations WHERE id = ?", (cid,))
    created = existing[0]["created_at"] if existing else now
    clean_title = title[:120] or "Untitled"
    execute(
        "INSERT OR REPLACE INTO conversations (id, title, pinned, created_at, updated_at, tree_json) VALUES (?,?,?,?,?,?)",
        (cid, enc("conversations", "title", cid, clean_title), int(pinned), created, now,
         enc("conversations", "tree_json", cid, json.dumps(tree, ensure_ascii=False))),
    )
    return {"id": cid, "title": clean_title, "pinned": int(pinned), "created_at": created, "updated_at": now}


def set_conversation_title(cid: str, title: str) -> bool:
    if not rows("SELECT 1 FROM conversations WHERE id = ?", (cid,)):
        return False
    execute("UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (enc("conversations", "title", cid, title[:120]), time.time(), cid))
    return True


def delete_conversation(cid: str) -> bool:
    existed = bool(rows("SELECT 1 FROM conversations WHERE id = ?", (cid,)))
    execute("DELETE FROM conversations WHERE id = ?", (cid,))
    return existed


# ---- skills & memory -----------------------------------------------------

def _skill_public(r: dict[str, Any]) -> dict[str, Any]:
    r["name"] = dec("skills", "name", r["id"], r["name"])
    r["instruction"] = dec("skills", "instruction", r["id"], r["instruction"])
    return r


def list_skills() -> list[dict[str, Any]]:
    return [_skill_public(r) for r in rows("SELECT * FROM skills ORDER BY created_at DESC")]


def upsert_skill(sid: str | None, name: str, instruction: str, enabled: bool = True) -> dict[str, Any]:
    skill_id = sid or new_id("skl")
    now = time.time()
    existing = rows("SELECT created_at FROM skills WHERE id = ?", (skill_id,))
    created = existing[0]["created_at"] if existing else now
    clean = name.strip() or "Untitled Skill"
    execute(
        "INSERT OR REPLACE INTO skills (id, name, instruction, enabled, created_at) VALUES (?,?,?,?,?)",
        (skill_id, enc("skills", "name", skill_id, clean), enc("skills", "instruction", skill_id, instruction), int(enabled), created),
    )
    return {"id": skill_id, "name": clean, "instruction": instruction, "enabled": int(enabled), "created_at": created}


def delete_skill(sid: str) -> bool:
    existed = bool(rows("SELECT 1 FROM skills WHERE id = ?", (sid,)))
    execute("DELETE FROM skills WHERE id = ?", (sid,))
    return existed


def list_memory() -> list[dict[str, Any]]:
    out = rows("SELECT * FROM memory ORDER BY created_at DESC")
    for r in out:
        r["content"] = dec("memory", "content", r["id"], r["content"])
    return out


def add_memory(content: str, source: str = "manual") -> dict[str, Any]:
    mid = new_id("mem")
    now = time.time()
    execute("INSERT INTO memory (id, content, source, created_at) VALUES (?,?,?,?)",
            (mid, enc("memory", "content", mid, content.strip()), source, now))
    return {"id": mid, "content": content.strip(), "source": source, "created_at": now}


def delete_memory(mid: str) -> bool:
    existed = bool(rows("SELECT 1 FROM memory WHERE id = ?", (mid,)))
    execute("DELETE FROM memory WHERE id = ?", (mid,))
    return existed


# ---- preferences (encrypted JSON values) ---------------------------------

def get_pref(key: str, default: Any = None) -> Any:
    found = rows("SELECT value_json FROM prefs WHERE key = ?", (key,))
    if not found:
        return default
    return json.loads(dec("prefs", "value", key, found[0]["value_json"]))


def set_pref(key: str, value: Any) -> None:
    execute("INSERT OR REPLACE INTO prefs (key, value_json) VALUES (?, ?)",
            (key, enc("prefs", "value", key, json.dumps(value, ensure_ascii=False))))


def delete_pref(key: str) -> None:
    execute("DELETE FROM prefs WHERE key = ?", (key,))


PERSONAL_PREF_KEYS = {"personalization"}


def get_prefs() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for r in rows("SELECT key, value_json FROM prefs"):
        if r["key"] in PERSONAL_PREF_KEYS:
            continue
        out[r["key"]] = json.loads(dec("prefs", "value", r["key"], r["value_json"]))
    return out


def set_prefs(values: dict[str, Any]) -> dict[str, Any]:
    for k, v in values.items():
        if k in PERSONAL_PREF_KEYS or not isinstance(k, str) or len(k) > 64:
            continue
        set_pref(k, v)
    return get_prefs()


# ---- media ---------------------------------------------------------------

def _resolve_disk_media_path(file_name: str) -> Any:
    if file_name.startswith("files/"):
        return paths.MEDIA_DIR / "files" / file_name[6:]
    return paths.MEDIA_DIR / file_name


def add_media(kind: str, file_name: str, prompt: str, meta: dict[str, Any], conversation_id: str | None = None) -> dict[str, Any]:
    mid = new_id("med")
    disk_path = _resolve_disk_media_path(file_name)
    sha12 = str(meta.get("content_sha256") or "") or library.compute_content_sha256(disk_path)
    if not sha12:
        sha12 = hashlib.sha256(f"{mid}:{file_name}".encode("utf-8")).hexdigest()[:12]
    enriched_meta = {**meta, "content_sha256": sha12}
    execute(
        "INSERT INTO media (id, kind, file_name, prompt, meta_json, conversation_id, content_sha256, created_at) VALUES (?,?,?,?,?,?,?,?)",
        (mid, kind, file_name, enc("media", "prompt", mid, prompt), enc("media", "meta_json", mid, json.dumps(enriched_meta)),
         conversation_id, sha12, time.time()),
    )
    return media_item(mid)  # type: ignore[return-value]


def media_item(mid: str) -> dict[str, Any] | None:
    found = rows("SELECT * FROM media WHERE id = ?", (mid,))
    return _media_public(found[0]) if found else None


def list_media(kind: str | None = None) -> list[dict[str, Any]]:
    if kind:
        items = rows("SELECT * FROM media WHERE kind = ? ORDER BY created_at DESC", (kind,))
    else:
        items = rows("SELECT * FROM media ORDER BY created_at DESC")
    return [_media_public(r) for r in items]


def set_media_favorite(mid: str, favorite: bool) -> bool:
    if not rows("SELECT 1 FROM media WHERE id = ?", (mid,)):
        return False
    execute("UPDATE media SET favorite = ? WHERE id = ?", (int(favorite), mid))
    return True


def update_media_meta(mid: str, meta_patch: dict[str, Any], prompt: str | None = None) -> dict[str, Any] | None:
    found = rows("SELECT * FROM media WHERE id = ?", (mid,))
    if not found:
        return None
    row = found[0]
    existing_meta = json.loads(dec("media", "meta_json", mid, row["meta_json"]) or "{}")
    merged_meta = {**existing_meta, **meta_patch}
    new_prompt = prompt if prompt is not None else dec("media", "prompt", mid, row["prompt"])
    execute(
        "UPDATE media SET prompt = ?, meta_json = ? WHERE id = ?",
        (enc("media", "prompt", mid, new_prompt), enc("media", "meta_json", mid, json.dumps(merged_meta, ensure_ascii=False)), mid),
    )
    return media_item(mid)


def delete_media(mid: str) -> None:
    execute("DELETE FROM media WHERE id = ?", (mid,))


_FILE_EXTS = {".html", ".htm", ".svg", ".txt", ".md", ".json", ".py", ".ts", ".tsx", ".js", ".css", ".csv"}


def classify_media_domain(kind: str, file_name: str, meta: dict[str, Any]) -> str:
    """Strictly classifies every library item into one of 4 isolated domains."""
    explicit = str(meta.get("media_domain") or "")
    if explicit in {"downloads", "generated_video", "generated_image", "files"}:
        return explicit
    source = str(meta.get("source") or "")
    mtype = str(meta.get("media_type") or "")
    lower_name = str(file_name or "").lower()
    if kind == "file" or lower_name.startswith("files/") or any(lower_name.endswith(ext) for ext in _FILE_EXTS):
        return "files"
    if source in {"downloaded", "vocal_isolated"} or mtype in {"download", "no_music"} or "_no_music" in lower_name:
        return "downloads"
    if kind == "image":
        return "generated_image"
    return "generated_video"


def migrate_media_domains() -> int:
    """Tags existing library items with explicit media_domain so downloads never leak into Studio."""
    migrated = 0
    for r in rows("SELECT id, kind, file_name, meta_json FROM media"):
        meta = json.loads(dec("media", "meta_json", r["id"], r["meta_json"]) or "{}")
        dom = classify_media_domain(r["kind"], r["file_name"], meta)
        if meta.get("media_domain") != dom:
            meta["media_domain"] = dom
            execute(
                "UPDATE media SET meta_json = ? WHERE id = ?",
                (enc("media", "meta_json", r["id"], json.dumps(meta, ensure_ascii=False)), r["id"]),
            )
            migrated += 1
    return migrated


def backfill_media_content_hashes() -> int:
    """Computes `content_sha256` for any existing media rows missing an immutable content hash."""
    updated = 0
    for r in rows("SELECT id, file_name, content_sha256 FROM media"):
        if r.get("content_sha256"):
            continue
        p = _resolve_disk_media_path(str(r["file_name"]))
        sha12 = library.compute_content_sha256(p) or hashlib.sha256(str(r["file_name"]).encode("utf-8")).hexdigest()[:12]
        execute("UPDATE media SET content_sha256 = ? WHERE id = ?", (sha12, r["id"]))
        updated += 1
    return updated


def _media_public(r: dict[str, Any]) -> dict[str, Any]:
    meta = json.loads(dec("media", "meta_json", r["id"], r["meta_json"]) or "{}")
    source = str(meta.get("source") or "")
    media_domain = classify_media_domain(r["kind"], r["file_name"], meta)
    sha12 = str(r.get("content_sha256") or meta.get("content_sha256") or "")
    if meta.get("media_type") in {"download", "video", "image", "no_music", "file"}:
        media_type = str(meta["media_type"])
    elif source == "vocal_isolated" or "_no_music" in str(r["file_name"]):
        media_type = "no_music"
    elif source == "downloaded":
        media_type = "download"
    elif media_domain == "files":
        media_type = "file"
    elif r["kind"] == "image":
        media_type = "image"
    else:
        media_type = "video"
    managed_rel_path = f"media_library/files/{r['file_name'][6:]}" if str(r["file_name"]).startswith("files/") else f"media_library/{r['file_name']}"
    clean_prompt = dec("media", "prompt", r["id"], r["prompt"])
    user_prompt = str(meta.get("user_prompt") or clean_prompt)
    return {
        "id": r["id"], "kind": r["kind"], "media_type": media_type, "media_domain": media_domain,
        "file_name": r["file_name"],
        "managed_rel_path": managed_rel_path,
        "content_sha256": sha12,
        "url": library.build_library_file_url(r["id"], sha12),
        "legacy_url": f"/api/media/file/{urllib.parse.quote(r['file_name'], safe='._-')}",
        "prompt": clean_prompt,
        "title": str(meta.get("title") or clean_prompt),
        "user_prompt": user_prompt,
        "meta": meta,
        "favorite": bool(r.get("favorite", 0)), "conversation_id": r.get("conversation_id"),
        "created_at": r["created_at"],
    }


def purge_procedural_media() -> int:
    """Delete every legacy procedural/noise clip (DB rows AND files). Neural/imported/artifact media is kept."""
    removed = 0
    for item in list_media():
        if item.get("kind") == "file":
            continue
        meta = item["meta"]
        legacy = meta.get("is_neural") is False or "PROCEDURAL" in str(meta.get("render_mode", "")).upper()
        if legacy:
            (paths.MEDIA_DIR / item["file_name"]).unlink(missing_ok=True)
            delete_media(item["id"])
            removed += 1
    if paths.MEDIA_DIR.is_dir():
        known = {i["file_name"] for i in list_media()}
        for f in paths.MEDIA_DIR.iterdir():
            if f.is_file() and f.name not in known and f.name.startswith(("vidjob_", "vidext_", "img_")):
                f.unlink(missing_ok=True)
                removed += 1
    if removed:
        vacuum()
    return removed


# ---- erasure receipts ----------------------------------------------------

def _id_hash(kind: str, item_id: str) -> str:
    return hashlib.sha256(f"{kind}:{item_id}".encode()).hexdigest()


def record_erasure(kind: str, item_id: str) -> None:
    execute("INSERT OR REPLACE INTO erasures (kind, id_hash, erased_at) VALUES (?,?,?)", (kind, _id_hash(kind, item_id), time.time()))


def has_erasure(kind: str, item_id: str) -> bool:
    return bool(rows("SELECT 1 FROM erasures WHERE kind = ? AND id_hash = ?", (kind, _id_hash(kind, item_id))))
