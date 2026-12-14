"""Persistent Sovereign Account, Foundation Memory & 5M-Token Sharded Vault."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import sys
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def default_vault_dir() -> Path:
    """Returns sovereign local storage dir outside Git (~/.local/share/rhenium or ~/Library/Application Support/Rhenium)."""
    override = os.environ.get("RHENIUM_VAULT_DIR") or os.environ.get("RHENIUM_DATA_DIR")
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Rhenium"
    return Path.home() / ".local" / "share" / "rhenium"


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


def _scrypt_hash(passcode: str, salt: bytes) -> str:
    derived = hashlib.scrypt(passcode.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return derived.hex()


class MemoryVault:
    """SQLite WAL + FTS5 + zlib-compressed sharded conversation & foundation memory."""

    def __init__(self, vault_dir: Path | None = None, shard_mount: Path | None = None) -> None:
        self.vault_dir = (vault_dir or default_vault_dir()).resolve()
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        env_mount = os.environ.get("RHENIUM_SHARD_MOUNT")
        self.shard_dir = (shard_mount or (Path(env_mount).expanduser() if env_mount else self.vault_dir / "shards")).resolve()
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.vault_dir / "vault.db"
        self._init_schema()
        self._seed_foundation_defaults()
        self._seed_owner_profile()
        self.sanitize_cjk_titles()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        return conn

    def checkpoint_and_close(self) -> None:
        """Flushes WAL cleanly to disk before macOS Cmd+Q exit."""
        if not self.db_path.is_file():
            return
        with self._connect() as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS vault_meta (
                    k TEXT PRIMARY KEY,
                    v TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS accounts (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    display_name TEXT NOT NULL,
                    salt_hex TEXT NOT NULL,
                    pin_digest TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS foundation_rules (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'directive',
                    pinned INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    account_id TEXT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    recalled_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    content, conversation_id UNINDEXED, role UNINDEXED, tokenize='unicode61'
                );
                CREATE TABLE IF NOT EXISTS cold_shards (
                    shard_id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    raw_bytes INTEGER NOT NULL,
                    compressed_bytes INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS cold_shards_fts USING fts5(
                    summary, shard_id UNINDEXED, tokenize='unicode61'
                );
                CREATE TABLE IF NOT EXISTS learned_memories (
                    id TEXT PRIMARY KEY,
                    mem_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'preference',
                    superseded_by TEXT,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pending_downloads (
                    conversation_id TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    title TEXT NOT NULL,
                    qualities_json TEXT NOT NULL,
                    arabic INTEGER NOT NULL DEFAULT 0,
                    use_safari_cookies INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS generation_recipes (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'video',
                    prompt_template TEXT NOT NULL,
                    params_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS media_learning (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    style TEXT NOT NULL DEFAULT '',
                    aspect TEXT NOT NULL DEFAULT '',
                    motion TEXT NOT NULL DEFAULT '',
                    prompt_sample TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS media_thread_state (
                    conversation_id TEXT PRIMARY KEY,
                    media_kind TEXT NOT NULL DEFAULT 'image',
                    world_bible_id TEXT NOT NULL DEFAULT '',
                    scene_ir_json TEXT NOT NULL DEFAULT '{}',
                    revision INTEGER NOT NULL DEFAULT 1,
                    latest_media_id TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                """
            )
            rcnt = conn.execute("SELECT COUNT(*) FROM generation_recipes").fetchone()[0]
            if rcnt == 0:
                now = datetime.now(UTC).isoformat()
                conn.execute(
                    "INSERT INTO generation_recipes(id, name, kind, prompt_template, params_json, updated_at) VALUES (?,?,?,?,?,?)",
                    (
                        "rec-cinema-director",
                        "Cinema Stack Director",
                        "video",
                        "Cinematic golden-hour documentary photography, 35mm anamorphic lens, natural motion, zero text",
                        json.dumps({"aspect": "16:9", "fps": 24, "duration_sec": 15}),
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO generation_recipes(id, name, kind, prompt_template, params_json, updated_at) VALUES (?,?,?,?,?,?)",
                    (
                        "rec-studio-photo",
                        "Photorealistic Studio",
                        "image",
                        "Ultra-detailed 8k DSLR studio portrait, soft key lighting, crisp texture, clean background",
                        json.dumps({"aspect": "1:1", "steps": 4}),
                        now,
                    ),
                )

    def _seed_foundation_defaults(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM foundation_rules").fetchone()[0]
            if count == 0:
                now = datetime.now(UTC).isoformat()
                defaults = [
                    ("core-hw", "M3 Pro Sovereign Envelope", "MacBook Pro 14 M3 Pro (18GB Unified RAM, 1TB NVMe) | Peak RAM <500MB | Thermal nominal.", "hardware"),
                    ("core-sec", "Air-Gapped Zero-Trust Law", "Zero paid external APIs, zero shell=True, FIPS 204 ML-DSA-65 signed receipts & CWE-22 safe snapshots.", "security"),
                    ("core-ar", "ذاكرة الأسس — الهوية السيادية", "التنفيذ المحلي الكامل على معمارية رينيوم 3D المتراصة مع الحفاظ الصارم على الخصوصية والصدق العلمي.", "identity"),
                ]
                for rid, title, content, cat in defaults:
                    conn.execute(
                        "INSERT INTO foundation_rules(id,title,content,category,pinned,updated_at) VALUES (?,?,?,?,1,?)",
                        (rid, title, content, cat, now),
                    )

    def _seed_owner_profile(self) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT v FROM vault_meta WHERE k = 'owner_profile'").fetchone()
            if not row:
                profile = {
                    "name": "Zaid Al-Hashimi / زيد الهاشمي",
                    "role": "Architect & Owner of RHENIUM v1.0",
                    "hardware": "MacBook Pro 14\" M3 Pro (18GB Unified RAM, 1TB NVMe)",
                    "languages": ["ar", "en"],
                    "preferences": "Direct, high-precision bilingual AR/EN execution; zero paid external APIs.",
                    "updated_at": datetime.now(UTC).isoformat(),
                }
                conn.execute("INSERT INTO vault_meta(k,v) VALUES ('owner_profile', ?)", (json.dumps(profile, ensure_ascii=False),))

    # --- Layer 1: Owner Identity Profile ---
    def get_owner_profile(self) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT v FROM vault_meta WHERE k = 'owner_profile'").fetchone()
            if row:
                return json.loads(row["v"])
        self._seed_owner_profile()
        return self.get_owner_profile()

    def update_owner_profile(self, patch: dict[str, Any]) -> dict[str, Any]:
        profile = self.get_owner_profile()
        for k, v in patch.items():
            if k in {"name", "role", "hardware", "languages", "preferences"} and v is not None:
                profile[k] = v
        profile["updated_at"] = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute("INSERT OR REPLACE INTO vault_meta(k,v) VALUES ('owner_profile', ?)", (json.dumps(profile, ensure_ascii=False),))
        return profile

    # --- Local Accounts ---
    def create_account(self, username: str, display_name: str, passcode: str) -> dict[str, Any]:
        uname = username.strip().lower()
        if not uname or len(passcode) < 4:
            raise ValueError("Username required and passcode must be >=4 characters")
        salt = secrets.token_bytes(16)
        digest = _scrypt_hash(passcode, salt)
        aid = f"acct_{secrets.token_hex(8)}"
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO accounts(id,username,display_name,salt_hex,pin_digest,created_at) VALUES (?,?,?,?,?,?)",
                (aid, uname, display_name.strip() or uname, salt.hex(), digest, now),
            )
            conn.execute("INSERT OR REPLACE INTO vault_meta(k,v) VALUES ('active_account_id', ?)", (aid,))
        return {"id": aid, "username": uname, "display_name": display_name.strip() or uname, "created_at": now}

    def login_account(self, username: str, passcode: str) -> dict[str, Any] | None:
        uname = username.strip().lower()
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM accounts WHERE username = ?", (uname,)).fetchone()
            if not row:
                return None
            cand = _scrypt_hash(passcode, bytes.fromhex(row["salt_hex"]))
            if not hmac.compare_digest(cand, row["pin_digest"]):
                return None
            conn.execute("INSERT OR REPLACE INTO vault_meta(k,v) VALUES ('active_account_id', ?)", (row["id"],))
            return {"id": row["id"], "username": row["username"], "display_name": row["display_name"]}

    def get_active_account(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            meta = conn.execute("SELECT v FROM vault_meta WHERE k = 'active_account_id'").fetchone()
            if not meta:
                return None
            row = conn.execute("SELECT id,username,display_name,created_at FROM accounts WHERE id = ?", (meta["v"],)).fetchone()
            return dict(row) if row else None

    def logout_account(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM vault_meta WHERE k = 'active_account_id'")

    # --- Foundation Memory ("ذاكرة الأسس") ---
    def list_foundation(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM foundation_rules ORDER BY pinned DESC, updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def upsert_foundation(self, title: str, content: str, category: str = "directive", rule_id: str | None = None) -> dict[str, Any]:
        rid = rule_id or f"rule_{secrets.token_hex(6)}"
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO foundation_rules(id,title,content,category,pinned,updated_at) VALUES (?,?,?,?,1,?)",
                (rid, title.strip(), content.strip(), category.strip() or "directive", now),
            )
        return {"id": rid, "title": title.strip(), "content": content.strip(), "category": category, "updated_at": now}

    def delete_foundation(self, rule_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM foundation_rules WHERE id = ?", (rule_id,))
            return cur.rowcount > 0

    def toggle_foundation(self, rule_id: str, pinned: bool) -> bool:
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cur = conn.execute("UPDATE foundation_rules SET pinned = ?, updated_at = ? WHERE id = ?", (int(pinned), now, rule_id))
            return cur.rowcount > 0

    # --- Layer 3: Auto-Learning & Correction Ledger ---
    def list_learned_memories(self, include_superseded: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
            sql = "SELECT * FROM learned_memories " + ("" if include_superseded else "WHERE active = 1 ") + "ORDER BY updated_at DESC"
            return [dict(r) for r in conn.execute(sql).fetchall()]

    def add_learned_memory(self, content: str, category: str = "preference", mem_key: str | None = None) -> dict[str, Any]:
        mid = f"lmem_{secrets.token_hex(6)}"
        now = datetime.now(UTC).isoformat()
        clean = content.strip()
        key = (mem_key or "_".join(re.findall(r"[\w\u0600-\u06FF]+", clean.lower())[:4]) or mid)[:64]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO learned_memories(id,mem_key,content,category,superseded_by,active,created_at,updated_at) VALUES (?,?,?,?,NULL,1,?,?)",
                (mid, key, clean, category, now, now),
            )
        return {"id": mid, "mem_key": key, "content": clean, "category": category, "active": 1, "created_at": now, "updated_at": now}

    def delete_learned_memory(self, mem_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM learned_memories WHERE id = ?", (mem_id,))
            return cur.rowcount > 0

    def learn_from_turn(self, user_text: str, *, private: bool = False) -> list[dict[str, Any]]:
        """Deterministic bilingual (AR/EN) turn extractor with Correction Ledger superseding."""
        if private:
            return []
        text = (user_text or "").strip()
        if not text:
            return []
        events: list[dict[str, Any]] = []
        f_match = re.match(r"^(?:/foundation\s+|احفظ\s+كأساس\s*[:：]?\s*)(.+)$", text, re.IGNORECASE | re.DOTALL)
        if f_match:
            rule_text = f_match.group(1).strip()
            rule = self.upsert_foundation(rule_text[:48], rule_text, category="directive")
            events.append({"kind": "foundation", "item": rule})
            return events

        corr_re = re.compile(r"^(?:صحح|عدّل|عدل|تعديل|correct\s*:|correction\s*:|actually,|instead\s+of)\s*(.+)$", re.IGNORECASE | re.DOTALL)
        pref_re = re.compile(r"(?:تذكر\s+(?:أن|ان)?|احفظ\s+(?:أن|ان)?|شروطي|أفضل\s+|افضل\s+|remember\s+(?:that\s+)?|my\s+rule\s*[:：]?|always\s+use|i\s+prefer\s+)(.+)", re.IGNORECASE)

        if corr_m := corr_re.match(text):
            body = corr_m.group(1).strip()
            new_mem = self.add_learned_memory(body, category="correction")
            tokens = set(re.findall(r"[\w\u0600-\u06FF]{3,}", body.lower()))
            with self._connect() as conn:
                for row in conn.execute("SELECT id, content FROM learned_memories WHERE active = 1 AND id != ?", (new_mem["id"],)).fetchall():
                    old_toks = set(re.findall(r"[\w\u0600-\u06FF]{3,}", row["content"].lower()))
                    if tokens & old_toks:
                        conn.execute("UPDATE learned_memories SET active = 0, superseded_by = ?, updated_at = ? WHERE id = ?",
                                     (new_mem["id"], new_mem["updated_at"], row["id"]))
            events.append({"kind": "correction", "item": new_mem})
        elif pref_m := pref_re.search(text):
            body = pref_m.group(1).strip()[:320]
            mem = self.add_learned_memory(body, category="preference")
            events.append({"kind": "learned", "item": mem})
        return events

    def sanitize_cjk_titles(self) -> int:
        from rhenium_stack.precision_gate import has_cjk, sanitize_title

        fixed = 0
        with self._connect() as conn:
            for r in conn.execute("SELECT id, title FROM conversations").fetchall():
                if has_cjk(r["title"]):
                    msg = conn.execute("SELECT content FROM messages WHERE conversation_id = ? AND role = 'user' ORDER BY id ASC LIMIT 1", (r["id"],)).fetchone()
                    cleaned = sanitize_title(r["title"], msg["content"] if msg else "")
                    conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (cleaned, r["id"]))
                    fixed += 1
        return fixed

    def build_memory_context_block(self, query: str, max_tokens: int = 1024) -> tuple[str, dict[str, Any]]:
        """Assembles 4-layer living memory prompt block (Owner + Foundation + Learned + Cross-Session Recall)."""
        owner = self.get_owner_profile()
        recalled = self.recall(query, limit=4, max_tokens=max_tokens)
        learned = self.list_learned_memories()[:8]
        pinned = [f for f in recalled["foundation"] if f.get("pinned", 1)]
        lines = [
            f"Owner Identity: {owner['name']} — {owner['role']} ({owner['hardware']}). Preferences: {owner['preferences']}",
        ]
        if pinned:
            lines.append("Foundation Memory (ذاكرة الأسس — Highest Priority):\n" + "\n".join(f"- [{f['category']}] {f['title']}: {f['content']}" for f in pinned))
        if learned:
            lines.append("Auto-Learned User Directives & Corrections:\n" + "\n".join(f"- [{m['category']}] {m['content']}" for m in learned))
        if recalled["past_messages"]:
            lines.append("Cross-Session Recall:\n" + "\n".join(f"- ({m['role']}) {m['snippet']}" for m in recalled["past_messages"]))
        return "\n\n".join(lines), recalled

    # --- Conversations & 5M-Token Sharded Indexing ---
    def create_conversation(self, title: str = "New Sovereign Session") -> dict[str, Any]:
        cid = f"chat_{secrets.token_hex(8)}"
        now = datetime.now(UTC).isoformat()
        acct = self.get_active_account()
        aid = acct["id"] if acct else None
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO conversations(id,account_id,title,created_at,updated_at) VALUES (?,?,?,?,?)",
                (cid, aid, title.strip() or "New Sovereign Session", now, now),
            )
        return {"id": cid, "title": title.strip() or "New Sovereign Session", "created_at": now}

    def list_conversations(self, query: str = "") -> list[dict[str, Any]]:
        with self._connect() as conn:
            if query.strip():
                like = f"%{query.strip()}%"
                rows = conn.execute("SELECT * FROM conversations WHERE title LIKE ? ORDER BY updated_at DESC", (like,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC", (conversation_id,)).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["recalled"] = json.loads(d.pop("recalled_json", "[]"))
                out.append(d)
            return out

    def add_message(self, conversation_id: str, role: str, content: str, recalled: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        tokens = _estimate_tokens(content)
        rec_json = json.dumps(recalled or [], ensure_ascii=False)
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO messages(conversation_id,role,content,token_count,recalled_json,created_at) VALUES (?,?,?,?,?,?)",
                (conversation_id, role, content, tokens, rec_json, now),
            )
            conn.execute("INSERT INTO messages_fts(content,conversation_id,role) VALUES (?,?,?)", (content, conversation_id, role))
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            if role == "user":
                msg_cnt = conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (conversation_id,)).fetchone()[0]
                if msg_cnt <= 1:
                    conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (content.strip()[:48] or "Session", conversation_id))
        return {"id": cur.lastrowid, "role": role, "content": content, "token_count": tokens, "recalled": recalled or [], "created_at": now}

    def write_cold_shard(self, shard_id: str, records: list[dict[str, Any]], token_count: int | None = None) -> dict[str, Any]:
        """Compresses a cold conversation shard via zlib (level 6) and indexes its summary in FTS5."""
        raw_bytes = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        compressed = zlib.compress(raw_bytes, level=6)
        shard_path = self.shard_dir / f"{shard_id}.rhen-shard.zlib"
        shard_path.write_bytes(compressed)
        toks = token_count if token_count is not None else sum(_estimate_tokens(str(r.get("text", ""))) for r in records)
        summary = " ".join(str(r.get("text", ""))[:180] for r in records[:8])
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cold_shards(shard_id,path,token_count,raw_bytes,compressed_bytes,summary,created_at) VALUES (?,?,?,?,?,?,?)",
                (shard_id, str(shard_path), toks, len(raw_bytes), len(compressed), summary, now),
            )
            conn.execute("DELETE FROM cold_shards_fts WHERE shard_id = ?", (shard_id,))
            conn.execute("INSERT INTO cold_shards_fts(summary,shard_id) VALUES (?,?)", (summary, shard_id))
        return {"shard_id": shard_id, "token_count": toks, "raw_bytes": len(raw_bytes), "compressed_bytes": len(compressed)}

    def read_cold_shard(self, shard_id: str) -> list[dict[str, Any]]:
        shard_path = self.shard_dir / f"{shard_id}.rhen-shard.zlib"
        return json.loads(zlib.decompress(shard_path.read_bytes()).decode("utf-8"))

    def recall(self, query: str, limit: int = 5, max_tokens: int = 2048) -> dict[str, Any]:
        """BM25 + recency-decay FTS5 recall with Foundation Memory pinning & token-budget packing."""
        t0 = time.perf_counter()
        tokens = [t for t in re.findall(r"[\w\u0600-\u06FF]+", query) if len(t) >= 2]
        fts_expr = " OR ".join(f'"{t}"' for t in tokens[:8])
        foundation = self.list_foundation()
        past_hits: list[dict[str, Any]] = []
        shard_hits: list[dict[str, Any]] = []

        now_ts = datetime.now(UTC).timestamp()
        used_tokens = sum(_estimate_tokens(f"{f['title']} {f['content']}") for f in foundation)

        if fts_expr:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT m.conversation_id, m.role, substr(m.content, 1, 180) AS snippet,
                           m.created_at, m.token_count, bm25(messages_fts) AS bm25_raw
                    FROM messages_fts
                    JOIN messages m ON m.rowid = messages_fts.rowid
                    WHERE messages_fts MATCH ?
                    ORDER BY bm25(messages_fts) ASC
                    LIMIT ?
                    """,
                    (fts_expr, limit * 3),
                ).fetchall()
                scored_rows: list[tuple[float, dict[str, Any]]] = []
                for r in rows:
                    d = dict(r)
                    try:
                        age_days = max(0.0, (now_ts - datetime.fromisoformat(d["created_at"]).timestamp()) / 86400.0)
                    except ValueError:
                        age_days = 0.0
                    bm25_pos = max(0.01, -float(d.pop("bm25_raw", -1.0)))
                    score = bm25_pos * math.exp(-age_days / 30.0)
                    d["score"] = round(score, 4)
                    scored_rows.append((score, d))
                scored_rows.sort(key=lambda item: item[0], reverse=True)
                for _, item in scored_rows:
                    tok = min(int(item.get("token_count", 32)), 180)
                    if len(past_hits) < limit and (used_tokens + tok <= max_tokens or not past_hits):
                        used_tokens += tok
                        past_hits.append(item)

                srows = conn.execute(
                    "SELECT shard_id, substr(summary, 1, 180) AS snippet, bm25(cold_shards_fts) AS bm25_raw "
                    "FROM cold_shards_fts WHERE cold_shards_fts MATCH ? ORDER BY bm25(cold_shards_fts) ASC LIMIT ?",
                    (fts_expr, limit),
                ).fetchall()
                shard_hits = [dict(r) for r in srows]

        return {
            "foundation": foundation,
            "past_messages": past_hits,
            "cold_shards": shard_hits,
            "packed_tokens": min(used_tokens, max_tokens),
            "max_tokens": max_tokens,
            "recall_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def reply_with_memory(self, conversation_id: str, user_prompt: str) -> dict[str, Any]:
        """Stores user message, recalls Foundation Rules + FTS5 history, and writes grounded local reply."""
        self.add_message(conversation_id, "user", user_prompt)
        recalled = self.recall(user_prompt, limit=4)
        badges: list[dict[str, str]] = [
            {"kind": "foundation", "label": f["title"]} for f in recalled["foundation"][:4]
        ] + [
            {"kind": "history", "label": f"{m['conversation_id']}: {m['snippet'][:48]}..."} for m in recalled["past_messages"][:3]
        ] + [
            {"kind": "shard", "label": f"Shard {s['shard_id']}"} for s in recalled["cold_shards"][:2]
        ]

        telem = self.get_memory_telemetry()
        is_ar = bool(re.search(r"[\u0600-\u06FF]", user_prompt))
        rule_titles = " · ".join(f["title"] for f in recalled["foundation"][:3])
        if is_ar:
            reply_text = (
                f"تم الاسترجاع المحلي خلال {recalled['recall_ms']} ms عبر ذاكرة الأسس ({rule_titles}) "
                f"والفهرس الهرمي ({telem['total_indexed_tokens']:,} توكن مفهرس، ضغط {telem['compression_ratio']}x).\n"
                f"المعالجة السيادية لطلبك: «{user_prompt.strip()}» مكتملة محلياً دون أي اتصال سحابي."
            )
        else:
            reply_text = (
                f"Local FTS5 + Foundation recall completed in {recalled['recall_ms']} ms "
                f"({len(recalled['foundation'])} foundation rules, {len(recalled['past_messages'])} past hits, "
                f"{telem['total_indexed_tokens']:,} indexed tokens at {telem['compression_ratio']}x compression).\n"
                f"Active directives: {rule_titles}. Processed locally for: \"{user_prompt.strip()}\"."
            )
        assistant_msg = self.add_message(conversation_id, "assistant", reply_text, recalled=badges)
        return {"message": assistant_msg, "recalled": recalled, "telemetry": self.get_memory_telemetry()}

    def get_memory_telemetry(self) -> dict[str, Any]:
        with self._connect() as conn:
            hot_tokens = conn.execute("SELECT COALESCE(SUM(token_count), 0) FROM messages").fetchone()[0]
            cold_row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(token_count),0), COALESCE(SUM(raw_bytes),0), COALESCE(SUM(compressed_bytes),0) FROM cold_shards"
            ).fetchone()
            f_cnt = conn.execute("SELECT COUNT(*) FROM foundation_rules").fetchone()[0]
            c_cnt = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]

        shard_cnt, cold_tokens, raw_b, comp_b = int(cold_row[0]), int(cold_row[1]), int(cold_row[2]), int(cold_row[3])
        db_bytes = self.db_path.stat().st_size if self.db_path.is_file() else 0
        total_raw = raw_b + db_bytes
        total_comp = comp_b + db_bytes
        ratio = round((raw_b / comp_b), 2) if comp_b > 0 else 1.0
        disk_mb = round((db_bytes + comp_b) / (1024 * 1024), 3)
        return {
            "active_context_tokens": min(int(hot_tokens), 8192),
            "hot_message_tokens": int(hot_tokens),
            "cold_shard_tokens": cold_tokens,
            "total_indexed_tokens": int(hot_tokens) + cold_tokens,
            "compression_ratio": ratio,
            "raw_shard_mb": round(total_raw / (1024 * 1024), 3),
            "disk_usage_mb": disk_mb,
            "compressed_disk_mb": round(total_comp / (1024 * 1024), 3),
            "shard_count": shard_cnt,
            "shard_mount_path": str(self.shard_dir),
            "foundation_rule_count": int(f_cnt),
            "conversation_count": int(c_cnt),
        }

    # ---- Persistent Media Pending Downloads & Generation Recipes -----------

    def set_pending_download(
        self,
        conversation_id: str,
        url: str,
        title: str,
        qualities: list[dict[str, Any]],
        *,
        arabic: bool = False,
        use_safari_cookies: bool = False,
    ) -> None:
        cid = (conversation_id or "__default__").strip() or "__default__"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO pending_downloads
                    (conversation_id, url, title, qualities_json, arabic, use_safari_cookies, updated_at)
                VALUES (?,?,?,?,?,?,?)
                """,
                (cid, url, title, json.dumps(qualities, ensure_ascii=False), int(arabic), int(use_safari_cookies), time.time()),
            )

    def get_pending_download(self, conversation_id: str) -> dict[str, Any] | None:
        cid = (conversation_id or "__default__").strip() or "__default__"
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM pending_downloads WHERE conversation_id = ?", (cid,)).fetchone()
        if not row:
            return None
        return {
            "conversation_id": row["conversation_id"],
            "url": row["url"],
            "title": row["title"],
            "qualities": json.loads(row["qualities_json"] or "[]"),
            "arabic": bool(row["arabic"]),
            "use_safari_cookies": bool(row["use_safari_cookies"]),
            "updated_at": float(row["updated_at"]),
        }

    def clear_pending_download(self, conversation_id: str) -> None:
        cid = (conversation_id or "__default__").strip() or "__default__"
        with self._connect() as conn:
            conn.execute("DELETE FROM pending_downloads WHERE conversation_id = ?", (cid,))

    def list_recipes(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM generation_recipes ORDER BY updated_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["params"] = json.loads(d.pop("params_json", "{}") or "{}")
            out.append(d)
        return out

    def upsert_recipe(
        self,
        recipe_id: str | None,
        name: str,
        kind: str,
        prompt_template: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        rid = (recipe_id or f"rec-{secrets.token_hex(4)}").strip()
        now = datetime.now(UTC).isoformat()
        clean_name = name.strip() or "Untitled Recipe"
        clean_kind = kind if kind in {"video", "image"} else "video"
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO generation_recipes(id, name, kind, prompt_template, params_json, updated_at) VALUES (?,?,?,?,?,?)",
                (rid, clean_name, clean_kind, prompt_template.strip(), json.dumps(params or {}, ensure_ascii=False), now),
            )
        return {"id": rid, "name": clean_name, "kind": clean_kind, "prompt_template": prompt_template.strip(), "params": params or {}, "updated_at": now}

    def delete_recipe(self, recipe_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM generation_recipes WHERE id = ?", (recipe_id,))
            return cur.rowcount > 0

    def record_media_learning(self, kind: str, style: str = "", aspect: str = "", motion: str = "", prompt_sample: str = "") -> dict[str, Any]:
        mid = f"ml_{secrets.token_hex(5)}"
        now = datetime.now(UTC).isoformat()
        clean_kind = kind if kind in {"video", "image"} else "image"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO media_learning(id, kind, style, aspect, motion, prompt_sample, updated_at) VALUES (?,?,?,?,?,?,?)",
                (mid, clean_kind, style.strip()[:80], aspect.strip()[:16], motion.strip()[:32], prompt_sample.strip()[:240], now),
            )
        return {"id": mid, "kind": clean_kind, "style": style, "aspect": aspect, "motion": motion, "updated_at": now}

    def get_media_learning_preferences(self, kind: str = "image", limit: int = 8) -> list[dict[str, Any]]:
        clean_kind = kind if kind in {"video", "image"} else "image"
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM media_learning WHERE kind = ? ORDER BY updated_at DESC LIMIT ?",
                (clean_kind, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def upsert_media_thread(
        self,
        conversation_id: str,
        *,
        title: str,
        media_kind: str,
        user_prompt: str,
        assistant_summary: str = "",
        world_bible_id: str = "",
        scene_ir: dict[str, Any] | None = None,
        media_id: str = "",
    ) -> dict[str, Any]:
        """Persists an Image/Video Studio thread into conversations, messages, FTS5, and SceneGraphIR state."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            exists = conn.execute("SELECT id FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
            if not exists:
                conn.execute(
                    "INSERT INTO conversations(id, account_id, title, created_at, updated_at) VALUES (?,NULL,?,?,?)",
                    (conversation_id, title[:120] or "Media Studio", now, now),
                )
            else:
                conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))

            prev = conn.execute("SELECT revision FROM media_thread_state WHERE conversation_id = ?", (conversation_id,)).fetchone()
            rev = (int(prev["revision"]) + 1) if prev else 1
            if scene_ir and isinstance(scene_ir.get("version"), int):
                rev = int(scene_ir["version"])
            sc_json = json.dumps(scene_ir or {}, ensure_ascii=False)
            conn.execute(
                "INSERT OR REPLACE INTO media_thread_state(conversation_id, media_kind, world_bible_id, scene_ir_json, revision, latest_media_id, updated_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (conversation_id, media_kind, world_bible_id, sc_json, rev, media_id, now),
            )
        if user_prompt.strip():
            self.add_message(conversation_id, "user", user_prompt.strip())
        if assistant_summary.strip():
            self.add_message(conversation_id, "assistant", assistant_summary.strip())
        return {
            "conversation_id": conversation_id,
            "media_kind": media_kind,
            "world_bible_id": world_bible_id,
            "revision": rev,
            "latest_media_id": media_id,
            "scene_ir": scene_ir or {},
        }

    def get_media_thread_state(self, conversation_id: str) -> dict[str, Any] | None:
        if not conversation_id:
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM media_thread_state WHERE conversation_id = ?", (conversation_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["scene_ir"] = json.loads(d.pop("scene_ir_json") or "{}")
        except ValueError:
            d["scene_ir"] = {}
        return d
