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
    override = os.environ.get("RHENIUM_VAULT_DIR")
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

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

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
                """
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
