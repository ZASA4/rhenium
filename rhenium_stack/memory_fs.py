"""Die 3 — Versioned Memory Filesystem, Background Extractor & Past-Chats FTS5 Recall."""
from __future__ import annotations

import hashlib
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rhenium_stack.memory_vault import MemoryVault, default_vault_dir

_MAX_FILE_BYTES = 12 * 1024
_ALLOWED_DIRS = ("areas", "topics", "people")
_ALLOWED_ROOT_FILES = ("/profile.md", "/preferences.md")


class VersionConflictError(ValueError):
    """Raised when optimistic concurrency if_version does not match current file version."""


def _compute_version(ver_num: int, body: str) -> str:
    digest = hashlib.sha256(body.encode("utf-8")).hexdigest()[:8]
    return f"v{ver_num}:{digest}"


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    if raw.startswith("---\n"):
        end = raw.find("\n---\n", 4)
        if end != -1:
            hdr = raw[4:end]
            body = raw[end + 5:]
            meta: dict[str, Any] = {}
            for line in hdr.splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            return meta, body
    return {}, raw


def _render_frontmatter(meta: dict[str, Any], body: str) -> str:
    ver = int(meta.get("version", 1))
    updated = datetime.now(UTC).isoformat()
    aliases = str(meta.get("aliases") or "[]")
    clean_body = body.lstrip("\n")
    return f"---\nversion: {ver}\nupdated_at: {updated}\naliases: {aliases}\n---\n{clean_body}"


class MemoryFS:
    """Versioned Markdown Memory Filesystem synced with vault.db for Cmd+Q safety."""

    def __init__(self, data_dir: Path | None = None) -> None:
        self.data_dir = (data_dir or default_vault_dir()).resolve()
        self.root = (self.data_dir / "memory_fs").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in _ALLOWED_DIRS:
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self._seed_defaults()

    def _resolve_vpath(self, vpath: str) -> tuple[str, Path]:
        norm = "/" + (vpath or "").strip().lstrip("/")
        if "\x00" in norm or ".." in norm or "\\" in norm:
            raise ValueError(f"Invalid memory path: {vpath}")
        if not norm.endswith(".md"):
            raise ValueError("Memory FS files must end with .md")
        if norm not in _ALLOWED_ROOT_FILES:
            parts = [p for p in norm.split("/") if p]
            if len(parts) != 2 or parts[0] not in _ALLOWED_DIRS:
                raise ValueError(f"Path must be in /profile.md, /preferences.md, or /areas|topics|people/*.md: {norm}")
            slug = re.sub(r"[^a-z0-9._-]", "", parts[1].lower())
            if not slug or slug.startswith("."):
                raise ValueError(f"Invalid filename: {parts[1]}")
            norm = f"/{parts[0]}/{slug}"
        real_root = os.path.realpath(self.root)
        target_real = os.path.realpath(os.path.join(real_root, norm.lstrip("/")))
        if os.path.commonpath([real_root, target_real]) != real_root or target_real == real_root:
            raise ValueError("Path escapes memory_fs root")
        return norm, Path(target_real)

    def _seed_defaults(self) -> None:
        prof = self.root / "profile.md"
        if not prof.is_file():
            prof.write_text(_render_frontmatter({"version": 1, "aliases": "[Zaid, زيد]"}, "# Owner Profile\n- [stated] Owner: Zaid Al-Hashimi / زيد الهاشمي\n- [stated] Machine: MacBook Pro M3 Pro (18GB Unified RAM, APFS NVMe)\n- [stated] Policy: 100% local execution, $0 external paid APIs.\n"), encoding="utf-8")
        pref = self.root / "preferences.md"
        if not pref.is_file():
            pref.write_text(_render_frontmatter({"version": 1, "aliases": "[style, engineering]"}, "# Preferences\n- [stated] Bilingual Arabic/English precision; match user language strictly.\n- [stated] Clean modular code, zero stubs, evidence-only reports.\n"), encoding="utf-8")

    def _read_one(self, vpath: str) -> dict[str, Any] | None:
        norm, fp = self._resolve_vpath(vpath)
        if not fp.is_file():
            return None
        raw = fp.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)
        ver_num = int(meta.get("version", 1))
        return {"path": norm, "version": _compute_version(ver_num, body), "version_num": ver_num, "meta": meta, "content": raw, "body": body}

    def memory_read(self, paths: list[str]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for p in paths:
            try:
                rec = self._read_one(p)
                out[p] = rec if rec else {"path": p, "exists": False}
            except ValueError as exc:
                out[p] = {"path": p, "error": str(exc)}
        return out

    def memory_list(self, path_prefix: str = "/", include_preview: bool = False) -> list[dict[str, Any]]:
        prefix = "/" + (path_prefix or "/").strip().lstrip("/")
        items: list[dict[str, Any]] = []
        for fp in sorted(self.root.rglob("*.md")):
            vpath = "/" + fp.relative_to(self.root).as_posix()
            if prefix != "/" and not vpath.startswith(prefix):
                continue
            rec = self._read_one(vpath)
            if not rec:
                continue
            entry: dict[str, Any] = {"path": vpath, "version": rec["version"], "bytes": len(rec["content"].encode("utf-8"))}
            if include_preview:
                entry["preview"] = rec["body"].strip()[:180]
            items.append(entry)
        return items

    def memory_write(self, path: str, content: str, if_version: str | None = None) -> dict[str, Any]:
        norm, fp = self._resolve_vpath(path)
        cur = self._read_one(norm)
        if if_version is not None and (not cur or cur["version"] != if_version):
            raise VersionConflictError(f"Version conflict on {norm}: expected {if_version}, got {cur['version'] if cur else 'missing'}")
        next_ver = (cur["version_num"] + 1) if cur else 1
        meta, body = _parse_frontmatter(content)
        meta["version"] = next_ver
        rendered = _render_frontmatter(meta, body)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(rendered, encoding="utf-8")
        return {"ok": True, "path": norm, "version": _compute_version(next_ver, body), "bytes": len(rendered.encode("utf-8"))}

    def memory_str_replace(self, path: str, old_str: str, new_str: str, if_version: str | None = None) -> dict[str, Any]:
        norm, fp = self._resolve_vpath(path)
        cur = self._read_one(norm)
        if not cur:
            raise FileNotFoundError(f"Memory file not found: {norm}")
        if if_version is not None and cur["version"] != if_version:
            raise VersionConflictError(f"Version conflict on {norm}: expected {if_version}, got {cur['version']}")
        cnt = cur["body"].count(old_str)
        if cnt != 1:
            raise ValueError(f"old_str must match uniquely (found {cnt}) in {norm}")
        new_body = cur["body"].replace(old_str, new_str, 1)
        next_ver = cur["version_num"] + 1
        meta = dict(cur["meta"])
        meta["version"] = next_ver
        rendered = _render_frontmatter(meta, new_body)
        fp.write_text(rendered, encoding="utf-8")
        return {"ok": True, "path": norm, "version": _compute_version(next_ver, new_body)}

    def memory_append(self, path: str, content: str, if_version: str | None = None) -> dict[str, Any]:
        norm, fp = self._resolve_vpath(path)
        cur = self._read_one(norm)
        if if_version is not None and (not cur or cur["version"] != if_version):
            raise VersionConflictError(f"Version conflict on {norm}")
        lines = [ln.strip() for ln in (content or "").splitlines() if ln.strip()]
        tagged = "\n".join(ln if "[stated]" in ln else f"- [stated] {ln.lstrip('- ')}" for ln in lines)
        existing_body = cur["body"].rstrip() if cur else f"# {Path(norm).stem.replace('-', ' ').title()}"
        new_body = f"{existing_body}\n{tagged}\n"
        if len(new_body.encode("utf-8")) > _MAX_FILE_BYTES:
            kept = [ln for ln in new_body.splitlines() if ln.strip()][-40:]
            new_body = "\n".join(kept) + "\n"
        next_ver = (cur["version_num"] + 1) if cur else 1
        meta = dict(cur["meta"]) if cur else {}
        meta["version"] = next_ver
        rendered = _render_frontmatter(meta, new_body)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(rendered, encoding="utf-8")
        return {"ok": True, "path": norm, "version": _compute_version(next_ver, new_body)}

    def memory_delete(self, path: str, if_version: str | None = None) -> dict[str, Any]:
        norm, fp = self._resolve_vpath(path)
        if norm in _ALLOWED_ROOT_FILES:
            raise ValueError(f"Cannot delete core memory file {norm}")
        cur = self._read_one(norm)
        if not cur:
            return {"ok": False, "path": norm, "deleted": False}
        if if_version is not None and cur["version"] != if_version:
            raise VersionConflictError(f"Version conflict on {norm}")
        fp.unlink()
        return {"ok": True, "path": norm, "deleted": True}

    def build_invisible_memory_block(self, prompt: str, project_root: Path | None = None) -> str:
        low = (prompt or "").lower()
        chunks: list[str] = []
        for core in _ALLOWED_ROOT_FILES:
            rec = self._read_one(core)
            if rec:
                chunks.append(rec["body"].strip())
        for folder in ("areas", "topics"):
            for fp in sorted((self.root / folder).glob("*.md"))[:4]:
                rec = self._read_one(f"/{folder}/{fp.name}")
                if rec:
                    chunks.append(rec["body"].strip()[:500])
        for fp in sorted((self.root / "people").glob("*.md")):
            rec = self._read_one(f"/people/{fp.name}")
            if rec and (fp.stem.lower() in low or any(a.lower() in low for a in re.findall(r"[\w\u0600-\u06FF]{2,}", str(rec["meta"].get("aliases", ""))))):
                chunks.append(rec["body"].strip()[:500])
        if project_root and project_root.is_dir():
            for cand in (project_root / "RHENIUM.md", project_root / "memory" / "MEMORY.md"):
                if cand.is_file():
                    chunks.append(cand.read_text(encoding="utf-8")[:1200])
        return "<memory_context apply_invisibly=\"true\">\n" + "\n\n".join(chunks) + "\n</memory_context>"

    def extract_and_persist_background(self, user_text: str, assistant_text: str = "", *, private: bool = False) -> dict[str, Any] | None:
        if private or not (user_text or "").strip():
            return None
        txt = user_text.strip()
        is_proj = bool(re.search(r"(?:مشروعي|أعمل\s+على|project\s+|working\s+on|area:|repo\s+)", txt, re.IGNORECASE))
        is_fact = bool(re.search(r"(?:تذكر|احفظ|فضّل|افضل|أفضل|تغيير|صحح|remember|prefer|always\s+use|actually,|correction)", txt, re.IGNORECASE))
        if not (is_proj or is_fact):
            return None
        target = "/areas/active-projects.md" if is_proj else "/topics/user-facts.md"
        MemoryVault(vault_dir=self.data_dir).learn_from_turn(txt, private=False)
        clean_fact = re.sub(r"\s+", " ", txt)[:240]
        return self.memory_append(target, f"- [stated] {clean_fact}")

    def conversation_search(self, query: str, within_conversation_id: str | None = None, max_results: int = 5, page_token: int = 0) -> dict[str, Any]:
        vault = MemoryVault(vault_dir=self.data_dir)
        tokens = [t for t in re.findall(r"[\w\u0600-\u06FF]+", query or "") if len(t) >= 2]
        if not tokens:
            return {"hits": [], "next_page_token": None}
        fts_expr = " OR ".join(f'"{t}"' for t in tokens[:8])
        offset = max(0, int(page_token)) * max_results
        with vault._connect() as conn:
            sql = "SELECT m.conversation_id, c.title, m.role, m.content, m.created_at FROM messages_fts JOIN messages m ON m.rowid = messages_fts.rowid LEFT JOIN conversations c ON c.id = m.conversation_id WHERE messages_fts MATCH ? "
            params: list[Any] = [fts_expr]
            if within_conversation_id:
                sql += "AND m.conversation_id = ? "
                params.append(within_conversation_id)
            sql += "ORDER BY bm25(messages_fts) ASC LIMIT ? OFFSET ?"
            params.extend([max_results + 1, offset])
            rows = conn.execute(sql, tuple(params)).fetchall()
        has_more = len(rows) > max_results
        hits = [{"conversation_id": r["conversation_id"], "title": r["title"] or "", "speaker": "Human" if r["role"] == "user" else "Assistant", "snippet": str(r["content"])[:260], "created_at": r["created_at"]} for r in rows[:max_results]]
        return {"hits": hits, "next_page_token": (page_token + 1) if has_more else None}

    def recent_chats(self, n: int = 5, before: str | None = None, after: str | None = None) -> list[dict[str, Any]]:
        vault = MemoryVault(vault_dir=self.data_dir)
        sql = "SELECT id, title, created_at, updated_at FROM conversations WHERE 1=1 "
        params: list[Any] = []
        if before:
            sql += "AND updated_at < ? "
            params.append(before)
        if after:
            sql += "AND updated_at > ? "
            params.append(after)
        sql += "ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, min(n, 25)))
        with vault._connect() as conn:
            return [dict(r) for r in conn.execute(sql, tuple(params)).fetchall()]

    def read_conversation(self, conversation_id: str, page_token: int = 0, max_turns: int = 10) -> dict[str, Any]:
        vault = MemoryVault(vault_dir=self.data_dir)
        offset = max(0, int(page_token)) * max_turns
        with vault._connect() as conn:
            rows = conn.execute("SELECT role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY id ASC LIMIT ? OFFSET ?", (conversation_id, max_turns + 1, offset)).fetchall()
        has_more = len(rows) > max_turns
        turns = [{"speaker": "Human" if r["role"] == "user" else "Assistant", "content": r["content"], "created_at": r["created_at"]} for r in rows[:max_turns]]
        return {"conversation_id": conversation_id, "turns": turns, "next_page_token": (page_token + 1) if has_more else None}
