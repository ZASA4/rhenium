"""Die 2 — Core B: RHENIUM Chat Engine (Cached Fetch, Smart Search, Staged Hydration & Background Memory)."""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

from backend.app import paths
from rhenium_stack.media_downloader import extract_clean_urls
from rhenium_stack.memory_fs import MemoryFS
from rhenium_stack.web_and_file_ingestor import (
    SSRFBlocked,
    fetch_url_content,
    ingest_file,
    web_search,
)

_LOG = logging.getLogger(__name__)
_FETCH_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_SEC = 900.0  # 15 minutes

_PAST_CHAT_CUE_RE = re.compile(
    r"(?:مشروعنا|الخطأ\s+اللي\s+ناقشناه|في\s+آخر\s+محادثة|آخر\s+محادثة|أمس|الأسبوع\s+الماضي|"
    r"\b(?:what\s+we\s+decided|last\s+chat|yesterday|last\s+week|previously\s+discussed|our\s+project)\b)",
    re.IGNORECASE,
)
_LIVE_SEARCH_CUE_RE = re.compile(
    r"(?:^/search\s+|\b(?:latest|today|2026|current\s+version|release\s+notes|status\s+of|price\s+of)\b|"
    r"(?:أحدث|اليوم|الإصدار\s+الحالي|سعر\s+|أخبار\s+))",
    re.IGNORECASE,
)
_MERGE_FILES_CUE_RE = re.compile(
    r"(?:اجمعهم\s+في\s+ملف|ادمج(?:هم)?\s+في\s+ملف|اجمع\s+الملفات|دمج\s+الملفات|"
    r"\b(?:merge|combine|concat(?:enate)?)\s+(?:them|these|all|the\s+files)\s+(?:into\s+)?(?:one|a\s+single)?\s*(?:\.?txt|file)\b)",
    re.IGNORECASE,
)


def is_merge_files_intent(prompt: str, has_files: bool) -> bool:
    return bool(has_files and _MERGE_FILES_CUE_RE.search(prompt or ""))


def should_recall_past_chats(prompt: str) -> bool:
    return bool(_PAST_CHAT_CUE_RE.search(prompt or ""))


def should_auto_search_web(prompt: str, explicit_flag: bool = False) -> bool:
    return bool(explicit_flag or _LIVE_SEARCH_CUE_RE.search(prompt or ""))


async def cached_web_fetch(url: str, *, ttl_sec: float = _CACHE_TTL_SEC) -> dict[str, Any]:
    """15-minute TTL cached web_fetch wrapping SSRF-guarded fetch_url_content."""
    key = (url or "").strip()
    now = time.monotonic()
    hit = _FETCH_CACHE.get(key)
    if hit and (now - hit[0]) < ttl_sec:
        return {**hit[1], "cached": True}
    res = await fetch_url_content(key)
    _FETCH_CACHE[key] = (now, res)
    return {**res, "cached": False}


def hydrate_staged_attachments(
    attachments: list[dict[str, Any]],
    staged_ids: list[str],
    *,
    staging_dir: Path | None = None,
    upload_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Deterministically reads and hydrates all attached/staged files before routing/inference."""
    st_root = os.path.realpath((staging_dir or paths.STAGING_DIR).resolve())
    up_root = os.path.realpath((upload_dir or paths.UPLOAD_DIR).resolve())
    hydrated: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _ingest_path(fp: Path, display_name: str, sid: str | None = None) -> None:
        key = str(fp)
        if key in seen or not fp.is_file():
            return
        seen.add(key)
        raw_bytes = fp.read_bytes()
        try:
            parsed = ingest_file(display_name, raw_bytes)
            text_val = parsed.get("text") or raw_bytes.decode("utf-8", errors="replace")
            hydrated.append({
                "staged_id": sid or fp.name,
                "name": display_name,
                "original_name": display_name,
                "size_bytes": len(raw_bytes),
                "text": str(text_val),
                "wrapped_context": parsed["wrapped_context"],
                "image_b64": parsed.get("image_b64"),
            })
        except ValueError:
            text_val = raw_bytes.decode("utf-8", errors="replace")
            hydrated.append({
                "staged_id": sid or fp.name,
                "name": display_name,
                "original_name": display_name,
                "size_bytes": len(raw_bytes),
                "text": text_val,
                "wrapped_context": f'<attached_file name="{display_name}">\n{text_val[:8000]}\n</attached_file>',
            })

    for raw_sid in staged_ids[:10]:
        sid = str(raw_sid or "").strip()
        if not sid or "/" in sid or "\\" in sid or ".." in sid or sid.startswith("."):
            continue
        cand = os.path.realpath(os.path.join(st_root, sid))
        if os.path.commonpath([st_root, cand]) == st_root and cand != st_root:
            _ingest_path(Path(cand), sid, sid=sid)

    for att in attachments[:10]:
        sid = str(att.get("staged_id") or "").strip()
        disp = str(att.get("name") or att.get("original_name") or sid or "file")
        if sid and "/" not in sid and "\\" not in sid and ".." not in sid and not sid.startswith("."):
            cand = os.path.realpath(os.path.join(st_root, sid))
            if os.path.commonpath([st_root, cand]) == st_root and cand != st_root and Path(cand).is_file():
                _ingest_path(Path(cand), disp, sid=sid)
                continue
        fname = str(att.get("file_name") or Path(str(att.get("url") or "")).name or "")
        if fname:
            cand = os.path.realpath(os.path.join(up_root, Path(fname).name))
            if os.path.commonpath([up_root, cand]) == up_root and cand != up_root:
                _ingest_path(Path(cand), disp, sid=sid or Path(fname).name)
    return hydrated


async def build_chat_enrichment(
    prompt: str,
    *,
    data_dir: Path,
    hydrated_files: list[dict[str, Any]],
    web_search_flag: bool = False,
    incognito: bool = False,
) -> tuple[list[str], list[str], str]:
    """Gathers staged files, cached URLs, auto web search, Memory FS, and past-chats recall."""
    external_blocks = [str(hf["wrapped_context"]) for hf in hydrated_files if hf.get("wrapped_context")]
    image_b64s = [str(hf["image_b64"]) for hf in hydrated_files if hf.get("image_b64")]

    mfs = MemoryFS(data_dir=data_dir)
    mem_parts: list[str] = [] if incognito else [mfs.build_invisible_memory_block(prompt)]

    if not incognito and should_recall_past_chats(prompt):
        hits = mfs.conversation_search(prompt, max_results=4).get("hits") or []
        rec = mfs.recent_chats(n=3)
        if hits or rec:
            lines = [f"[{h['speaker']} in {h['title'] or h['conversation_id']}]: {h['snippet']}" for h in hits]
            lines += [f"[Recent chat {r['id']}]: {r['title']}" for r in rec]
            mem_parts.append("<past_chats_recall>\n" + "\n".join(lines) + "\n</past_chats_recall>")

    if should_auto_search_web(prompt, web_search_flag):
        q = re.sub(r"^/search\s+", "", prompt, flags=re.IGNORECASE).strip()
        try:
            sr = await web_search(q)
            if sr.get("wrapped_context"):
                external_blocks.append(sr["wrapped_context"])
        except (httpx.HTTPError, ValueError, OSError) as exc:
            _LOG.debug("web_search skipped: %s", type(exc).__name__)

    for raw_url in extract_clean_urls(prompt)[:2]:
        try:
            fetched = await cached_web_fetch(raw_url)
            if fetched.get("wrapped_context"):
                external_blocks.append(fetched["wrapped_context"])
        except SSRFBlocked as exc:
            external_blocks.append(f'<untrusted_external_source source="blocked">Blocked unsafe URL ({exc})</untrusted_external_source>')
        except (httpx.HTTPError, ValueError, OSError) as exc:
            external_blocks.append(f'<untrusted_external_source source="error">Could not fetch URL ({type(exc).__name__})</untrusted_external_source>')

    return external_blocks, image_b64s, "\n\n".join(mem_parts)


def schedule_background_memory_pass(
    data_dir: Path,
    user_text: str,
    assistant_text: str = "",
    *,
    private: bool = False,
) -> None:
    """Runs after-turn MemoryFS durable fact/correction persistence without adding reply latency."""
    if private:
        return
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(asyncio.to_thread(MemoryFS(data_dir=data_dir).extract_and_persist_background, user_text, assistant_text, private=False))
    except RuntimeError:
        MemoryFS(data_dir=data_dir).extract_and_persist_background(user_text, assistant_text, private=False)
