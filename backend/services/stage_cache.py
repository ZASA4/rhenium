"""System 3: Content-Addressed SHA-256 Stage Cache with Bounded LRU Eviction.

Caches Gemma text embeddings, grounded entity specs, and verified keyframes on disk so
prompt refinements, audio tweaks, or re-exports skip already-completed heavy stages.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any


def _default_cache_dir() -> Path:
    override = os.environ.get("RHENIUM_DATA_DIR") or os.environ.get("RHENIUM_VAULT_DIR")
    if override:
        return Path(override).expanduser().resolve() / "stage_cache"
    return Path.home() / "Library" / "Application Support" / "Rhenium" / "stage_cache"


class StageCache:
    """Disk-backed SHA-256 content-addressed cache with bounded LRU size cap."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        *,
        max_bytes: int = 2 * 1024 * 1024 * 1024,
    ) -> None:
        self.cache_dir = (cache_dir or _default_cache_dir()).resolve()
        self.max_bytes = max(1, int(max_bytes))
        self.index_path = self.cache_dir / "index.json"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._index: dict[str, dict[str, Any]] = self._load_index()

    def _load_index(self) -> dict[str, dict[str, Any]]:
        if not self.index_path.is_file():
            return {}
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            entries = data.get("entries")
            return dict(entries) if isinstance(entries, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def _save_index(self) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=".rhen_sc_", suffix=".tmp", dir=str(self.cache_dir))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"entries": self._index}, fh, ensure_ascii=False, indent=2)
                fh.flush()
            os.replace(tmp_path, self.index_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def make_key(stage: str, payload: Any) -> str:
        canonical = json.dumps({"stage": stage, "payload": payload}, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _entry_path(self, stage: str, key: str, ext: str) -> Path:
        safe_stage = "".join(ch for ch in stage if ch.isalnum() or ch in ("_", "-")) or "stage"
        safe_ext = ext if ext.startswith(".") else f".{ext}"
        return self.cache_dir / safe_stage / f"{key}{safe_ext}"

    def total_bytes(self) -> int:
        return sum(int(meta.get("size_bytes") or 0) for meta in self._index.values())

    def _evict_if_needed(self) -> None:
        total = self.total_bytes()
        if total <= self.max_bytes:
            return
        ordered = sorted(self._index.items(), key=lambda kv: float(kv[1].get("last_access") or 0.0))
        for full_key, meta in ordered:
            if total <= self.max_bytes:
                break
            fpath = Path(str(meta.get("path") or ""))
            size = int(meta.get("size_bytes") or 0)
            fpath.unlink(missing_ok=True)
            self._index.pop(full_key, None)
            total = max(0, total - size)
        self._save_index()

    def put_json(self, stage: str, key: str, value: Any) -> Path:
        raw = json.dumps(value, ensure_ascii=False).encode("utf-8")
        return self.put_bytes(stage, key, raw, ext=".json", kind="json")

    def put_bytes(
        self,
        stage: str,
        key: str,
        data: bytes,
        *,
        ext: str = ".bin",
        kind: str = "bytes",
    ) -> Path:
        dest = self._entry_path(stage, key, ext)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        full_key = f"{stage}:{key}"
        now = time.time()
        self._index[full_key] = {
            "stage": stage,
            "key": key,
            "kind": kind,
            "path": str(dest),
            "size_bytes": len(data),
            "last_access": now,
        }
        self._save_index()
        self._evict_if_needed()
        return dest

    def put_file(self, stage: str, key: str, src_path: Path) -> Path:
        ext = src_path.suffix or ".bin"
        return self.put_bytes(stage, key, src_path.read_bytes(), ext=ext, kind="file")

    def get_json(self, stage: str, key: str) -> Any | None:
        p = self.get_path(stage, key)
        if p is None:
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def get_path(self, stage: str, key: str) -> Path | None:
        full_key = f"{stage}:{key}"
        meta = self._index.get(full_key)
        if not meta:
            return None
        fpath = Path(str(meta.get("path") or ""))
        if not fpath.is_file():
            self._index.pop(full_key, None)
            self._save_index()
            return None
        meta["last_access"] = time.time()
        self._save_index()
        return fpath

    def stats(self) -> dict[str, Any]:
        return {
            "entries": len(self._index),
            "total_bytes": self.total_bytes(),
            "max_bytes": self.max_bytes,
            "cache_dir": str(self.cache_dir),
        }
