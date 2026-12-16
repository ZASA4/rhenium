"""Zero-Copy Hardlink SHA-256 Content-Addressed Cache for RHENIUM v1.0 Video Pipeline."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

_DEFAULT_MAX_BYTES = 6 * 1024 * 1024 * 1024  # 6 GB bounded LRU cache


def is_efficiency_cache_enabled(*, force_enable: bool = False) -> bool:
    if force_enable:
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    return os.environ.get("RHENIUM_EFFICIENCY_CACHE", "1").strip().lower() not in {"0", "false", "off", "no"}


def default_cache_root() -> Path:
    override = os.environ.get("RHENIUM_EFFICIENCY_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / "Library" / "Application Support" / "Rhenium" / "cache_v1"


def compute_digest(namespace: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps({"ns": namespace, "v": "rhenium-v1.0", **payload}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


def _entry_path(namespace: str, digest: str, suffix: str, *, root: Path | None = None) -> Path:
    base = (root or default_cache_root()) / namespace
    base.mkdir(parents=True, exist_ok=True)
    ext = suffix if suffix.startswith(".") else f".{suffix}"
    return base / f"{digest}{ext}"


def materialize_cached_file(
    namespace: str,
    payload: dict[str, Any],
    dest_path: Path,
    *,
    suffix: str,
    min_bytes: int = 1024,
    root: Path | None = None,
    force_enable: bool = False,
) -> bool:
    """Zero-copy hardlinks (or copies across volumes) a verified cached artifact to dest_path."""
    if not is_efficiency_cache_enabled(force_enable=force_enable):
        return False
    digest = compute_digest(namespace, payload)
    src = _entry_path(namespace, digest, suffix, root=root)
    if not src.is_file() or src.stat().st_size < min_bytes:
        return False
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        with contextlib.suppress(OSError):
            dest_path.unlink()
    try:
        os.link(src, dest_path)
    except OSError:
        shutil.copy2(src, dest_path)
    with contextlib.suppress(OSError):
        os.utime(src, None)
    return dest_path.is_file() and dest_path.stat().st_size >= min_bytes


def store_cached_file(
    namespace: str,
    payload: dict[str, Any],
    src_path: Path,
    *,
    suffix: str,
    min_bytes: int = 1024,
    root: Path | None = None,
    force_enable: bool = False,
) -> Path | None:
    """Atomically stores a verified artifact into the SHA-256 cache using hardlink/rename."""
    if not is_efficiency_cache_enabled(force_enable=force_enable):
        return None
    if not src_path.is_file() or src_path.stat().st_size < min_bytes:
        return None
    digest = compute_digest(namespace, payload)
    dst = _entry_path(namespace, digest, suffix, root=root)
    tmp_dst = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    try:
        try:
            os.link(src_path, tmp_dst)
        except OSError:
            shutil.copy2(src_path, tmp_dst)
        os.replace(tmp_dst, dst)
    except OSError:
        with contextlib.suppress(OSError):
            tmp_dst.unlink()
        return None
    sweep_lru_quota(root or default_cache_root())
    return dst


def sweep_lru_quota(cache_root: Path, max_bytes: int = _DEFAULT_MAX_BYTES) -> int:
    """Evicts oldest cache entries when total disk footprint exceeds max_bytes."""
    if not cache_root.is_dir():
        return 0
    files: list[tuple[float, int, Path]] = []
    total = 0
    for p in cache_root.rglob("*"):
        if not p.is_file() or ".tmp." in p.name:
            continue
        with contextlib.suppress(OSError):
            st = p.stat()
            files.append((st.st_mtime, st.st_size, p))
            total += st.st_size
    if total <= max_bytes:
        return 0
    files.sort(key=lambda x: x[0])
    removed = 0
    for _, sz, p in files:
        if total <= int(max_bytes * 0.85):
            break
        with contextlib.suppress(OSError):
            p.unlink()
            total -= sz
            removed += 1
    return removed
