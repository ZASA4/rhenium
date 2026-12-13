"""18GB Apple Silicon Unified Memory Governor for RHENIUM v1.0.

Prevents Ollama LLMs (~9GB) and Diffusion/Video/Demucs workers (~5-8GB) from colliding in 18GB Unified RAM.
"""
from __future__ import annotations

import contextlib
import fcntl
import gc
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_KEEP_ALIVE = "3m"
_PROCESS_LOCK = threading.RLock()
_SLOT_DEPTH = 0


def _default_vault_dir() -> Path:
    override = os.environ.get("RHENIUM_DATA_DIR") or os.environ.get("RHENIUM_VAULT_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Rhenium"
    return Path.home() / ".local" / "share" / "rhenium"


def evict_ollama(ollama_base: str | None = None) -> dict[str, Any]:
    """Queries /api/ps for resident Ollama models and unloads each via keep_alive=0."""
    base = (ollama_base or OLLAMA_BASE).rstrip("/")
    evicted: list[str] = []
    try:
        with httpx.Client(timeout=2.5, trust_env=False) as client:
            ps_resp = client.get(f"{base}/api/ps")
            if ps_resp.status_code != 200:
                return {"ok": True, "ollama_online": False, "evicted": []}
            models = ps_resp.json().get("models") or []
            for item in models:
                name = str(item.get("name") or item.get("model") or "").strip()
                if not name:
                    continue
                with contextlib.suppress(httpx.HTTPError, OSError):
                    client.post(
                        f"{base}/api/generate",
                        json={"model": name, "keep_alive": 0, "prompt": "", "stream": False},
                        timeout=5.0,
                    )
                    evicted.append(name)
        return {"ok": True, "ollama_online": True, "evicted": evicted}
    except (httpx.HTTPError, ValueError, OSError):
        return {"ok": True, "ollama_online": False, "evicted": evicted}


def get_free_memory_mb() -> float:
    """Returns estimated immediately available Unified RAM (MB) via vm_stat on macOS or /proc/meminfo."""
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2.0, check=False)
            if proc.returncode == 0 and proc.stdout:
                page_m = re.search(r"page size of (\d+) bytes", proc.stdout)
                page_bytes = int(page_m.group(1)) if page_m else 16384
                pages = 0
                for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
                    m = re.search(rf"{re.escape(key)}:\s+(\d+)", proc.stdout)
                    if m:
                        pages += int(m.group(1))
                return round((pages * page_bytes) / (1024.0 * 1024.0), 1)
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        with contextlib.suppress(OSError, ValueError):
            for ln in meminfo.read_text(encoding="utf-8").splitlines():
                if ln.startswith("MemAvailable:"):
                    kb = int(ln.split()[1])
                    return round(kb / 1024.0, 1)
    return 0.0


def reclaim_mps_memory() -> None:
    """Releases Python objects and Metal/MPS/MLX buffer caches back to macOS XNU."""
    gc.collect()
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import torch  # type: ignore

        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import mlx.core as mx  # type: ignore

        if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()


@contextmanager
def acquire_compute_slot(
    role: str,
    *,
    vault_dir: Path | None = None,
    min_free_mb: float = 4096.0,
    wait_reclaim_sec: float = 4.0,
) -> Iterator[dict[str, Any]]:
    """Re-entrant cross-process mutual exclusion slot that evicts Ollama before heavy GPU/MPS execution."""
    global _SLOT_DEPTH
    with _PROCESS_LOCK:
        _SLOT_DEPTH += 1
        is_outer = _SLOT_DEPTH == 1
        try:
            if not is_outer:
                yield {"role": role, "evicted": [], "free_mb": get_free_memory_mb(), "reentrant": True}
                return
            root = (vault_dir or _default_vault_dir()).resolve()
            root.mkdir(parents=True, exist_ok=True)
            lock_path = root / ".compute_slot.lock"
            with open(lock_path, "a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    if os.environ.get("RHENIUM_HEADLESS") == "1":
                        eviction: dict[str, Any] = {"ok": True, "ollama_online": False, "evicted": []}
                    else:
                        eviction = evict_ollama()
                    reclaim_mps_memory()
                    deadline = time.monotonic() + max(0.0, min(wait_reclaim_sec, 4.0))
                    free_mb = get_free_memory_mb()
                    while eviction.get("evicted") and free_mb > 0 and free_mb < min_free_mb and time.monotonic() < deadline:
                        time.sleep(0.2)
                        free_mb = get_free_memory_mb()
                    yield {"role": role, "evicted": eviction.get("evicted", []), "free_mb": free_mb}
                finally:
                    reclaim_mps_memory()
                    with contextlib.suppress(OSError):
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            _SLOT_DEPTH -= 1
