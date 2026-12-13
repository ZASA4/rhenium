"""18GB Apple Silicon Unified Memory Governor for RHENIUM v1.0.

Delegates exclusively to `silicon_governor` so Ollama LLMs and Diffusion/Video/Demucs workers
share one POSIX `fcntl.flock` Metal Accelerator Lease and live vm_stat watermark calculation.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from rhenium_stack.silicon_governor import (
    OLLAMA_BASE,
    OLLAMA_KEEP_ALIVE,
    acquire_metal_lease,
    evict_ollama,
    evict_ollama_blocking,
    free_ram_now,
    get_free_memory_mb,
    read_silicon_memory_telemetry,
    reclaim_mps_memory,
)

__all__ = [
    "OLLAMA_BASE",
    "OLLAMA_KEEP_ALIVE",
    "acquire_compute_slot",
    "acquire_metal_lease",
    "evict_ollama",
    "evict_ollama_blocking",
    "free_ram_now",
    "get_free_memory_mb",
    "read_silicon_memory_telemetry",
    "reclaim_mps_memory",
]


@contextmanager
def acquire_compute_slot(
    role: str,
    *,
    vault_dir: Path | None = None,
    min_free_mb: float = 4096.0,
    wait_reclaim_sec: float = 4.0,
) -> Iterator[dict[str, Any]]:
    """Re-entrant cross-process mutual exclusion slot backed by `acquire_metal_lease`."""
    required_gb = max(1.5, round(float(min_free_mb) / 1024.0, 2))
    with acquire_metal_lease(
        role,
        required_gb=required_gb,
        vault_dir=vault_dir,
        wait_reclaim_sec=wait_reclaim_sec,
    ) as lease:
        yield lease
