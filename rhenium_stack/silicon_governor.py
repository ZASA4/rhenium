"""18GB Apple Silicon Dynamic Memory Governor & Exclusive Metal Accelerator Lease for RHENIUM v1.0."""
from __future__ import annotations

import contextlib
import fcntl
import gc
import json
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
import psutil

from rhenium_stack.lut_gemm import get_thermal_and_rss

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_KEEP_ALIVE = "90s"
METAL_LOCK_FILENAME = "metal_accelerator.lock"
METAL_STATE_FILENAME = ".metal_lease_state.json"

_PROCESS_LOCK = threading.RLock()
_LEASE_DEPTH = 0


def default_vault_dir() -> Path:
    override = os.environ.get("RHENIUM_DATA_DIR") or os.environ.get("RHENIUM_VAULT_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Rhenium"
    return Path.home() / ".local" / "share" / "rhenium"


def compute_dynamic_mps_watermark(
    available_mb: float,
    total_mb: float,
    pressure_level: int = 1,
    swap_used_mb: float = 0.0,
) -> float:
    """Computes a dynamic MPS high-watermark ratio clamped strictly to [0.35, 0.58] from live macOS pressure."""
    safe_total = max(1024.0, float(total_mb or 18432.0))
    safe_avail = max(0.0, float(available_mb or 0.0))
    avail_frac = min(1.0, safe_avail / safe_total)
    # Normal macOS pressure calibrates [0.44, 0.58] against recommendedMaxWorkingSetSize (~72% of RAM);
    # elevated VM pressure / heavy swap steps down safely toward 0.35.
    ratio = 0.42 + (0.16 * min(1.0, avail_frac * 2.0))
    if pressure_level >= 4:
        ratio -= 0.16
    elif pressure_level == 2:
        ratio -= 0.09
    if swap_used_mb > 4096.0:
        ratio -= 0.03
    return round(max(0.35, min(0.58, ratio)), 2)


def _parse_size_mb(raw: str) -> float:
    m = re.match(r"([0-9.]+)\s*([KMG]?)", raw.strip(), re.IGNORECASE)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "G":
        return val * 1024.0
    if unit == "K":
        return val / 1024.0
    return val


def _app_rss_mb() -> float:
    total_bytes = 0
    with contextlib.suppress(psutil.Error, OSError):
        proc = psutil.Process(os.getpid())
        total_bytes += int(proc.memory_info().rss)
        for child in proc.children(recursive=True):
            with contextlib.suppress(psutil.Error, OSError):
                total_bytes += int(child.memory_info().rss)
    return round(total_bytes / (1024.0 * 1024.0), 1)


def read_silicon_memory_telemetry(vault_dir: Path | None = None) -> dict[str, Any]:
    """Reads live macOS vm_stat / swapusage / vm_pressure_level / thermal + app RSS."""
    vm = psutil.virtual_memory()
    total_mb = round(vm.total / (1024.0 * 1024.0), 1)
    available_mb = round(vm.available / (1024.0 * 1024.0), 1)
    swap_used_mb = 0.0
    swap_total_mb = 0.0
    pressure_level = 1
    thermal_state = str(get_thermal_and_rss().get("thermal_state") or "nominal")

    if sys.platform == "darwin":
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            proc = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2.0, check=False)
            if proc.returncode == 0 and proc.stdout:
                page_m = re.search(r"page size of (\d+) bytes", proc.stdout)
                page_bytes = int(page_m.group(1)) if page_m else 16384
                pages = 0
                for key in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
                    m = re.search(rf"{re.escape(key)}:\s+(\d+)", proc.stdout)
                    if m:
                        pages += int(m.group(1))
                if pages > 0:
                    available_mb = round((pages * page_bytes) / (1024.0 * 1024.0), 1)

        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=1.5, check=False)
            if sw.returncode == 0 and sw.stdout:
                mt = re.search(r"total\s*=\s*([0-9.]+[KMG]?)", sw.stdout, re.IGNORECASE)
                mu = re.search(r"used\s*=\s*([0-9.]+[KMG]?)", sw.stdout, re.IGNORECASE)
                if mt:
                    swap_total_mb = round(_parse_size_mb(mt.group(1)), 1)
                if mu:
                    swap_used_mb = round(_parse_size_mb(mu.group(1)), 1)

        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            pr = subprocess.run(
                ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if pr.returncode == 0 and pr.stdout.strip().isdigit():
                pressure_level = int(pr.stdout.strip())
    else:
        with contextlib.suppress(OSError, ValueError):
            sw = psutil.swap_memory()
            swap_total_mb = round(sw.total / (1024.0 * 1024.0), 1)
            swap_used_mb = round(sw.used / (1024.0 * 1024.0), 1)

    pressure_label = "critical" if pressure_level >= 4 else "warn" if pressure_level >= 2 else "normal"
    watermark = compute_dynamic_mps_watermark(available_mb, total_mb, pressure_level, swap_used_mb)

    active_role: str | None = None
    root = (vault_dir or default_vault_dir()).resolve()
    state_file = root / METAL_STATE_FILENAME
    if state_file.is_file():
        with contextlib.suppress(OSError, ValueError):
            st = json.loads(state_file.read_text(encoding="utf-8"))
            pid = int(st.get("pid") or 0)
            if pid > 0 and psutil.pid_exists(pid):
                active_role = str(st.get("role") or "") or None

    return {
        "total_mb": total_mb,
        "available_mb": available_mb,
        "free_memory_mb": available_mb,
        "swap_total_mb": swap_total_mb,
        "swap_used_mb": swap_used_mb,
        "memory_pressure_level": pressure_level,
        "memory_pressure": pressure_label,
        "thermal_state": thermal_state,
        "app_rss_mb": _app_rss_mb(),
        "mps_watermark_ratio": watermark,
        "active_metal_role": active_role,
        "keep_alive": OLLAMA_KEEP_ALIVE,
    }


def get_free_memory_mb() -> float:
    """Returns live available Unified RAM (MB)."""
    return float(read_silicon_memory_telemetry()["available_mb"])


def get_ollama_ps(ollama_base: str | None = None) -> tuple[bool, list[dict[str, Any]]]:
    """Queries Ollama /api/ps with trust_env=False (never blocked by local HTTP proxy)."""
    if os.environ.get("RHENIUM_HEADLESS") == "1" and ollama_base is None:
        return False, []
    base = (ollama_base or OLLAMA_BASE).rstrip("/")
    try:
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            resp = client.get(f"{base}/api/ps")
            if resp.status_code != 200:
                return False, []
            return True, list(resp.json().get("models") or [])
    except (httpx.HTTPError, ValueError, OSError):
        return False, []


def evict_ollama_blocking(timeout_s: float = 10.0, ollama_base: str | None = None) -> dict[str, Any]:
    """Unloads every resident Ollama model via keep_alive=0 and polls /api/ps until models == []."""
    base = (ollama_base or OLLAMA_BASE).rstrip("/")
    online, models = get_ollama_ps(ollama_base=base)
    if not online:
        return {"ok": True, "ollama_online": False, "evicted": [], "ps_models_remaining": [], "ps_empty": True}

    evicted: list[str] = []
    with contextlib.suppress(httpx.HTTPError, ValueError, OSError), httpx.Client(timeout=4.0, trust_env=False) as client:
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

    deadline = time.monotonic() + max(0.2, float(timeout_s))
    remaining: list[str] = []
    while True:
        still_online, cur_models = get_ollama_ps(ollama_base=base)
        if not still_online:
            remaining = []
            break
        remaining = [str(m.get("name") or m.get("model") or "") for m in cur_models if (m.get("name") or m.get("model"))]
        if not remaining or time.monotonic() >= deadline:
            break
        time.sleep(0.25)

    return {
        "ok": True,
        "ollama_online": True,
        "evicted": evicted,
        "ps_models_remaining": remaining,
        "ps_empty": len(remaining) == 0,
    }


def evict_ollama(ollama_base: str | None = None) -> dict[str, Any]:
    """Backward-compatible wrapper around blocking Ollama eviction."""
    return evict_ollama_blocking(timeout_s=8.0, ollama_base=ollama_base)


def reclaim_mps_memory() -> None:
    """Releases Python objects and Metal/MPS/MLX buffer caches back to macOS XNU without cold-importing heavy libs."""
    gc.collect()
    if "torch" in sys.modules:
        with contextlib.suppress(RuntimeError, AttributeError):
            torch = sys.modules["torch"]
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
    if "mlx.core" in sys.modules:
        with contextlib.suppress(RuntimeError, AttributeError):
            mx = sys.modules["mlx.core"]
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()


def free_ram_now(*, evict_ollama_only: bool = False, vault_dir: Path | None = None) -> dict[str, Any]:
    """Evicts resident Ollama models and optionally flushes MPS/MLX caches, returning live telemetry."""
    eviction = evict_ollama_blocking(timeout_s=8.0)
    if not evict_ollama_only:
        reclaim_mps_memory()
    telem = read_silicon_memory_telemetry(vault_dir=vault_dir)
    return {"eviction": eviction, "telemetry": telem}


def enforce_phase_barrier(
    phase_name: str,
    *,
    require_ollama_empty: bool = True,
    timeout_s: float = 12.0,
    ollama_base: str | None = None,
    vault_dir: Path | None = None,
) -> dict[str, Any]:
    """Hard 18GB Phase-Barrier: evicts all Ollama models, asserts /api/ps == [], and flushes Metal caches."""
    is_headless = os.environ.get("RHENIUM_HEADLESS") == "1"
    if require_ollama_empty and (not is_headless or ollama_base is not None):
        eviction = evict_ollama_blocking(timeout_s=timeout_s, ollama_base=ollama_base)
        if not eviction.get("ps_empty", True):
            raise RuntimeError(
                f"Phase barrier '{phase_name}' failed: Ollama models still resident in Metal RAM: "
                f"{eviction.get('ps_models_remaining')}"
            )
    else:
        eviction = {"ok": True, "ollama_online": False, "evicted": [], "ps_models_remaining": [], "ps_empty": True}

    reclaim_mps_memory()
    telem = read_silicon_memory_telemetry(vault_dir=vault_dir)
    return {
        "phase": phase_name,
        "ps_empty": bool(eviction.get("ps_empty", True)),
        "evicted": list(eviction.get("evicted") or []),
        "free_mb": telem["available_mb"],
        "memory_pressure": telem["memory_pressure"],
        "thermal_state": telem["thermal_state"],
        "timestamp": round(time.time(), 3),
    }


@contextmanager
def acquire_metal_lease(
    role: str,
    required_gb: float = 4.0,
    *,
    vault_dir: Path | None = None,
    wait_reclaim_sec: float = 4.0,
) -> Iterator[dict[str, Any]]:
    """POSIX fcntl.flock exclusive Metal Accelerator Lease (Ollama OR Diffusion/MLX OR Demucs)."""
    global _LEASE_DEPTH
    with _PROCESS_LOCK:
        _LEASE_DEPTH += 1
        is_outer = _LEASE_DEPTH == 1
        try:
            if not is_outer:
                telem = read_silicon_memory_telemetry(vault_dir=vault_dir)
                yield {
                    "role": role,
                    "required_gb": required_gb,
                    "evicted": [],
                    "ps_empty": True,
                    "free_mb": telem["available_mb"],
                    "mps_watermark_ratio": telem["mps_watermark_ratio"],
                    "memory_pressure": telem["memory_pressure"],
                    "reentrant": True,
                }
                return

            root = (vault_dir or default_vault_dir()).resolve()
            root.mkdir(parents=True, exist_ok=True)
            lock_path = root / METAL_LOCK_FILENAME
            state_path = root / METAL_STATE_FILENAME

            with open(lock_path, "a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    if role != "ollama" and os.environ.get("RHENIUM_HEADLESS") != "1":
                        eviction = evict_ollama_blocking(timeout_s=10.0)
                    else:
                        eviction = {"ok": True, "ollama_online": False, "evicted": [], "ps_empty": True}

                    reclaim_mps_memory()
                    min_free_mb = max(2048.0, float(required_gb) * 680.0)
                    deadline = time.monotonic() + max(0.0, min(wait_reclaim_sec, 4.0))
                    telem = read_silicon_memory_telemetry(vault_dir=root)
                    while (
                        eviction.get("evicted")
                        and 0 < telem["available_mb"] < min_free_mb
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.25)
                        telem = read_silicon_memory_telemetry(vault_dir=root)

                    wm = float(telem["mps_watermark_ratio"])
                    os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{wm:.2f}"
                    os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.0"

                    with contextlib.suppress(OSError):
                        state_path.write_text(
                            json.dumps(
                                {
                                    "role": role,
                                    "required_gb": required_gb,
                                    "pid": os.getpid(),
                                    "mps_watermark_ratio": wm,
                                    "acquired_at": time.time(),
                                }
                            ),
                            encoding="utf-8",
                        )

                    yield {
                        "role": role,
                        "required_gb": required_gb,
                        "evicted": eviction.get("evicted", []),
                        "ps_empty": bool(eviction.get("ps_empty", True)),
                        "free_mb": telem["available_mb"],
                        "mps_watermark_ratio": wm,
                        "memory_pressure": telem["memory_pressure"],
                        "lock_path": str(lock_path),
                    }
                finally:
                    reclaim_mps_memory()
                    with contextlib.suppress(OSError):
                        state_path.unlink(missing_ok=True)
                    with contextlib.suppress(OSError):
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            _LEASE_DEPTH -= 1
