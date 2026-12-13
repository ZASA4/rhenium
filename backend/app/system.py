"""Real host telemetry + live Apple Silicon HUD metrics."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from typing import Any

import httpx
import psutil

from rhenium_stack.lut_gemm import get_thermal_and_rss
from rhenium_stack.silicon_governor import (
    OLLAMA_BASE,
    OLLAMA_KEEP_ALIVE,
    read_silicon_memory_telemetry,
)

_chip_name: str | None = None
_last_tokens_per_sec: float = 0.0
_last_model_name: str = ""
_thermal_cache: tuple[float, str] = (0.0, "nominal")


def record_tokens_per_sec(tok_s: float, model_name: str = "") -> None:
    """Records the most recent local LLM generation throughput for the HUD."""
    global _last_tokens_per_sec, _last_model_name
    if tok_s > 0:
        _last_tokens_per_sec = round(float(tok_s), 1)
    if model_name:
        _last_model_name = model_name


def chip_name() -> str:
    global _chip_name
    if _chip_name is None:
        try:
            _chip_name = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=2
            ).stdout.strip() or platform.processor()
        except Exception:
            _chip_name = platform.processor() or "Unknown CPU"
    return _chip_name


def _cached_thermal_state() -> str:
    global _thermal_cache
    now = time.monotonic()
    if now - _thermal_cache[0] < 3.0:
        return _thermal_cache[1]
    state = str(get_thermal_and_rss().get("thermal_state") or "nominal")
    _thermal_cache = (now, state)
    return state


def _resident_ollama_models() -> list[dict[str, Any]]:
    if os.environ.get("RHENIUM_HEADLESS") == "1":
        return []
    try:
        with httpx.Client(timeout=0.6, trust_env=False) as client:
            resp = client.get(f"{OLLAMA_BASE}/api/ps")
            if resp.status_code != 200:
                return []
            out: list[dict[str, Any]] = []
            for item in resp.json().get("models") or []:
                name = str(item.get("name") or item.get("model") or "").strip()
                if not name:
                    continue
                vram = int(item.get("size_vram") or item.get("size") or 0)
                out.append({"name": name, "size_gb": round(vram / (1024 ** 3), 2)})
            return out
    except (httpx.HTTPError, ValueError, OSError):
        return []


def telemetry() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(os.path.expanduser("~"))
    gb = 1024 ** 3
    si = read_silicon_memory_telemetry()
    return {
        "chip": chip_name(),
        "ram_total_gb": round(vm.total / gb, 2),
        # "used" = total minus what the OS reports as available (matches Activity Monitor pressure better than vm.used).
        "ram_used_gb": round((vm.total - vm.available) / gb, 2),
        "ram_percent": vm.percent,
        "free_memory_mb": si["available_mb"],
        "app_rss_mb": si["app_rss_mb"],
        "memory_pressure": si["memory_pressure"],
        "memory_pressure_level": si["memory_pressure_level"],
        "swap_used_mb": si["swap_used_mb"],
        "mps_watermark_ratio": si["mps_watermark_ratio"],
        "active_metal_role": si["active_metal_role"],
        "thermal_state": _cached_thermal_state(),
        "resident_models": _resident_ollama_models(),
        "last_tokens_per_sec": _last_tokens_per_sec,
        "last_model": _last_model_name,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_count": psutil.cpu_count(logical=True),
        "disk_total_gb": round(disk.total / gb, 1),
        "disk_free_gb": round(disk.free / gb, 1),
        "platform": f"macOS {platform.mac_ver()[0]}" if platform.system() == "Darwin" else platform.platform(),
    }
