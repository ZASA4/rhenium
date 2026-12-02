"""Real host telemetry."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from typing import Any

import psutil

_chip_name: str | None = None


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


def telemetry() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(os.path.expanduser("~"))
    gb = 1024 ** 3
    return {
        "chip": chip_name(),
        "ram_total_gb": round(vm.total / gb, 2),
        # "used" = total minus what the OS reports as available (matches Activity Monitor pressure better than vm.used).
        "ram_used_gb": round((vm.total - vm.available) / gb, 2),
        "ram_percent": vm.percent,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_count": psutil.cpu_count(logical=True),
        "disk_total_gb": round(disk.total / gb, 1),
        "disk_free_gb": round(disk.free / gb, 1),
        "platform": f"macOS {platform.mac_ver()[0]}" if platform.system() == "Darwin" else platform.platform(),
    }
