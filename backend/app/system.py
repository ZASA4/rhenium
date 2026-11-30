"""Real host telemetry and the 5x APFS replica bridge."""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
from typing import Any

import psutil

from . import paths

REPLICA_SLOTS = [
    ("replica_01_GOLDEN_MASTER", "Golden master (read-only)"),
    ("replica_02_ACTIVE_DEV", "Active development"),
    ("replica_03_LAB_EXPERIMENTS", "Lab experiments"),
    ("replica_04_UI_DESIGN_SANDBOX", "UI design sandbox"),
    ("replica_05_EMERGENCY_RESERVE", "Emergency reserve"),
]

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


def replica_status() -> list[dict[str, Any]]:
    out = []
    for name, role in REPLICA_SLOTS:
        slot = paths.REPLICA_DIR / name
        manifest = slot / "REPLICA_SHA256.manifest"
        probe = slot / "MODULE_MANIFEST.json"
        entry: dict[str, Any] = {"name": name, "role": role, "exists": slot.is_dir()}
        if slot.is_dir():
            entry["read_only"] = probe.exists() and not os.access(probe, os.W_OK)
            if manifest.exists():
                data = manifest.read_bytes()
                entry["manifest_sha256"] = hashlib.sha256(data).hexdigest()
                entry["file_count"] = data.count(b"\n")
        out.append(entry)
    return out


def run_replica_command(action: str) -> dict[str, Any]:
    if action not in {"create", "sync", "verify"}:
        raise ValueError("action must be create, sync or verify")
    if not paths.REPLICA_SCRIPT.exists():
        raise FileNotFoundError(str(paths.REPLICA_SCRIPT))
    proc = subprocess.run(
        ["/bin/zsh", str(paths.REPLICA_SCRIPT), action],
        cwd=paths.WORKSPACE_ROOT, capture_output=True, text=True, timeout=600,
    )
    return {"ok": proc.returncode == 0, "output": (proc.stdout + proc.stderr)[-6000:], "slots": replica_status()}
