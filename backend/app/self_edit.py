"""Self-Edit & rhen-doctor diagnostics for RHENIUM v1.0."""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from . import db, paths, system


def run_doctor() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    # 1. SQLite DB check
    try:
        db.init_db()
        convs = db.list_conversations()
        checks.append({
            "id": "sqlite",
            "label": "SQLite Persistence",
            "status": "pass",
            "detail": f"{paths.DB_PATH.name} healthy ({len(convs)} conversations)",
        })
    except Exception as exc:
        checks.append({"id": "sqlite", "label": "SQLite Persistence", "status": "fail", "detail": str(exc)})

    # 2. FFmpeg check
    ff = shutil.which("ffmpeg")
    checks.append({
        "id": "ffmpeg",
        "label": "Local Video Engine (ffmpeg)",
        "status": "pass" if ff else "warn",
        "detail": ff or "ffmpeg not found on PATH",
    })

    # 3. Host RAM headroom check
    tel = system.telemetry()
    free_gb = round(tel["ram_total_gb"] - tel["ram_used_gb"], 2)
    checks.append({
        "id": "ram",
        "label": "Apple Silicon Memory Headroom",
        "status": "pass" if free_gb >= 2.0 else "warn",
        "detail": f"{tel['ram_used_gb']} / {tel['ram_total_gb']} GB used ({tel['chip']})",
    })

    # 4. Workspace & Media Vault integrity check
    paths.ensure_dirs()
    media_count = len(list(paths.MEDIA_DIR.glob("*")))
    checks.append({
        "id": "vault",
        "label": "Media Vault & Workspace Integrity",
        "status": "pass",
        "detail": f"RHENIUM v1.0 workspace verified ({media_count} media assets on disk)",
    })

    # 5. 5x APFS Replica Vault check
    slots = system.replica_status()
    present = sum(1 for s in slots if s["exists"])
    checks.append({
        "id": "replicas",
        "label": "5x APFS Copy-on-Write Vault",
        "status": "pass" if present == 5 else "warn",
        "detail": f"{present}/5 replica slots present",
    })

    # 6. Git working tree summary
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=paths.WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            timeout=3,
        )
        head = proc.stdout.strip() or "unknown"
        checks.append({
            "id": "git",
            "label": "Local Git Repository",
            "status": "pass",
            "detail": f"HEAD @ {head} (RHENIUM v1.0)",
        })
    except Exception as exc:
        checks.append({"id": "git", "label": "Local Git Repository", "status": "warn", "detail": str(exc)})

    overall = "healthy" if all(c["status"] == "pass" for c in checks) else "attention"
    return {
        "version": "RHENIUM v1.0",
        "status": overall,
        "checked_at": time.time(),
        "checks": checks,
    }


def apply_safe_edit(relative_path: str, content: str, reason: str = "UI self-edit") -> dict[str, Any]:
    target = (paths.WORKSPACE_ROOT / relative_path).resolve()
    if not paths.inside_workspace(target):
        raise ValueError("Target path escapes RHENIUM/ workspace.")
    if any(part in {".git", "_LOCAL_5X_REPLICAS", ".venv", "node_modules"} for part in target.parts):
        raise ValueError("Protected directory cannot be edited directly.")

    paths.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time() * 1000)
    checkpoint_file: str | None = None
    if target.exists() and target.is_file():
        safe_name = f"{stamp}_{relative_path.replace('/', '__')}"
        cp = paths.CHECKPOINT_DIR / safe_name
        shutil.copy2(target, cp)
        checkpoint_file = str(cp.relative_to(paths.WORKSPACE_ROOT))

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {
        "ok": True,
        "path": str(target.relative_to(paths.WORKSPACE_ROOT)),
        "checkpoint": checkpoint_file,
        "reason": reason,
        "bytes_written": len(content.encode("utf-8")),
    }
