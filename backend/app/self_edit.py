"""Interactive Self-Edit Architecture Map, rhen-doctor Self-Heal Rollback, & Golden Master Diff."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import db, paths, system

IGNORE_DIRS = {".git", "node_modules", ".venv", "__pycache__", "dist", "build", ".build"}


def _module_stats(rel_dir: str) -> dict[str, Any]:
    target = paths.WORKSPACE_ROOT / rel_dir
    files = 0
    loc = 0
    sample_files: list[str] = []
    if target.is_dir():
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = [d for d in sorted(dirnames) if d not in IGNORE_DIRS]
            for fn in sorted(filenames):
                if fn == ".DS_Store":
                    continue
                fp = Path(dirpath) / fn
                files += 1
                rel = str(fp.relative_to(paths.WORKSPACE_ROOT))
                if len(sample_files) < 18:
                    sample_files.append(rel)
                if fp.suffix.lower() in {".py", ".ts", ".tsx", ".css", ".swift", ".c", ".h", ".cpp", ".mm", ".metal", ".sh", ".md", ".json"}:
                    try:
                        loc += fp.read_text(encoding="utf-8", errors="ignore").count("\n") + 1
                    except Exception:
                        pass
    return {"files": files, "loc": loc, "sample_files": sample_files}


def get_architecture_topology() -> dict[str, Any]:
    """Live System Topology Graph built directly from disk inventory of RHENIUM/."""
    modules = [
        {
            "id": "rhen_core",
            "name": "rhen_core (C++20 + Metal 3)",
            "path": "rhen_core",
            "tier": "immutable_core",
            "editable": False,
            "verifier": "cmake --build build && ctest",
            **_module_stats("rhen_core"),
        },
        {
            "id": "backend",
            "name": "backend (FastAPI + SQLite + SSE)",
            "path": "backend/app",
            "tier": "hot_editable",
            "editable": True,
            "verifier": "python -m py_compile",
            **_module_stats("backend/app"),
        },
        {
            "id": "web_studio",
            "name": "web_studio (React 19 + Tailwind v4)",
            "path": "web_studio/src",
            "tier": "hot_editable",
            "editable": True,
            "verifier": "npx tsc --noEmit",
            **_module_stats("web_studio/src"),
        },
        {
            "id": "native_shell",
            "name": "native_shell (Frameless AppKit + WKWebView)",
            "path": "native_shell",
            "tier": "hot_editable",
            "editable": True,
            "verifier": "swiftc -typecheck",
            **_module_stats("native_shell"),
        },
        {
            "id": "tools",
            "name": "tools (Launcher + 5x APFS Vault)",
            "path": "tools",
            "tier": "hot_editable",
            "editable": True,
            "verifier": "zsh -n",
            **_module_stats("tools"),
        },
    ]

    edges = [
        {"from": "native_shell", "to": "web_studio", "label": "WKWebView"},
        {"from": "web_studio", "to": "backend", "label": "HTTP/SSE 127.0.0.1:8765"},
        {"from": "backend", "to": "rhen_core", "label": "C-ABI / Benchmarks"},
        {"from": "backend", "to": "tools", "label": "5x APFS CoW"},
    ]

    return {
        "version": "RHENIUM v1.0",
        "workspace_root": str(paths.WORKSPACE_ROOT),
        "modules": modules,
        "edges": edges,
        "replicas": system.replica_status(),
    }


def read_workspace_file(relative_path: str) -> dict[str, Any]:
    target = (paths.WORKSPACE_ROOT / relative_path).resolve()
    if not paths.inside_workspace(target) or not target.is_file():
        raise FileNotFoundError(f"File not found inside workspace: {relative_path}")
    return {
        "path": str(target.relative_to(paths.WORKSPACE_ROOT)),
        "content": target.read_text(encoding="utf-8", errors="ignore"),
        "size_bytes": target.stat().st_size,
    }


def _run_targeted_verifier(target: Path) -> tuple[bool, str]:
    rel = str(target.relative_to(paths.WORKSPACE_ROOT))
    if rel.startswith("backend/") and target.suffix == ".py":
        proc = subprocess.run([sys.executable, "-m", "py_compile", str(target)], capture_output=True, text=True, timeout=20)
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip() or "py_compile OK"
    if rel.startswith("web_studio/") and target.suffix in {".ts", ".tsx"}:
        proc = subprocess.run(
            ["npx", "tsc", "--noEmit"],
            cwd=paths.WORKSPACE_ROOT / "web_studio",
            capture_output=True,
            text=True,
            timeout=45,
        )
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip() or "tsc --noEmit OK"
    if rel.startswith("native_shell/") and target.suffix == ".swift":
        proc = subprocess.run(["swiftc", "-typecheck", str(target)], capture_output=True, text=True, timeout=30)
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip() or "swiftc -typecheck OK"
    if target.suffix == ".sh":
        proc = subprocess.run(["/bin/zsh", "-n", str(target)], capture_output=True, text=True, timeout=10)
        return proc.returncode == 0, (proc.stdout + proc.stderr).strip() or "zsh -n OK"
    return True, "No compiler gate required for this file type."


def apply_safe_edit(relative_path: str, content: str, reason: str = "UI self-edit", auto_heal: bool = True) -> dict[str, Any]:
    target = (paths.WORKSPACE_ROOT / relative_path).resolve()
    if not paths.inside_workspace(target):
        raise ValueError("Target path escapes RHENIUM/ workspace.")
    if any(part in {".git", "_LOCAL_5X_REPLICAS", ".venv", "node_modules", "rhen_core"} for part in target.parts):
        raise ValueError("Immutable Core / protected directory cannot be hot-edited from UI.")

    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000}"
    cp_dir = paths.CHECKPOINT_DIR / stamp
    cp_dir.mkdir(parents=True, exist_ok=True)

    existed = target.exists() and target.is_file()
    checkpoint_file: Path | None = None
    if existed:
        checkpoint_file = cp_dir / relative_path.replace("/", "__")
        shutil.copy2(target, checkpoint_file)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    if auto_heal:
        ok, verify_out = _run_targeted_verifier(target)
        if not ok:
            # Quarantine broken diff and restore exact pre-edit checkpoint
            broken_dir = paths.QUARANTINE_DIR / "broken_diffs" / stamp
            broken_dir.mkdir(parents=True, exist_ok=True)
            broken_copy = broken_dir / relative_path.replace("/", "__")
            shutil.copy2(target, broken_copy)

            if existed and checkpoint_file and checkpoint_file.exists():
                shutil.copy2(checkpoint_file, target)
            elif not existed and target.exists():
                target.unlink()

            return {
                "ok": False,
                "rolled_back": True,
                "path": str(target.relative_to(paths.WORKSPACE_ROOT)),
                "checkpoint": str(checkpoint_file.relative_to(paths.WORKSPACE_ROOT)) if checkpoint_file else None,
                "quarantined_broken_diff": str(broken_copy.relative_to(paths.WORKSPACE_ROOT)),
                "verifier_output": verify_out[-3000:],
                "reason": reason,
            }

        return {
            "ok": True,
            "rolled_back": False,
            "path": str(target.relative_to(paths.WORKSPACE_ROOT)),
            "checkpoint": str(checkpoint_file.relative_to(paths.WORKSPACE_ROOT)) if checkpoint_file else None,
            "verifier_output": verify_out[-2000:],
            "reason": reason,
            "bytes_written": len(content.encode("utf-8")),
        }

    return {
        "ok": True,
        "rolled_back": False,
        "path": str(target.relative_to(paths.WORKSPACE_ROOT)),
        "checkpoint": str(checkpoint_file.relative_to(paths.WORKSPACE_ROOT)) if checkpoint_file else None,
        "reason": reason,
        "bytes_written": len(content.encode("utf-8")),
    }


def quarantine_workspace_file(relative_path: str) -> dict[str, Any]:
    target = (paths.WORKSPACE_ROOT / relative_path).resolve()
    if not paths.inside_workspace(target) or not target.is_file():
        raise FileNotFoundError(f"File not found: {relative_path}")
    if any(part in {".git", "_LOCAL_5X_REPLICAS", "rhen_core"} for part in target.parts):
        raise ValueError("Cannot quarantine immutable core or vault files.")
    q_dir = paths.QUARANTINE_DIR / "quarantined_modules" / str(int(time.time()))
    q_dir.mkdir(parents=True, exist_ok=True)
    dest = q_dir / target.name
    shutil.move(str(target), str(dest))
    return {"ok": True, "moved_to": str(dest.relative_to(paths.WORKSPACE_ROOT))}


def diff_vs_golden_master() -> dict[str, Any]:
    golden = paths.REPLICA_DIR / "replica_01_GOLDEN_MASTER"
    if not golden.is_dir():
        return {"ok": False, "detail": "replica_01_GOLDEN_MASTER not found", "changed_files": []}
    changed: list[str] = []
    for rel_root in ("backend/app", "web_studio/src", "native_shell", "rhen_core", "tools"):
        live_dir = paths.WORKSPACE_ROOT / rel_root
        gold_dir = golden / rel_root
        if not live_dir.is_dir():
            continue
        for fp in live_dir.rglob("*"):
            if not fp.is_file() or any(p in IGNORE_DIRS for p in fp.parts):
                continue
            rel = fp.relative_to(paths.WORKSPACE_ROOT)
            g_fp = golden / rel
            if not g_fp.exists():
                changed.append(f"+ {rel}")
            elif fp.read_bytes() != g_fp.read_bytes():
                changed.append(f"M {rel}")
    return {"ok": True, "changed_count": len(changed), "changed_files": changed[:40]}


def run_doctor() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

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

    ff = shutil.which("ffmpeg")
    checks.append({
        "id": "ffmpeg",
        "label": "Local Media Encoder (ffmpeg)",
        "status": "pass" if ff else "warn",
        "detail": ff or "ffmpeg not found on PATH",
    })

    tel = system.telemetry()
    free_gb = round(tel["ram_total_gb"] - tel["ram_used_gb"], 2)
    checks.append({
        "id": "ram",
        "label": "Apple Silicon Memory Headroom",
        "status": "pass" if free_gb >= 2.0 else "warn",
        "detail": f"{tel['ram_used_gb']} / {tel['ram_total_gb']} GB used ({tel['chip']})",
    })

    slots = system.replica_status()
    present = sum(1 for s in slots if s["exists"])
    checks.append({
        "id": "replicas",
        "label": "5x APFS Copy-on-Write Vault",
        "status": "pass" if present == 5 else "warn",
        "detail": f"{present}/5 replica slots present",
    })

    bench_json = paths.WORKSPACE_ROOT / "benchmarks" / "results" / "block2_m3_pro.json"
    checks.append({
        "id": "block2",
        "label": "Block 2 Hardware Benchmarks (rhen_core)",
        "status": "pass" if bench_json.is_file() else "warn",
        "detail": "M3 Pro benchmark JSON present" if bench_json.is_file() else "Pending C3 hardware benchmark run",
    })

    overall = "healthy" if all(c["status"] == "pass" for c in checks) else "attention"
    return {
        "version": "RHENIUM v1.0",
        "status": overall,
        "checked_at": time.time(),
        "checks": checks,
    }
