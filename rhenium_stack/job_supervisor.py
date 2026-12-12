"""Isolated OS-Process Job Supervisor backed by SQLite WAL `jobs` table."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

ACTIVE_STATUSES = ("queued", "running")
TERMINAL_STATUSES = ("completed", "failed", "cancelled", "interrupted")
_SPAWNED_PROCS: dict[int, subprocess.Popen[Any]] = {}


def default_vault_dir() -> Path:
    override = os.environ.get("RHENIUM_DATA_DIR") or os.environ.get("RHENIUM_VAULT_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Rhenium"
    return Path.home() / ".local" / "share" / "rhenium"


def _reap_if_child(pid: int) -> None:
    proc = _SPAWNED_PROCS.get(pid)
    if proc is not None and proc.poll() is not None:
        _SPAWNED_PROCS.pop(pid, None)
        return
    with contextlib.suppress(ChildProcessError, OSError):
        waited_pid, _ = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            _SPAWNED_PROCS.pop(pid, None)


def pid_is_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    _reap_if_child(int(pid))
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


class JobSupervisor:
    """Manages isolated child worker processes with boot-sweep anti-stuck-lock and SIGTERM->SIGKILL cancel."""

    def __init__(self, vault_dir: Path | None = None) -> None:
        self.vault_dir = (vault_dir or default_vault_dir()).resolve()
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.vault_dir / "vault.db"
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress_pct REAL NOT NULL DEFAULT 0.0,
                    speed_mbps REAL,
                    detail TEXT NOT NULL DEFAULT '',
                    pid INTEGER,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT,
                    error TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if not row:
            return None
        d = dict(row)
        for key in ("payload_json", "result_json"):
            raw = d.get(key)
            if isinstance(raw, str) and raw:
                try:
                    d[key[:-5]] = json.loads(raw)
                except ValueError:
                    d[key[:-5]] = None
            else:
                d[key[:-5]] = None
        return d

    def boot_sweep(self) -> int:
        """Marks any queued/running jobs whose OS PID is dead as 'interrupted' on startup."""
        swept = 0
        now = time.time()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, pid FROM jobs WHERE status IN ('queued', 'running')"
            ).fetchall()
            for r in rows:
                if not pid_is_alive(r["pid"]):
                    conn.execute(
                        "UPDATE jobs SET status='interrupted', error=?, updated_at=? WHERE id=?",
                        ("Process terminated before completion (boot sweep).", now, r["id"]),
                    )
                    swept += 1
        return swept

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_dict(row)

    def list_active_jobs(self) -> list[dict[str, Any]]:
        self.boot_sweep()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE status IN ('queued', 'running') ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_dict(r) for r in rows if r is not None]  # type: ignore[misc]

    def update_job(self, job_id: str, **fields: Any) -> None:
        allowed = {"status", "progress_pct", "speed_mbps", "detail", "pid", "result_json", "error"}
        updates: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            if k == "result_json" and v is not None and not isinstance(v, str):
                v = json.dumps(v, ensure_ascii=False)
            updates.append(f"{k} = ?")
            values.append(v)
        if not updates:
            return
        updates.append("updated_at = ?")
        values.append(time.time())
        values.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE jobs SET {', '.join(updates)} WHERE id = ?", tuple(values))

    def start_job(self, kind: str, target_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Spawns an isolated worker process unless a live job for the same (kind, target_id) is already running."""
        self.boot_sweep()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM jobs WHERE kind = ? AND target_id = ? AND status IN ('queued', 'running') ORDER BY created_at DESC LIMIT 1",
                (kind, target_id),
            ).fetchone()
            if existing and pid_is_alive(existing["pid"]):
                d = self._row_to_dict(existing)
                assert d is not None
                return {**d, "already_active": True}

            job_id = f"job_{secrets.token_hex(6)}"
            now = time.time()
            conn.execute(
                "INSERT INTO jobs(id, kind, target_id, status, progress_pct, detail, payload_json, created_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (job_id, kind, target_id, "queued", 0.0, "Starting isolated worker", json.dumps(payload or {}, ensure_ascii=False), now, now),
            )

        env = {**os.environ, "RHENIUM_DATA_DIR": str(self.vault_dir), "RHENIUM_VAULT_DIR": str(self.vault_dir), "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(
            [sys.executable, "-m", "rhenium_stack.job_worker", job_id, str(self.vault_dir)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        _SPAWNED_PROCS[proc.pid] = proc
        self.update_job(job_id, pid=proc.pid, status="running", detail="Worker active")
        job = self.get_job(job_id)
        assert job is not None
        return job

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        job = self.get_job(job_id)
        if not job:
            return {"ok": False, "job_id": job_id, "status": "not_found", "pid_killed": False}
        pid = job.get("pid")
        pid_killed = False
        if pid and pid_is_alive(pid):
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(int(pid), sig)
                    pid_killed = True
                except ProcessLookupError:
                    break
                except OSError:
                    try:
                        os.kill(int(pid), sig)
                        pid_killed = True
                    except OSError:
                        pass
                deadline = time.monotonic() + (1.2 if sig == signal.SIGTERM else 0.5)
                while time.monotonic() < deadline and pid_is_alive(pid):
                    time.sleep(0.05)
                if not pid_is_alive(pid):
                    break
            _reap_if_child(int(pid))
        self.update_job(job_id, status="cancelled", detail="Cancelled by user", error=None)
        return {"ok": True, "job_id": job_id, "status": "cancelled", "pid_killed": pid_killed}

    async def stream_job_events(self, job_id: str, poll_interval: float = 0.25) -> AsyncIterator[str]:
        def sse(ev: str, data: dict[str, Any]) -> str:
            return f"event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

        last_sig: tuple[Any, ...] | None = None
        while True:
            job = await asyncio.to_thread(self.get_job, job_id)
            if not job:
                yield sse("error", {"job_id": job_id, "message": "Job not found."})
                return
            status = str(job["status"])
            if status in ("queued", "running") and job.get("pid") and not pid_is_alive(job["pid"]):
                await asyncio.to_thread(self.boot_sweep)
                job = await asyncio.to_thread(self.get_job, job_id) or job
                status = str(job["status"])

            sig = (status, job.get("progress_pct"), job.get("detail"), job.get("speed_mbps"))
            if sig != last_sig:
                last_sig = sig
                if status in ("queued", "running"):
                    yield sse("progress", {
                        "job_id": job_id,
                        "kind": job["kind"],
                        "target_id": job["target_id"],
                        "status": status,
                        "progress": job.get("progress_pct", 0.0),
                        "speed_mbps": job.get("speed_mbps"),
                        "detail": job.get("detail", ""),
                        "pid": job.get("pid"),
                    })
            if status == "completed":
                yield sse("done", {"job_id": job_id, "status": "completed", "progress": 100.0, "result": job.get("result") or {}})
                return
            if status == "cancelled":
                yield sse("cancelled", {"job_id": job_id, "status": "cancelled", "detail": job.get("detail", "Cancelled")})
                return
            if status in ("failed", "interrupted"):
                yield sse("error", {"job_id": job_id, "status": status, "message": job.get("error") or f"Job {status}."})
                return
            await asyncio.sleep(poll_interval)
