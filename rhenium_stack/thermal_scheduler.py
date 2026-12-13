"""Die 0 — Active-Chat Thermal Preemption & Background Worker Governor."""
from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

from rhenium_stack.job_supervisor import JobSupervisor, pid_is_alive
from rhenium_stack.lut_gemm import get_thermal_and_rss

PREEMPTIBLE_JOB_KINDS: tuple[str, ...] = ("vocal_remove", "video_gen", "image_gen", "sleep_test")


def worker_nice_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Limits background worker BLAS/OpenMP threads to 2 so interactive LLM stays responsive."""
    env = dict(base_env if base_env is not None else os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    return env


def apply_background_nice(nice_delta: int = 12) -> int:
    """Applies low CPU priority inside background workers."""
    with contextlib.suppress(OSError, AttributeError):
        return os.nice(nice_delta)
    return 0


def check_thermal_pressure_and_preempt(vault_dir: Path | None = None) -> dict[str, Any]:
    """Immediately SIGSTOPs heavy background workers when macOS thermal pressure rises above nominal."""
    telem = get_thermal_and_rss()
    if telem.get("thermal_state") != "nominal":
        paused = pause_preemptible_workers(vault_dir=vault_dir)
        return {"preempted": True, "thermal_state": telem.get("thermal_state"), "paused_pids": paused}
    return {"preempted": False, "thermal_state": "nominal", "paused_pids": []}


def _send_signal_pg(pid: int, sig: int) -> bool:
    try:
        os.killpg(int(pid), sig)
        return True
    except ProcessLookupError:
        return False
    except OSError:
        try:
            os.kill(int(pid), sig)
            return True
        except OSError:
            return False


def pause_preemptible_workers(vault_dir: Path | None = None) -> list[int]:
    """Sends SIGSTOP to running background media/vocal jobs so active LLM chat gets clean thermal/RAM headroom."""
    supervisor = JobSupervisor(vault_dir=vault_dir)
    active = supervisor.list_active_jobs()
    paused: list[int] = []
    for job in active:
        if str(job.get("kind") or "") not in PREEMPTIBLE_JOB_KINDS:
            continue
        pid = job.get("pid")
        if pid and pid_is_alive(int(pid)) and _send_signal_pg(int(pid), signal.SIGSTOP):
            paused.append(int(pid))
    return paused


def resume_preempted_workers(pids: list[int], wait_nominal_sec: float = 1.5) -> dict[str, Any]:
    """Waits briefly for nominal thermal state, then sends SIGCONT to paused background workers."""
    if not pids:
        return {"resumed": [], "thermal_state": get_thermal_and_rss()["thermal_state"]}
    deadline = time.monotonic() + max(0.0, wait_nominal_sec)
    telem = get_thermal_and_rss()
    while telem.get("thermal_state") != "nominal" and time.monotonic() < deadline:
        time.sleep(0.15)
        telem = get_thermal_and_rss()

    resumed: list[int] = []
    for pid in pids:
        if pid_is_alive(pid) and _send_signal_pg(pid, signal.SIGCONT):
            resumed.append(pid)
    return {"resumed": resumed, "thermal_state": telem.get("thermal_state", "nominal")}


@contextmanager
def preempt_background_workers(vault_dir: Path | None = None) -> Iterator[dict[str, Any]]:
    """Sync context manager: SIGSTOP background workers during LLM turn, SIGCONT on exit."""
    paused = pause_preemptible_workers(vault_dir=vault_dir)
    try:
        yield {"paused_pids": paused}
    finally:
        resume_preempted_workers(paused)


@asynccontextmanager
async def async_preempt_background_workers(vault_dir: Path | None = None) -> AsyncIterator[dict[str, Any]]:
    """Async context manager: SIGSTOP background workers during streaming LLM turn, SIGCONT on exit."""
    paused = await asyncio.to_thread(pause_preemptible_workers, vault_dir)
    try:
        yield {"paused_pids": paused}
    finally:
        await asyncio.to_thread(resume_preempted_workers, paused)
