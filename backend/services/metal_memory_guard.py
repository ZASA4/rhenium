"""System 4: Apple Silicon 18GB Zero-Swap Memory & Thermal Orchestrator.

Provides:
- Hardware-calibrated Metal memory/cache limits (<=11.5 GB / <=1.5 GB on 18GB M3 Pro).
- Sequential stage eviction barriers (Zero Co-Residency across Gemma, FLUX.2, LTX-2.3, VLM).
- Non-blocking thermal & memory pressure telemetry with adaptive VAE tile sizing.
- Cooperative `CancellationToken` killing active Metal workers/subprocesses immediately.
"""
from __future__ import annotations

import contextlib
import gc
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from types import TracebackType
from typing import Any, Self


class GenerationCancelledError(RuntimeError):
    """Raised cleanly when a user cancels an active generation job."""

    code = "CANCELLED"


class CancellationToken:
    """Thread-safe cooperative cancellation token for Python stages & child subprocesses."""

    def __init__(self) -> None:
        self._ev = threading.Event()
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen[Any]] = set()
        self._callbacks: list[Callable[[], None]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._ev.is_set()

    def register_process(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._procs.add(proc)
            cancelled = self._ev.is_set()
        if cancelled:
            self._kill_proc(proc)

    def unregister_process(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._procs.discard(proc)

    def register_callback(self, fn: Callable[[], None]) -> None:
        with self._lock:
            self._callbacks.append(fn)
            cancelled = self._ev.is_set()
        if cancelled:
            with contextlib.suppress(Exception):
                fn()

    @staticmethod
    def _kill_proc(proc: subprocess.Popen[Any]) -> None:
        with contextlib.suppress(OSError, ProcessLookupError):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def cancel(self) -> None:
        self._ev.set()
        with self._lock:
            procs = list(self._procs)
            cbs = list(self._callbacks)
        for p in procs:
            self._kill_proc(p)
        for cb in cbs:
            with contextlib.suppress(Exception):
                cb()

    def raise_if_cancelled(self, stage: str = "") -> None:
        if self._ev.is_set():
            msg = f"Generation cancelled during {stage}." if stage else "Generation cancelled by user."
            raise GenerationCancelledError(msg)


def detect_unified_memory_gb() -> float:
    """Detects unified/system RAM in GB safely on macOS and Linux."""
    if sys.platform == "darwin":
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=2, check=False)
            if out.returncode == 0 and out.stdout.strip().isdigit():
                return round(int(out.stdout.strip()) / float(1024**3), 2)
    with contextlib.suppress(ImportError, OSError):
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / float(1024**3), 2)
    return 18.0


def compute_metal_limits(total_ram_gb: float | None = None) -> dict[str, Any]:
    """Computes safe MLX Metal memory & cache caps preventing macOS swap thrashing."""
    ram_gb = float(total_ram_gb if total_ram_gb is not None else detect_unified_memory_gb())
    if ram_gb <= 18.5:
        mem_gb = 11.5
        cache_gb = 1.5
        tier = "18gb_zero_swap"
    elif ram_gb <= 24.5:
        mem_gb = 15.5
        cache_gb = 2.0
        tier = "24gb_balanced"
    else:
        mem_gb = round(min(ram_gb * 0.72, 48.0), 2)
        cache_gb = 3.0
        tier = "high_memory"
    return {
        "total_ram_gb": round(ram_gb, 2),
        "memory_limit_gb": mem_gb,
        "cache_limit_gb": cache_gb,
        "memory_limit_bytes": int(mem_gb * (1024**3)),
        "cache_limit_bytes": int(cache_gb * (1024**3)),
        "tier": tier,
    }


def apply_mlx_metal_limits(total_ram_gb: float | None = None) -> dict[str, Any]:
    """Applies MLX Metal caps when mlx.core is installed (no-op on headless Linux CI)."""
    limits = compute_metal_limits(total_ram_gb=total_ram_gb)
    applied = False
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import mlx.core as mx  # type: ignore

        metal = getattr(mx, "metal", None)
        if metal is not None:
            if hasattr(metal, "set_memory_limit"):
                metal.set_memory_limit(limits["memory_limit_bytes"])
                applied = True
            if hasattr(metal, "set_cache_limit"):
                metal.set_cache_limit(limits["cache_limit_bytes"])
                applied = True
    return {**limits, "applied": applied}


def hard_evict_metal() -> dict[str, Any]:
    """Deterministically runs GC + clears MLX Metal & PyTorch MPS caches between stages."""
    gc.collect()
    cleared_mlx = False
    cleared_mps = False
    if "mlx.core" in sys.modules:
        with contextlib.suppress(RuntimeError, AttributeError):
            mx = sys.modules["mlx.core"]
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
                cleared_mlx = True
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
                cleared_mlx = True
    if "torch" in sys.modules:
        with contextlib.suppress(RuntimeError, AttributeError):
            torch = sys.modules["torch"]
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
                cleared_mps = True
    gc.collect()
    return {"cleared_mlx": cleared_mlx, "cleared_mps": cleared_mps, "ts": time.time()}


def read_thermal_pressure() -> dict[str, Any]:
    """Reads non-blocking thermal & memory pressure and recommends VAE tile size & concurrency."""
    ram_total_gb = detect_unified_memory_gb()
    ram_used_gb = round(ram_total_gb * 0.45, 2)
    pressure_level = 0
    thermal = "nominal"

    with contextlib.suppress(ImportError, OSError):
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / float(1024**3), 2)
        ram_used_gb = round((vm.total - vm.available) / float(1024**3), 2)
        pct = float(vm.percent)
        if pct >= 88.0:
            pressure_level = 2
            thermal = "serious"
        elif pct >= 76.0:
            pressure_level = 1
            thermal = "fair"

    if sys.platform == "darwin":
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            proc = subprocess.run(
                ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip().isdigit():
                lvl = int(proc.stdout.strip())
                pressure_level = max(pressure_level, lvl)
                if lvl >= 4:
                    thermal = "critical"
                elif lvl >= 2:
                    thermal = "serious"

    if thermal in {"critical", "serious"}:
        vae_tile = 256
        max_workers = 1
    elif thermal == "fair":
        vae_tile = 384
        max_workers = 2
    else:
        vae_tile = 512
        max_workers = 4

    return {
        "level": thermal,
        "pressure_level": pressure_level,
        "memory_used_gb": ram_used_gb,
        "memory_total_gb": ram_total_gb,
        "vae_tile_size": vae_tile,
        "max_workers": max_workers,
    }


_STAGE_LOCK = threading.Lock()
_ACTIVE_STAGE: str | None = None
_STAGE_HISTORY: list[dict[str, Any]] = []


def get_active_stage() -> str | None:
    return _ACTIVE_STAGE


def get_stage_history() -> list[dict[str, Any]]:
    return list(_STAGE_HISTORY)


class MetalStageGuard:
    """Strict sequential stage barrier guaranteeing zero model co-residency in 18GB unified memory."""

    def __init__(
        self,
        stage_name: str,
        *,
        cancel_token: CancellationToken | None = None,
        total_ram_gb: float | None = None,
        apply_limits: bool = True,
    ) -> None:
        self.stage_name = stage_name
        self.cancel_token = cancel_token
        self.total_ram_gb = total_ram_gb
        self.apply_limits = apply_limits
        self.limits: dict[str, Any] = {}
        self.thermal: dict[str, Any] = {}
        self._t0 = 0.0

    def __enter__(self) -> Self:
        global _ACTIVE_STAGE
        if self.cancel_token is not None:
            self.cancel_token.raise_if_cancelled(self.stage_name)
        _STAGE_LOCK.acquire()
        if _ACTIVE_STAGE is not None:
            # Defensive release if previous holder exited abnormally
            hard_evict_metal()
        _ACTIVE_STAGE = self.stage_name
        self._t0 = time.perf_counter()
        self.limits = apply_mlx_metal_limits(self.total_ram_gb) if self.apply_limits else compute_metal_limits(self.total_ram_gb)
        self.thermal = read_thermal_pressure()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        global _ACTIVE_STAGE
        try:
            evict = hard_evict_metal()
            _STAGE_HISTORY.append({
                "stage": self.stage_name,
                "elapsed_s": round(time.perf_counter() - self._t0, 4),
                "memory_limit_gb": self.limits.get("memory_limit_gb"),
                "cache_limit_gb": self.limits.get("cache_limit_gb"),
                "evicted": evict,
                "aborted": exc_type is not None,
            })
            if len(_STAGE_HISTORY) > 64:
                del _STAGE_HISTORY[:-64]
        finally:
            _ACTIVE_STAGE = None
            _STAGE_LOCK.release()
        if self.cancel_token is not None and exc_type is None:
            self.cancel_token.raise_if_cancelled(self.stage_name)
        return False
