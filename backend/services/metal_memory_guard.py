"""System 4: Apple Silicon 18GB Zero-Swap Memory & Thermal Orchestrator.

Provides:
- Hardware-calibrated Metal memory/cache limits (<=11.5 GB / <=1.5 GB on 18GB M3 Pro).
- Sequential stage eviction barriers (Zero Co-Residency across Gemma, FLUX.2, LTX-2.3, VLM).
- Non-blocking thermal & memory pressure telemetry with adaptive VAE tile sizing.
- Cooperative `CancellationToken` killing active Metal workers/subprocesses immediately.
"""
from __future__ import annotations

import contextlib
import ctypes
import ctypes.util
import gc
import os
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


_THERMAL_ORDER: dict[str, int] = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "critical": 3,
}


def _map_darwin_notify_thermal(raw: int) -> tuple[str, int]:
    """Maps macOS `com.apple.system.thermalpressurelevel` values (0/10/20/30 or 0..3) to thermal levels."""
    val = int(raw)
    if val >= 30 or val == 3:
        return ("critical", 3)
    if val >= 20 or val == 2:
        return ("serious", 2)
    if val >= 10 or val == 1:
        return ("fair", 1)
    return ("nominal", 0)


def _read_darwin_notify_thermal() -> tuple[str, int, int] | None:
    """Queries live macOS Darwin `notify_get_state("com.apple.system.thermalpressurelevel")`."""
    if sys.platform != "darwin":
        return None
    with contextlib.suppress(OSError, AttributeError, ValueError):
        lib_path = ctypes.util.find_library("System") or "/usr/lib/libSystem.B.dylib"
        lib = ctypes.CDLL(lib_path)
        token = ctypes.c_int(0)
        rc_reg = lib.notify_register_check(
            b"com.apple.system.thermalpressurelevel",
            ctypes.byref(token),
        )
        if rc_reg != 0:
            return None
        try:
            state = ctypes.c_uint64(0)
            rc_get = lib.notify_get_state(token, ctypes.byref(state))
            if rc_get != 0:
                return None
            raw = int(state.value)
            level, rank = _map_darwin_notify_thermal(raw)
            return (level, rank, raw)
        finally:
            with contextlib.suppress(Exception):
                lib.notify_cancel(token)
    return None


def _read_nsprocessinfo_thermal() -> tuple[str, int, int] | None:
    """Queries live macOS `NSProcessInfo.processInfo.thermalState` via ctypes Objective-C runtime."""
    if sys.platform != "darwin":
        return None
    with contextlib.suppress(OSError, AttributeError, ValueError):
        objc_path = ctypes.util.find_library("objc") or "/usr/lib/libobjc.A.dylib"
        objc = ctypes.CDLL(objc_path)
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.objc_msgSend.restype = ctypes.c_void_p
        objc.objc_msgSend.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

        cls = objc.objc_getClass(b"NSProcessInfo")
        if not cls:
            return None
        pi = objc.objc_msgSend(cls, objc.sel_registerName(b"processInfo"))
        if not pi:
            return None
        objc.objc_msgSend.restype = ctypes.c_long
        raw = int(objc.objc_msgSend(pi, objc.sel_registerName(b"thermalState")))
        level_map = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}
        clamped = max(0, min(3, raw))
        return (level_map[clamped], clamped, raw)
    return None


def _read_darwin_thermal_state() -> tuple[str, int, str, int | None]:
    """Reads live Apple Silicon thermal pressure via Darwin notify API + NSProcessInfo."""
    if sys.platform != "darwin":
        return ("nominal", 0, "non_darwin", None)
    notify_res = _read_darwin_notify_thermal()
    ns_res = _read_nsprocessinfo_thermal()
    if notify_res is not None and ns_res is not None:
        if ns_res[1] > notify_res[1]:
            return (ns_res[0], ns_res[1], "nsprocessinfo", ns_res[2])
        return (notify_res[0], notify_res[1], "darwin_notify", notify_res[2])
    if notify_res is not None:
        return (notify_res[0], notify_res[1], "darwin_notify", notify_res[2])
    if ns_res is not None:
        return (ns_res[0], ns_res[1], "nsprocessinfo", ns_res[2])
    return ("nominal", 0, "darwin_fallback", None)


def _max_thermal_level(a: str, b: str) -> str:
    return a if _THERMAL_ORDER.get(a, 0) >= _THERMAL_ORDER.get(b, 0) else b


def apply_thermal_thread_caps(env: dict[str, str] | None = None, max_threads: int = 4) -> dict[str, str]:
    """Caps CPU BLAS/OpenMP threads during Metal inference so CPU+GPU heat do not stack."""
    target = os.environ if env is None else env
    cap = str(max(1, min(8, int(max_threads))))
    target["OMP_NUM_THREADS"] = cap
    target["VECLIB_MAXIMUM_THREADS"] = cap
    target["OPENBLAS_NUM_THREADS"] = cap
    return target


def read_thermal_pressure() -> dict[str, Any]:
    """Reads live macOS Darwin thermal state + memory pressure and recommends VAE tile size & cooldown."""
    ram_total_gb = detect_unified_memory_gb()
    ram_used_gb = round(ram_total_gb * 0.45, 2)
    pressure_level = 0
    mem_thermal = "nominal"

    with contextlib.suppress(ImportError, OSError):
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / float(1024**3), 2)
        ram_used_gb = round((vm.total - vm.available) / float(1024**3), 2)
        pct = float(vm.percent)
        if pct >= 88.0:
            pressure_level = 2
            mem_thermal = "serious"
        elif pct >= 76.0:
            pressure_level = 1
            mem_thermal = "fair"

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
                    mem_thermal = _max_thermal_level(mem_thermal, "critical")
                elif lvl >= 2:
                    mem_thermal = _max_thermal_level(mem_thermal, "serious")

    darwin_thermal, darwin_rank, thermal_source, darwin_raw = _read_darwin_thermal_state()
    thermal = _max_thermal_level(darwin_thermal, mem_thermal)
    pressure_level = max(pressure_level, darwin_rank)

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
        "thermal_source": thermal_source,
        "darwin_thermal_raw": darwin_raw,
        "memory_used_gb": ram_used_gb,
        "memory_total_gb": ram_total_gb,
        "vae_tile_size": vae_tile,
        "max_workers": max_workers,
    }


def thermal_cooldown_if_needed(*, headless_skip: bool = True) -> dict[str, Any]:
    """Applies Metal sync cooldown pacing when macOS thermal state is fair/serious/critical."""
    info = read_thermal_pressure()
    level = str(info.get("level") or "nominal")
    if headless_skip and os.environ.get("RHENIUM_HEADLESS") == "1":
        return {"level": level, "slept_s": 0.0, "cleared_cache": False}
    slept_s = 0.0
    cleared = False
    if level == "fair":
        time.sleep(0.15)
        slept_s = 0.15
    elif level in {"serious", "critical"}:
        hard_evict_metal()
        cleared = True
        time.sleep(0.40)
        slept_s = 0.40
    return {"level": level, "slept_s": slept_s, "cleared_cache": cleared}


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
