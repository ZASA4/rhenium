"""1-Click Sovereign Diagnostics & Live Hardware Benchmark Runner for RHENIUM v1.0."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

from backend.app import system
from rhenium_stack import atomic_model_store, provenance_seal
from rhenium_stack.ffmpeg_env import get_ffmpeg_bin, get_ffprobe_bin
from rhenium_stack.lut_gemm import run_lut_benchmark
from rhenium_stack.memory_governor import OLLAMA_BASE, OLLAMA_KEEP_ALIVE
from rhenium_stack.sovereign_models import RHENIUM_CHAT_MODEL, RHENIUM_CODE_MODEL


def _binary_version(bin_path: str | None) -> dict[str, Any]:
    if not bin_path:
        return {"available": False, "version": "missing"}
    try:
        proc = subprocess.run([bin_path, "-version"], capture_output=True, text=True, timeout=4, check=False)
        first = proc.stdout.splitlines()[0].strip() if proc.stdout else "installed"
        return {"available": proc.returncode == 0, "version": first[:120]}
    except (OSError, subprocess.SubprocessError):
        return {"available": False, "version": "error"}


def _ollama_profiles_status() -> dict[str, Any]:
    if os.environ.get("RHENIUM_HEADLESS") == "1":
        return {"online": False, "rhenium_code_ready": False, "rhenium_chat_ready": False, "tags": []}
    try:
        with httpx.Client(timeout=1.5, trust_env=False) as client:
            resp = client.get(f"{OLLAMA_BASE}/api/tags")
            if resp.status_code != 200:
                return {"online": False, "rhenium_code_ready": False, "rhenium_chat_ready": False, "tags": []}
            tags = [str(m.get("name") or "") for m in (resp.json().get("models") or []) if m.get("name")]
            return {
                "online": True,
                "rhenium_code_ready": RHENIUM_CODE_MODEL in tags,
                "rhenium_chat_ready": RHENIUM_CHAT_MODEL in tags,
                "tags": tags,
            }
    except (httpx.HTTPError, ValueError, OSError):
        return {"online": False, "rhenium_code_ready": False, "rhenium_chat_ready": False, "tags": []}


def run_sovereign_diagnostics(data_dir: Path | None = None) -> dict[str, Any]:
    """Executes live hardware, model readiness, LUT-GEMM v2, ML-DSA-65, and FFmpeg checks."""
    t0 = time.perf_counter()
    models_root = (data_dir / "models") if data_dir else atomic_model_store.default_models_root()
    sdxl_ready = atomic_model_store.is_model_ready("sdxl-turbo", models_root=models_root)
    htdemucs_ready = atomic_model_store.is_model_ready("htdemucs", models_root=models_root)
    ollama_info = _ollama_profiles_status()

    lut = run_lut_benchmark(shapes=((1024, 1024),), runs=4)
    lut_row = (lut.get("benchmarks") or [{}])[0]

    sample_bytes = b"RHENIUM-v1.0-SOVEREIGN-DIAGNOSTIC-PROBE"
    seal = provenance_seal.seal_artifact_bytes(
        sample_bytes,
        artifact_id="diag_probe",
        filename="diag.bin",
        media_kind="file",
        title="Diagnostics Probe",
    )
    verify_res = provenance_seal.verify_artifact_seal(sample_bytes, seal)

    telem = system.telemetry()
    return {
        "ok": True,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "models_ready": {
            "sdxl_turbo": sdxl_ready,
            "htdemucs": htdemucs_ready,
            "rhenium_code_v1": ollama_info["rhenium_code_ready"],
            "rhenium_chat_v1": ollama_info["rhenium_chat_ready"],
            "ollama_online": ollama_info["online"],
            "ollama_tags": ollama_info["tags"],
        },
        "lut_gemm_v2": {
            "backend": lut["parity"]["backend"],
            "parity_pass": bool(lut["parity"]["parity_pass"]),
            "compression_ratio": lut_row.get("compression_ratio", 16.0),
            "effective_gops": lut_row.get("effective_gops", 0.0),
            "effective_gbps": lut_row.get("effective_gbps", 0.0),
            "median_ms": lut_row.get("median_ms", 0.0),
        },
        "pqc_mldsa65": {
            "algorithm": seal["algorithm"],
            "valid": bool(verify_res["valid"]),
            "sign_ms": seal["sign_ms"],
            "verify_ms": verify_res["verify_ms"],
        },
        "media_toolchain": {
            "ffmpeg": _binary_version(get_ffmpeg_bin()),
            "ffprobe": _binary_version(get_ffprobe_bin()),
        },
        "telemetry": {
            "chip": telem["chip"],
            "ram_used_gb": telem["ram_used_gb"],
            "ram_total_gb": telem["ram_total_gb"],
            "free_memory_mb": telem["free_memory_mb"],
            "thermal_state": telem["thermal_state"],
            "resident_models": telem["resident_models"],
            "keep_alive": OLLAMA_KEEP_ALIVE,
        },
    }
