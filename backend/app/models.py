"""Honest local model discovery for RHENIUM v1.0 (Live Ollama, local Apple MLX, real weight checks)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

import httpx

from . import paths

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


def _has_open_video_weights(keyword: str) -> bool:
    search_roots = [
        paths.WORKSPACE_ROOT / "models_weights",
        Path.home() / ".cache" / "huggingface" / "hub",
    ]
    kw = keyword.lower()
    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            for entry in root.iterdir():
                if kw in entry.name.lower():
                    return True
        except Exception:
            continue
    return False


def _probe_ollama() -> tuple[bool, list[dict[str, Any]]]:
    discovered: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=0.9) as client:
            resp = client.get(f"{OLLAMA_BASE}/api/tags")
            if resp.status_code != 200:
                return False, []
            data = resp.json()
            for item in data.get("models", []):
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                size_bytes = int(item.get("size", 0) or 0)
                size_gb = round(size_bytes / (1024 ** 3), 2) if size_bytes > 0 else 0.0
                details = item.get("details") or {}
                param_size = str(details.get("parameter_size") or "").strip()
                quant = str(details.get("quantization_level") or "").strip()
                meta_desc = " · ".join(p for p in (param_size, quant) if p) or "Local Ollama model"
                discovered.append({
                    "id": f"ollama:{name}",
                    "name": name,
                    "family": "ollama",
                    "category": "chat",
                    "provider": "Ollama (127.0.0.1:11434)",
                    "ram_gb": size_gb,
                    "size_bytes": size_bytes,
                    "parameter_size": param_size or None,
                    "quantization": quant or None,
                    "status": "live",
                    "weights_installed": True,
                    "license": "Local",
                    "description": meta_desc,
                    "capabilities": ["chat", "thinking", "code"],
                })
            return True, discovered
    except Exception:
        return False, []


def _probe_mlx_local() -> tuple[bool, list[dict[str, Any]]]:
    mlx_installed = importlib.util.find_spec("mlx_lm") is not None
    discovered: list[dict[str, Any]] = []
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if not hf_cache.is_dir():
        return mlx_installed, []
    try:
        for entry in sorted(hf_cache.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            repo_id = entry.name[len("models--"):].replace("--", "/")
            if "mlx" not in repo_id.lower():
                continue
            total_bytes = sum(
                f.stat().st_size for f in entry.rglob("*") if f.is_file()
            )
            discovered.append({
                "id": f"mlx:{repo_id}",
                "name": repo_id.split("/")[-1],
                "family": "mlx",
                "category": "chat",
                "provider": "Apple MLX (mlx_lm)" if mlx_installed else "HF MLX Cache (mlx_lm not installed)",
                "ram_gb": round(total_bytes / (1024 ** 3), 2),
                "size_bytes": total_bytes,
                "status": "live" if mlx_installed else "runtime-missing",
                "weights_installed": True,
                "license": "Local",
                "description": repo_id,
                "capabilities": ["chat", "thinking", "code"],
            })
            if len(discovered) >= 8:
                break
    except Exception:
        return mlx_installed, []
    return mlx_installed, discovered


def _media_engines() -> list[dict[str, Any]]:
    ltx_installed = _has_open_video_weights("ltx-video") or _has_open_video_weights("ltx_video")
    wan_installed = _has_open_video_weights("wan2.1") or _has_open_video_weights("wan-2.1")
    flux_installed = _has_open_video_weights("flux")

    return [
        {
            "id": "ltx-video-2b",
            "name": "LTX-Video 2B",
            "family": "video",
            "category": "video",
            "provider": "Open Weights (Apache 2.0)" if ltx_installed else "Procedural Test Fallback (Weights Not Installed)",
            "ram_gb": 6.2 if ltx_installed else 0.1,
            "status": "neural-ready" if ltx_installed else "procedural-fallback",
            "weights_installed": ltx_installed,
            "license": "Apache 2.0",
            "description": (
                "Local LTX-Video 2B weights detected."
                if ltx_installed
                else "Open weights not installed on disk; runs labeled local procedural ffmpeg test clip."
            ),
            "capabilities": ["t2v", "i2v", "camera_control", "16:9", "9:16", "1:1"],
        },
        {
            "id": "wan2.1-t2v-1.3b",
            "name": "Wan2.1-T2V-1.3B",
            "family": "video",
            "category": "video",
            "provider": "Open Weights (Apache 2.0)" if wan_installed else "Procedural Test Fallback (Weights Not Installed)",
            "ram_gb": 5.4 if wan_installed else 0.1,
            "status": "neural-ready" if wan_installed else "procedural-fallback",
            "weights_installed": wan_installed,
            "license": "Apache 2.0",
            "description": (
                "Local Wan2.1-T2V-1.3B weights detected."
                if wan_installed
                else "Open weights not installed on disk; runs labeled local procedural ffmpeg test clip."
            ),
            "capabilities": ["t2v", "extend", "camera_control", "16:9", "9:16", "1:1"],
        },
        {
            "id": "flux-1-schnell-local",
            "name": "FLUX.1-schnell (Local)",
            "family": "image",
            "category": "image",
            "provider": "Open Weights (Apache 2.0)" if flux_installed else "Procedural Test Fallback (Weights Not Installed)",
            "ram_gb": 4.8 if flux_installed else 0.1,
            "status": "neural-ready" if flux_installed else "procedural-fallback",
            "weights_installed": flux_installed,
            "license": "Apache 2.0",
            "description": (
                "Local FLUX.1-schnell weights detected."
                if flux_installed
                else "Open weights not installed on disk; generates labeled procedural test image."
            ),
            "capabilities": ["t2i", "16:9", "9:16", "1:1"],
        },
    ]


def list_all_models() -> dict[str, Any]:
    ollama_online, ollama_models = _probe_ollama()
    mlx_runtime, mlx_models = _probe_mlx_local()
    chat_models = [*ollama_models, *mlx_models]
    media_models = _media_engines()
    return {
        "models": [*chat_models, *media_models],
        "chat_models": chat_models,
        "ollama_online": ollama_online,
        "ollama_count": len(ollama_models),
        "mlx_runtime_installed": mlx_runtime,
        "mlx_count": len(mlx_models),
        "any_live_llm": any(m.get("status") == "live" for m in chat_models),
    }
