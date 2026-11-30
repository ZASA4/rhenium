"""Local model discovery for RHENIUM v1.0 (Ollama, MLX, RHENIUM-1, Video & Image engines)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

BUILTIN_MODELS: list[dict[str, Any]] = [
    {
        "id": "rhenium-1-core",
        "name": "RHENIUM-1 Core",
        "family": "rhenium",
        "category": "chat",
        "provider": "RHENIUM Local Engine",
        "ram_gb": 1.4,
        "context_window": 128000,
        "status": "ready",
        "license": "Apache 2.0",
        "description": "Balanced local assistant for bilingual EN/AR reasoning, synthesis, and architecture.",
        "capabilities": ["chat", "thinking", "citations", "code"],
    },
    {
        "id": "rhenium-1-reason",
        "name": "RHENIUM-1 Reason",
        "family": "rhenium",
        "category": "chat",
        "provider": "RHENIUM Local Engine",
        "ram_gb": 2.2,
        "context_window": 128000,
        "status": "ready",
        "license": "Apache 2.0",
        "description": "Deep multi-step structured reasoning with steerable thought chains.",
        "capabilities": ["chat", "thinking", "citations", "math"],
    },
    {
        "id": "rhenium-1-code",
        "name": "RHENIUM-1 Code",
        "family": "rhenium",
        "category": "chat",
        "provider": "RHENIUM Local Engine",
        "ram_gb": 1.8,
        "context_window": 128000,
        "status": "ready",
        "license": "Apache 2.0",
        "description": "Systems & full-stack code generation wired directly to the split-view Code Canvas.",
        "capabilities": ["chat", "thinking", "code", "diff"],
    },
    {
        "id": "ltx-video-2b",
        "name": "LTX-Video 2B",
        "family": "video",
        "category": "video",
        "provider": "RHENIUM-Video (Apache 2.0)",
        "ram_gb": 6.2,
        "context_window": 0,
        "status": "ready",
        "license": "Apache 2.0",
        "description": "Real-time distilled 2B DiT video generator optimized for Apple Silicon M3 Pro 18GB.",
        "capabilities": ["t2v", "i2v", "camera_control", "16:9", "9:16", "1:1"],
    },
    {
        "id": "wan2.1-t2v-1.3b",
        "name": "Wan2.1-T2V-1.3B",
        "family": "video",
        "category": "video",
        "provider": "RHENIUM-Video (Apache 2.0)",
        "ram_gb": 5.4,
        "context_window": 0,
        "status": "ready",
        "license": "Apache 2.0",
        "description": "Compact 1.3B text-to-video & temporal extension engine fitting comfortably in 18GB RAM.",
        "capabilities": ["t2v", "extend", "camera_control", "16:9", "9:16", "1:1"],
    },
    {
        "id": "flux-1-schnell-local",
        "name": "FLUX.1-schnell (Local)",
        "family": "image",
        "category": "image",
        "provider": "RHENIUM-Image (Apache 2.0)",
        "ram_gb": 4.8,
        "context_window": 0,
        "status": "ready",
        "license": "Apache 2.0",
        "description": "4-step fast local image synthesis for concepts, storyboards, and I2V anchor frames.",
        "capabilities": ["t2i", "16:9", "9:16", "1:1"],
    },
    {
        "id": "sdxl-turbo-local",
        "name": "SDXL-Turbo (Local)",
        "family": "image",
        "category": "image",
        "provider": "RHENIUM-Image (Open Rail)",
        "ram_gb": 3.4,
        "context_window": 0,
        "status": "ready",
        "license": "Stability Community",
        "description": "Lightweight local image generator for instant visual drafts.",
        "capabilities": ["t2i", "1:1", "16:9"],
    },
]


def _probe_ollama() -> list[dict[str, Any]]:
    discovered: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=0.75) as client:
            resp = client.get(f"{OLLAMA_BASE}/api/tags")
            if resp.status_code != 200:
                return []
            data = resp.json()
            for item in data.get("models", []):
                name = str(item.get("name", "")).strip()
                if not name:
                    continue
                size_bytes = int(item.get("size", 0) or 0)
                ram_gb = round(max(size_bytes / (1024 ** 3), 0.5) * 1.15, 1)
                discovered.append({
                    "id": f"ollama:{name}",
                    "name": name,
                    "family": "ollama",
                    "category": "chat",
                    "provider": "Ollama (Live Local)",
                    "ram_gb": ram_gb,
                    "context_window": 32768,
                    "status": "ollama-live",
                    "license": "Local",
                    "description": f"Live local Ollama model ({item.get('details', {}).get('parameter_size', 'quantized')}).",
                    "capabilities": ["chat", "thinking", "code"],
                })
    except Exception:
        return []
    return discovered


def _probe_mlx_cache() -> list[dict[str, Any]]:
    discovered: list[dict[str, Any]] = []
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if not hf_cache.is_dir():
        return []
    try:
        for entry in sorted(hf_cache.iterdir()):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            repo_id = entry.name[len("models--"):].replace("--", "/")
            low = repo_id.lower()
            if "mlx" not in low:
                continue
            discovered.append({
                "id": f"mlx:{repo_id}",
                "name": repo_id.split("/")[-1],
                "family": "mlx",
                "category": "chat",
                "provider": "MLX Cache (Apple Silicon)",
                "ram_gb": 4.2,
                "context_window": 32768,
                "status": "mlx-cached",
                "license": "Local",
                "description": f"Detected Apple Silicon MLX weights in local cache ({repo_id}).",
                "capabilities": ["chat", "thinking", "code"],
            })
            if len(discovered) >= 6:
                break
    except Exception:
        return []
    return discovered


def list_all_models() -> dict[str, Any]:
    ollama_models = _probe_ollama()
    mlx_models = _probe_mlx_cache()
    models = [*BUILTIN_MODELS, *ollama_models, *mlx_models]
    return {
        "models": models,
        "ollama_online": len(ollama_models) > 0,
        "mlx_count": len(mlx_models),
    }
