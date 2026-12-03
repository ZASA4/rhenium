"""Honest local model discovery for RHENIUM v1.0 (Live Ollama, local Apple MLX, real weight checks)."""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx



OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


_BRANDS = {"deepseek": "DeepSeek", "qwen": "Qwen", "llama": "Llama", "gemma": "Gemma", "mistral": "Mistral", "mixtral": "Mixtral",
           "phi": "Phi", "gpt": "GPT", "oss": "OSS", "r1": "R1", "smollm": "SmolLM", "codellama": "CodeLlama", "starcoder": "StarCoder",
           "granite": "Granite", "yi": "Yi", "glm": "GLM", "llava": "LLaVA", "mlx": "MLX", "it": "", "gguf": ""}
_PARAM_RE = re.compile(r"^(\d+(?:\.\d+)?)([bm])$", re.I)
_VERSION_RE = re.compile(r"^v\d+(?:\.\d+)*$", re.I)
_QUANT_RE = re.compile(r"^(?:(\d+)-?bit|q\d\w*|fp16|bf16|int\d+)$", re.I)


def format_model_name(raw: str) -> str:
    """'deepseek-coder-v2:16b' -> 'DeepSeek Coder v2 · 16B'. Never exposes runtime prefixes or repo owners."""
    name = raw.split("/")[-1]
    base, _, tag = name.partition(":")
    words: list[str] = []
    meta: list[str] = []
    for tok in [t for t in re.split(r"[-_\s]+", base) if t]:
        if _PARAM_RE.match(tok):
            meta.append(tok.upper())
        elif _QUANT_RE.match(tok):
            m = re.match(r"^(\d+)-?bit$", tok, re.I)
            meta.append(f"{m.group(1)}-bit" if m else tok.upper())
        elif _VERSION_RE.match(tok):
            words.append(tok.lower())
        elif tok.lower() in _BRANDS:
            if _BRANDS[tok.lower()]:
                words.append(_BRANDS[tok.lower()])
        else:
            words.append(tok if any(c.isupper() for c in tok[1:]) else tok.capitalize())
    for tok in [t for t in re.split(r"[-_\s]+", tag) if t and t.lower() not in {"latest"}]:
        if _PARAM_RE.match(tok):
            meta.append(tok.upper())
        elif _QUANT_RE.match(tok):
            meta.append(tok.upper())
    title = " ".join(words) or base
    return title + (" \u00b7 " + " \u00b7 ".join(dict.fromkeys(meta)) if meta else "")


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
                    "name": format_model_name(name),
                    "family": "ollama",
                    "category": "chat",
                    "provider": "Ollama",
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
                "name": format_model_name(repo_id),
                "family": "mlx",
                "category": "chat",
                "provider": "Apple MLX" if mlx_installed else "Apple MLX (runtime not installed)",
                "ram_gb": round(total_bytes / (1024 ** 3), 2),
                "size_bytes": total_bytes,
                "status": "live" if mlx_installed else "runtime-missing",
                "weights_installed": True,
                "license": "Local",
                "description": "Apple MLX model",
                "capabilities": ["chat", "thinking", "code"],
            })
            if len(discovered) >= 8:
                break
    except Exception:
        return mlx_installed, []
    return mlx_installed, discovered


def _media_engines() -> list[dict[str, Any]]:
    from . import video
    return video.catalog_status()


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


def _find_ollama_binary() -> str | None:
    found = shutil.which("ollama")
    if found:
        return found
    for candidate in (
        "/opt/homebrew/bin/ollama",
        "/usr/local/bin/ollama",
        "/Applications/Ollama.app/Contents/Resources/ollama",
    ):
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def start_or_refresh_local_models(wait_seconds: float = 1.5) -> dict[str, Any]:
    """Safely launch installed local `ollama serve` on loopback if offline, then rescan live models."""
    ollama_online, _ = _probe_ollama()
    binary = _find_ollama_binary()
    if ollama_online:
        return {
            **list_all_models(),
            "started": False,
            "already_running": True,
            "ollama_binary_found": binary is not None,
            "message": "Local model engine is online.",
        }
    if not binary:
        return {
            **list_all_models(),
            "started": False,
            "already_running": False,
            "ollama_binary_found": False,
            "message": "Ollama is not installed on this Mac yet.",
        }

    spawned = False
    try:
        env = {**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"}
        subprocess.Popen(
            [binary, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        spawned = True
    except OSError:
        spawned = False

    if spawned and wait_seconds > 0:
        deadline = time.monotonic() + min(wait_seconds, 4.0)
        while time.monotonic() < deadline:
            online, _ = _probe_ollama()
            if online:
                break
            time.sleep(0.2)

    state = list_all_models()
    return {
        **state,
        "started": bool(spawned and state["ollama_online"]),
        "already_running": False,
        "ollama_binary_found": True,
        "message": (
            "Started local Ollama engine."
            if state["ollama_online"]
            else "Attempted to start Ollama; engine is still warming up or has no models pulled."
        ),
    }
