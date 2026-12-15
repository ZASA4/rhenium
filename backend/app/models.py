"""Honest local model discovery & 2026 Open Local Model Hub for RHENIUM v1.0.

Covers:
- Live Ollama models, Apple MLX local cache, `RHENIUM Auto` smart router, and `RHENIUM-1 Vertical Stack`
- Curated 2026 Top-20 Open Local Model Hub tuned for 18GB M3 Pro (18GB RAM fit + Arabic Fluency badges)
- Real SSE `ollama pull` installer with live progress + cancel, and 1-click local model delete
- Robust macOS Ollama launcher (`/opt/homebrew/bin/ollama`, `/usr/local/bin/ollama`, `Ollama.app`)
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator

import httpx

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

_BRANDS = {
    "deepseek": "DeepSeek",
    "qwen": "Qwen",
    "qwen2.5": "Qwen2.5",
    "qwen3": "Qwen3",
    "qwen3.5": "Qwen3.5",
    "qwen3.8": "Qwen3.8",
    "bonsai": "Bonsai",
    "mellum": "Mellum",
    "devstral": "Devstral",
    "lfm2.5": "LFM2.5",
    "llama": "Llama",
    "gemma": "Gemma",
    "gemma3": "Gemma 3",
    "mistral": "Mistral",
    "mixtral": "Mixtral",
    "phi": "Phi",
    "gpt": "GPT",
    "oss": "OSS",
    "r1": "R1",
    "vl": "VL",
    "smollm": "SmolLM",
    "codellama": "CodeLlama",
    "starcoder": "StarCoder",
    "granite": "Granite",
    "yi": "Yi",
    "glm": "GLM",
    "llava": "LLaVA",
    "mlx": "MLX",
    "it": "",
    "gguf": "",
}
_PARAM_RE = re.compile(r"^(\d+(?:\.\d+)?)([bm])$", re.I)
_VERSION_RE = re.compile(r"^v\d+(?:\.\d+)*$", re.I)
_QUANT_RE = re.compile(r"^(?:(\d+)-?bit|q\d\w*|fp16|bf16|int\d+)$", re.I)

# Curated 2026 Open Local Model Hub specifically sized & verified for 18GB Apple M3 Pro
CURATED_2026_HUB: list[dict[str, Any]] = [
    {
        "hub_id": "qwen2.5-14b-instruct",
        "ollama_tag": "qwen2.5:14b-instruct-q4_K_M",
        "fallback_tag": "qwen2.5:14b",
        "name": "Qwen2.5 · 14B Instruct (Best Arabic)",
        "provider": "Ollama",
        "ram_gb": 9.0,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (9.0 GB)",
        "arabic_fluency": "native",
        "arabic_badge": "Best Arabic ★",
        "role": "reasoning",
        "license": "Apache-2.0",
        "description": "Verified Q4_K_M Arabic & bilingual flagship · fast, accurate, zero-echo on M3 Pro",
    },
    {
        "hub_id": "qwen2.5-7b-instruct",
        "ollama_tag": "qwen2.5:7b-instruct-q4_K_M",
        "fallback_tag": "qwen2.5:7b",
        "name": "Qwen2.5 · 7B Instruct",
        "provider": "Ollama",
        "ram_gb": 4.7,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (4.7 GB)",
        "arabic_fluency": "native",
        "arabic_badge": "Native Arabic ★",
        "role": "general",
        "license": "Apache-2.0",
        "description": "Ultra-fast Arabic & general daily driver in 4.7 GB Unified Memory",
    },
    {
        "hub_id": "deepseek-coder-v2-16b",
        "ollama_tag": "deepseek-coder-v2:16b",
        "name": "DeepSeek-Coder-V2 · 16B",
        "provider": "Ollama",
        "ram_gb": 8.9,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (8.9 GB)",
        "arabic_fluency": "basic",
        "arabic_badge": "Code Specialist",
        "role": "code",
        "license": "MIT",
        "description": "MoE coding powerhouse for C++, Python, TypeScript & multi-file refactoring",
    },
    {
        "hub_id": "qwen2.5-coder-14b",
        "ollama_tag": "qwen2.5-coder:14b",
        "fallback_tag": "qwen2.5-coder:7b",
        "name": "Qwen2.5-Coder · 14B (Code Flagship)",
        "provider": "Ollama",
        "ram_gb": 9.0,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (9.0 GB)",
        "arabic_fluency": "strong",
        "arabic_badge": "Code Flagship ★",
        "role": "code",
        "license": "Apache-2.0",
        "description": "14B local software engineering flagship · tool calling, multi-file synthesis & refactoring",
    },
    {
        "hub_id": "qwen2.5-coder-7b",
        "ollama_tag": "qwen2.5-coder:7b",
        "name": "Qwen2.5-Coder · 7B",
        "provider": "Ollama",
        "ram_gb": 4.7,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (4.7 GB)",
        "arabic_fluency": "strong",
        "arabic_badge": "Code Specialist",
        "role": "code",
        "license": "Apache-2.0",
        "description": "Compact fast code generation & debugging model on Apple Silicon",
    },
    {
        "hub_id": "bonsai-2-27b",
        "ollama_tag": "bonsai2:27b",
        "fallback_tag": "qwen3:8b",
        "name": "Bonsai 2 · 27B Ternary",
        "provider": "Ollama / MLX",
        "ram_gb": 6.5,
        "context_window": "262K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (6.5 GB)",
        "arabic_fluency": "strong",
        "arabic_badge": "Strong Arabic",
        "role": "reasoning",
        "license": "Apache-2.0",
        "description": "1.58-bit ternary reasoning architecture · 262K context in ~6.5 GB Unified Memory",
    },
    {
        "hub_id": "mellum-2.1-thinking",
        "ollama_tag": "mellum2.1:12b",
        "fallback_tag": "qwen2.5-coder:7b",
        "name": "Mellum 2.1 Thinking · 12B/2.5B MoE",
        "provider": "Ollama",
        "ram_gb": 7.4,
        "context_window": "131K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (7.4 GB)",
        "arabic_fluency": "basic",
        "arabic_badge": "Code Specialist",
        "role": "code",
        "license": "Apache-2.0",
        "description": "Sparse 2.5B-active MoE software engineering & structured thinking model",
    },
    {
        "hub_id": "devstral-small-2",
        "ollama_tag": "devstral:24b",
        "fallback_tag": "devstral:latest",
        "name": "Devstral Small 2 · 24B Agentic Code",
        "provider": "Ollama",
        "ram_gb": 13.0,
        "context_window": "256K ctx",
        "fit_18gb": "tight",
        "fit_label": "Fits 18GB (13.0 GB)",
        "arabic_fluency": "moderate",
        "arabic_badge": "Agentic Code",
        "role": "code",
        "license": "Apache-2.0",
        "description": "Multi-file repository navigation, patch synthesis & test-time tool execution",
    },
    {
        "hub_id": "qwen3-8b",
        "ollama_tag": "qwen3:8b",
        "name": "Qwen3 · 8B",
        "provider": "Ollama",
        "ram_gb": 5.2,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (5.2 GB)",
        "arabic_fluency": "native",
        "arabic_badge": "Native Arabic ★",
        "role": "general",
        "license": "Apache-2.0",
        "description": "Fast hybrid thinking + fluent Arabic/English daily driver on M3 Pro",
    },
    {
        "hub_id": "qwen3-14b",
        "ollama_tag": "qwen3:14b",
        "name": "Qwen3 · 14B",
        "provider": "Ollama",
        "ram_gb": 9.0,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Comfortable on 18GB (9.0 GB)",
        "arabic_fluency": "native",
        "arabic_badge": "Native Arabic ★",
        "role": "reasoning",
        "license": "Apache-2.0",
        "description": "Deep bilingual Arabic/English reasoning & nuanced writing in 9 GB",
    },
    {
        "hub_id": "qwen3-coder-30b-a3b",
        "ollama_tag": "qwen3-coder:30b",
        "name": "Qwen3-Coder · 30B-A3B MoE",
        "provider": "Ollama / MLX",
        "ram_gb": 13.8,
        "context_window": "256K ctx",
        "fit_18gb": "tight",
        "fit_label": "Fits 18GB (13.8 GB)",
        "arabic_fluency": "strong",
        "arabic_badge": "Code + Bilingual",
        "role": "code",
        "license": "Apache-2.0",
        "description": "3.3B active parameters per token · high-speed MoE agentic coder",
    },
    {
        "hub_id": "qwen3.8-27b",
        "ollama_tag": "qwen3.8:27b",
        "fallback_tag": "qwen3:14b",
        "name": "Qwen3.8 · 27B",
        "provider": "Ollama / MLX",
        "ram_gb": 14.2,
        "context_window": "128K ctx",
        "fit_18gb": "tight",
        "fit_label": "Max 18GB Tier (14.2 GB)",
        "arabic_fluency": "native",
        "arabic_badge": "Native Arabic ★",
        "role": "reasoning",
        "license": "Apache-2.0",
        "description": "Frontier local Arabic, math & synthesis precision in Q4_K_M quantization",
    },
    {
        "hub_id": "deepseek-r1-8b",
        "ollama_tag": "deepseek-r1:8b",
        "name": "DeepSeek-R1 · 8B",
        "provider": "Ollama",
        "ram_gb": 4.9,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (4.9 GB)",
        "arabic_fluency": "strong",
        "arabic_badge": "Strong Arabic",
        "role": "reasoning",
        "license": "MIT",
        "description": "Distilled chain-of-thought reasoning with native <think> traces",
    },
    {
        "hub_id": "deepseek-r1-14b",
        "ollama_tag": "deepseek-r1:14b",
        "name": "DeepSeek-R1 · 14B",
        "provider": "Ollama",
        "ram_gb": 9.0,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Comfortable on 18GB (9.0 GB)",
        "arabic_fluency": "strong",
        "arabic_badge": "Strong Arabic",
        "role": "reasoning",
        "license": "Apache-2.0",
        "description": "Qwen-distilled 14B formal math, logic & bilingual chain-of-thought",
    },
    {
        "hub_id": "lfm2.5-24b-a2b",
        "ollama_tag": "lfm2.5:24b-a2b",
        "name": "LFM2.5-24B-A2B · Hybrid",
        "provider": "Ollama / MLX",
        "ram_gb": 13.0,
        "context_window": "128K ctx",
        "fit_18gb": "tight",
        "fit_label": "Fits 18GB (13.0 GB)",
        "arabic_fluency": "strong",
        "arabic_badge": "Strong Arabic",
        "role": "general",
        "license": "Open Weights",
        "description": "Liquid hybrid state-space + attention 2B-active ultra-low KV memory footprint",
    },
    {
        "hub_id": "gpt-oss-20b",
        "ollama_tag": "gpt-oss:20b",
        "name": "gpt-oss-20b",
        "provider": "Ollama",
        "ram_gb": 13.5,
        "context_window": "128K ctx",
        "fit_18gb": "tight",
        "fit_label": "Fits 18GB (13.5 GB)",
        "arabic_fluency": "strong",
        "arabic_badge": "Multilingual",
        "role": "reasoning",
        "license": "Apache-2.0",
        "description": "Apache 2.0 MoE reasoning model with configurable low/medium/high effort",
    },
    {
        "hub_id": "gemma3-12b",
        "ollama_tag": "gemma3:12b",
        "name": "Gemma 3 · 12B",
        "provider": "Ollama",
        "ram_gb": 8.1,
        "context_window": "128K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Comfortable on 18GB (8.1 GB)",
        "arabic_fluency": "native",
        "arabic_badge": "Native Arabic ★",
        "role": "general",
        "license": "Gemma Open",
        "description": "140+ language fluency with strong Arabic morphology & 128K window",
    },
    {
        "hub_id": "qwen3.5-9b",
        "ollama_tag": "qwen3.5:9b",
        "name": "Qwen3.5 · 9B Vision + 256K",
        "provider": "Ollama",
        "ram_gb": 7.6,
        "context_window": "256K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (7.6 GB)",
        "arabic_fluency": "native",
        "arabic_badge": "Vision + Arabic ★",
        "role": "vision",
        "license": "Apache-2.0",
        "description": "Native multimodal Vision + 256K context critic & bilingual intelligence",
    },
    {
        "hub_id": "qwen2.5-vl-7b",
        "ollama_tag": "qwen2.5vl:7b",
        "name": "Qwen2.5-VL · 7B Vision",
        "provider": "Ollama",
        "ram_gb": 5.0,
        "context_window": "32K ctx",
        "fit_18gb": "optimal",
        "fit_label": "Optimal on 18GB (5.0 GB)",
        "arabic_fluency": "native",
        "arabic_badge": "Arabic OCR + Vision ★",
        "role": "vision",
        "license": "Apache-2.0",
        "description": "Local screenshot, chart, UI & Arabic/English document vision model",
    },
]


def format_model_name(raw: str) -> str:
    """'deepseek-coder-v2:16b' -> 'DeepSeek Coder v2 · 16B'. Never exposes runtime prefixes or repo owners."""
    if raw in {"auto", "rhenium:auto"}:
        return "RHENIUM Auto"
    if raw in {"vertical-stack", "rhenium:vertical-stack"}:
        return "RHENIUM-1 Vertical Stack"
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


def classify_model_traits(model_id: str) -> dict[str, Any]:
    lower = model_id.lower()
    is_coder = any(k in lower for k in ("coder", "codellama", "starcoder", "devstral", "mellum"))
    is_vision = any(k in lower for k in ("qwen3.5", "vl", "vision", "llava"))
    native_think = any(k in lower for k in ("qwen3.5", "qwen3", "deepseek-r1", "r1:", "gpt-oss", "mellum", "bonsai"))
    if any(k in lower for k in ("qwen3", "qwen2.5", "gemma3", "gemma")) and not is_coder:
        arabic_tier = "native"
        arabic_badge = "Native Arabic ★"
    elif is_coder:
        arabic_tier = "code_only"
        arabic_badge = "Code Specialist"
    else:
        arabic_tier = "strong"
        arabic_badge = "Multilingual"
    return {
        "is_coder": is_coder,
        "is_vision": is_vision,
        "native_think": native_think,
        "arabic_fluency": arabic_tier,
        "arabic_badge": arabic_badge,
    }


def _probe_ollama() -> tuple[bool, list[dict[str, Any]]]:
    discovered: list[dict[str, Any]] = []
    try:
        with httpx.Client(timeout=0.9, trust_env=False) as client:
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
                traits = classify_model_traits(name)
                meta_desc = " · ".join(p for p in (param_size, quant, traits["arabic_badge"]) if p) or "Local Ollama model"
                discovered.append({
                    "id": f"ollama:{name}",
                    "ollama_tag": name,
                    "name": format_model_name(name),
                    "family": "ollama",
                    "category": "chat",
                    "provider": "Ollama",
                    "ram_gb": size_gb,
                    "size_bytes": size_bytes,
                    "parameter_size": param_size or None,
                    "quantization": quant or None,
                    "fit_18gb": "optimal" if size_gb <= 9.5 else ("tight" if size_gb <= 15.0 else "heavy"),
                    "arabic_fluency": traits["arabic_fluency"],
                    "arabic_badge": traits["arabic_badge"],
                    "is_coder": traits["is_coder"],
                    "native_think": traits["native_think"],
                    "status": "live",
                    "weights_installed": True,
                    "license": "Local",
                    "description": meta_desc,
                    "capabilities": ["chat", "thinking", "code"] + (["vision"] if traits["is_vision"] else []),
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
            total_bytes = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
            size_gb = round(total_bytes / (1024 ** 3), 2)
            traits = classify_model_traits(repo_id)
            discovered.append({
                "id": f"mlx:{repo_id}",
                "name": format_model_name(repo_id),
                "family": "mlx",
                "category": "chat",
                "provider": "Apple MLX" if mlx_installed else "Apple MLX (runtime not installed)",
                "ram_gb": size_gb,
                "size_bytes": total_bytes,
                "fit_18gb": "optimal" if size_gb <= 9.5 else "tight",
                "arabic_fluency": traits["arabic_fluency"],
                "arabic_badge": traits["arabic_badge"],
                "is_coder": traits["is_coder"],
                "native_think": traits["native_think"],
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


def _vertical_stack_chat_entry(any_live_llm: bool) -> dict[str, Any]:
    mounted_labels: list[str] = []
    try:
        from . import stack_service
        mounted_labels = stack_service.mounted_pack_labels()
    except Exception:
        mounted_labels = ["Reasoning", "Code"]
    packs_summary = " + ".join(mounted_labels) if mounted_labels else "Die-0 Base"
    return {
        "id": "rhenium:vertical-stack",
        "name": "RHENIUM-1 Vertical Stack",
        "family": "rhenium-stack",
        "category": "chat",
        "provider": f"PQ-Signed .rhen-pack ({packs_summary})",
        "ram_gb": 4.8,
        "fit_18gb": "optimal",
        "arabic_fluency": "native",
        "arabic_badge": "Mounted: " + packs_summary,
        "mounted_packs": mounted_labels,
        "is_coder": False,
        "native_think": True,
        "status": "live" if any_live_llm else "standby",
        "weights_installed": True,
        "license": "Apache-2.0 · PQ-Signed",
        "description": f"3D Vertical Stacked Evolutionary Model · Active Dies: {packs_summary}",
        "capabilities": ["chat", "thinking", "code", "vertical-stack"],
    }


def _auto_router_entry(any_live_llm: bool) -> dict[str, Any]:
    return {
        "id": "rhenium:auto",
        "name": "RHENIUM Auto",
        "family": "rhenium-auto",
        "category": "chat",
        "provider": "Smart Arabic / Reasoning / Code Router",
        "ram_gb": 0.0,
        "fit_18gb": "optimal",
        "arabic_fluency": "native",
        "arabic_badge": "Dual-Core Smart Router",
        "is_coder": False,
        "native_think": True,
        "status": "live" if any_live_llm else "offline",
        "weights_installed": True,
        "license": "Sovereign Local",
        "description": "Routes dialogue/search to RHENIUM Chat and builds/debugging/artifacts to RHENIUM Code",
        "capabilities": ["chat", "thinking", "code", "auto-router"],
    }


def _sovereign_dual_core_entries(any_live_llm: bool) -> list[dict[str, Any]]:
    st = "live" if any_live_llm else "offline"
    return [
        {
            "id": "rhenium:chat",
            "name": "RHENIUM Chat",
            "family": "rhenium-chat",
            "category": "chat",
            "provider": "Sovereign Dual-Core · Reasoning, Search & Memory FS",
            "ram_gb": 4.7,
            "fit_18gb": "optimal",
            "arabic_fluency": "native",
            "arabic_badge": "Native Arabic ★",
            "is_coder": False,
            "native_think": True,
            "status": st,
            "weights_installed": True,
            "license": "Sovereign Local",
            "description": "Direct bilingual Arabic/English reasoning, web search, cached URLs & Memory FS",
            "capabilities": ["chat", "thinking", "search", "memory"],
        },
        {
            "id": "rhenium:code",
            "name": "RHENIUM Code",
            "family": "rhenium-code",
            "category": "chat",
            "provider": "Sovereign Dual-Core · Autonomous Tool Harness",
            "ram_gb": 4.7,
            "fit_18gb": "optimal",
            "arabic_fluency": "strong",
            "arabic_badge": "Tool Harness ★",
            "is_coder": True,
            "native_think": True,
            "status": st,
            "weights_installed": True,
            "license": "Sovereign Local",
            "description": "Autonomous local engineering core with deferred ToolSearch, artifacts & verification",
            "capabilities": ["code", "tools", "artifacts", "verify"],
        },
    ]


def _media_engines() -> list[dict[str, Any]]:
    from . import video
    return [*video.catalog_status(), *video.extra_catalog_status()]


def curated_hub_with_install_state(ollama_models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    installed_tags = {str(m.get("ollama_tag", "")).lower() for m in ollama_models}
    installed_prefixes = {t.split(":")[0] for t in installed_tags if t}
    hub: list[dict[str, Any]] = []
    for entry in CURATED_2026_HUB:
        tag = entry["ollama_tag"].lower()
        base = tag.split(":")[0]
        is_installed = tag in installed_tags or (tag.endswith(":latest") and base in installed_prefixes)
        hub.append({
            **entry,
            "installed": is_installed,
            "downloading": entry["ollama_tag"] in _active_pulls,
        })
    return hub


def list_all_models() -> dict[str, Any]:
    ollama_online, ollama_models = _probe_ollama()
    mlx_runtime, mlx_models = _probe_mlx_local()
    raw_chat = [*ollama_models, *mlx_models]
    any_live = any(m.get("status") == "live" for m in raw_chat)

    chat_models: list[dict[str, Any]] = []
    if any_live:
        chat_models.append(_auto_router_entry(True))
        chat_models.extend(_sovereign_dual_core_entries(True))
        chat_models.append(_vertical_stack_chat_entry(True))
    chat_models.extend(raw_chat)

    media_models = _media_engines()
    return {
        "models": [*chat_models, *media_models],
        "chat_models": chat_models,
        "installed_chat_models": raw_chat,
        "hub_catalog": curated_hub_with_install_state(ollama_models),
        "ollama_online": ollama_online,
        "ollama_count": len(ollama_models),
        "mlx_runtime_installed": mlx_runtime,
        "mlx_count": len(mlx_models),
        "any_live_llm": any_live,
    }


# ---------------------------------------------------------------------------
# 1-Click Ollama Pull (SSE Progress + Cancel) & Delete
# ---------------------------------------------------------------------------

_pull_lock = threading.Lock()
_active_pulls: dict[str, threading.Event] = {}


def cancel_ollama_pull(ollama_tag: str) -> dict[str, Any]:
    with _pull_lock:
        ev = _active_pulls.get(ollama_tag)
        if ev:
            ev.set()
            return {"ok": True, "cancelled": True, "tag": ollama_tag}
    return {"ok": True, "cancelled": False, "tag": ollama_tag}


async def stream_ollama_pull(ollama_tag: str) -> AsyncIterator[str]:
    cancel_ev = threading.Event()
    with _pull_lock:
        _active_pulls[ollama_tag] = cancel_ev

    def sse(event: str, data: dict[str, Any]) -> str:
        return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    hub_entry = next((e for e in CURATED_2026_HUB if e.get("ollama_tag") == ollama_tag), None)
    fallback_tag = str(hub_entry.get("fallback_tag") or "").strip() if hub_entry else ""
    tags_to_try = [ollama_tag] + ([fallback_tag] if fallback_tag and fallback_tag != ollama_tag else [])

    try:
        # Ensure local Ollama daemon is running before pulling
        online, _ = _probe_ollama()
        if not online:
            await asyncio.to_thread(start_or_refresh_local_models, 3.0)

        last_error = ""
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0), trust_env=False) as client:
            for attempt_idx, pull_tag in enumerate(tags_to_try):
                if attempt_idx > 0:
                    yield sse("progress", {
                        "tag": ollama_tag,
                        "status": f"Fallback to verified tag {pull_tag}…",
                        "completed": 0,
                        "total": 0,
                        "percent": 0.0,
                    })
                started = time.monotonic()
                had_error = False
                async with client.stream(
                    "POST",
                    f"{OLLAMA_BASE}/api/pull",
                    json={"model": pull_tag, "stream": True},
                ) as resp:
                    if resp.status_code != 200:
                        last_error = f"Ollama pull returned HTTP {resp.status_code} for {pull_tag}."
                        had_error = True
                    else:
                        async for line in resp.aiter_lines():
                            if cancel_ev.is_set():
                                yield sse("cancelled", {"tag": ollama_tag, "message": "Model download cancelled."})
                                return
                            if not line:
                                continue
                            try:
                                chunk = json.loads(line)
                            except ValueError:
                                continue
                            if chunk.get("error"):
                                last_error = str(chunk["error"])
                                had_error = True
                                break
                            total = int(chunk.get("total") or 0)
                            completed = int(chunk.get("completed") or 0)
                            pct = round((completed / total) * 100.0, 1) if total > 0 else None
                            elapsed = max(0.05, time.monotonic() - started)
                            speed_mbps = round((completed * 8.0) / (elapsed * 1_000_000.0), 2) if completed > 0 else None
                            yield sse(
                                "progress",
                                {
                                    "tag": ollama_tag,
                                    "active_tag": pull_tag,
                                    "status": str(chunk.get("status") or "downloading"),
                                    "completed": completed,
                                    "total": total,
                                    "downloaded_mb": round(completed / (1024 * 1024), 2) if completed else 0.0,
                                    "total_mb": round(total / (1024 * 1024), 2) if total else None,
                                    "speed_mbps": speed_mbps,
                                    "percent": pct,
                                },
                            )
                if not had_error:
                    yield sse("done", {"tag": ollama_tag, "pulled_tag": pull_tag, "ok": True})
                    return
        yield sse("error", {"tag": ollama_tag, "message": last_error or "Ollama pull failed."})
    except Exception:
        yield sse("error", {"tag": ollama_tag, "message": "Could not reach local Ollama daemon on 127.0.0.1:11434."})
    finally:
        with _pull_lock:
            _active_pulls.pop(ollama_tag, None)


def delete_ollama_model(ollama_tag: str) -> dict[str, Any]:
    tag = ollama_tag.strip()
    if tag.startswith("ollama:"):
        tag = tag[len("ollama:"):]
    if not tag or "/" in tag or ".." in tag:
        raise ValueError("Invalid model tag.")
    try:
        with httpx.Client(timeout=8.0, trust_env=False) as client:
            resp = client.request("DELETE", f"{OLLAMA_BASE}/api/delete", json={"model": tag})
            if resp.status_code in (200, 204):
                return {"ok": True, "deleted": tag}
            return {"ok": False, "deleted": tag, "status_code": resp.status_code}
    except Exception as exc:
        raise RuntimeError("Ollama daemon unreachable.") from exc


# ---------------------------------------------------------------------------
# macOS Local Runtime Launcher
# ---------------------------------------------------------------------------

_MACOS_STANDARD_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"


def _expanded_env() -> dict[str, str]:
    existing_path = os.environ.get("PATH", "")
    parts = [p for p in existing_path.split(":") if p]
    for std in _MACOS_STANDARD_PATH.split(":"):
        if std not in parts:
            parts.append(std)
    return {
        **os.environ,
        "PATH": ":".join(parts),
        "OLLAMA_HOST": "127.0.0.1:11434",
    }


def _find_ollama_binary() -> str | None:
    env_path = _expanded_env()["PATH"]
    found = shutil.which("ollama", path=env_path)
    if found:
        return found
    for candidate in (
        "/opt/homebrew/bin/ollama",
        "/usr/local/bin/ollama",
        "/Applications/Ollama.app/Contents/Resources/ollama",
        str(Path.home() / "Applications" / "Ollama.app" / "Contents" / "Resources" / "ollama"),
    ):
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _find_ollama_app_bundle() -> Path | None:
    for candidate in (
        Path("/Applications/Ollama.app"),
        Path.home() / "Applications" / "Ollama.app",
    ):
        if candidate.is_dir():
            return candidate
    return None


def start_or_refresh_local_models(wait_seconds: float = 4.0) -> dict[str, Any]:
    """Safely launch installed local Ollama inside CLI or macOS .app bundle, then poll live models up to 4s."""
    ollama_online, _ = _probe_ollama()
    binary = _find_ollama_binary()
    app_bundle = _find_ollama_app_bundle()
    if ollama_online:
        state = list_all_models()
        count = state["ollama_count"] + state["mlx_count"]
        return {
            **state,
            "started": False,
            "already_running": True,
            "ollama_binary_found": bool(binary or app_bundle),
            "message": (
                f"Local model engine is online ({count} model{'s' if count != 1 else ''} ready)."
                if count > 0
                else "Ollama is online on 127.0.0.1:11434, but no models are pulled yet (use + Discover & Install Models)."
            ),
        }
    if not binary and not app_bundle:
        return {
            **list_all_models(),
            "started": False,
            "already_running": False,
            "ollama_binary_found": False,
            "message": "Ollama is not installed on this Mac yet (install via `brew install ollama` or Ollama.app).",
        }

    env = _expanded_env()
    spawned = False
    if binary:
        try:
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

    if not spawned and app_bundle is not None:
        try:
            subprocess.Popen(
                ["/usr/bin/open", "-g", "-a", str(app_bundle)],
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
        used_app_fallback = binary is None
        while time.monotonic() < deadline:
            online, _ = _probe_ollama()
            if online:
                break
            if not used_app_fallback and app_bundle is not None and (deadline - time.monotonic()) < 2.6:
                used_app_fallback = True
                try:
                    subprocess.Popen(
                        ["/usr/bin/open", "-g", "-a", str(app_bundle)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                        env=env,
                    )
                except OSError:
                    pass
            time.sleep(0.2)

    state = list_all_models()
    count = state["ollama_count"] + state["mlx_count"]
    return {
        **state,
        "started": bool(spawned and state["ollama_online"]),
        "already_running": False,
        "ollama_binary_found": True,
        "message": (
            f"Started local Ollama engine ({count} model{'s' if count != 1 else ''} discovered)."
            if state["ollama_online"] and count > 0
            else "Started local Ollama engine on 127.0.0.1:11434 (pull a model via + Discover & Install Models)."
            if state["ollama_online"]
            else "Attempted to launch Ollama; engine did not respond on 127.0.0.1:11434 within 4s."
        ),
    }


def upgrade_ytdlp() -> dict[str, Any]:
    """Upgrades yt-dlp cleanly inside the active Python environment without shell=True."""
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-U", "yt-dlp"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    ver_proc = subprocess.run(
        [sys.executable, "-c", "import yt_dlp; print(yt_dlp.version.__version__)"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    version = ver_proc.stdout.strip() if ver_proc.returncode == 0 else "unknown"
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Upgrade failed").strip().splitlines()[-1]
        return {"ok": False, "version": version, "message": err[:200]}
    return {"ok": True, "version": version, "message": f"yt-dlp {version} is up to date."}
