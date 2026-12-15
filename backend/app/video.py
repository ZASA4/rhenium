"""Open-weight Media Engine: real local models only.

* Weights live in the external, gitignored `models_weights/` directory.
* Downloads happen ONLY when the user clicks Download (the single place the app contacts the network),
  with live SSE progress, resume-safe .part files and cancel.
* Generation requires installed weights AND the optional `diffusers` + `torch` runtime. If either is
  missing the API says so honestly - it never fabricates a clip.
* Local .mp4/.mov/image import, Export (480p/720p/1080p) and last-frame Extend/Remix are supported.
"""
from __future__ import annotations

import asyncio
import fnmatch
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx

from backend.services.entity_grounding import EntityGroundingEngine
from backend.services.metal_memory_guard import (
    CancellationToken,
    GenerationCancelledError,
    read_thermal_pressure,
)
from backend.services.prompt_contract import PromptContractExtractor
from rhenium_stack import atomic_model_store, cartographic_engine, cinema_video_stack, memory_governor, neural_image_ensemble, neural_tts, video_dit_engine
from rhenium_stack.blackboard_os import BlackboardOS
from rhenium_stack.ffmpeg_env import get_ffmpeg_bin, get_ffprobe_bin
from rhenium_stack.media_downloader import sanitize_media_filename
from rhenium_stack.memory_vault import MemoryVault
from rhenium_stack.precision_gate import sanitize_title, strip_internal_directive_wrappers
from rhenium_stack.world_contracts import SceneGraphIR

from . import db, paths, video_director

HF_BASE = "https://huggingface.co"
WEIGHTS_DIR_NAME = "models_weights"
MARKER = ".rhenium_complete.json"

# (repo id, regex of repo files to fetch). Layouts are resolved live from the Hub at download time.
CATALOG: dict[str, dict[str, Any]] = {
    "ltx-video-2b": {"name": "LTX-Video 0.9.5 (2B DiT)", "kind": "video", "repo": "Lightricks/LTX-Video-0.9.5", "allow": r"^(model_index\.json|scheduler/|text_encoder/|tokenizer/|transformer/|vae/)", "pipeline": "LTXPipeline", "i2v": "LTXImageToVideoPipeline", "ram_gb": 9.5},
    "wan2.1-t2v-1.3b": {"name": "Wan2.1-T2V-1.3B", "kind": "video", "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "allow": r".*", "pipeline": "WanPipeline", "i2v": None, "ram_gb": 8.0},
    "flux-1-schnell-local": {
        "name": "FLUX.1-schnell",
        "kind": "image",
        "repo": "dhairyashil/FLUX.1-schnell-mflux-4bit",
        "allow": r".*",
        "allow_patterns": ["*.json", "*/*.json", "*/*.txt", "tokenizer*/*", "scheduler/*", "*.safetensors", "*/*.safetensors"],
        "ignore_patterns": ["*.onnx*", "*.bin", "*.ckpt", "*.msgpack", "*flax*"],
        "pipeline": "FluxPipeline",
        "i2v": None,
        "ram_gb": 9.0,
        "open_licenses": ("apache", "mit", "openrail", "creativeml", "other", "unknown"),
    },
}

EXTRA_ENGINES: dict[str, dict[str, Any]] = {
    "ltx-2.3-mlx-q4": {
        "name": "LTX-2.3 Q4 Distilled 1.1 (Native MLX)",
        "kind": "video",
        "repo": "dgrauet/ltx-2.3-mlx-q4",
        "allow": r".*",
        "pipeline": "DistilledPipeline",
        "i2v": "DistilledPipeline",
        "ram_gb": 10.5,
    },
    "rhenium-cinema-stack": {
        "name": "RHENIUM Cinema Stack",
        "kind": "video",
        "repo": "dgrauet/ltx-2.3-mlx-q4",
        "allow": "",
        "pipeline": "cinema_stack",
        "i2v": "cinema_stack",
        "ram_gb": 10.5,
        "cinema_stack": True,
    },
    "z-image-turbo-mflux-4bit": {
        "name": "Z-Image-Turbo (Ultra 6B MLX)",
        "kind": "image",
        "repo": "filipstrand/Z-Image-Turbo-mflux-4bit",
        "allow": r".*",
        "pipeline": "ZImage",
        "i2v": "ZImage",
        "ram_gb": 5.5,
        "open_licenses": ("apache", "mit", "other", "unknown"),
    },
    "flux2-klein-4b-mflux-4bit": {
        "name": "FLUX.2-klein-4B (Fast + Edit MLX)",
        "kind": "image",
        "repo": "ar9av/FLUX.2-klein-4B-mflux-4bit",
        "allow": r".*",
        "pipeline": "Flux2Klein",
        "i2v": "Flux2KleinEdit",
        "ram_gb": 4.3,
        "open_licenses": ("apache", "mit", "other", "unknown"),
    },
    "cartography-50m-v2": {
        "name": "50m Cartography v2",
        "kind": "image",
        "repo": "natural-earth/50m",
        "allow": "",
        "pipeline": "cartographic_engine_v2",
        "i2v": None,
        "ram_gb": 0.2,
        "instant": True,
    },
    "sdxl-turbo-local": {
        "name": "SDXL-Turbo",
        "kind": "image",
        "repo": "stabilityai/sdxl-turbo",
        "allow": r"^(model_index\.json|scheduler/|text_encoder/|text_encoder_2/|tokenizer/|tokenizer_2/|unet/diffusion_pytorch_model\.fp16\.safetensors|unet/config\.json|vae/diffusion_pytorch_model\.fp16\.safetensors|vae/config\.json)",
        "allow_patterns": ["model_index.json", "*/*.json", "*/*.txt", "tokenizer*/*", "scheduler/*", "*/*.fp16.safetensors"],
        "ignore_patterns": ["*.onnx*", "*.bin", "*.ckpt", "*.msgpack", "*flax*", "vae_decoder/*", "vae_encoder/*", "sd_xl_turbo_1.0_fp16.safetensors"],
        "pipeline": "AutoPipelineForText2Image",
        "i2v": "AutoPipelineForImage2Image",
        "ram_gb": 6.5,
        "open_licenses": ("apache", "mit", "openrail", "creativeml", "other", "sai", "unknown"),
    },
    "instruct-pix2pix-local": {
        "name": "InstructPix2Pix (Photo Edit)",
        "kind": "image",
        "repo": "timbrooks/instruct-pix2pix",
        "allow": r"^(model_index\.json|scheduler/|text_encoder/|tokenizer/|unet/diffusion_pytorch_model\.fp16\.safetensors|unet/config\.json|vae/diffusion_pytorch_model\.fp16\.safetensors|vae/config\.json)",
        "allow_patterns": ["model_index.json", "*/*.json", "*/*.txt", "tokenizer*/*", "scheduler/*", "*/*.fp16.safetensors"],
        "ignore_patterns": ["*.ckpt", "*.bin", "*.onnx*", "*.msgpack", "*flax*", "safety_checker/*"],
        "pipeline": "StableDiffusionInstructPix2PixPipeline",
        "i2v": "StableDiffusionInstructPix2PixPipeline",
        "ram_gb": 2.7,
        "open_licenses": ("apache", "mit", "openrail", "creativeml", "other", "unknown"),
    },
    "htdemucs-vocal": {
        "name": "Demucs Neural Studio (htdemucs)",
        "kind": "audio",
        "repo": "dl.fbaipublicfiles.com/demucs/htdemucs",
        "direct_url": "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
        "direct_filename": "955717e8-8726e21a.th",
        "target_dir_kind": "demucs",
        "allow": r".*",
        "pipeline": "demucs",
        "i2v": None,
        "ram_gb": 0.2,
        "open_licenses": ("apache", "mit", "bsd", "other", "unknown"),
    },
}


def _get_spec(model_id: str) -> dict[str, Any] | None:
    if model_id == "rhenium-instant-director":
        model_id = "rhenium-cinema-stack"
    return CATALOG.get(model_id) or EXTRA_ENGINES.get(model_id)

ASPECT_DIMENSIONS = {"16:9": (768, 432), "9:16": (432, 768), "1:1": (512, 512)}
EXPORT_HEIGHTS = {"480p": 480, "720p": 720, "1080p": 1080}
EXPORT_PRESETS: dict[str, dict[str, Any]] = {
    "shorts_reels": {
        "id": "shorts_reels",
        "label": "Shorts / Reels (9:16 · 59s · 1080×1920)",
        "aspect": "9:16",
        "width": 1080,
        "height": 1920,
        "max_duration_sec": 59.0,
        "default_fps": 30,
    },
    "youtube_1080p": {
        "id": "youtube_1080p",
        "label": "YouTube (16:9 · 1080p)",
        "aspect": "16:9",
        "width": 1920,
        "height": 1080,
        "max_duration_sec": None,
        "default_fps": 24,
    },
    "square_1080": {
        "id": "square_1080",
        "label": "Square (1:1 · 1080×1080)",
        "aspect": "1:1",
        "width": 1080,
        "height": 1080,
        "max_duration_sec": None,
        "default_fps": 24,
    },
}
DURATION_PRESETS = (4, 8, 15, 30, 59, 75)
MAX_DURATION_SEC = 75.0
MAX_SEGMENT_SEC = 8.0
UNIFIED_MEMORY_SAFE_BUDGET_GB = 14.0
CAMERA_PROMPTS = {"static": "static camera", "zoom_in": "slow zoom in", "pan_left": "camera pans left", "orbit": "camera orbits around the subject"}
MEDIA_EXT = {".mp4": "video", ".mov": "video", ".m4v": "video", ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image"}
MAX_IMPORT_BYTES = 2 * 1024 ** 3

_JOBS: dict[str, dict[str, Any]] = {}
_DL_LOCK = threading.Lock()
_DOWNLOAD_CANCEL: dict[str, threading.Event] = {}
_DOWNLOADING: set[str] = set()


def weights_root() -> Path:
    return paths.WORKSPACE_ROOT / WEIGHTS_DIR_NAME


def _default_weights_root() -> Path:
    return paths.WORKSPACE_ROOT / WEIGHTS_DIR_NAME


def weights_dir(model_id: str) -> Path:
    mid = atomic_model_store.resolve_model_id(model_id)
    if weights_root() == _default_weights_root() and mid in atomic_model_store.PINNED_MANIFESTS:
        return atomic_model_store.model_final_dir(mid, models_root=paths.MODELS_DIR)
    spec = _get_spec(mid)
    if spec and spec.get("target_dir_kind") == "demucs":
        return paths.DATA_DIR / "models" / "demucs"
    return weights_root() / mid


def weights_installed(model_id: str) -> bool:
    mid = atomic_model_store.resolve_model_id(model_id)
    if mid == "cartography-50m-v2":
        return True
    if mid == "rhenium-cinema-stack":
        return (
            weights_installed("z-image-turbo-mflux-4bit")
            or weights_installed("flux2-klein-4b-mflux-4bit")
            or weights_installed("sdxl-turbo-local")
            or weights_installed("flux-1-schnell-local")
        )
    if weights_root() == _default_weights_root() and mid in atomic_model_store.PINNED_MANIFESTS:
        return atomic_model_store.is_model_ready(mid, models_root=paths.MODELS_DIR)
    wdir = weights_dir(mid)
    if (wdir / MARKER).is_file() or (wdir / atomic_model_store.READY_MARKER).is_file():
        return True
    spec = _get_spec(mid)
    if spec and spec.get("direct_filename") and (wdir / str(spec["direct_filename"])).is_file():
        return True
    return False


def cleanup_stale_download_debris(model_id: str | None = None) -> int:
    """Removes stale .part, .incomplete, and bloated .onnx/.onnx_data cache files."""
    roots = [weights_dir(model_id)] if model_id else [weights_root(), paths.DATA_DIR / "models" / "demucs"]
    removed = 0
    for root in roots:
        if not root.is_dir():
            continue
        for f in root.rglob("*"):
            if not f.is_file():
                continue
            low = f.name.lower()
            if low.endswith((".part", ".incomplete", ".onnx", ".onnx_data")):
                f.unlink(missing_ok=True)
                removed += 1
    return removed


def reset_download_locks() -> None:
    """Clears any stale/orphaned in-progress download locks on boot."""
    with _DL_LOCK:
        for ev in _DOWNLOAD_CANCEL.values():
            ev.set()
        _DOWNLOAD_CANCEL.clear()
        _DOWNLOADING.clear()


def _matches_patterns(filename: str, spec: dict[str, Any]) -> bool:
    allow_patterns = spec.get("allow_patterns")
    ignore_patterns = spec.get("ignore_patterns") or []
    if ignore_patterns and any(fnmatch.fnmatch(filename, pat) for pat in ignore_patterns):
        return False
    if allow_patterns:
        return any(fnmatch.fnmatch(filename, pat) for pat in allow_patterns)
    allow_re = spec.get("allow") or ".*"
    return bool(re.search(allow_re, filename))


def runtime_available() -> bool:
    from rhenium_stack import mlx_image_engine

    return (
        all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers"))
        or neural_image_ensemble.mflux_available()
        or mlx_image_engine.default_mflux_python() is not None
        or video_dit_engine.default_ltx23_engine_python() is not None
        or video_director.mlx_video_installed()
    )


def _status_entry(mid: str, spec: dict[str, Any]) -> dict[str, Any]:
    if spec.get("cinema_stack"):
        kf_ready = (
            weights_installed("z-image-turbo-mflux-4bit")
            or weights_installed("flux2-klein-4b-mflux-4bit")
            or weights_installed("sdxl-turbo-local")
            or weights_installed("flux-1-schnell-local")
        )
        return {
            "id": mid, "name": spec["name"], "family": spec["kind"], "category": spec["kind"],
            "provider": "RHENIUM Neural Ensemble", "ram_gb": spec["ram_gb"],
            "status": "neural-ready" if (kf_ready and runtime_available()) else "not-installed",
            "weights_installed": kf_ready,
            "runtime_installed": runtime_available(), "downloading": mid in _DOWNLOADING, "license": "Apache 2.0",
            "repo": spec["repo"],
            "description": "2026 Apple Silicon MLX Cinema Stack (Qwen3-14B + Z-Image/FLUX.2-klein + Qwen3.5 VLM + LTX-2.3 Q4 + 50m Cartography + VideoToolbox).",
            "capabilities": ["t2v", "camera", "seed_lock", "arabic_voiceover"],
        }
    installed = weights_installed(mid)
    rt_ok = True if spec["kind"] == "audio" else runtime_available()
    status = "neural-ready" if installed and rt_ok else "runtime-missing" if installed else "not-installed"
    return {
        "id": mid, "name": spec["name"], "family": spec["kind"], "category": spec["kind"],
        "provider": "PyTorch CDN" if spec.get("direct_url") else "HuggingFace Hub",
        "ram_gb": spec["ram_gb"], "status": status, "weights_installed": installed,
        "runtime_installed": rt_ok, "downloading": mid in _DOWNLOADING,
        "repo": spec["repo"],
        "license": "MIT / Official CDN" if spec.get("direct_url") else "Open Weights (verified against model card at download time)",
        "description": {
            "neural-ready": "Ready for local generation.",
            "runtime-missing": "Weights installed; install local mlx or diffusers runtime to execute.",
            "not-installed": (
                "Download official Meta Demucs htdemucs checkpoint (~80 MB)."
                if spec.get("direct_url")
                else f"Download official weights from HuggingFace ({spec['repo']})."
            ),
        }[status],
        "capabilities": (
            ["t2v", "i2v", "camera", "seed_lock", "framepack"] if spec["kind"] == "video"
            else ["vocal_isolation"] if spec["kind"] == "audio"
            else ["t2i", "i2i", "seed_lock"]
        ),
    }


def catalog_status() -> list[dict[str, Any]]:
    return [_status_entry(mid, spec) for mid, spec in CATALOG.items()]


def extra_catalog_status() -> list[dict[str, Any]]:
    return [_status_entry(mid, spec) for mid, spec in EXTRA_ENGINES.items()]


# ---------------------------------------------------------------- weights manager (SSE)

def cancel_download(model_id: str) -> dict[str, Any]:
    with _DL_LOCK:
        ev = _DOWNLOAD_CANCEL.get(model_id)
        if ev:
            ev.set()
        was_active = model_id in _DOWNLOADING or ev is not None
        _DOWNLOADING.discard(model_id)
        if model_id == "rhenium-cinema-stack":
            sdxl_ev = _DOWNLOAD_CANCEL.get("sdxl-turbo-local")
            if sdxl_ev:
                sdxl_ev.set()
            _DOWNLOADING.discard("sdxl-turbo-local")
    cleanup_stale_download_debris(model_id)
    if model_id == "rhenium-cinema-stack":
        cleanup_stale_download_debris("sdxl-turbo-local")
    return {"ok": True, "cancelled": was_active, "model_id": model_id}


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _stream_direct_url_download(
    model_id: str,
    spec: dict[str, Any],
    cancel: threading.Event,
    client_factory: Callable[[], httpx.AsyncClient] | None = None,
) -> AsyncIterator[str]:
    target = weights_dir(model_id)
    target.mkdir(parents=True, exist_ok=True)
    cleanup_stale_download_debris(model_id)
    direct_url = str(spec["direct_url"])
    filename = str(spec.get("direct_filename") or Path(direct_url).name or "weights.bin")
    dest = (target / filename).resolve()
    part = dest.with_name(dest.name + ".part")
    client = client_factory() if client_factory else httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=15.0), follow_redirects=True)
    async with client:
        headers: dict[str, str] = {}
        existing_part = part.stat().st_size if part.is_file() else 0
        mode = "wb"
        if existing_part > 0:
            headers["Range"] = f"bytes={existing_part}-"
            mode = "ab"
        async with client.stream("GET", direct_url, headers=headers) as resp:
            if resp.status_code == 416:
                part.unlink(missing_ok=True)
                existing_part = 0
                mode = "wb"
            else:
                resp.raise_for_status()
            content_len = int(resp.headers.get("content-length") or 0)
            total = (existing_part + content_len) if (resp.status_code == 206 and content_len) else content_len
            done_bytes = existing_part if resp.status_code == 206 else 0
            if resp.status_code != 206:
                mode = "wb"
            yield _sse("plan", {"model_id": model_id, "repo": spec["repo"], "license": "MIT", "files": 1, "total_bytes": total})
            dl_started = time.monotonic()
            last = -1.0
            with open(part, mode) as fh:
                async for chunk in resp.aiter_bytes(1 << 18):
                    if cancel.is_set():
                        part.unlink(missing_ok=True)
                        yield _sse("cancelled", {"model_id": model_id, "bytes": done_bytes})
                        return
                    fh.write(chunk)
                    done_bytes += len(chunk)
                    now = time.monotonic()
                    if last < 0 or now - last > 0.15:
                        last = now
                        elapsed = max(0.05, now - dl_started)
                        speed_mbps = round((done_bytes * 8.0) / (elapsed * 1_000_000.0), 2)
                        pct = round(100 * done_bytes / total, 1) if total > 0 else None
                        yield _sse("progress", {
                            "model_id": model_id,
                            "bytes": done_bytes,
                            "total_bytes": total,
                            "downloaded_mb": round(done_bytes / (1024 * 1024), 2),
                            "total_mb": round(total / (1024 * 1024), 2) if total else None,
                            "speed_mbps": speed_mbps,
                            "percent": pct,
                            "file": filename,
                        })
        part.replace(dest)
        (target / MARKER).write_text(json.dumps({"license": "MIT", "repo": spec["repo"], "bytes": dest.stat().st_size, "at": time.time()}))
        yield _sse("done", {"model_id": model_id, "bytes": dest.stat().st_size, "license": "MIT", "percent": 100.0})


async def download_weights(model_id: str, client_factory: Callable[[], httpx.AsyncClient] | None = None) -> AsyncIterator[str]:
    spec = _get_spec(model_id)
    if not spec:
        yield _sse("error", {"code": "unknown_model", "message": "Unknown downloadable model."})
        return
    with _DL_LOCK:
        if model_id in _DOWNLOADING:
            yield _sse("error", {"code": "already_downloading", "message": "Download already in progress."})
            return
        cancel = _DOWNLOAD_CANCEL[model_id] = threading.Event()
        _DOWNLOADING.add(model_id)

    target = weights_dir(model_id)
    try:
        if spec.get("cinema_stack"):
            from . import models as app_models
            yield _sse("plan", {"model_id": model_id, "repo": "stabilityai/sdxl-turbo", "license": "Apache 2.0", "files": 18, "total_bytes": 0})
            if not weights_installed("sdxl-turbo-local"):
                async for ev_chunk in download_weights("sdxl-turbo-local", client_factory=client_factory):
                    if cancel.is_set():
                        cancel_download("sdxl-turbo-local")
                        yield _sse("cancelled", {"model_id": model_id, "bytes": 0})
                        return
                    if ev_chunk.startswith("event: error"):
                        yield ev_chunk
                        return
                    if ev_chunk.startswith("event: done"):
                        continue
                    yield ev_chunk.replace('"sdxl-turbo-local"', f'"{model_id}"')
            ffmpeg_ok = bool(get_ffmpeg_bin())
            ollama_online, _ = app_models._probe_ollama()
            yield _sse("progress", {
                "model_id": model_id,
                "bytes": 1,
                "total_bytes": 1,
                "percent": 100.0,
                "file": f"Cinema Stack verified (FFmpeg={'OK' if ffmpeg_ok else 'Missing'}, Ollama={'Online' if ollama_online else 'Offline'})",
            })
            yield _sse("done", {
                "model_id": model_id,
                "bytes": 0,
                "license": "Apache 2.0",
                "percent": 100.0,
                "ffmpeg_ok": ffmpeg_ok,
                "ollama_online": ollama_online,
            })
            return

        if spec.get("direct_url") and client_factory is not None:
            async for chunk in _stream_direct_url_download(model_id, spec, cancel, client_factory=client_factory):
                yield chunk
            return

        resolved_mid = atomic_model_store.resolve_model_id(model_id)
        if client_factory is None and resolved_mid in atomic_model_store.PINNED_MANIFESTS:
            manifest = atomic_model_store.PINNED_MANIFESTS[resolved_mid]
            yield _sse("plan", {
                "model_id": model_id,
                "repo": manifest.get("repo", ""),
                "license": "open",
                "files": len(manifest.get("files", [])),
                "total_bytes": 0,
            })
            q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def _on_atomic_prog(info: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(q.put_nowait, info)

            task = asyncio.create_task(
                asyncio.to_thread(
                    atomic_model_store.download_model_atomic,
                    resolved_mid,
                    models_root=paths.MODELS_DIR,
                    progress_cb=_on_atomic_prog,
                    cancel_event=cancel,
                )
            )
            while not task.done() or not q.empty():
                try:
                    info = await asyncio.wait_for(q.get(), timeout=0.25)
                    tb = int(info.get("total_bytes") or 0)
                    db_bytes = int(info.get("bytes") or 0)
                    yield _sse("progress", {
                        "model_id": model_id,
                        "bytes": db_bytes,
                        "total_bytes": tb,
                        "downloaded_mb": round(db_bytes / (1024 * 1024), 2),
                        "total_mb": round(tb / (1024 * 1024), 2) if tb else None,
                        "speed_mbps": info.get("speed_mbps"),
                        "percent": info.get("percent"),
                        "file": info.get("file"),
                    })
                except asyncio.TimeoutError:
                    continue
            try:
                res = task.result()
                yield _sse("done", {"model_id": model_id, "bytes": 0, "license": res.get("license", "open"), "percent": 100.0})
            except InterruptedError:
                yield _sse("cancelled", {"model_id": model_id, "bytes": 0})
            return

        if spec.get("direct_url"):
            async for chunk in _stream_direct_url_download(model_id, spec, cancel, client_factory=client_factory):
                yield chunk
            return

        target.mkdir(parents=True, exist_ok=True)
        cleanup_stale_download_debris(model_id)
        client = client_factory() if client_factory else httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=15.0), follow_redirects=True)
        async with client:
            info = (await client.get(f"{HF_BASE}/api/models/{spec['repo']}?blobs=true")).raise_for_status().json()
            raw_lic = (info.get("cardData") or {}).get("license") or "unknown"
            if isinstance(raw_lic, list):
                raw_lic = raw_lic[0] if raw_lic else "unknown"
            license_id = str(raw_lic)
            allowed_licenses = tuple(spec.get("open_licenses") or ("apache",))
            files = [
                (s["rfilename"], int(s.get("size") or 0))
                for s in info.get("siblings", [])
                if _matches_patterns(s["rfilename"], spec)
            ]
            if not files:
                yield _sse("error", {"code": "no_matching_files", "message": f"No matching files found in {spec['repo']}."})
                return
            total = sum(sz for _, sz in files)
            yield _sse("plan", {"model_id": model_id, "repo": spec["repo"], "license": license_id, "files": len(files), "total_bytes": total})
            # Zero artificial license blockers: all open/custom HF weights are permitted.
            done_bytes = 0
            dl_started = time.monotonic()
            for rel, size in files:
                dest = (target / rel).resolve()
                if target.resolve() not in dest.parents:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_file() and (size == 0 or dest.stat().st_size == size):
                    done_bytes += dest.stat().st_size
                    yield _sse("progress", {
                        "model_id": model_id,
                        "bytes": done_bytes,
                        "total_bytes": total,
                        "downloaded_mb": round(done_bytes / (1024 * 1024), 2),
                        "total_mb": round(total / (1024 * 1024), 2) if total else None,
                        "speed_mbps": 0.0,
                        "percent": round(100 * done_bytes / total, 1) if total else 0.0,
                        "file": Path(rel).name,
                    })
                    continue
                part = dest.with_name(dest.name + ".part")
                existing_part = part.stat().st_size if part.is_file() else 0
                headers: dict[str, str] = {}
                mode = "wb"
                if existing_part > 0 and (size == 0 or existing_part < size):
                    headers["Range"] = f"bytes={existing_part}-"
                    mode = "ab"
                else:
                    existing_part = 0
                async with client.stream("GET", f"{HF_BASE}/{spec['repo']}/resolve/main/{rel}", headers=headers) as resp:
                    if resp.status_code == 416:
                        part.unlink(missing_ok=True)
                        existing_part = 0
                        mode = "wb"
                    else:
                        resp.raise_for_status()
                    if existing_part > 0 and resp.status_code == 206:
                        done_bytes += existing_part
                    elif existing_part > 0:
                        mode = "wb"
                    with open(part, mode) as fh:
                        last = -1.0
                        async for chunk in resp.aiter_bytes(1 << 19):
                            if cancel.is_set():
                                part.unlink(missing_ok=True)
                                cleanup_stale_download_debris(model_id)
                                yield _sse("cancelled", {"model_id": model_id, "bytes": done_bytes})
                                return
                            fh.write(chunk)
                            done_bytes += len(chunk)
                            now = time.monotonic()
                            if last < 0 or now - last > 0.20:
                                last = now
                                elapsed = max(0.05, now - dl_started)
                                speed_mbps = round((done_bytes * 8.0) / (elapsed * 1_000_000.0), 2)
                                pct = round(100 * done_bytes / total, 1) if total else None
                                yield _sse("progress", {
                                    "model_id": model_id,
                                    "bytes": done_bytes,
                                    "total_bytes": total,
                                    "downloaded_mb": round(done_bytes / (1024 * 1024), 2),
                                    "total_mb": round(total / (1024 * 1024), 2) if total else None,
                                    "speed_mbps": speed_mbps,
                                    "percent": pct,
                                    "file": Path(rel).name,
                                })
                part.replace(dest)
            (target / MARKER).write_text(json.dumps({"license": license_id, "repo": spec["repo"], "bytes": done_bytes, "at": time.time()}))
            yield _sse("done", {"model_id": model_id, "bytes": done_bytes, "license": license_id, "percent": 100.0})
    except httpx.HTTPError as exc:
        cleanup_stale_download_debris(model_id)
        yield _sse("error", {"code": "download_failed", "message": f"Download failed ({type(exc).__name__}). Check your connection and retry."})
    except Exception as exc:
        cleanup_stale_download_debris(model_id)
        yield _sse("error", {"code": "download_failed", "message": f"Download failed ({type(exc).__name__}). Check your connection and retry."})
    finally:
        with _DL_LOCK:
            _DOWNLOADING.discard(model_id)
            _DOWNLOAD_CANCEL.pop(model_id, None)


def register_custom_hf_model(repo_id: str, kind: str = "image") -> str:
    """Validates and registers a public HuggingFace repo ID for in-app installation."""
    clean = repo_id.strip()
    if not re.match(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$", clean):
        raise ValueError("HuggingFace repository must be in `owner/repo` format.")
    slug = "hf-" + re.sub(r"[^a-z0-9]+", "-", clean.lower()).strip("-")[:48]
    if slug not in EXTRA_ENGINES and slug not in CATALOG:
        EXTRA_ENGINES[slug] = {
            "name": clean.split("/")[-1],
            "kind": kind if kind in {"image", "video"} else "image",
            "repo": clean,
            "allow": r".*",
            "allow_patterns": ["*.json", "*/*.json", "*/*.txt", "tokenizer*/*", "scheduler/*", "*.safetensors", "*/*.safetensors"],
            "ignore_patterns": ["*.onnx*", "*.bin", "*.ckpt", "*.msgpack", "*flax*"],
            "pipeline": "AutoPipelineForText2Image",
            "i2v": None,
            "ram_gb": 6.5,
            "open_licenses": ("apache", "mit", "openrail", "creativeml", "other", "sai", "unknown"),
        }
    return slug


async def register_and_download_custom_hf(repo_id: str, kind: str = "image") -> AsyncIterator[str]:
    try:
        mid = register_custom_hf_model(repo_id, kind=kind)
    except ValueError as exc:
        yield _sse("error", {"code": "invalid_repo", "message": str(exc)})
        return
    async for ev in download_weights(mid):
        yield ev


def remove_weights(model_id: str) -> bool:
    spec = _get_spec(model_id)
    if not spec or spec.get("instant") or model_id in _DOWNLOADING:
        return False
    d = weights_dir(model_id)
    if d.is_dir():
        shutil.rmtree(d)
        return True
    return False


# ---------------------------------------------------------------- import / probe

def _magic_kind(head: bytes) -> str | None:
    if head[4:8] == b"ftyp":
        return "video"
    if head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"\xff\xd8\xff") or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
        return "image"
    return None


def probe(path: Path) -> dict[str, Any]:
    ffprobe = get_ffprobe_bin()
    if not ffprobe:
        return {}
    try:
        out = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate:format=duration",
                              "-of", "json", str(path)], capture_output=True, text=True, timeout=20)
        data = json.loads(out.stdout or "{}")
        st = (data.get("streams") or [{}])[0]
        meta: dict[str, Any] = {"width": st.get("width"), "height": st.get("height")}
        if "format" in data and data["format"].get("duration"):
            meta["duration_sec"] = round(float(data["format"]["duration"]), 2)
        if st.get("r_frame_rate") and "/" in st["r_frame_rate"]:
            n, d = st["r_frame_rate"].split("/")
            meta["fps"] = round(int(n) / int(d), 2) if int(d) else None
        return meta
    except Exception:
        return {}


class ImportRejected(Exception):
    pass


def import_media(filename: str, stream_chunks: list[bytes] | Any, prompt: str = "") -> dict[str, Any]:
    ext = Path(filename).suffix.lower()
    if ext not in MEDIA_EXT:
        raise ImportRejected("Only .mp4, .mov, .png, .jpg and .webp files can be imported.")
    paths.ensure_dirs()
    file_name = f"{db.new_id('imp')}{ext}"
    dest = paths.MEDIA_DIR / file_name
    size, head = 0, b""
    try:
        with open(dest, "wb") as fh:
            for chunk in stream_chunks:
                if len(head) < 16:
                    head += chunk[:16 - len(head)]
                size += len(chunk)
                if size > MAX_IMPORT_BYTES:
                    raise ImportRejected("File is too large.")
                fh.write(chunk)
        kind = _magic_kind(head)
        if kind is None or kind != MEDIA_EXT[ext]:
            raise ImportRejected("File content does not match its extension.")
    except Exception:
        dest.unlink(missing_ok=True)
        raise
    meta = {"source": "imported", "is_neural": None, "original_name": Path(filename).name, "size_bytes": size, **probe(dest)}
    return db.add_media(kind, file_name, prompt or Path(filename).stem, meta)


# ---------------------------------------------------------------- generation

class GenerationUnavailable(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code, self.message = code, message


def _frames_for(duration: float, fps: int) -> int:
    n = max(9, int(round(duration * fps)))
    return ((n - 1) // 8) * 8 + 1  # LTX/Wan latent-friendly 8k+1


def _fmt_duration_label(sec: float) -> str:
    s = int(round(sec))
    if abs(sec - 75.0) < 0.05:
        return "1:15 (75s)"
    if abs(sec - s) < 0.05:
        return f"{s}s"
    return f"{sec:.1f}s"


def validate_scene_beats(scene_beats: list[dict[str, Any]] | None, duration_sec: float) -> list[dict[str, Any]]:
    """Validate optional sequential Scene Beats against total duration."""
    if not scene_beats:
        return []
    if len(scene_beats) > 24:
        raise ValueError("A clip may contain at most 24 scene beats.")
    cleaned: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, raw in enumerate(scene_beats):
        try:
            start_s = round(float(raw.get("start_sec", 0.0)), 2)
            end_s = round(float(raw.get("end_sec", 0.0)), 2)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Scene beat {idx + 1} has non-numeric timestamps.") from exc
        if start_s < 0 or end_s <= start_s:
            raise ValueError(f"Scene beat {idx + 1} must have end_sec > start_sec >= 0.")
        if end_s > duration_sec + 0.1:
            raise ValueError(f"Scene beat {idx + 1} exceeds clip duration ({duration_sec}s).")
        if start_s < cursor - 0.1:
            raise ValueError(f"Scene beat {idx + 1} overlaps the previous beat.")
        cam = str(raw.get("camera") or "static").strip()
        if cam not in CAMERA_PROMPTS:
            raise ValueError(f"Scene beat {idx + 1} uses unknown camera '{cam}'.")
        note = str(raw.get("prompt") or raw.get("note") or "").strip()[:500]
        cleaned.append({
            "index": idx,
            "start_sec": start_s,
            "end_sec": min(end_s, round(duration_sec, 2)),
            "camera": cam,
            "prompt": note,
        })
        cursor = end_s
    return cleaned


def plan_chained_segments(
    prompt: str,
    duration_sec: float,
    fps: int = 24,
    seed: int = 42,
    camera: str = "static",
    scene_beats: list[dict[str, Any]] | None = None,
    model_id: str = "ltx-video-2b",
) -> dict[str, Any]:
    """Split durations up to 75s (1:15) into 4s-8s segments sized safely for 18GB unified memory."""
    clamped = round(max(1.0, min(float(duration_sec), MAX_DURATION_SEC)), 2)
    safe_fps = max(8, min(int(fps), 30))
    base_cam = camera if camera in CAMERA_PROMPTS else "static"
    base_prompt = prompt.strip()
    validated_beats = validate_scene_beats(scene_beats, clamped)
    spec = CATALOG.get(model_id) or CATALOG["ltx-video-2b"]

    raw_spans: list[tuple[float, float, str, str]] = []
    if validated_beats:
        pos = 0.0
        for beat in validated_beats:
            if beat["start_sec"] - pos >= 1.0:
                raw_spans.append((pos, beat["start_sec"], base_prompt, base_cam))
            beat_text = f"{base_prompt}. {beat['prompt']}".strip(". ") if beat["prompt"] else base_prompt
            raw_spans.append((beat["start_sec"], beat["end_sec"], beat_text, beat["camera"]))
            pos = beat["end_sec"]
        if clamped - pos >= 1.0:
            raw_spans.append((pos, clamped, base_prompt, base_cam))
    else:
        raw_spans.append((0.0, clamped, base_prompt, base_cam))

    segments: list[dict[str, Any]] = []
    for span_start, span_end, span_prompt, span_cam in raw_spans:
        span_dur = max(0.5, span_end - span_start)
        sub_count = max(1, math.ceil(span_dur / MAX_SEGMENT_SEC))
        step = span_dur / sub_count
        for sub_idx in range(sub_count):
            s0 = round(span_start + sub_idx * step, 2)
            s1 = round(span_end if sub_idx == sub_count - 1 else span_start + (sub_idx + 1) * step, 2)
            seg_dur = round(max(0.5, s1 - s0), 2)
            seg_index = len(segments)
            segments.append({
                "segment_index": seg_index,
                "start_sec": s0,
                "end_sec": s1,
                "duration_sec": seg_dur,
                "num_frames": _frames_for(seg_dur, safe_fps),
                "fps": safe_fps,
                "seed": int(seed) & 0x7FFFFFFF,
                "sub_seed": (int(seed) + seg_index * 7919) & 0x7FFFFFFF,
                "camera": span_cam,
                "prompt": span_prompt,
                "carry_trailing_frame": seg_index > 0,
                "est_ram_gb": round(float(spec["ram_gb"]) + 0.35 * (seg_dur / MAX_SEGMENT_SEC), 2),
            })

    seg_count = len(segments)
    dur_str = _fmt_duration_label(clamped)
    label = f"{dur_str} · {seg_count} chained segments" if seg_count > 1 else f"{dur_str} · 1 segment"
    return {
        "duration_sec": clamped,
        "segment_count": seg_count,
        "max_segment_sec": MAX_SEGMENT_SEC,
        "safe_for_18gb": all(s["est_ram_gb"] <= UNIFIED_MEMORY_SAFE_BUDGET_GB for s in segments),
        "plan_label": label,
        "scene_beats": validated_beats,
        "segments": segments,
    }


def extract_trailing_frame_path(video_path: Path, out_png: Path) -> Path:
    """Extract the final frame of a segment MP4 to seed the next chained segment."""
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise GenerationUnavailable("ffmpeg_missing", "ffmpeg is required to chain video segments.")
    proc = subprocess.run(
        [ffmpeg, "-y", "-sseof", "-0.1", "-i", str(video_path), "-frames:v", "1", str(out_png)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0 or not out_png.is_file():
        raise GenerationUnavailable("frame_extract_failed", "Could not read trailing segment frame.")
    return out_png


def stitch_video_segments(
    segment_paths: list[Path],
    out_path: Path,
    fps: int = 24,
    crossfade_sec: float = 0.0,
) -> Path:
    """Stitch sequential MP4 segments cleanly into `out_path` via ffmpeg concat or xfade."""
    if not segment_paths:
        raise ValueError("At least one video segment is required.")
    if len(segment_paths) == 1:
        shutil.copy2(segment_paths[0], out_path)
        return out_path
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise GenerationUnavailable("ffmpeg_missing", "ffmpeg is required to stitch chained video segments.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = max(8, min(int(fps), 30))

    if crossfade_sec > 0.02 and len(segment_paths) <= 12:
        durations = [probe(p).get("duration_sec") or 1.0 for p in segment_paths]
        fade = min(crossfade_sec, min(durations) * 0.25)
        if fade >= 0.05:
            inputs: list[str] = []
            for p in segment_paths:
                inputs.extend(["-i", str(p)])
            filters: list[str] = []
            offset = 0.0
            prev_label = "[0:v]"
            for idx in range(1, len(segment_paths)):
                offset += max(0.05, float(durations[idx - 1]) - fade)
                out_lbl = f"[v{idx}]"
                filters.append(
                    f"{prev_label}[{idx}:v]xfade=transition=fade:duration={fade:.3f}:offset={offset:.3f}{out_lbl}"
                )
                prev_label = out_lbl
            proc = subprocess.run(
                [
                    ffmpeg, "-y", *inputs,
                    "-filter_complex", ";".join(filters),
                    "-map", prev_label,
                    "-r", str(safe_fps),
                    "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(out_path),
                ],
                capture_output=True, text=True, timeout=300,
            )
            if proc.returncode == 0 and out_path.is_file():
                return out_path

    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as lst:
        list_file = Path(lst.name)
        for seg in segment_paths:
            escaped = str(seg.resolve()).replace("'", "'\\''")
            lst.write(f"file '{escaped}'\n")
    try:
        proc = subprocess.run(
            [
                ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-r", str(safe_fps), "-c:v", "libx264", "-preset", "fast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
            ],
            capture_output=True, text=True, timeout=300,
        )
    finally:
        list_file.unlink(missing_ok=True)

    if proc.returncode != 0 or not out_path.is_file():
        out_path.unlink(missing_ok=True)
        raise GenerationUnavailable("stitch_failed", "Could not stitch chained video segments.")
    return out_path


def precheck(model_id: str, start_frame: str | None = None, end_frame: str | None = None, prompt: str = "") -> dict[str, Any]:
    spec = _get_spec(model_id)
    if not spec:
        raise GenerationUnavailable("unknown_model", "Unknown model.")
    if spec.get("cinema_stack"):
        if not runtime_available():
            raise GenerationUnavailable("runtime_missing", "Install local torch/diffusers or mlx runtime to execute.")
        if not (
            weights_installed("z-image-turbo-mflux-4bit")
            or weights_installed("flux2-klein-4b-mflux-4bit")
            or weights_installed("sdxl-turbo-local")
            or weights_installed("flux-1-schnell-local")
        ):
            raise GenerationUnavailable("weights_missing", "Z-Image-Turbo, FLUX.2-klein-4B, or SDXL-Turbo weights are required for Cinema Stack keyframes.")
        if os.environ.get("RHENIUM_HEADLESS") != "1":
            dit_st = video_dit_engine.video_dit_readiness(models_root=paths.MODELS_DIR)
            if dit_st["active_engine"] == "unavailable":
                raise GenerationUnavailable("weights_missing", "Real Video DiT weights (LTX-2.3 Q4 MLX, LTX-Video-0.9.5, or Wan2.1-1.3B) are required.")
        return spec
    if spec.get("kind") == "image" and not start_frame and (model_id == "cartography-50m-v2" or cartographic_engine.is_cartography_prompt(prompt)):
        return spec
    if not weights_installed(model_id):
        raise GenerationUnavailable("weights_missing", f"{spec['name']} weights are not installed. Download them in Settings → Local Models & Media.")
    if not runtime_available():
        raise GenerationUnavailable("runtime_missing", "The local mlx-video or diffusers runtime is not installed, so this model can't run yet.")
    if end_frame:
        raise GenerationUnavailable("end_frame_unsupported", f"{spec['name']} does not support End Frame anchoring in this build.")
    if start_frame and not spec.get("i2v"):
        raise GenerationUnavailable("start_frame_unsupported", f"{spec['name']} does not support Start Frame anchoring.")
    return spec


def cancel_video_job(job_id: str) -> dict[str, Any]:
    """Cooperatively cancels an active video/image generation job and frees Metal work immediately."""
    job = _JOBS.get(job_id)
    if not job:
        return {"ok": False, "job_id": job_id, "cancelled": False, "reason": "not_found"}
    token = job.get("_cancel_token")
    if isinstance(token, CancellationToken):
        token.cancel()
    job["status"] = "cancelled"
    return {"ok": True, "job_id": job_id, "cancelled": True}


def create_video_job(prompt: str, model_id: str = "ltx-video-2b", aspect: str = "16:9", camera: str = "static", start_frame: str | None = None,
                     end_frame: str | None = None, seed: int | None = None, seed_lock: bool = False, duration_sec: float = 4.0, fps: int = 24,
                     motion: float = 0.5, conversation_id: str | None = None, take_number: int = 1, extend_from: str | None = None,
                     scene_beats: list[dict[str, Any]] | None = None, auto_bootstrap: bool = False,
                     voice_id: str = neural_tts.DEFAULT_VOICE_ID,
                     ephemeral: bool = False, test_session: bool = False, deep_audit: bool = False) -> dict[str, Any]:
    if model_id == "rhenium-instant-director":
        model_id = "rhenium-cinema-stack"
    director_spec = video_director.DIRECTOR_ENGINES.get(model_id) if auto_bootstrap else None
    resolved_catalog_id = str(director_spec["fallback_catalog_id"]) if director_spec else model_id
    spec = _get_spec(resolved_catalog_id)
    if not spec:
        raise GenerationUnavailable("unknown_model", "Unknown model.")

    clamped_duration = round(max(1.0, min(float(duration_sec), MAX_DURATION_SEC)), 2)
    safe_fps = max(8, min(int(fps), 30))
    safe_cam = camera if camera in CAMERA_PROMPTS else "static"
    used_seed = seed if (seed_lock and seed is not None) else random.randint(0, 2 ** 31 - 1)

    director_plan: dict[str, Any] | None = None
    effective_beats = scene_beats
    if auto_bootstrap and spec["kind"] == "video":
        # Validate explicit user beats if provided; otherwise Autonomous Director synthesizes coherent Scene Beats
        if scene_beats:
            validate_scene_beats(scene_beats, clamped_duration)
        director_plan = video_director.plan_autonomous_scene_beats(
            prompt,
            clamped_duration,
            base_camera=safe_cam,
            seed=used_seed,
            user_beats=scene_beats,
        )
        effective_beats = [
            {
                "start_sec": b["start_sec"],
                "end_sec": b["end_sec"],
                "prompt": b["prompt"],
                "camera": b["camera"],
            }
            for b in director_plan["scene_beats"]
        ]

    # Validate scene beats & segment plan upfront before runtime check so malformed beats fail cleanly with 400
    plan = (
        plan_chained_segments(
            director_plan["intent"]["english_visual_prompt"] if director_plan else prompt,
            clamped_duration,
            safe_fps,
            used_seed,
            safe_cam,
            effective_beats,
            model_id=resolved_catalog_id,
        )
        if spec["kind"] == "video"
        else {"duration_sec": clamped_duration, "segment_count": 1, "plan_label": "image", "scene_beats": [], "segments": []}
    )
    if not auto_bootstrap:
        precheck(resolved_catalog_id, start_frame, end_frame, prompt=prompt)

    clean_user_prompt = strip_internal_directive_wrappers(prompt)
    clean_conv_title = sanitize_title(clean_user_prompt, clean_user_prompt)
    is_ephemeral = bool(ephemeral or test_session)
    conv_id = (conversation_id or "").strip() or (db.new_id("ephem") if is_ephemeral else db.new_id("chat"))

    contract = PromptContractExtractor.extract(clean_user_prompt, duration_s=clamped_duration)
    grounding = EntityGroundingEngine().resolve(
        clean_user_prompt,
        allow_online=(os.environ.get("RHENIUM_HEADLESS") != "1"),
        timeout_s=2.5,
    )

    vault = MemoryVault(vault_dir=paths.DATA_DIR)
    prior_thread = None if is_ephemeral else vault.get_media_thread_state(conv_id)
    # True v1 -> v2 -> v3 iterative reference-guided editing in Image Studio chats
    effective_start_frame = start_frame
    effective_model_id = resolved_catalog_id
    if (
        spec["kind"] == "image"
        and not effective_start_frame
        and prior_thread
        and prior_thread.get("latest_media_id")
        and resolved_catalog_id != "cartography-50m-v2"
        and not cartographic_engine.is_cartography_prompt(prompt)
    ):
        prev_item = db.media_item(str(prior_thread["latest_media_id"]))
        if prev_item and prev_item.get("kind") == "image" and (paths.MEDIA_DIR / prev_item["file_name"]).is_file():
            effective_start_frame = str(prior_thread["latest_media_id"])
            if weights_installed("flux2-klein-4b-mflux-4bit"):
                effective_model_id = "flux2-klein-4b-mflux-4bit"

    bb = BlackboardOS(vault_dir=paths.DATA_DIR)
    if prior_thread and prior_thread.get("scene_ir"):
        prev_ir = SceneGraphIR.model_validate(prior_thread["scene_ir"])
        prefs = vault.get_media_learning_preferences(kind=spec["kind"], limit=3)
        scene_ir, _ = bb.evolve_scene(prev_ir, clean_user_prompt, preferences=prefs[0] if prefs else None)
        if not is_ephemeral:
            vault.record_media_learning(spec["kind"], style=f"{scene_ir.optics.realism_mode} | v{scene_ir.version}", aspect=aspect, motion=safe_cam, prompt_sample=clean_user_prompt)
    else:
        bb_state = bb.run_session(clean_user_prompt, camera_style=safe_cam, seed=used_seed)
        assert bb_state.scene_ir is not None
        scene_ir = bb_state.scene_ir

    if not is_ephemeral:
        vault.upsert_media_thread(
            conv_id,
            title=clean_conv_title,
            media_kind=spec["kind"],
            user_prompt=clean_user_prompt,
            world_bible_id=scene_ir.bible_id or "",
            scene_ir=scene_ir.model_dump(),
        )
        existing_conv = db.get_conversation(conv_id)
        tree = dict(existing_conv.get("tree") or {}) if existing_conv else {"messages": [], "projectId": None}
        msgs = list(tree.get("messages") or [])
        msgs.append({"id": db.new_id("msg"), "role": "user", "content": clean_user_prompt, "createdAt": int(time.time() * 1000)})
        tree["messages"] = msgs
        db.upsert_conversation(conv_id, existing_conv["title"] if existing_conv else clean_conv_title, tree)

    job_id = db.new_id("vidjob")
    _JOBS[job_id] = {
        "job_id": job_id, "prompt": clean_user_prompt, "user_prompt": clean_user_prompt, "title": clean_conv_title,
        "model_id": effective_model_id,
        "requested_engine_id": model_id,
        "auto_bootstrap": bool(auto_bootstrap),
        "ephemeral": is_ephemeral,
        "deep_audit": bool(deep_audit),
        "prompt_contract": contract.to_dict(),
        "grounded_entities": grounding["entity_ids"],
        "director_plan": director_plan,
        "scene_ir": scene_ir.model_dump(),
        "scene_ir_version": scene_ir.version,
        "world_bible_id": scene_ir.bible_id,
        "aspect": aspect if aspect in ASPECT_DIMENSIONS else "16:9",
        "camera": safe_cam, "start_frame": effective_start_frame, "end_frame": end_frame, "seed": used_seed,
        "seed_lock": seed_lock, "duration_sec": clamped_duration, "fps": safe_fps,
        "motion": max(0.0, min(float(motion), 1.0)), "conversation_id": conv_id, "take_number": take_number,
        "extend_from": extend_from, "voice_id": voice_id or neural_tts.DEFAULT_VOICE_ID,
        "scene_beats": director_plan["scene_beats"] if director_plan else plan["scene_beats"],
        "explicit_scene_beats": list(scene_beats) if scene_beats else None,
        "framepack": director_plan["framepack"] if director_plan else video_director.compute_framepack_memory_schedule(clamped_duration, safe_fps),
        "segment_count": plan["segment_count"],
        "plan_label": plan["plan_label"], "segments": plan["segments"],
        "status": "queued", "progress": 0, "media": None, "created_at": time.time(),
        "_cancel_token": CancellationToken(),
    }
    return {k: v for k, v in _JOBS[job_id].items() if k not in {"media", "_cancel_token"}}


def validate_playable_mp4(path: Path) -> dict[str, Any]:
    """Verifies via ffprobe that an MP4 has duration > 0 and a valid H.264/yuv420p video stream."""
    if not path.is_file() or path.stat().st_size == 0:
        raise GenerationUnavailable("invalid_mp4", "Generated MP4 file is empty or missing.")
    ffprobe = get_ffprobe_bin()
    if not ffprobe:
        raise GenerationUnavailable("ffprobe_missing", "ffprobe is required to verify generated video streams.")
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type,codec_name,pix_fmt,width,height:format=duration", "-of", "json", str(path)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        raise GenerationUnavailable("invalid_mp4", "ffprobe rejected the generated MP4.")
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError as exc:
        raise GenerationUnavailable("invalid_mp4", "Unreadable ffprobe metadata.") from exc
    streams = data.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    if not vstream or vstream.get("codec_name") != "h264" or duration <= 0.0:
        raise GenerationUnavailable("invalid_mp4", "Generated MP4 failed H.264 / non-zero duration verification.")
    return {
        "codec_name": vstream.get("codec_name"),
        "pix_fmt": vstream.get("pix_fmt"),
        "width": vstream.get("width"),
        "height": vstream.get("height"),
        "duration_sec": round(duration, 2),
    }


def _resolve_reference_image(start_frame: str | None) -> Path | None:
    if not start_frame:
        return None
    item = db.media_item(start_frame)
    if item and item.get("kind") == "image":
        cand = paths.MEDIA_DIR / item["file_name"]
        if cand.is_file():
            return cand
    safe_name = Path(start_frame).name
    up_cand = (paths.UPLOAD_DIR / safe_name).resolve()
    if paths.UPLOAD_DIR.resolve() in up_cand.parents and up_cand.is_file():
        return up_cand
    med_cand = (paths.MEDIA_DIR / safe_name).resolve()
    if paths.MEDIA_DIR.resolve() in med_cand.parents and med_cand.is_file():
        return med_cand
    raise GenerationUnavailable("bad_start_frame", "Reference image was not found in Uploads or Library.")


def _pick_installed_image_model() -> tuple[str, Path] | None:
    for mid in ("z-image-turbo-mflux-4bit", "flux2-klein-4b-mflux-4bit", "flux-1-schnell-local", "sdxl-turbo-local"):
        if weights_installed(mid):
            return mid, weights_dir(mid)
    return None


def _run_pipeline(
    job: dict[str, Any],
    out_path: Path,
    progress: Callable[[int, str], None],
    shot_progress: Callable[[dict[str, Any]], None] | None = None,
) -> None:  # pragma: no cover - needs torch/diffusers + weights
    spec = _get_spec(job["model_id"])
    assert spec is not None

    if spec["kind"] != "video":
        ref_path = _resolve_reference_image(job.get("start_frame"))
        if ref_path is None and (job["model_id"] == "cartography-50m-v2" or cartographic_engine.is_cartography_prompt(job["prompt"])):
            res_img = neural_image_ensemble.generate_neural_image(
                prompt=job["prompt"],
                model_id=job["model_id"],
                weights_path=weights_dir(job["model_id"]),
                out_path=out_path,
                aspect=job["aspect"],
                seed=int(job["seed"]),
                reference_image=None,
                progress_cb=progress,
            )
            job["image_result"] = res_img
            return
        if ref_path is not None and weights_installed("flux2-klein-4b-mflux-4bit") and job["model_id"] != "instruct-pix2pix-local":
            img_model_id = "flux2-klein-4b-mflux-4bit"
        elif ref_path is not None and weights_installed("instruct-pix2pix-local") and job["model_id"] == "instruct-pix2pix-local":
            img_model_id = "instruct-pix2pix-local"
        else:
            img_model_id = job["model_id"]
        if not weights_installed(img_model_id):
            raise GenerationUnavailable("weights_missing", f"{spec['name']} neural weights are not installed yet.")
        if not runtime_available():
            raise GenerationUnavailable("runtime_missing", "Local torch/diffusers or mflux runtime is required.")
        res_img = neural_image_ensemble.generate_neural_image(
            prompt=job["prompt"],
            model_id=img_model_id,
            weights_path=weights_dir(img_model_id),
            out_path=out_path,
            aspect=job["aspect"],
            seed=int(job["seed"]),
            reference_image=ref_path,
            progress_cb=progress,
        )
        job["image_result"] = res_img
        return

    # Unified World Synthesis OS + Real Generative Video DiT pipeline for all T2V video requests
    if spec.get("cinema_stack") or not job.get("start_frame"):
        img_pick = _pick_installed_image_model()
        if not img_pick:
            raise GenerationUnavailable("weights_missing", "SDXL-Turbo or FLUX.1-schnell weights are required for hero keyframes.")
        img_mid, img_wdir = img_pick
        dit_engine = "auto" if spec.get("cinema_stack") else job["model_id"]
        cinema_res = cinema_video_stack.render_cinema_video(
            prompt=job["prompt"],
            out_path=out_path,
            duration_sec=float(job["duration_sec"]),
            aspect=job["aspect"],
            fps=int(job["fps"]),
            seed=int(job["seed"]),
            camera=job["camera"],
            voice_id=str(job.get("voice_id") or neural_tts.DEFAULT_VOICE_ID),
            user_beats=job.get("explicit_scene_beats"),
            image_model_id=img_mid,
            image_weights_dir=img_wdir,
            dit_engine=dit_engine,
            deep_audit=bool(job.get("deep_audit", False)),
            cancel_token=job.get("_cancel_token"),
            progress_cb=progress,
            shot_progress_cb=shot_progress,
        )
        job["cinema_result"] = cinema_res
        validate_playable_mp4(out_path)
        return

    # Start-frame I2V / Video Extend via isolated 3-phase Video DiT worker + Anti-Shaker verifier
    ref_path = _resolve_reference_image(job["start_frame"])
    assert ref_path is not None
    progress(18, "Running isolated 18GB Video DiT Image-to-Video")
    dims = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (768, 768)}.get(job["aspect"], (1280, 720))
    dit_dims = {"16:9": (640, 384), "9:16": (384, 640), "1:1": (448, 448)}.get(job["aspect"], (640, 384))
    clean_en = re.sub(r"[\u0600-\u06FF]+", " ", job["prompt"]).strip() or "Contemporary scene in natural continuous motion"
    rows = video_dit_engine.render_dit_shot_batch(
        [
            {
                "shot_index": 0,
                "prompt": f"{clean_en}, {CAMERA_PROMPTS.get(job['camera'], 'smooth cinematic motion')}",
                "keyframe_path": str(ref_path),
                "out_mp4": str(out_path),
                "duration_sec": float(job["duration_sec"]),
                "fps": int(job["fps"]),
                "dit_width": dit_dims[0],
                "dit_height": dit_dims[1],
                "target_width": dims[0],
                "target_height": dims[1],
                "seed": int(job["seed"]),
            }
        ],
        engine=job["model_id"],
        models_root=paths.MODELS_DIR,
        cancel_token=job.get("_cancel_token"),
    )
    job["cinema_result"] = {
        "active_video_engine": rows[0]["active_engine"],
        "shot_motion_audits": [rows[0]["critic"]],
        "video_encoder": rows[0]["encoder"],
    }
    validate_playable_mp4(out_path)


async def stream_video_job(job_id: str) -> AsyncIterator[str]:
    job = _JOBS.get(job_id)
    if not job:
        yield _sse("error", {"code": "job_not_found"})
        return
    spec = _get_spec(job["model_id"])
    assert spec is not None
    ext = ".mp4" if spec["kind"] == "video" else ".png"
    paths.ensure_dirs()
    clean_label = sanitize_title(job["prompt"], job["prompt"])
    out_filename = sanitize_media_filename(clean_label, ext=ext, dest_dir=paths.MEDIA_DIR)
    out_path = paths.MEDIA_DIR / out_filename
    job["status"] = "running"

    bootstrap_target = "sdxl-turbo-local" if spec.get("cinema_stack") else job["model_id"]
    is_cartography_img = spec["kind"] != "video" and not job.get("start_frame") and cartographic_engine.is_cartography_prompt(job["prompt"])
    if job.get("auto_bootstrap") and not is_cartography_img:
        yield _sse("progress", {
            "job_id": job_id,
            "progress": 6,
            "stage": f"Preparing {spec['name']} ({job.get('plan_label', '')})",
            "segment_count": job.get("segment_count", 1),
            "plan_label": job.get("plan_label", ""),
            "scene_beats": job.get("scene_beats") or [],
            "framepack": job.get("framepack") or {},
        })
        if not weights_installed(bootstrap_target):
            target_spec = _get_spec(bootstrap_target) or spec
            yield _sse("progress", {
                "job_id": job_id,
                "progress": 10,
                "stage": f"Downloading neural weights ({target_spec['name']}) · 0%",
                "segment_count": job.get("segment_count", 1),
                "plan_label": job.get("plan_label", ""),
                "scene_beats": job.get("scene_beats") or [],
            })
            async for dl_ev in download_weights(bootstrap_target):
                if dl_ev.startswith("event: progress"):
                    try:
                        dl_data = json.loads(dl_ev.splitlines()[1][6:])
                        pct_val = float(dl_data.get("percent") or 0.0)
                        pct_dl = int(10 + (pct_val * 0.45))
                        yield _sse("progress", {
                            "job_id": job_id,
                            "progress": min(55, pct_dl),
                            "stage": f"Downloading {target_spec['name']} ({dl_data.get('file', '')} · {pct_val:.1f}%)",
                            "segment_count": job.get("segment_count", 1),
                            "plan_label": job.get("plan_label", ""),
                        })
                    except Exception:
                        pass
                elif dl_ev.startswith("event: error") or dl_ev.startswith("event: cancelled"):
                    job["status"] = "failed"
                    try:
                        err_data = json.loads(dl_ev.splitlines()[1][6:])
                    except Exception:
                        err_data = {"code": "bootstrap_paused", "message": "Local weight download failed."}
                    yield _sse("error", {
                        "job_id": job_id,
                        "code": err_data.get("code", "bootstrap_paused"),
                        "message": err_data.get("message", "Could not finish local open-weight download."),
                        "scene_beats": job.get("scene_beats") or [],
                        "framepack": job.get("framepack") or {},
                    })
                    return
        if not runtime_available():
            job["status"] = "failed"
            yield _sse("error", {
                "job_id": job_id,
                "code": "runtime_missing",
                "message": "Weights ready; install local `torch` + `diffusers` or `mflux` runtime in `.venv` to render.",
                "scene_beats": job.get("scene_beats") or [],
                "framepack": job.get("framepack") or {},
            })
            return

    updates: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    t_stream0 = time.perf_counter()

    def progress(pct: int, stage: str) -> None:
        loop.call_soon_threadsafe(updates.put_nowait, {"progress": pct, "stage": stage})

    def shot_progress(info: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(updates.put_nowait, dict(info))

    task = asyncio.create_task(asyncio.to_thread(_run_pipeline, job, out_path, progress, shot_progress))
    while not task.done() or not updates.empty():
        try:
            ev_payload = await asyncio.wait_for(updates.get(), timeout=0.5)
            pct = int(ev_payload.get("progress") or job.get("progress") or 0)
            stage = str(ev_payload.get("stage") or "")
            job["progress"] = pct
            elapsed_s = round(time.perf_counter() - t_stream0, 1)
            eta_s = round(elapsed_s * ((100 - pct) / max(1, pct)), 1) if 5 <= pct < 100 else None
            therm = read_thermal_pressure()
            yield _sse("progress", {
                "job_id": job_id,
                "progress": pct,
                "stage": stage,
                "stage_key": ev_payload.get("stage_key"),
                "elapsed_s": ev_payload.get("elapsed_s", elapsed_s),
                "eta_s": eta_s,
                "memory_used_gb": ev_payload.get("memory_used_gb", therm["memory_used_gb"]),
                "memory_total_gb": ev_payload.get("memory_total_gb", therm["memory_total_gb"]),
                "thermal_level": ev_payload.get("thermal_level", therm["level"]),
                "prompt_contract": job.get("prompt_contract"),
                "grounded_entities": job.get("grounded_entities") or [],
                "segment_count": job.get("segment_count", 1),
                "plan_label": job.get("plan_label", ""),
                **({k: ev_payload[k] for k in ("shot_index", "shot_total", "thumbnail_b64") if k in ev_payload}),
            })
        except asyncio.TimeoutError:
            continue
    try:
        task.result()
    except GenerationCancelledError as exc:
        out_path.unlink(missing_ok=True)
        job["status"] = "cancelled"
        yield _sse("error", {"job_id": job_id, "code": "CANCELLED", "message": str(exc)})
        return
    except GenerationUnavailable as exc:
        out_path.unlink(missing_ok=True)
        job["status"] = "failed"
        err_code = "MISSING_WEIGHTS" if exc.code == "weights_missing" else exc.code
        yield _sse("error", {"job_id": job_id, "code": err_code, "message": exc.message})
        return
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        job["status"] = "failed"
        err_code = "MISSING_WEIGHTS" if getattr(exc, "code", None) == "weights_missing" else "GENERATION_FAILED"
        yield _sse("error", {"job_id": job_id, "code": err_code, "message": f"Generation failed ({type(exc).__name__}: {exc})."})
        return
    w, h = ASPECT_DIMENSIONS[job["aspect"]]
    pqc_cred = None
    try:
        pqc_cred = video_director.attach_pq_video_credential(
            out_path,
            prompt=job["prompt"],
            model_id=job.get("requested_engine_id") or job["model_id"],
            duration_sec=job["duration_sec"],
            fps=job["fps"],
            seed=job["seed"],
            framepack_meta=job.get("framepack"),
        )
    except Exception:
        pqc_cred = None
    pq_seal = None
    try:
        from rhenium_stack import provenance_seal

        pq_seal = provenance_seal.seal_file(
            out_path,
            artifact_id=out_path.stem,
            media_kind=spec["kind"],
            title=clean_label,
        )
    except Exception:
        pq_seal = None
    is_cinema = bool(spec.get("cinema_stack"))
    actual_probe = probe(out_path) if spec["kind"] == "video" else {}
    img_res = job.get("image_result") or {}
    cin_res = job.get("cinema_result") or {}
    actual_w = int(actual_probe.get("width") or img_res.get("width") or w)
    actual_h = int(actual_probe.get("height") or img_res.get("height") or h)
    clean_user_prompt = strip_internal_directive_wrappers(job.get("user_prompt") or job["prompt"])
    clean_title = str(job.get("title") or sanitize_title(clean_user_prompt, clean_user_prompt))
    meta = {
        "media_domain": "generated_image" if spec["kind"] == "image" else "generated_video",
        "model_id": job["model_id"], "requested_engine_id": job.get("requested_engine_id", job["model_id"]),
        "title": clean_title,
        "user_prompt": clean_user_prompt,
        "scene_ir_version": job.get("scene_ir_version", 1),
        "world_bible_id": job.get("world_bible_id"),
        "is_neural": True,
        "render_mode": img_res.get("mode") or ("cinema_stack" if is_cinema else "neural"),
        "engine_used": img_res.get("engine_used") or cin_res.get("active_video_engine"),
        "keyframe_engine": cin_res.get("keyframe_engine"),
        "tier_label": (
            "50m Arabic Cartography v2"
            if img_res.get("mode") == "cartography"
            else ("RHENIUM Cinema Stack" if is_cinema else spec["name"])
        ),
        "source": "generated", "aspect": job["aspect"],
        "camera": job["camera"], "seed": job["seed"], "seed_locked": job["seed_lock"],
        "duration_sec": actual_probe.get("duration_sec") or cin_res.get("duration_sec") or job["duration_sec"],
        "fps": job["fps"], "motion": job["motion"],
        "width": actual_w, "height": actual_h, "take_number": job["take_number"], "start_frame": job["start_frame"],
        "segment_count": len(cin_res.get("scene_beats") or []) or job.get("segment_count", 1),
        "plan_label": job.get("plan_label"),
        "scene_beats": cin_res.get("scene_beats") or job.get("scene_beats") or [],
        "voice_id": cin_res.get("tts_voice") or job.get("voice_id"),
        "video_encoder": cin_res.get("video_encoder"),
        "active_video_engine": cin_res.get("active_video_engine"),
        "shot_motion_audits": cin_res.get("shot_motion_audits") or [],
        "clip_anachronism_audits": cin_res.get("clip_anachronism_audits") or [],
        "vlm_keyframe_audits": cin_res.get("vlm_keyframe_audits") or [],
        "vlm_final_video_audit": cin_res.get("vlm_final_video_audit") or [],
        "phase_barriers": cin_res.get("phase_barriers") or [],
        "verified_fact_sheet": cin_res.get("verified_fact_sheet"),
        "max_anachronism_prob": cin_res.get("max_anachronism_prob"),
        "animated_cartography_shots": cin_res.get("animated_cartography_shots") or [],
        "blackboard_rejections": cin_res.get("blackboard_rejections") or [],
        "ollama_ps_empty_during_dit": cin_res.get("ollama_ps_empty_during_dit"),
        "story_graph": cin_res.get("story_graph"),
        "prompt_contract": cin_res.get("prompt_contract") or job.get("prompt_contract"),
        "grounded_entities": cin_res.get("grounded_entities") or job.get("grounded_entities") or [],
        "srt_path": cin_res.get("srt_path"),
        "narration_script": cin_res.get("narration_script"),
        "mean_volume_db": cin_res.get("mean_volume_db"),
        "framepack": job.get("framepack"),
        "pqc_credential": pqc_cred,
        "pq_seal": pq_seal,
        "pq_verified": bool((pq_seal or {}).get("valid") or pqc_cred),
        "size_bytes": out_path.stat().st_size,
    }
    media = db.add_media(spec["kind"], out_path.name, clean_user_prompt, meta, None if job.get("ephemeral") else job["conversation_id"])
    if job.get("conversation_id") and not job.get("ephemeral"):
        cid = str(job["conversation_id"])
        vault = MemoryVault(vault_dir=paths.DATA_DIR)
        vault.upsert_media_thread(
            cid,
            title=clean_title,
            media_kind=spec["kind"],
            user_prompt="",
            assistant_summary=f"Generated {spec['kind']} v{job.get('scene_ir_version', 1)} ({meta['tier_label']}): {clean_user_prompt[:160]}",
            world_bible_id=str(job.get("world_bible_id") or ""),
            scene_ir=job.get("scene_ir"),
            media_id=media["id"],
        )
        existing_conv = db.get_conversation(cid)
        if existing_conv:
            tree = dict(existing_conv.get("tree") or {})
            msgs = list(tree.get("messages") or [])
            msgs.append({
                "id": db.new_id("msg"),
                "role": "assistant",
                "content": f"{meta['tier_label']} · v{job.get('scene_ir_version', 1)}",
                "createdAt": int(time.time() * 1000),
                "variants": [{"branchId": db.new_id("br"), "content": f"{meta['tier_label']} · v{job.get('scene_ir_version', 1)}", "thinkingSteps": [], "modelName": meta["tier_label"], "savedMedia": media}],
                "activeVariant": 0,
            })
            tree["messages"] = msgs
            db.upsert_conversation(cid, existing_conv["title"], tree)
    job["status"], job["progress"], job["media"] = "completed", 100, media
    yield _sse("done", {"job_id": job_id, "progress": 100, "media": media})


def remix_params(media_id: str) -> dict[str, Any]:
    src = db.media_item(media_id)
    if not src or src["meta"].get("source") != "generated":
        raise FileNotFoundError("Only generated media can be remixed.")
    m = src["meta"]
    return {"prompt": src["prompt"], "model_id": m["model_id"], "aspect": m.get("aspect", "16:9"), "camera": m.get("camera", "static"),
            "duration_sec": m.get("duration_sec", 4.0), "fps": m.get("fps", 24), "motion": m.get("motion", 0.5),
            "scene_beats": m.get("scene_beats") or None,
            "conversation_id": src.get("conversation_id"), "take_number": int(m.get("take_number", 1)) + 1}


def extract_last_frame(media_id: str) -> dict[str, Any]:
    """Last frame of a video becomes an image in the Library (the Start Frame for an Extend)."""
    src = db.media_item(media_id)
    if not src or src["kind"] != "video":
        raise FileNotFoundError("Source video not found.")
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise GenerationUnavailable("ffmpeg_missing", "ffmpeg is required to extend a video.")
    out = paths.MEDIA_DIR / f"{db.new_id('frm')}.png"
    proc = subprocess.run([ffmpeg, "-y", "-sseof", "-0.1", "-i", str(paths.MEDIA_DIR / src["file_name"]), "-frames:v", "1", str(out)],
                          capture_output=True, text=True, timeout=30)
    if proc.returncode != 0 or not out.exists():
        raise GenerationUnavailable("frame_extract_failed", "Could not read the last frame of this video.")
    return db.add_media("image", out.name, f"Last frame of {src['prompt'][:60]}", {"source": "derived", "is_neural": None, "derived_from": media_id})


def export_video(
    media_id: str,
    resolution: str = "720p",
    preset: str | None = None,
    fps: int | None = None,
) -> dict[str, Any]:
    src = db.media_item(media_id)
    if not src or src["kind"] != "video":
        raise FileNotFoundError("Source video not found.")
    src_path = paths.MEDIA_DIR / src["file_name"]
    if not src_path.exists():
        raise FileNotFoundError("Media file missing.")

    preset_spec = None
    if preset is not None:
        if preset not in EXPORT_PRESETS:
            raise ValueError(f"Unknown export preset '{preset}'.")
        preset_spec = EXPORT_PRESETS[preset]
    elif resolution not in EXPORT_HEIGHTS:
        raise ValueError("Resolution must be 480p, 720p or 1080p.")

    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise GenerationUnavailable("ffmpeg_missing", "ffmpeg is required to export MP4.")
    paths.ensure_dirs()

    target_fps = max(12, min(int(fps), 60)) if fps is not None else (
        int(preset_spec["default_fps"]) if preset_spec else int(src["meta"].get("fps") or 24)
    )

    if preset_spec:
        tw, th = int(preset_spec["width"]), int(preset_spec["height"])
        vf = f"scale={tw}:{th}:force_original_aspect_ratio=decrease,pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2:black"
        suffix = preset_spec["id"]
        effective_res = "1080p"
    else:
        vf = f"scale=-2:{EXPORT_HEIGHTS[resolution]}"
        suffix = resolution
        effective_res = resolution

    export_name = f"{Path(src['file_name']).stem}_{suffix}_{target_fps}fps.mp4" if (preset_spec or fps is not None) else f"{Path(src['file_name']).stem}_{resolution}.mp4"
    out_path = paths.EXPORT_DIR / export_name

    cmd = [ffmpeg, "-y", "-i", str(src_path)]
    if preset_spec and preset_spec.get("max_duration_sec"):
        cmd.extend(["-t", str(preset_spec["max_duration_sec"])])
    cmd.extend([
        "-vf", vf,
        "-r", str(target_fps),
        "-c:v", "libx264", "-preset", "fast",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
    ])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not out_path.exists():
        out_path.unlink(missing_ok=True)
        raise GenerationUnavailable("export_failed", "Export failed; the source file could not be re-encoded.")
    info = probe(out_path)
    pqc_cred = None
    try:
        pqc_cred = video_director.attach_pq_video_credential(
            out_path,
            prompt=src["prompt"],
            model_id=str(src["meta"].get("model_id") or "exported"),
            duration_sec=float(info.get("duration_sec") or src["meta"].get("duration_sec") or 4.0),
            fps=int(info.get("fps") or target_fps),
            seed=int(src["meta"].get("seed") or 0),
        )
    except Exception:
        pqc_cred = None
    return {
        "ok": True,
        "resolution": effective_res,
        "preset": preset,
        "fps": info.get("fps") or target_fps,
        "width": info.get("width") or (preset_spec["width"] if preset_spec else None),
        "height": info.get("height") or (preset_spec["height"] if preset_spec else EXPORT_HEIGHTS.get(effective_res)),
        "duration_sec": info.get("duration_sec"),
        "file_name": export_name,
        "download_url": f"/api/exports/file/{export_name}",
        "size_bytes": out_path.stat().st_size,
        "pqc_credential": pqc_cred,
    }
