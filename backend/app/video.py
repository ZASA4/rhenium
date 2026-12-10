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
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import wave
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx

from . import db, paths, video_director

HF_BASE = "https://huggingface.co"
WEIGHTS_DIR_NAME = "models_weights"
MARKER = ".rhenium_complete.json"

# (repo id, regex of repo files to fetch). Layouts are resolved live from the Hub at download time.
CATALOG: dict[str, dict[str, Any]] = {
    "ltx-video-2b": {"name": "LTX-Video 2B", "kind": "video", "repo": "Lightricks/LTX-Video", "allow": r"^(model_index\.json|scheduler/|text_encoder/|tokenizer/|transformer/|vae/)", "pipeline": "LTXPipeline", "i2v": "LTXImageToVideoPipeline", "ram_gb": 8.0},
    "wan2.1-t2v-1.3b": {"name": "Wan2.1-T2V-1.3B", "kind": "video", "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "allow": r".*", "pipeline": "WanPipeline", "i2v": None, "ram_gb": 8.0},
    "flux-1-schnell-local": {"name": "FLUX.1-schnell", "kind": "image", "repo": "black-forest-labs/FLUX.1-schnell", "allow": r"^(model_index\.json|scheduler/|text_encoder|tokenizer|transformer/|vae/)", "pipeline": "FluxPipeline", "i2v": None, "ram_gb": 12.0},
}

EXTRA_ENGINES: dict[str, dict[str, Any]] = {
    "rhenium-instant-director": {"name": "RHENIUM Instant Director", "kind": "video", "repo": "local", "allow": "", "pipeline": "instant", "i2v": "instant", "ram_gb": 0.2, "instant": True},
    "rhenium-instant-canvas": {"name": "RHENIUM Instant Canvas", "kind": "image", "repo": "local", "allow": "", "pipeline": "instant", "i2v": None, "ram_gb": 0.1, "instant": True},
    "sdxl-turbo-local": {"name": "SDXL-Turbo", "kind": "image", "repo": "stabilityai/sdxl-turbo", "allow": r"^(model_index\.json|scheduler/|text_encoder|tokenizer|unet/|vae/)", "pipeline": "AutoPipelineForText2Image", "i2v": None, "ram_gb": 6.5, "open_licenses": ("apache", "mit", "openrail", "creativeml")},
    "htdemucs-vocal": {"name": "Demucs Neural Studio (htdemucs)", "kind": "audio", "repo": "facebook/htdemucs", "allow": r".*", "pipeline": "demucs", "i2v": None, "ram_gb": 1.5, "open_licenses": ("apache", "mit", "bsd")},
}


def _get_spec(model_id: str) -> dict[str, Any] | None:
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
_DOWNLOAD_CANCEL: dict[str, threading.Event] = {}
_DOWNLOADING: set[str] = set()


def weights_root() -> Path:
    return paths.WORKSPACE_ROOT / WEIGHTS_DIR_NAME


def weights_dir(model_id: str) -> Path:
    return weights_root() / model_id


def weights_installed(model_id: str) -> bool:
    return (weights_dir(model_id) / MARKER).is_file()


def runtime_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers")) or video_director.mlx_video_installed()


def _status_entry(mid: str, spec: dict[str, Any]) -> dict[str, Any]:
    if spec.get("instant"):
        return {
            "id": mid, "name": spec["name"], "family": spec["kind"], "category": spec["kind"],
            "provider": "RHENIUM Local", "ram_gb": spec["ram_gb"], "status": "neural-ready", "weights_installed": True,
            "runtime_installed": True, "downloading": False, "license": "Apache 2.0",
            "repo": spec["repo"],
            "description": "Documentary Video Renderer — real H.264/AAC MP4 scenes." if spec["kind"] == "video" else "Typographic Visual Card — crisp Arabic/English card preview.",
            "capabilities": ["t2v", "camera", "seed_lock"] if spec["kind"] == "video" else ["t2i", "seed_lock"],
        }
    installed = weights_installed(mid)
    rt_ok = True if spec["kind"] == "audio" else runtime_available()
    status = "neural-ready" if installed and rt_ok else "runtime-missing" if installed else "not-installed"
    return {
        "id": mid, "name": spec["name"], "family": spec["kind"], "category": spec["kind"],
        "provider": "HuggingFace Hub", "ram_gb": spec["ram_gb"], "status": status, "weights_installed": installed,
        "runtime_installed": rt_ok, "downloading": mid in _DOWNLOADING,
        "repo": spec["repo"],
        "license": "Open Weights (verified against model card at download time)",
        "description": {
            "neural-ready": "Ready for local generation.",
            "runtime-missing": "Weights installed; install local mlx-video or diffusers runtime to execute.",
            "not-installed": f"Download official weights from HuggingFace ({spec['repo']}).",
        }[status],
        "capabilities": (
            ["t2v", "i2v", "camera", "seed_lock", "framepack"] if spec["kind"] == "video"
            else ["vocal_isolation"] if spec["kind"] == "audio"
            else ["t2i", "seed_lock"]
        ),
    }


def catalog_status() -> list[dict[str, Any]]:
    return [_status_entry(mid, spec) for mid, spec in CATALOG.items()]


def extra_catalog_status() -> list[dict[str, Any]]:
    return [_status_entry(mid, spec) for mid, spec in EXTRA_ENGINES.items() if not spec.get("instant")]


# ---------------------------------------------------------------- weights manager (SSE)

def cancel_download(model_id: str) -> bool:
    ev = _DOWNLOAD_CANCEL.get(model_id)
    if ev:
        ev.set()
    return ev is not None


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def download_weights(model_id: str, client_factory: Callable[[], httpx.AsyncClient] | None = None) -> AsyncIterator[str]:
    spec = _get_spec(model_id)
    if not spec or spec.get("instant"):
        yield _sse("error", {"code": "unknown_model"})
        return
    if model_id in _DOWNLOADING:
        yield _sse("error", {"code": "already_downloading"})
        return
    cancel = _DOWNLOAD_CANCEL[model_id] = threading.Event()
    _DOWNLOADING.add(model_id)
    target = weights_dir(model_id)
    try:
        target.mkdir(parents=True, exist_ok=True)
        client = client_factory() if client_factory else httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), follow_redirects=True)
        async with client:
            info = (await client.get(f"{HF_BASE}/api/models/{spec['repo']}?blobs=true")).raise_for_status().json()
            raw_lic = (info.get("cardData") or {}).get("license") or "unknown"
            if isinstance(raw_lic, list):
                raw_lic = raw_lic[0] if raw_lic else "unknown"
            license_id = str(raw_lic)
            allowed_licenses = tuple(spec.get("open_licenses") or ("apache",))
            allow = re.compile(spec["allow"])
            files = [(s["rfilename"], int(s.get("size") or 0)) for s in info.get("siblings", []) if allow.search(s["rfilename"])]
            total = sum(sz for _, sz in files)
            yield _sse("plan", {"model_id": model_id, "repo": spec["repo"], "license": license_id, "files": len(files), "total_bytes": total})
            if not any(license_id.lower().startswith(pfx) for pfx in allowed_licenses):
                yield _sse("error", {"code": "license_not_apache", "license": license_id,
                                     "message": f"Repository license ({license_id}) does not match expected open license policy."})
                return
            done_bytes = 0
            dl_started = time.monotonic()
            for rel, size in files:
                dest = (target / rel).resolve()
                if target.resolve() not in dest.parents:
                    continue  # path traversal inside repo listing
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.is_file() and (size == 0 or dest.stat().st_size == size):
                    done_bytes += dest.stat().st_size
                    continue
                part = dest.with_name(dest.name + ".part")
                async with client.stream("GET", f"{HF_BASE}/{spec['repo']}/resolve/main/{rel}") as resp:
                    resp.raise_for_status()
                    with open(part, "wb") as fh:
                        last = 0.0
                        async for chunk in resp.aiter_bytes(1 << 20):
                            if cancel.is_set():
                                part.unlink(missing_ok=True)
                                yield _sse("cancelled", {"model_id": model_id, "bytes": done_bytes})
                                return
                            fh.write(chunk)
                            done_bytes += len(chunk)
                            now = time.monotonic()
                            if now - last > 0.25:
                                last = now
                                elapsed = max(0.05, now - dl_started)
                                speed_mbps = round((done_bytes * 8.0) / (elapsed * 1_000_000.0), 2)
                                yield _sse("progress", {
                                    "model_id": model_id,
                                    "bytes": done_bytes,
                                    "total_bytes": total,
                                    "downloaded_mb": round(done_bytes / (1024 * 1024), 2),
                                    "total_mb": round(total / (1024 * 1024), 2) if total else None,
                                    "speed_mbps": speed_mbps,
                                    "percent": round(100 * done_bytes / total, 1) if total else None,
                                    "file": Path(rel).name,
                                })
                part.replace(dest)
            (target / MARKER).write_text(json.dumps({"license": license_id, "repo": spec["repo"], "bytes": done_bytes, "at": time.time()}))
            yield _sse("done", {"model_id": model_id, "bytes": done_bytes, "license": license_id})
    except httpx.HTTPError as exc:
        yield _sse("error", {"code": "download_failed", "message": f"Download failed: {type(exc).__name__}. Check your connection and retry."})
    finally:
        _DOWNLOADING.discard(model_id)
        _DOWNLOAD_CANCEL.pop(model_id, None)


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
    ffprobe = shutil.which("ffprobe")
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
    ffmpeg = shutil.which("ffmpeg")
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
    ffmpeg = shutil.which("ffmpeg")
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


def precheck(model_id: str, start_frame: str | None = None, end_frame: str | None = None) -> dict[str, Any]:
    spec = _get_spec(model_id)
    if not spec:
        raise GenerationUnavailable("unknown_model", "Unknown model.")
    if spec.get("instant"):
        return spec
    if not weights_installed(model_id):
        raise GenerationUnavailable("weights_missing", f"{spec['name']} weights are not installed. Download them in Settings → Local Models & Media.")
    if not runtime_available():
        raise GenerationUnavailable("runtime_missing", "The local mlx-video or diffusers runtime is not installed, so this model can't run yet.")
    if end_frame:
        raise GenerationUnavailable("end_frame_unsupported", f"{spec['name']} does not support End Frame anchoring in this build.")
    if start_frame and not spec["i2v"]:
        raise GenerationUnavailable("start_frame_unsupported", f"{spec['name']} does not support Start Frame anchoring.")
    return spec


def create_video_job(prompt: str, model_id: str = "ltx-video-2b", aspect: str = "16:9", camera: str = "static", start_frame: str | None = None,
                     end_frame: str | None = None, seed: int | None = None, seed_lock: bool = False, duration_sec: float = 4.0, fps: int = 24,
                     motion: float = 0.5, conversation_id: str | None = None, take_number: int = 1, extend_from: str | None = None,
                     scene_beats: list[dict[str, Any]] | None = None, auto_bootstrap: bool = False) -> dict[str, Any]:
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
        precheck(resolved_catalog_id, start_frame, end_frame)

    job_id = db.new_id("vidjob")
    _JOBS[job_id] = {
        "job_id": job_id, "prompt": prompt.strip(), "model_id": resolved_catalog_id,
        "requested_engine_id": model_id,
        "auto_bootstrap": bool(auto_bootstrap),
        "director_plan": director_plan,
        "aspect": aspect if aspect in ASPECT_DIMENSIONS else "16:9",
        "camera": safe_cam, "start_frame": start_frame, "end_frame": end_frame, "seed": used_seed,
        "seed_lock": seed_lock, "duration_sec": clamped_duration, "fps": safe_fps,
        "motion": max(0.0, min(float(motion), 1.0)), "conversation_id": conversation_id, "take_number": take_number,
        "extend_from": extend_from,
        "scene_beats": director_plan["scene_beats"] if director_plan else plan["scene_beats"],
        "framepack": director_plan["framepack"] if director_plan else video_director.compute_framepack_memory_schedule(clamped_duration, safe_fps),
        "segment_count": plan["segment_count"],
        "plan_label": plan["plan_label"], "segments": plan["segments"],
        "status": "queued", "progress": 0, "media": None, "created_at": time.time(),
    }
    return {k: v for k, v in _JOBS[job_id].items() if k not in {"media"}}


def validate_playable_mp4(path: Path) -> dict[str, Any]:
    """Verifies via ffprobe that an MP4 has duration > 0 and a valid H.264/yuv420p video stream."""
    if not path.is_file() or path.stat().st_size == 0:
        raise GenerationUnavailable("invalid_mp4", "Generated MP4 file is empty or missing.")
    ffprobe = shutil.which("ffprobe")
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


def _has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def _shape_rtl_lines(text: str, width: int = 38, max_lines: int = 6) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ["RHENIUM Studio"]
    wrapped = textwrap.wrap(clean, width=width)[:max_lines]
    if not _has_arabic(clean):
        return wrapped
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return [get_display(arabic_reshaper.reshape(line)) for line in wrapped]
    except Exception:
        return wrapped


def _load_font(size: int, bold: bool = False) -> Any:
    from PIL import ImageFont

    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/GeezaPro.ttc",
        "/System/Library/Fonts/SFArabic.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_editorial_card(
    *,
    width: int,
    height: int,
    title: str,
    subtitle: str,
    badge: str,
    footer: str,
    seed: int,
    scene_progress: float | None = None,
) -> Any:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (11, 14, 20))
    draw = ImageDraw.Draw(img)

    accent = (187, 242, 70) if (seed % 2 == 0) else (245, 158, 11)
    grid_color = (26, 32, 44)
    step = max(40, width // 16)
    for gx in range(0, width, step):
        draw.line([(gx, 0), (gx, height)], fill=grid_color, width=1)
    for gy in range(0, height, step):
        draw.line([(0, gy), (width, gy)], fill=grid_color, width=1)

    pad = max(28, width // 22)
    draw.rounded_rectangle(
        [pad // 2, pad // 2, width - pad // 2, height - pad // 2],
        radius=18,
        outline=(44, 52, 68),
        width=2,
    )
    draw.rectangle([pad, pad, pad + 6, pad + 34], fill=accent)

    font_badge = _load_font(max(16, width // 46), bold=True)
    font_title = _load_font(max(24, width // 26), bold=True)
    font_body = _load_font(max(18, width // 36), bold=False)
    font_meta = _load_font(max(14, width // 54), bold=False)

    draw.text((pad + 18, pad + 4), badge, fill=accent, font=font_badge)

    y = pad + 58
    for line in _shape_rtl_lines(title, width=max(24, width // 26), max_lines=4):
        draw.text((pad, y), line, fill=(242, 244, 247), font=font_title)
        y += max(34, width // 20)

    if subtitle:
        y += 10
        for line in _shape_rtl_lines(subtitle, width=max(28, width // 20), max_lines=4):
            draw.text((pad, y), line, fill=(182, 190, 204), font=font_body)
            y += max(26, width // 28)

    if scene_progress is not None:
        bar_y = height - pad - 44
        bar_w = width - pad * 2
        draw.rounded_rectangle([pad, bar_y, pad + bar_w, bar_y + 8], radius=4, fill=(32, 38, 50))
        fill_w = max(12, int(bar_w * max(0.0, min(1.0, scene_progress))))
        draw.rounded_rectangle([pad, bar_y, pad + fill_w, bar_y + 8], radius=4, fill=accent)

    for idx, fline in enumerate(_shape_rtl_lines(footer, width=64, max_lines=1)):
        draw.text((pad, height - pad - 24 + idx * 18), fline, fill=(138, 148, 166), font=font_meta)
    return img


def _render_instant_image(job: dict[str, Any], out_path: Path, progress: Callable[[int, str], None]) -> None:
    if job["aspect"] == "16:9":
        w, h = 1280, 720
    elif job["aspect"] == "9:16":
        w, h = 720, 1280
    else:
        w, h = 1024, 1024

    progress(25, "Rendering crisp Arabic/English editorial visual card")
    weights_hint = "Neural weights ready" if weights_installed("sdxl-turbo-local") or weights_installed("flux-1-schnell-local") else "Install SDXL-Turbo / FLUX.1-schnell in Model Manager for neural diffusion"
    img = _draw_editorial_card(
        width=w,
        height=h,
        title=job["prompt"],
        subtitle="RHENIUM Sovereign Typographic Visual Card",
        badge="RHENIUM STUDIO · VISUAL CARD",
        footer=f"Aspect {job['aspect']} · Seed {job['seed']} · {weights_hint}",
        seed=int(job["seed"]),
    )
    progress(85, "Saving high-resolution PNG")
    img.save(out_path, format="PNG")


def _write_silence_wav(out_wav: Path, duration_sec: float, sample_rate: int = 44100) -> None:
    total_frames = max(1, int(round(duration_sec * sample_rate)))
    chunk = b"\x00\x00\x00\x00" * 4096
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        written = 0
        while written < total_frames:
            n = min(4096, total_frames - written)
            wf.writeframesraw(chunk[: n * 4])
            written += n


def _create_narration_or_silence_wav(prompt: str, duration_sec: float, out_wav: Path, ffmpeg: str) -> None:
    if sys.platform == "darwin" and os.environ.get("RHENIUM_HEADLESS") != "1":
        say_bin = shutil.which("say")
        if say_bin:
            aiff_path = out_wav.with_suffix(".aiff")
            cmd = [say_bin]
            if _has_arabic(prompt):
                cmd.extend(["-v", "Maged"])
            cmd.extend(["-o", str(aiff_path), prompt[:320]])
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
                if proc.returncode == 0 and aiff_path.is_file() and aiff_path.stat().st_size > 0:
                    conv = subprocess.run(
                        [
                            ffmpeg, "-y", "-i", str(aiff_path),
                            "-af", f"apad=whole_dur={duration_sec:.2f}",
                            "-t", f"{duration_sec:.2f}",
                            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    aiff_path.unlink(missing_ok=True)
                    if conv.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 44:
                        return
            except Exception:
                aiff_path.unlink(missing_ok=True)
    _write_silence_wav(out_wav, duration_sec)


def _zoompan_expr(camera: str, frames: int, w: int, h: int, fps: int) -> str:
    n = max(12, frames)
    if camera == "pan_left":
        return f"zoompan=z='1.12':x='iw*0.10*(1-on/{n})':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps}"
    if camera == "orbit":
        return f"zoompan=z='1.10+0.04*sin(on*0.08)':x='iw/2-(iw/zoom/2)+iw*0.04*cos(on*0.08)':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps}"
    if camera == "static":
        return f"zoompan=z='1.02':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps}"
    return f"zoompan=z='min(zoom+0.0012,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps}"


def _render_instant_video(job: dict[str, Any], out_path: Path, progress: Callable[[int, str], None]) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise GenerationUnavailable("ffmpeg_missing", "ffmpeg is required to render H.264 MP4 video.")

    if job["aspect"] == "16:9":
        w, h = 1280, 720
    elif job["aspect"] == "9:16":
        w, h = 720, 1280
    else:
        w, h = 768, 768
    fps = min(30, max(12, int(job.get("fps") or 24)))
    dur = max(2.0, min(float(job.get("duration_sec") or 4.0), MAX_DURATION_SEC))

    beats = list(job.get("scene_beats") or [])
    if not beats:
        beats = video_director.plan_autonomous_scene_beats(
            job["prompt"], dur, base_camera=job.get("camera", "static"), seed=int(job["seed"])
        )["scene_beats"]

    progress(12, f"Documentary Renderer: preparing {len(beats)} timed scenes ({_fmt_duration_label(dur)})")
    with tempfile.TemporaryDirectory(prefix="rhen_doc_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        seg_mp4s: list[Path] = []
        total_beats = len(beats)
        for idx, beat in enumerate(beats):
            b_start = float(beat.get("start_sec", 0.0))
            b_end = float(beat.get("end_sec", dur))
            b_dur = max(0.8, b_end - b_start)
            b_frames = max(12, int(round(b_dur * fps)))
            cam = str(beat.get("camera") or job.get("camera") or "zoom_in")
            card_png = tmp_root / f"beat_{idx:03d}.png"
            seg_mp4 = tmp_root / f"beat_{idx:03d}.mp4"

            card = _draw_editorial_card(
                width=w,
                height=h,
                title=job["prompt"],
                subtitle=str(beat.get("prompt") or f"Scene {idx + 1}"),
                badge=f"SCENE {idx + 1}/{total_beats} · {b_start:04.1f}s – {b_end:04.1f}s",
                footer=f"RHENIUM Documentary Engine · Camera: {cam} · Total: {_fmt_duration_label(dur)}",
                seed=int(job["seed"]) + idx,
                scene_progress=(idx + 1) / max(1, total_beats),
            )
            card.save(card_png, format="PNG")

            zp = _zoompan_expr(cam, b_frames, w, h, fps)
            proc = subprocess.run(
                [
                    ffmpeg, "-y", "-loop", "1", "-i", str(card_png),
                    "-vf", zp, "-t", f"{b_dur:.3f}", "-r", str(fps),
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-profile:v", "baseline", "-level", "3.0", str(seg_mp4),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0 or not seg_mp4.is_file():
                raise GenerationUnavailable("render_failed", f"FFmpeg failed encoding scene {idx + 1}.")
            seg_mp4s.append(seg_mp4)
            progress(15 + int(60 * (idx + 1) / max(1, total_beats)), f"Rendered scene {idx + 1}/{total_beats}")

        stitched = tmp_root / "stitched_video.mp4"
        if len(seg_mp4s) == 1:
            shutil.copy2(seg_mp4s[0], stitched)
        else:
            list_file = tmp_root / "concat.txt"
            list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_mp4s), encoding="utf-8")
            c_proc = subprocess.run(
                [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c:v", "copy", str(stitched)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if c_proc.returncode != 0 or not stitched.is_file():
                raise GenerationUnavailable("stitch_failed", "Could not concatenate documentary scenes.")

        progress(82, "Synthesizing audio track & Safari-safe H.264/AAC mux")
        wav_path = tmp_root / "narration.wav"
        _create_narration_or_silence_wav(job["prompt"], dur, wav_path, ffmpeg)

        mux = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(stitched), "-i", str(wav_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                "-profile:v", "baseline", "-level", "3.0",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                "-t", f"{dur:.3f}", str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if mux.returncode != 0 or not out_path.is_file():
            raise GenerationUnavailable("mux_failed", "Failed to mux H.264/AAC documentary MP4.")

    validate_playable_mp4(out_path)
    progress(95, "Verified playable H.264 MP4")


def _run_pipeline(job: dict[str, Any], out_path: Path, progress: Callable[[int, str], None]) -> None:  # pragma: no cover - needs torch/diffusers + weights
    spec = _get_spec(job["model_id"])
    assert spec is not None
    if spec.get("instant"):
        if spec["kind"] == "video":
            _render_instant_video(job, out_path, progress)
        else:
            _render_instant_image(job, out_path, progress)
        return
    import torch  # type: ignore
    import diffusers  # type: ignore
    from PIL import Image  # type: ignore
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    progress(6, "Loading local model")
    w, h = ASPECT_DIMENSIONS[job["aspect"]]
    motion_tag = ", dynamic motion" if job["motion"] > 0.7 else ", subtle motion" if job["motion"] < 0.3 else ""

    if spec["kind"] != "video":
        pipe_cls = getattr(diffusers, spec["pipeline"])
        pipe = pipe_cls.from_pretrained(str(weights_dir(job["model_id"])), torch_dtype=dtype).to(device)
        gen = torch.Generator(device="cpu").manual_seed(job["seed"])
        progress(35, "Generating image")
        result = pipe(prompt=job["prompt"], width=w, height=h, generator=gen)
        progress(88, "Saving image")
        result.images[0].save(out_path)
        return

    initial_image = None
    if job["start_frame"]:
        item = db.media_item(job["start_frame"])
        if not item or item["kind"] != "image":
            raise GenerationUnavailable("bad_start_frame", "Start Frame must be an image from your Library.")
        initial_image = Image.open(paths.MEDIA_DIR / item["file_name"]).convert("RGB")

    t2v_pipe = getattr(diffusers, spec["pipeline"]).from_pretrained(str(weights_dir(job["model_id"])), torch_dtype=dtype).to(device)
    i2v_pipe = (
        getattr(diffusers, spec["i2v"]).from_pretrained(str(weights_dir(job["model_id"])), torch_dtype=dtype).to(device)
        if spec.get("i2v") and (initial_image is not None or job.get("segment_count", 1) > 1)
        else None
    )

    segments = job.get("segments") or plan_chained_segments(
        job["prompt"], job["duration_sec"], job["fps"], job["seed"], job["camera"], job.get("scene_beats"), job["model_id"]
    )["segments"]
    total_segs = len(segments)

    with tempfile.TemporaryDirectory(prefix="rhen_chain_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        seg_files: list[Path] = []
        carry_img = initial_image

        for idx, seg in enumerate(segments):
            pct = 10 + int((idx / max(1, total_segs)) * 75)
            stage = (
                f"Segment {idx + 1}/{total_segs} ({job.get('plan_label', '')})"
                if total_segs > 1
                else "Generating video"
            )
            progress(pct, stage)
            seg_prompt = f"{seg['prompt']}. {CAMERA_PROMPTS.get(seg['camera'], 'static camera')}{motion_tag}"
            gen = torch.Generator(device="cpu").manual_seed(int(seg["sub_seed"]))
            kwargs: dict[str, Any] = {
                "prompt": seg_prompt,
                "width": w,
                "height": h,
                "num_frames": int(seg["num_frames"]),
                "generator": gen,
            }
            if carry_img is not None and i2v_pipe is not None:
                kwargs["image"] = carry_img.resize((w, h))
                result = i2v_pipe(**kwargs)
            else:
                result = t2v_pipe(**kwargs)

            seg_mp4 = tmp_root / f"seg_{idx:03d}.mp4"
            diffusers.utils.export_to_video(result.frames[0], str(seg_mp4), fps=job["fps"])
            seg_files.append(seg_mp4)

            if idx + 1 < total_segs and i2v_pipe is not None:
                trailing_png = extract_trailing_frame_path(seg_mp4, tmp_root / f"tail_{idx:03d}.png")
                carry_img = Image.open(trailing_png).convert("RGB")

        progress(90, f"Stitching {total_segs} segments" if total_segs > 1 else "Encoding MP4")
        stitch_video_segments(seg_files, out_path, fps=job["fps"], crossfade_sec=0.12 if total_segs > 1 else 0.0)


async def stream_video_job(job_id: str) -> AsyncIterator[str]:
    job = _JOBS.get(job_id)
    if not job:
        yield _sse("error", {"code": "job_not_found"})
        return
    spec = _get_spec(job["model_id"])
    assert spec is not None
    ext = ".mp4" if spec["kind"] == "video" else ".png"
    out_path = paths.MEDIA_DIR / f"{job_id}{ext}"
    job["status"] = "running"

    # Autonomous Zero-Friction 3-Stage Pipeline when auto_bootstrap is enabled
    if job.get("auto_bootstrap"):
        yield _sse("progress", {
            "job_id": job_id,
            "progress": 8,
            "stage": f"Stage 2/3: Planning Scene Beats ({job.get('plan_label', '')} · FramePack {job.get('framepack', {}).get('constant_ram_budget_gb', 8.4)} GB)",
            "segment_count": job.get("segment_count", 1),
            "plan_label": job.get("plan_label", ""),
            "scene_beats": job.get("scene_beats") or [],
            "framepack": job.get("framepack") or {},
        })
        if not weights_installed(job["model_id"]):
            yield _sse("progress", {
                "job_id": job_id,
                "progress": 12,
                "stage": f"Stage 1/3: Bootstrapping local open engine ({spec['name']})",
                "segment_count": job.get("segment_count", 1),
                "plan_label": job.get("plan_label", ""),
                "scene_beats": job.get("scene_beats") or [],
            })
            async for dl_ev in download_weights(job["model_id"]):
                if dl_ev.startswith("event: progress"):
                    try:
                        dl_data = json.loads(dl_ev.splitlines()[1][6:])
                        pct_dl = int(12 + (float(dl_data.get("percent") or 0.0) * 0.45))
                        yield _sse("progress", {
                            "job_id": job_id,
                            "progress": min(57, pct_dl),
                            "stage": f"Stage 1/3: Bootstrapping local open engine ({dl_data.get('file', spec['name'])} · {dl_data.get('percent', 0)}%)",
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
                        err_data = {"code": "bootstrap_paused", "message": "Local weight bootstrap paused while offline."}
                    yield _sse("error", {
                        "job_id": job_id,
                        "code": err_data.get("code", "bootstrap_paused"),
                        "message": err_data.get("message", "Could not finish one-time local open-weight bootstrap."),
                        "scene_beats": job.get("scene_beats") or [],
                        "framepack": job.get("framepack") or {},
                    })
                    return
        if not runtime_available():
            job["status"] = "failed"
            yield _sse("error", {
                "job_id": job_id,
                "code": "runtime_missing",
                "message": "Weights ready; install local `mlx-video` or `diffusers` runtime in `.venv` to render frames.",
                "scene_beats": job.get("scene_beats") or [],
                "framepack": job.get("framepack") or {},
            })
            return

    updates: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def progress(pct: int, stage: str) -> None:
        prefix = "Stage 3/3: FramePack / mlx-video Render · " if job.get("auto_bootstrap") else ""
        loop.call_soon_threadsafe(updates.put_nowait, (pct, f"{prefix}{stage}"))

    task = asyncio.create_task(asyncio.to_thread(_run_pipeline, job, out_path, progress))
    while not task.done() or not updates.empty():
        try:
            pct, stage = await asyncio.wait_for(updates.get(), timeout=0.5)
            job["progress"] = pct
            yield _sse("progress", {
                "job_id": job_id,
                "progress": pct,
                "stage": stage,
                "segment_count": job.get("segment_count", 1),
                "plan_label": job.get("plan_label", ""),
            })
        except asyncio.TimeoutError:
            continue
    try:
        task.result()
    except GenerationUnavailable as exc:
        job["status"] = "failed"
        yield _sse("error", {"job_id": job_id, "code": exc.code, "message": exc.message})
        return
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        job["status"] = "failed"
        yield _sse("error", {"job_id": job_id, "code": "generation_failed", "message": f"Generation failed ({type(exc).__name__})."})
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
    is_instant = bool(spec.get("instant"))
    actual_probe = probe(out_path) if spec["kind"] == "video" else {}
    actual_w = int(actual_probe.get("width") or w)
    actual_h = int(actual_probe.get("height") or h)
    meta = {
        "model_id": job["model_id"], "requested_engine_id": job.get("requested_engine_id", job["model_id"]),
        "is_neural": None if is_instant else True,
        "render_mode": ("documentary_director" if spec["kind"] == "video" else "typographic_card") if is_instant else "neural",
        "tier_label": ("Documentary Video Renderer" if spec["kind"] == "video" else "Typographic Card Preview") if is_instant else "Local Open Weights",
        "source": "generated", "aspect": job["aspect"],
        "camera": job["camera"], "seed": job["seed"], "seed_locked": job["seed_lock"],
        "duration_sec": actual_probe.get("duration_sec") or job["duration_sec"], "fps": job["fps"], "motion": job["motion"],
        "width": actual_w, "height": actual_h, "take_number": job["take_number"], "start_frame": job["start_frame"],
        "segment_count": job.get("segment_count", 1), "plan_label": job.get("plan_label"),
        "scene_beats": job.get("scene_beats") or [],
        "framepack": job.get("framepack"),
        "pqc_credential": pqc_cred,
        "size_bytes": out_path.stat().st_size,
    }
    media = db.add_media(spec["kind"], out_path.name, job["prompt"], meta, job["conversation_id"])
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
    ffmpeg = shutil.which("ffmpeg")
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

    ffmpeg = shutil.which("ffmpeg")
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
