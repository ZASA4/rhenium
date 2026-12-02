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
import random
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx

from . import db, paths

HF_BASE = "https://huggingface.co"
WEIGHTS_DIR_NAME = "models_weights"
MARKER = ".rhenium_complete.json"

# (repo id, regex of repo files to fetch). Layouts are resolved live from the Hub at download time.
CATALOG: dict[str, dict[str, Any]] = {
    "ltx-video-2b": {"name": "LTX-Video 2B", "kind": "video", "repo": "Lightricks/LTX-Video", "allow": r"^(model_index\.json|scheduler/|text_encoder/|tokenizer/|transformer/|vae/)", "pipeline": "LTXPipeline", "i2v": "LTXImageToVideoPipeline", "ram_gb": 8.0},
    "wan2.1-t2v-1.3b": {"name": "Wan2.1-T2V-1.3B", "kind": "video", "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "allow": r".*", "pipeline": "WanPipeline", "i2v": None, "ram_gb": 8.0},
    "flux-1-schnell-local": {"name": "FLUX.1-schnell", "kind": "image", "repo": "black-forest-labs/FLUX.1-schnell", "allow": r"^(model_index\.json|scheduler/|text_encoder|tokenizer|transformer/|vae/)", "pipeline": "FluxPipeline", "i2v": None, "ram_gb": 12.0},
}

ASPECT_DIMENSIONS = {"16:9": (768, 432), "9:16": (432, 768), "1:1": (512, 512)}
EXPORT_HEIGHTS = {"480p": 480, "720p": 720, "1080p": 1080}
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
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers"))


def catalog_status() -> list[dict[str, Any]]:
    out = []
    for mid, spec in CATALOG.items():
        installed = weights_installed(mid)
        status = "neural-ready" if installed and runtime_available() else "runtime-missing" if installed else "not-installed"
        out.append({
            "id": mid, "name": spec["name"], "family": spec["kind"], "category": spec["kind"],
            "provider": "Open weights", "ram_gb": spec["ram_gb"], "status": status, "weights_installed": installed,
            "runtime_installed": runtime_available(), "downloading": mid in _DOWNLOADING,
            "license": "Apache 2.0 (verified against the model card at download time)",
            "description": {"neural-ready": "Ready for local generation.", "runtime-missing": "Weights installed; the local diffusers + torch runtime is not installed.",
                            "not-installed": "Weights not downloaded yet. Download or import media to get started."}[status],
            "capabilities": ["t2v", "i2v", "camera", "seed_lock"] if spec["kind"] == "video" else ["t2i", "seed_lock"],
        })
    return out


# ---------------------------------------------------------------- weights manager (SSE)

def cancel_download(model_id: str) -> bool:
    ev = _DOWNLOAD_CANCEL.get(model_id)
    if ev:
        ev.set()
    return ev is not None


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def download_weights(model_id: str, client_factory: Callable[[], httpx.AsyncClient] | None = None) -> AsyncIterator[str]:
    spec = CATALOG.get(model_id)
    if not spec:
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
            license_id = str((info.get("cardData") or {}).get("license") or "unknown")
            allow = re.compile(spec["allow"])
            files = [(s["rfilename"], int(s.get("size") or 0)) for s in info.get("siblings", []) if allow.search(s["rfilename"])]
            total = sum(sz for _, sz in files)
            yield _sse("plan", {"model_id": model_id, "license": license_id, "files": len(files), "total_bytes": total})
            if not license_id.lower().startswith("apache"):
                yield _sse("error", {"code": "license_not_apache", "license": license_id,
                                     "message": "This repository is not published under Apache 2.0, so it was not downloaded."})
                return
            done_bytes = 0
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
                            if time.monotonic() - last > 0.25:
                                last = time.monotonic()
                                yield _sse("progress", {"model_id": model_id, "bytes": done_bytes, "total_bytes": total,
                                                        "percent": round(100 * done_bytes / total, 1) if total else None, "file": Path(rel).name})
                part.replace(dest)
            (target / MARKER).write_text(json.dumps({"license": license_id, "repo": spec["repo"], "bytes": done_bytes, "at": time.time()}))
            yield _sse("done", {"model_id": model_id, "bytes": done_bytes, "license": license_id})
    except httpx.HTTPError as exc:
        yield _sse("error", {"code": "download_failed", "message": f"Download failed: {type(exc).__name__}. Check your connection and retry."})
    finally:
        _DOWNLOADING.discard(model_id)
        _DOWNLOAD_CANCEL.pop(model_id, None)


def remove_weights(model_id: str) -> bool:
    if model_id not in CATALOG or model_id in _DOWNLOADING:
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


def precheck(model_id: str, start_frame: str | None = None, end_frame: str | None = None) -> dict[str, Any]:
    spec = CATALOG.get(model_id)
    if not spec:
        raise GenerationUnavailable("unknown_model", "Unknown model.")
    if not weights_installed(model_id):
        raise GenerationUnavailable("weights_missing", f"{spec['name']} weights are not installed. Download them in Settings → Local Models & Media, or import an existing .mp4.")
    if not runtime_available():
        raise GenerationUnavailable("runtime_missing", "The local diffusers + torch runtime is not installed, so this model can't run yet.")
    if end_frame:
        raise GenerationUnavailable("end_frame_unsupported", f"{spec['name']} does not support End Frame anchoring in this build.")
    if start_frame and not spec["i2v"]:
        raise GenerationUnavailable("start_frame_unsupported", f"{spec['name']} does not support Start Frame anchoring.")
    return spec


def create_video_job(prompt: str, model_id: str = "ltx-video-2b", aspect: str = "16:9", camera: str = "static", start_frame: str | None = None,
                     end_frame: str | None = None, seed: int | None = None, seed_lock: bool = False, duration_sec: float = 4.0, fps: int = 24,
                     motion: float = 0.5, conversation_id: str | None = None, take_number: int = 1, extend_from: str | None = None) -> dict[str, Any]:
    precheck(model_id, start_frame, end_frame)
    job_id = db.new_id("vidjob")
    used_seed = seed if (seed_lock and seed is not None) else random.randint(0, 2 ** 31 - 1)
    _JOBS[job_id] = {
        "job_id": job_id, "prompt": prompt.strip(), "model_id": model_id, "aspect": aspect if aspect in ASPECT_DIMENSIONS else "16:9",
        "camera": camera if camera in CAMERA_PROMPTS else "static", "start_frame": start_frame, "end_frame": end_frame, "seed": used_seed,
        "seed_lock": seed_lock, "duration_sec": max(1.0, min(float(duration_sec), 10.0)), "fps": max(8, min(int(fps), 30)),
        "motion": max(0.0, min(float(motion), 1.0)), "conversation_id": conversation_id, "take_number": take_number,
        "extend_from": extend_from, "status": "queued", "progress": 0, "media": None, "created_at": time.time(),
    }
    return {k: v for k, v in _JOBS[job_id].items() if k not in {"media"}}


def _run_pipeline(job: dict[str, Any], out_path: Path, progress: Callable[[int, str], None]) -> None:  # pragma: no cover - needs torch/diffusers + weights
    import torch  # type: ignore
    import diffusers  # type: ignore
    from PIL import Image  # type: ignore

    spec = CATALOG[job["model_id"]]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    progress(10, "Loading local model")
    start_image = None
    if job["start_frame"]:
        item = db.media_item(job["start_frame"])
        if not item or item["kind"] != "image":
            raise GenerationUnavailable("bad_start_frame", "Start Frame must be an image from your Library.")
        start_image = Image.open(paths.MEDIA_DIR / item["file_name"]).convert("RGB")
    pipe_cls = getattr(diffusers, spec["i2v"] if start_image is not None else spec["pipeline"])
    pipe = pipe_cls.from_pretrained(str(weights_dir(job["model_id"])), torch_dtype=dtype).to(device)
    w, h = ASPECT_DIMENSIONS[job["aspect"]]
    prompt = f"{job['prompt']}. {CAMERA_PROMPTS[job['camera']]}" + (", dynamic motion" if job["motion"] > 0.7 else ", subtle motion" if job["motion"] < 0.3 else "")
    gen = torch.Generator(device="cpu").manual_seed(job["seed"])
    progress(30, "Generating")
    kwargs: dict[str, Any] = dict(prompt=prompt, width=w, height=h, generator=gen)
    if spec["kind"] == "video":
        kwargs.update(num_frames=_frames_for(job["duration_sec"], job["fps"]))
    if start_image is not None:
        kwargs["image"] = start_image.resize((w, h))
    result = pipe(**kwargs)
    progress(85, "Encoding")
    if spec["kind"] == "video":
        diffusers.utils.export_to_video(result.frames[0], str(out_path), fps=job["fps"])
    else:
        result.images[0].save(out_path)


async def stream_video_job(job_id: str) -> AsyncIterator[str]:
    job = _JOBS.get(job_id)
    if not job:
        yield _sse("error", {"code": "job_not_found"})
        return
    spec = CATALOG[job["model_id"]]
    ext = ".mp4" if spec["kind"] == "video" else ".png"
    out_path = paths.MEDIA_DIR / f"{job_id}{ext}"
    updates: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    job["status"] = "running"

    def progress(pct: int, stage: str) -> None:
        loop.call_soon_threadsafe(updates.put_nowait, (pct, stage))

    task = asyncio.create_task(asyncio.to_thread(_run_pipeline, job, out_path, progress))
    while not task.done() or not updates.empty():
        try:
            pct, stage = await asyncio.wait_for(updates.get(), timeout=0.5)
            job["progress"] = pct
            yield _sse("progress", {"job_id": job_id, "progress": pct, "stage": stage})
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
    meta = {"model_id": job["model_id"], "is_neural": True, "source": "generated", "aspect": job["aspect"], "camera": job["camera"], "seed": job["seed"],
            "seed_locked": job["seed_lock"], "duration_sec": job["duration_sec"], "fps": job["fps"], "motion": job["motion"], "width": w, "height": h,
            "take_number": job["take_number"], "start_frame": job["start_frame"], "size_bytes": out_path.stat().st_size}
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


def export_video(media_id: str, resolution: str = "720p") -> dict[str, Any]:
    src = db.media_item(media_id)
    if not src or src["kind"] != "video":
        raise FileNotFoundError("Source video not found.")
    src_path = paths.MEDIA_DIR / src["file_name"]
    if not src_path.exists():
        raise FileNotFoundError("Media file missing.")
    if resolution not in EXPORT_HEIGHTS:
        raise ValueError("Resolution must be 480p, 720p or 1080p.")
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise GenerationUnavailable("ffmpeg_missing", "ffmpeg is required to export MP4.")
    paths.ensure_dirs()
    export_name = f"{Path(src['file_name']).stem}_{resolution}.mp4"
    out_path = paths.EXPORT_DIR / export_name
    proc = subprocess.run([ffmpeg, "-y", "-i", str(src_path), "-vf", f"scale=-2:{EXPORT_HEIGHTS[resolution]}", "-c:v", "libx264", "-preset", "fast",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)], capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not out_path.exists():
        out_path.unlink(missing_ok=True)
        raise GenerationUnavailable("export_failed", "Export failed; the source file could not be re-encoded.")
    return {"ok": True, "resolution": resolution, "file_name": export_name, "download_url": f"/api/exports/file/{export_name}", "size_bytes": out_path.stat().st_size}
