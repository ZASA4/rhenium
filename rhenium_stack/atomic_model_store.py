"""Atomic Content-Addressed Model Store for RHENIUM v1.0 (Pinned manifests, zero .onnx bloat, zero license blockers)."""
from __future__ import annotations

import concurrent.futures
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

if importlib.util.find_spec("hf_transfer") is not None:
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

HF_BASE = "https://huggingface.co"
READY_MARKER = ".ready.json"

MODEL_ALIASES: dict[str, str] = {
    "sdxl-turbo": "sdxl-turbo-local",
    "instruct-pix2pix": "instruct-pix2pix-local",
    "flux-schnell": "flux-1-schnell-local",
    "flux2-klein": "flux2-klein-4b-mflux-4bit",
    "z-image-turbo": "z-image-turbo-mflux-4bit",
    "ltx-2.3": "ltx-2.3-mlx-q4",
    "ltx-video": "ltx-video-2b",
    "wan2.1-1.3b": "wan2.1-t2v-1.3b",
    "clip-auditor": "clip-vit-b32",
    "htdemucs": "htdemucs-vocal",
    "rhenium-instant-director": "rhenium-cinema-stack",
}

PINNED_MANIFESTS: dict[str, dict[str, Any]] = {
    "sdxl-turbo-local": {
        "name": "SDXL-Turbo",
        "kind": "image",
        "repo": "stabilityai/sdxl-turbo",
        "variant": "fp16",
        "files": [
            "model_index.json",
            "scheduler/scheduler_config.json",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "text_encoder_2/config.json",
            "text_encoder_2/model.fp16.safetensors",
            "tokenizer/merges.txt",
            "tokenizer/special_tokens_map.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/vocab.json",
            "tokenizer_2/merges.txt",
            "tokenizer_2/special_tokens_map.json",
            "tokenizer_2/tokenizer_config.json",
            "tokenizer_2/vocab.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
    },
    "instruct-pix2pix-local": {
        "name": "InstructPix2Pix (Photo Edit)",
        "kind": "image",
        "repo": "timbrooks/instruct-pix2pix",
        "variant": "fp16",
        "files": [
            "model_index.json",
            "scheduler/scheduler_config.json",
            "text_encoder/config.json",
            "text_encoder/model.fp16.safetensors",
            "tokenizer/merges.txt",
            "tokenizer/special_tokens_map.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/vocab.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.fp16.safetensors",
        ],
    },
    "flux-1-schnell-local": {
        "name": "FLUX.1-schnell",
        "kind": "image",
        "repo": "dhairyashil/FLUX.1-schnell-mflux-4bit",
        "variant": "4bit",
        "files": [
            "config.json",
            "text_encoder/0.safetensors",
            "text_encoder_2/0.safetensors",
            "text_encoder_2/1.safetensors",
            "tokenizer/merges.txt",
            "tokenizer/special_tokens_map.json",
            "tokenizer/tokenizer_config.json",
            "tokenizer/vocab.json",
            "tokenizer_2/added_tokens.json",
            "tokenizer_2/special_tokens_map.json",
            "tokenizer_2/spiece.model",
            "tokenizer_2/tokenizer_config.json",
            "transformer/0.safetensors",
            "transformer/1.safetensors",
            "transformer/2.safetensors",
            "transformer/3.safetensors",
            "vae/0.safetensors",
        ],
    },
    "htdemucs-vocal": {
        "name": "Demucs Neural Studio (htdemucs)",
        "kind": "audio",
        "repo": "dl.fbaipublicfiles.com/demucs/htdemucs",
        "direct_url": "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th",
        "subdir": "demucs",
        "files": ["955717e8-8726e21a.th"],
        "min_bytes": {"955717e8-8726e21a.th": 50_000_000},
    },
    "rhenium-cinema-stack": {
        "name": "RHENIUM Cinema Stack",
        "kind": "video",
        "repo": "stabilityai/sdxl-turbo",
        "depends_on": "sdxl-turbo-local",
    },
    "ltx-video-2b": {
        "name": "LTX-Video 0.9.5 (2B DiT)",
        "kind": "video",
        "repo": "Lightricks/LTX-Video-0.9.5",
        "variant": "bf16",
        "files": [
            "model_index.json",
            "scheduler/scheduler_config.json",
            "tokenizer/added_tokens.json",
            "tokenizer/special_tokens_map.json",
            "tokenizer/spiece.model",
            "tokenizer/tokenizer_config.json",
            "text_encoder/config.json",
            "text_encoder/model.safetensors.index.json",
            "text_encoder/model-00001-of-00004.safetensors",
            "text_encoder/model-00002-of-00004.safetensors",
            "text_encoder/model-00003-of-00004.safetensors",
            "text_encoder/model-00004-of-00004.safetensors",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ],
    },
    "wan2.1-t2v-1.3b": {
        "name": "Wan2.1-T2V-1.3B",
        "kind": "video",
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "variant": "bf16",
        "files": [
            "model_index.json",
            "scheduler/scheduler_config.json",
            "tokenizer/special_tokens_map.json",
            "tokenizer/spiece.model",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
            "text_encoder/config.json",
            "text_encoder/model.safetensors.index.json",
            "text_encoder/model-00001-of-00005.safetensors",
            "text_encoder/model-00002-of-00005.safetensors",
            "text_encoder/model-00003-of-00005.safetensors",
            "text_encoder/model-00004-of-00005.safetensors",
            "text_encoder/model-00005-of-00005.safetensors",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors.index.json",
            "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
        ],
    },
    "clip-vit-b32": {
        "name": "CLIP-ViT-B-32 Pixel Auditor",
        "kind": "vision",
        "repo": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
        "variant": "fp32",
        "files": [
            "config.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "model.safetensors",
        ],
    },
    "flux2-klein-4b-mflux-4bit": {
        "name": "FLUX.2-klein-4B (Fast + Edit MLX)",
        "kind": "image",
        "repo": "ar9av/FLUX.2-klein-4B-mflux-4bit",
        "variant": "4bit",
        "preprovisioned_dirs": ["text_encoder", "tokenizer", "transformer", "vae"],
        "files": [],
    },
    "z-image-turbo-mflux-4bit": {
        "name": "Z-Image-Turbo (Ultra 6B MLX)",
        "kind": "image",
        "repo": "filipstrand/Z-Image-Turbo-mflux-4bit",
        "variant": "4bit",
        "preprovisioned_dirs": ["text_encoder", "tokenizer", "transformer", "vae"],
        "files": [],
    },
    "ltx-2.3-mlx-q4": {
        "name": "LTX-2.3 Q4 Distilled 1.1 (Native MLX)",
        "kind": "video",
        "repo": "dgrauet/ltx-2.3-mlx-q4",
        "variant": "q4",
        "files": [
            "transformer-distilled-1.1.safetensors",
            "connector.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
            "config.json",
        ],
    },
    "gemma-3-12b-it-4bit": {
        "name": "Gemma 3 12B IT 4-bit (LTX-2.3 Text Encoder)",
        "kind": "text_encoder",
        "repo": "mlx-community/gemma-3-12b-it-4bit",
        "variant": "4bit",
        "preprovisioned_dirs": [],
        "files": ["config.json"],
    },
}


def default_models_root() -> Path:
    override = os.environ.get("RHENIUM_DATA_DIR") or os.environ.get("RHENIUM_VAULT_DIR")
    if override:
        base = Path(override).expanduser().resolve()
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Rhenium"
    else:
        base = Path.home() / ".local" / "share" / "rhenium"
    return base / "models"


def resolve_model_id(model_id: str) -> str:
    clean = (model_id or "").strip()
    return MODEL_ALIASES.get(clean, clean)


def model_final_dir(model_id: str, models_root: Path | None = None) -> Path:
    mid = resolve_model_id(model_id)
    root = (models_root or default_models_root()).resolve()
    manifest = PINNED_MANIFESTS.get(mid) or {}
    sub = manifest.get("subdir")
    return (root / str(sub)) if sub else (root / mid)


def model_staging_dir(model_id: str, models_root: Path | None = None) -> Path:
    mid = resolve_model_id(model_id)
    root = (models_root or default_models_root()).resolve()
    return root / ".staging" / mid


def validate_safetensors_header(path: Path) -> bool:
    """Validates safetensors 8-byte uint64 header length and JSON object payload."""
    try:
        size = path.stat().st_size
        if size < 16:
            return False
        with open(path, "rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return False
            hdr_len = struct.unpack("<Q", raw_len)[0]
            if hdr_len <= 0 or hdr_len > 64 * 1024 * 1024 or (8 + hdr_len) > size:
                return False
            hdr_bytes = fh.read(hdr_len)
        parsed = json.loads(hdr_bytes.decode("utf-8"))
        return isinstance(parsed, dict) and len(parsed) > 0
    except (OSError, struct.error, UnicodeDecodeError, ValueError):
        return False


def verify_manifest_integrity(target_dir: Path, model_id: str) -> tuple[bool, list[str]]:
    mid = resolve_model_id(model_id)
    manifest = PINNED_MANIFESTS.get(mid)
    if not manifest:
        return False, [f"Unknown model manifest: {model_id}"]
    if manifest.get("depends_on"):
        return verify_manifest_integrity(target_dir, str(manifest["depends_on"]))
    min_map: dict[str, int] = manifest.get("min_bytes") or {}
    errors: list[str] = []
    root_real = target_dir.resolve()
    for rel in manifest.get("files", []):
        fp = (root_real / rel).resolve()
        if os.path.commonpath([str(root_real), str(fp)]) != str(root_real) or not fp.is_file():
            errors.append(f"Missing required file: {rel}")
            continue
        req_min = int(min_map.get(rel, 1024 if rel.endswith(".safetensors") else 1))
        if fp.stat().st_size < req_min:
            errors.append(f"Truncated file {rel} ({fp.stat().st_size} < {req_min} B)")
            continue
        if rel.endswith(".safetensors") and not validate_safetensors_header(fp):
            errors.append(f"Corrupt safetensors header: {rel}")
    return len(errors) == 0, errors


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def promote_staged_model(model_id: str, models_root: Path | None = None, license_info: str = "open") -> Path:
    mid = resolve_model_id(model_id)
    staging_dir = model_staging_dir(mid, models_root=models_root)
    ok, errs = verify_manifest_integrity(staging_dir, mid)
    if not ok:
        raise ValueError("Integrity check failed: " + "; ".join(errs[:4]))
    manifest = PINNED_MANIFESTS[mid]
    final_dir = model_final_dir(mid, models_root=models_root)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists():
        shutil.rmtree(final_dir)
    os.replace(staging_dir, final_dir)
    file_hashes = {
        rel: {"bytes": (final_dir / rel).stat().st_size, "sha256": _sha256_file(final_dir / rel)}
        for rel in manifest.get("files", [])
    }
    ready_payload = {
        "model_id": mid,
        "repo": manifest.get("repo", ""),
        "variant": manifest.get("variant"),
        "license": license_info or "open",
        "files": file_hashes,
        "ready_at": time.time(),
    }
    (final_dir / READY_MARKER).write_text(json.dumps(ready_payload, indent=2), encoding="utf-8")
    return final_dir


def read_ready_metadata(model_id: str, models_root: Path | None = None) -> dict[str, Any] | None:
    marker = model_final_dir(model_id, models_root=models_root) / READY_MARKER
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def is_model_ready(model_id: str, models_root: Path | None = None) -> bool:
    mid = resolve_model_id(model_id)
    if mid == "rhenium-cinema-stack":
        return (
            is_model_ready("z-image-turbo-mflux-4bit", models_root)
            or is_model_ready("flux2-klein-4b-mflux-4bit", models_root)
            or is_model_ready("sdxl-turbo-local", models_root)
            or is_model_ready("flux-1-schnell-local", models_root)
        )
    manifest = PINNED_MANIFESTS.get(mid)
    if not manifest:
        return False
    final_dir = model_final_dir(mid, models_root=models_root)
    if not final_dir.is_dir():
        return False
    pre_dirs = manifest.get("preprovisioned_dirs")
    if pre_dirs:
        return all((final_dir / d).is_dir() for d in pre_dirs) and any(
            (final_dir / d).glob("*.safetensors") for d in ("transformer", "vae") if (final_dir / d).is_dir()
        )
    if mid in {"ltx-2.3-mlx-q4", "gemma-3-12b-it-4bit"}:
        files_ok = all((final_dir / rel).is_file() for rel in manifest.get("files", []))
        if mid == "gemma-3-12b-it-4bit":
            return files_ok and any(final_dir.glob("*.safetensors"))
        return files_ok
    if not (final_dir / READY_MARKER).is_file():
        return False
    return all((final_dir / rel).is_file() for rel in manifest.get("files", []))


def _probe_remote_range(client: httpx.Client, url: str) -> tuple[int, bool]:
    """Probes Content-Length and byte-range support via HEAD (with Range fallback)."""
    try:
        head = client.head(url)
        if head.status_code < 400:
            cl = int(head.headers.get("content-length") or 0)
            accept_ranges = "bytes" in str(head.headers.get("accept-ranges") or "").lower()
            if cl > 0:
                return cl, accept_ranges
    except httpx.HTTPError:
        pass
    try:
        with client.stream("GET", url, headers={"Range": "bytes=0-0"}) as probe_r:
            cr = str(probe_r.headers.get("content-range") or "")
            if probe_r.status_code == 206 and "/" in cr:
                total_str = cr.rsplit("/", 1)[-1].strip()
                if total_str.isdigit():
                    return int(total_str), True
    except httpx.HTTPError:
        pass
    return 0, False


def _download_file_parallel_ranged(
    url: str,
    part: Path,
    dest: Path,
    expected_size: int,
    *,
    connections: int = 16,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int], None] | None = None,
) -> int:
    """16-connection parallel HTTP byte-range downloader preserving existing sequential .part prefix bytes."""
    ranged_flag = part.with_name(part.name + ".ranged")
    if ranged_flag.is_file():
        # Previous ranged run was interrupted mid-flight and may have sparse gaps; restart cleanly.
        part.unlink(missing_ok=True)
        ranged_flag.unlink(missing_ok=True)
    existing = part.stat().st_size if part.is_file() else 0
    if existing == expected_size and expected_size > 0:
        part.replace(dest)
        return expected_size
    if existing > expected_size > 0:
        part.unlink(missing_ok=True)
        existing = 0

    remaining = expected_size - existing
    min_chunk = 2 * 1024 * 1024
    worker_count = max(1, min(int(connections), max(1, remaining // min_chunk)))
    if worker_count <= 1 or remaining < 4 * 1024 * 1024:
        return 0

    part.parent.mkdir(parents=True, exist_ok=True)
    ranged_flag.write_text("1", encoding="utf-8")
    fd = os.open(str(part), os.O_RDWR | os.O_CREAT, 0o644)
    done_bytes = existing
    done_lock = threading.Lock()
    ranges: list[tuple[int, int]] = []
    span = remaining // worker_count
    cursor = existing
    for idx in range(worker_count):
        end = (expected_size - 1) if idx == worker_count - 1 else (cursor + span - 1)
        ranges.append((cursor, end))
        cursor = end + 1

    def _fetch_range(start: int, end: int) -> None:
        nonlocal done_bytes
        pos = start
        use_env = not url.startswith(("http://127.0.0.1", "http://localhost"))
        for attempt in range(4):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Download cancelled.")
            try:
                with (
                    httpx.Client(timeout=httpx.Timeout(25.0, connect=10.0), follow_redirects=True, trust_env=use_env) as rc,
                    rc.stream("GET", url, headers={"Range": f"bytes={pos}-{end}"}) as resp,
                ):
                    if resp.status_code != 206:
                        raise RuntimeError(f"Expected 206 Partial Content, got {resp.status_code}")
                    for chunk in resp.iter_bytes(1 << 18):
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("Download cancelled.")
                        if not chunk:
                            continue
                        os.pwrite(fd, chunk, pos)
                        pos += len(chunk)
                        with done_lock:
                            done_bytes += len(chunk)
                            cur_total = done_bytes
                        if progress_cb:
                            progress_cb(cur_total)
                if pos > end:
                    return
            except InterruptedError:
                raise
            except (httpx.HTTPError, OSError, RuntimeError):
                if attempt == 3:
                    raise
                time.sleep(0.4 * (attempt + 1))

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
            futs = [pool.submit(_fetch_range, s, e) for s, e in ranges]
            for fut in futs:
                fut.result()
    finally:
        os.close(fd)

    if part.stat().st_size < expected_size:
        raise RuntimeError(f"Ranged download incomplete ({part.stat().st_size} < {expected_size})")
    part.replace(dest)
    ranged_flag.unlink(missing_ok=True)
    return expected_size


def download_model_atomic(
    model_id: str,
    *,
    models_root: Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
    client_factory: Callable[[], httpx.Client] | None = None,
    parallel_connections: int = 16,
) -> dict[str, Any]:
    """Downloads pinned files strictly into .staging/<id>, verifies headers, and promotes via os.replace."""
    mid = resolve_model_id(model_id)
    if mid == "rhenium-cinema-stack":
        mid = "sdxl-turbo-local"
    manifest = PINNED_MANIFESTS.get(mid)
    if not manifest:
        raise ValueError(f"Unknown pinned model: {model_id}")

    staging_dir = model_staging_dir(mid, models_root=models_root)
    staging_dir.mkdir(parents=True, exist_ok=True)
    files_list: list[str] = list(manifest.get("files", []))
    direct_url = manifest.get("direct_url")
    license_id = "open"
    size_map: dict[str, int] = {}

    client = client_factory() if client_factory else httpx.Client(timeout=httpx.Timeout(120.0, connect=15.0), follow_redirects=True)
    with client:
        if not direct_url:
            meta_resp = client.get(f"{HF_BASE}/api/models/{manifest['repo']}?blobs=true")
            if meta_resp.status_code == 200:
                info = meta_resp.json()
                raw_lic = (info.get("cardData") or {}).get("license") or "open"
                license_id = str(raw_lic[0] if isinstance(raw_lic, list) and raw_lic else raw_lic)
                size_map = {str(s.get("rfilename")): int(s.get("size") or 0) for s in info.get("siblings", [])}
        elif len(files_list) == 1:
            cl, _ = _probe_remote_range(client, str(direct_url))
            if cl > 0:
                size_map[files_list[0]] = cl
        total_bytes = sum(size_map.get(f, 0) for f in files_list)
        completed_prefix = 0
        done_bytes = 0
        started = time.monotonic()

        for rel in files_list:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Download cancelled.")
            dest = (staging_dir / rel).resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            exp_size = size_map.get(rel, 0)
            if dest.is_file() and exp_size > 0 and dest.stat().st_size == exp_size:
                completed_prefix += exp_size
                done_bytes = completed_prefix
                continue
            url = str(direct_url) if direct_url else f"{HF_BASE}/{manifest['repo']}/resolve/main/{rel}"
            part = dest.with_name(dest.name + ".part")

            used_parallel = False
            if client_factory is None and parallel_connections > 1 and exp_size >= 4 * 1024 * 1024:
                probe_size, accepts_ranges = _probe_remote_range(client, url)
                target_size = probe_size or exp_size
                if accepts_ranges and target_size >= 4 * 1024 * 1024:
                    last_p_emit = -1.0

                    def _on_ranged_prog(
                        cur_file_bytes: int,
                        _prefix: int = completed_prefix,
                        _total: int = total_bytes,
                        _rel: str = rel,
                    ) -> None:
                        nonlocal last_p_emit, done_bytes
                        done_bytes = _prefix + cur_file_bytes
                        now = time.monotonic()
                        if progress_cb and (last_p_emit < 0 or now - last_p_emit > 0.2):
                            last_p_emit = now
                            elapsed = max(0.05, now - started)
                            progress_cb({
                                "model_id": mid,
                                "bytes": done_bytes,
                                "total_bytes": _total,
                                "percent": round(100.0 * done_bytes / _total, 1) if _total > 0 else None,
                                "speed_mbps": round((done_bytes * 8.0) / (elapsed * 1_000_000.0), 2),
                                "file": Path(_rel).name,
                            })

                    got = _download_file_parallel_ranged(
                        url,
                        part,
                        dest,
                        target_size,
                        connections=parallel_connections,
                        cancel_event=cancel_event,
                        progress_cb=_on_ranged_prog,
                    )
                    if got == target_size:
                        completed_prefix += got
                        done_bytes = completed_prefix
                        used_parallel = True

            if used_parallel:
                continue

            existing = part.stat().st_size if part.is_file() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 and (exp_size == 0 or existing < exp_size) else {}
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code == 416:
                    part.unlink(missing_ok=True)
                    existing = 0
                else:
                    resp.raise_for_status()
                if resp.status_code == 206 and existing > 0:
                    done_bytes = completed_prefix + existing
                    mode = "ab"
                else:
                    done_bytes = completed_prefix
                    mode = "wb"
                if direct_url and total_bytes == 0:
                    total_bytes = int(resp.headers.get("content-length") or 0) + (existing if resp.status_code == 206 else 0)
                last_emit = -1.0
                with open(part, mode) as fh:
                    for chunk in resp.iter_bytes(1 << 19):
                        if cancel_event and cancel_event.is_set():
                            part.unlink(missing_ok=True)
                            raise InterruptedError("Download cancelled.")
                        fh.write(chunk)
                        done_bytes += len(chunk)
                        now = time.monotonic()
                        if progress_cb and (last_emit < 0 or now - last_emit > 0.2):
                            last_emit = now
                            elapsed = max(0.05, now - started)
                            progress_cb({
                                "model_id": mid,
                                "bytes": done_bytes,
                                "total_bytes": total_bytes,
                                "percent": round(100.0 * done_bytes / total_bytes, 1) if total_bytes > 0 else None,
                                "speed_mbps": round((done_bytes * 8.0) / (elapsed * 1_000_000.0), 2),
                                "file": Path(rel).name,
                            })
            part.replace(dest)
            completed_prefix += dest.stat().st_size
            done_bytes = completed_prefix

    final_dir = promote_staged_model(mid, models_root=models_root, license_info=license_id)
    return {"ok": True, "model_id": mid, "final_dir": str(final_dir), "license": license_id}
