"""3-Stage Stacked Neural Image Ensemble (Photorealistic / Portrait Edit / YouTube Thumbnail).

Strictly NO fake text-on-grid cards or blurry gradient fallbacks:
- Stage 1: Local Prompt Architect (Qwen2.5-14B/7B via Ollama with deterministic offline fallback)
- Stage 2: Real Local Neural Diffusion (`mflux` FLUX.1-schnell 4-bit MLX OR `diffusers` MPS SDXL-Turbo / InstructPix2Pix)
- Stage 3: Optional Arabic Typography Compositor (ONLY when user asks for Arabic overlay text on thumbnails/maps)
"""
from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import os
import re
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

ASPECT_IMAGE_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "1:1": (768, 768),
}

_THUMBNAIL_CUE_RE = re.compile(
    r"(?:youtube|thumbnail|poster|cover|map|خريطة|ثامبنيل|غلاف|صورة\s*مصغرة|يوتيوب|عنوان\s*على\s*الصورة)",
    re.IGNORECASE,
)
_PORTRAIT_EDIT_CUE_RE = re.compile(
    r"(?:edit|retouch|fix|hair|suit|meeting|outfit|attire|background|عدل|عدّل|صلح|صلّح|شعر|بدلة|اجتماع|ملابس|اضبط|تعديل)",
    re.IGNORECASE,
)
_QUOTED_ARABIC_RE = re.compile(r"[«\"“]([^»\"”\n]{2,90})[»\"”]")


def unload_neural_memory() -> None:
    """Releases MPS/MLX caches and runs GC between ensemble stages for 18GB M3 Pro safety."""
    gc.collect()
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import torch  # type: ignore

        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import mlx.core as mx  # type: ignore

        if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()


def mflux_available() -> bool:
    return importlib.util.find_spec("mflux") is not None


def _has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def _detect_image_mode(prompt: str, has_reference: bool) -> str:
    if has_reference:
        return "portrait_edit"
    if _THUMBNAIL_CUE_RE.search(prompt or ""):
        return "youtube_thumbnail"
    if _PORTRAIT_EDIT_CUE_RE.search(prompt or "") and not _has_arabic(prompt):
        return "photorealistic"
    return "photorealistic"


def _extract_requested_overlay(prompt: str, mode: str) -> str | None:
    m = _QUOTED_ARABIC_RE.search(prompt or "")
    if m and _has_arabic(m.group(1)):
        return m.group(1).strip()
    if mode != "youtube_thumbnail":
        return None
    m_with = re.search(r"(?:مع\s*(?:نص|كتابة|عنوان)|بعنوان|with\s+text)\s*[:：]?\s*(.+)$", prompt, re.IGNORECASE)
    if m_with and _has_arabic(m_with.group(1)):
        return m_with.group(1).strip()[:72]
    return None


def _fallback_english_prompt(prompt: str, mode: str) -> str:
    clean = re.sub(r"https?://\S+", " ", prompt or "").strip()
    if mode == "portrait_edit":
        if _has_arabic(clean):
            return (
                "preserve facial identity and natural skin texture, neat professionally styled hair, "
                "crisp tailored formal business attire suitable for an executive meeting, balanced studio lighting, photorealistic"
            )
        return f"{clean}, preserve facial identity, natural lighting, photorealistic portrait retouch"
    if mode == "youtube_thumbnail":
        if _has_arabic(clean):
            return (
                "dramatic high-contrast cinematic YouTube thumbnail photograph, rule of thirds composition with clean copy space, "
                "8k DSLR photography, sharp focus, rich volumetric lighting, no embedded text"
            )
        return f"{clean}, dramatic high-contrast YouTube thumbnail photography, clean composition, sharp focus, no text"
    if _has_arabic(clean):
        return (
            "ultra-detailed photorealistic 35mm DSLR documentary photograph, authentic historical architecture and atmosphere, "
            "natural golden-hour lighting, shallow depth of field, sharp focus, 8k, no text or watermarks"
        )
    return f"{clean}, ultra-detailed photorealistic photography, natural lighting, sharp focus, 8k"


def _pick_local_ollama_model() -> str | None:
    if os.environ.get("RHENIUM_HEADLESS") == "1":
        return None
    try:
        with httpx.Client(timeout=1.0) as client:
            r = client.get(f"{OLLAMA_BASE}/api/tags")
            if r.status_code != 200:
                return None
            names = [str(m.get("name") or "") for m in r.json().get("models", []) if m.get("name")]
            for pref in ("qwen2.5:14b", "qwen3:14b", "qwen2.5:7b", "qwen3:8b", "gemma3"):
                match = next((n for n in names if pref in n.lower() and "coder" not in n.lower()), None)
                if match:
                    return match
            non_coder = [n for n in names if "coder" not in n.lower()]
            return non_coder[0] if non_coder else (names[0] if names else None)
    except (httpx.HTTPError, ValueError, OSError):
        return None


def architect_image_prompt(
    user_prompt: str,
    *,
    has_reference: bool = False,
    ollama_model: str | None = None,
) -> dict[str, Any]:
    """Stage 1: Translates Arabic/English request into diffusion-grade English prompt + optional Arabic overlay."""
    mode = _detect_image_mode(user_prompt, has_reference=has_reference)
    overlay = _extract_requested_overlay(user_prompt, mode)
    chosen_model = ollama_model or _pick_local_ollama_model()

    if chosen_model and os.environ.get("RHENIUM_HEADLESS") != "1":
        sys_msg = (
            "You are a photographic prompt architect for local diffusion models (FLUX / SDXL-Turbo / InstructPix2Pix). "
            'Return ONLY valid JSON: {"english_prompt": "...", "overlay_arabic": null or "..."}. '
            "Translate the user's request into vivid, concrete photographic English (camera, lens, lighting, textures, composition). "
            "Never include text inside english_prompt. Only set overlay_arabic when the user explicitly requests Arabic text on a YouTube thumbnail or map."
        )
        with contextlib.suppress(httpx.HTTPError, ValueError, OSError), httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{OLLAMA_BASE}/api/chat",
                json={
                    "model": chosen_model,
                    "stream": False,
                    "think": False,
                    "keep_alive": "3m",
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"mode={mode}\nrequest={user_prompt}"},
                    ],
                    "options": {"temperature": 0.25, "num_predict": 220},
                },
            )
            if resp.status_code == 200:
                raw = str(resp.json().get("message", {}).get("content", ""))
                m_json = re.search(r"\{[\s\S]*\}", raw)
                if m_json:
                    parsed = json.loads(m_json.group(0))
                    eng = str(parsed.get("english_prompt") or "").strip()
                    ov = parsed.get("overlay_arabic")
                    if eng:
                        from rhenium_stack import media_learner

                        eng = media_learner.enrich_prompt_with_taste(eng, kind="image")
                        return {
                            "mode": mode,
                            "english_prompt": eng[:600],
                            "overlay_text": str(ov).strip() if ov else overlay,
                            "architect_model": chosen_model,
                        }

    from rhenium_stack import media_learner

    return {
        "mode": mode,
        "english_prompt": media_learner.enrich_prompt_with_taste(_fallback_english_prompt(user_prompt, mode), kind="image"),
        "overlay_text": overlay,
        "architect_model": "deterministic_fallback",
    }


def _load_arabic_font(size: int, bold: bool = True) -> Any:
    from PIL import ImageFont

    candidates = [
        "/System/Library/Fonts/GeezaPro.ttc",
        "/System/Library/Fonts/SFArabic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            with contextlib.suppress(OSError, ValueError):
                return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _shape_rtl(text: str, max_chars: int = 24) -> list[str]:
    wrapped = textwrap.wrap(re.sub(r"\s+", " ", text.strip()), width=max_chars)[:3]
    if not _has_arabic(text):
        return wrapped
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return [get_display(arabic_reshaper.reshape(ln)) for ln in wrapped]
    except (ImportError, ValueError, RuntimeError):
        return wrapped


def composite_arabic_overlay(image: Any, overlay_text: str) -> Any:
    """Stage 3: Composites crisp shaped Arabic headline on top of a real neural photograph."""
    from PIL import Image, ImageDraw

    if not overlay_text or not overlay_text.strip():
        return image
    base = image.convert("RGBA")
    w, h = base.size
    scrim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(scrim)
    band_top = int(h * 0.60)
    for y in range(band_top, h):
        alpha = int(195 * ((y - band_top) / max(1, h - band_top)))
        sdraw.line([(0, y), (w, y)], fill=(6, 8, 12, alpha))
    composed = Image.alpha_composite(base, scrim).convert("RGB")
    draw = ImageDraw.Draw(composed)

    lines = _shape_rtl(overlay_text, max_chars=24)
    font = _load_arabic_font(max(28, w // 18), bold=True)
    line_h = max(36, w // 14)
    y_cursor = h - max(32, h // 16) - len(lines) * line_h
    for ln in lines:
        bbox = draw.textbbox((0, 0), ln, font=font)
        tw = bbox[2] - bbox[0]
        x = max(24, (w - tw) // 2)
        draw.text((x + 2, y_cursor + 2), ln, fill=(0, 0, 0), font=font)
        draw.text((x, y_cursor), ln, fill=(248, 250, 252), font=font)
        y_cursor += line_h
    return composed


def _run_mflux_t2i(prompt: str, width: int, height: int, seed: int, out_path: Path) -> Path:
    from mflux import Config, Flux1  # type: ignore

    flux = Flux1.from_name(model_name="schnell", quantize=4)
    try:
        image = flux.generate_image(
            seed=seed,
            prompt=prompt,
            config=Config(num_inference_steps=4, height=height, width=width),
        )
        image.save(path=str(out_path))
        return out_path
    finally:
        del flux
        unload_neural_memory()


def _detect_variant_kwargs(weights_path: Path) -> dict[str, Any]:
    ready_file = weights_path / ".ready.json"
    if ready_file.is_file():
        with contextlib.suppress(OSError, ValueError):
            meta = json.loads(ready_file.read_text(encoding="utf-8"))
            if meta.get("variant") == "fp16":
                return {"variant": "fp16"}
    has_fp16 = any(weights_path.rglob("*.fp16.safetensors"))
    has_fp32 = any(
        f.name.endswith(".safetensors") and ".fp16." not in f.name
        for f in weights_path.rglob("*.safetensors")
    )
    return {"variant": "fp16"} if (has_fp16 and not has_fp32) else {}


def _load_pipe_uncensored(cls: Any, weights_path: Path, **kwargs: Any) -> Any:
    try:
        pipe = cls.from_pretrained(str(weights_path), safety_checker=None, requires_safety_checker=False, **kwargs)
    except TypeError:
        pipe = cls.from_pretrained(str(weights_path), **kwargs)
    if hasattr(pipe, "safety_checker"):
        pipe.safety_checker = None
    if hasattr(pipe, "requires_safety_checker"):
        pipe.requires_safety_checker = False
    if hasattr(pipe, "enable_attention_slicing"):
        with contextlib.suppress(RuntimeError, AttributeError):
            pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        with contextlib.suppress(RuntimeError, AttributeError):
            pipe.enable_vae_slicing()
    return pipe


def _image_pixel_variance(image: Any) -> float:
    import numpy as np

    arr = np.asarray(image, dtype=np.float32)
    return float(arr.var()) if arr.size else 0.0


def _upcast_mps_vae(pipe: Any, device: str) -> None:
    """Prevents SDXL FP16 VAE NaN black-frame output on Apple Silicon MPS."""
    if device != "mps":
        return
    if hasattr(pipe, "upcast_vae"):
        with contextlib.suppress(RuntimeError, AttributeError):
            pipe.upcast_vae()
            return
    if hasattr(pipe, "vae") and pipe.vae is not None:
        with contextlib.suppress(RuntimeError, AttributeError):
            import torch  # type: ignore

            pipe.vae.to(dtype=torch.float32)


def _run_diffusers_image(
    *,
    prompt: str,
    model_id: str,
    weights_path: Path,
    width: int,
    height: int,
    seed: int,
    reference_image: Path | None,
    out_path: Path,
) -> Path:
    import diffusers  # type: ignore
    import torch  # type: ignore
    from PIL import Image

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)

    pipe = None
    fp16_kw = _detect_variant_kwargs(weights_path)
    try:
        if reference_image is not None:
            ref_img = Image.open(reference_image).convert("RGB").resize((width, height))
            if model_id == "instruct-pix2pix-local" or "instruct" in str(weights_path).lower():
                pipe = _load_pipe_uncensored(
                    diffusers.StableDiffusionInstructPix2PixPipeline,
                    weights_path,
                    torch_dtype=dtype,
                    **fp16_kw,
                ).to(device)
                _upcast_mps_vae(pipe, device)
                result = pipe(
                    prompt=prompt,
                    image=ref_img,
                    num_inference_steps=20,
                    image_guidance_scale=1.5,
                    guidance_scale=7.5,
                    generator=gen,
                )
            else:
                pipe = _load_pipe_uncensored(
                    diffusers.AutoPipelineForImage2Image,
                    weights_path,
                    torch_dtype=dtype,
                    **fp16_kw,
                ).to(device)
                _upcast_mps_vae(pipe, device)
                result = pipe(
                    prompt=prompt,
                    image=ref_img,
                    num_inference_steps=4 if "turbo" in model_id else 20,
                    strength=0.45,
                    guidance_scale=0.0 if "turbo" in model_id else 5.0,
                    generator=gen,
                )
        elif model_id == "flux-1-schnell-local":
            pipe = _load_pipe_uncensored(
                diffusers.FluxPipeline,
                weights_path,
                torch_dtype=torch.bfloat16 if device == "mps" else torch.float32,
            ).to(device)
            result = pipe(prompt=prompt, width=width, height=height, num_inference_steps=4, guidance_scale=0.0, generator=gen)
        else:
            pipe = _load_pipe_uncensored(
                diffusers.AutoPipelineForText2Image,
                weights_path,
                torch_dtype=dtype,
                **fp16_kw,
            ).to(device)
            _upcast_mps_vae(pipe, device)
            steps = 4 if "turbo" in model_id else 20
            guidance = 0.0 if "turbo" in model_id else 7.0
            result = pipe(
                prompt=prompt,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=gen,
            )
            if device == "mps" and _image_pixel_variance(result.images[0]) < 20.0:
                del pipe
                unload_neural_memory()
                pipe = _load_pipe_uncensored(
                    diffusers.AutoPipelineForText2Image,
                    weights_path,
                    torch_dtype=torch.float32,
                    **fp16_kw,
                ).to(device)
                gen_retry = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFF)
                result = pipe(
                    prompt=prompt,
                    width=width,
                    height=height,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    generator=gen_retry,
                )
        result.images[0].save(out_path, format="PNG")
        return out_path
    finally:
        if pipe is not None:
            del pipe
        unload_neural_memory()


def generate_neural_image(
    *,
    prompt: str,
    model_id: str,
    weights_path: Path,
    out_path: Path,
    aspect: str = "1:1",
    seed: int = 42,
    reference_image: Path | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    backend_runner: Callable[..., Path] | None = None,
    manage_memory: bool = True,
) -> dict[str, Any]:
    """Executes the 3-stage Neural Image Ensemble without any fake text-on-grid fallback."""
    width, height = ASPECT_IMAGE_DIMS.get(aspect, (768, 768))
    if progress_cb:
        progress_cb(18, "Stage 1/3: Architecting photographic diffusion prompt")
    arch = architect_image_prompt(prompt, has_reference=reference_image is not None)
    unload_neural_memory()

    if progress_cb:
        label = "Portrait Retouch (Img2Img)" if reference_image else model_id
        progress_cb(42, f"Stage 2/3: Running neural diffusion ({label})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    from rhenium_stack.memory_governor import acquire_compute_slot

    ctx = acquire_compute_slot("diffusion") if (manage_memory and backend_runner is None) else contextlib.nullcontext()
    with ctx:
        if backend_runner is not None:
            backend_runner(
                prompt=arch["english_prompt"],
                model_id=model_id,
                weights_path=weights_path,
                width=width,
                height=height,
                seed=seed,
                reference_image=reference_image,
                out_path=out_path,
            )
        elif model_id == "flux-1-schnell-local" and reference_image is None and mflux_available():
            _run_mflux_t2i(arch["english_prompt"], width, height, seed, out_path)
        else:
            _run_diffusers_image(
                prompt=arch["english_prompt"],
                model_id=model_id,
                weights_path=weights_path,
                width=width,
                height=height,
                seed=seed,
                reference_image=reference_image,
                out_path=out_path,
            )

    if arch.get("overlay_text") and out_path.is_file():
        if progress_cb:
            progress_cb(86, "Stage 3/3: Compositing shaped Arabic typography overlay")
        from PIL import Image

        with Image.open(out_path) as im:
            composited = composite_arabic_overlay(im, str(arch["overlay_text"]))
            composited.save(out_path, format="PNG")

    unload_neural_memory()
    if out_path.is_file() and os.environ.get("RHENIUM_HEADLESS") != "1":
        with contextlib.suppress(Exception):
            from rhenium_stack import media_learner

            media_learner.record_successful_render("image", prompt=prompt, aspect=aspect, style=arch["mode"])
    if progress_cb:
        progress_cb(96, "Saved neural PNG")
    return {
        "ok": True,
        "mode": arch["mode"],
        "english_prompt": arch["english_prompt"],
        "overlay_text": arch.get("overlay_text"),
        "architect_model": arch.get("architect_model"),
        "width": width,
        "height": height,
        "out_path": str(out_path),
    }
