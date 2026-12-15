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
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

ASPECT_IMAGE_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (1024, 576),
    "9:16": (576, 1024),
    "1:1": (1024, 1024),
}
SDXL_TURBO_DIMS: dict[str, tuple[int, int]] = {
    "16:9": (768, 432),
    "9:16": (432, 768),
    "1:1": (640, 640),
}

_THUMBNAIL_CUE_RE = re.compile(
    r"(?:youtube|thumbnail|poster|cover|ثامبنيل|غلاف|صورة\s*مصغرة|يوتيوب|عنوان\s*على\s*الصورة)",
    re.IGNORECASE,
)
_PORTRAIT_EDIT_CUE_RE = re.compile(
    r"(?:edit|retouch|fix|hair|suit|meeting|outfit|attire|background|عدل|عدّل|صلح|صلّح|شعر|بدلة|اجتماع|ملابس|اضبط|تعديل)",
    re.IGNORECASE,
)
_QUOTED_ARABIC_RE = re.compile(r"[«\"“]([^»\"”\n]{2,90})[»\"”]")


def unload_neural_memory() -> None:
    """Releases loaded MPS/MLX caches and runs GC between ensemble stages for 18GB M3 Pro safety."""
    gc.collect()
    if "torch" in sys.modules:
        with contextlib.suppress(RuntimeError, AttributeError):
            torch = sys.modules["torch"]
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
                torch.mps.empty_cache()
    if "mlx.core" in sys.modules:
        with contextlib.suppress(RuntimeError, AttributeError):
            mx = sys.modules["mlx.core"]
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
            elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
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


def _fallback_english_prompt(prompt: str, mode: str, *, contract: Any | None = None) -> str:
    clean = re.sub(r"https?://\S+", " ", prompt or "").strip()
    era_cls = getattr(contract, "era_classification", None)
    photoreal = (
        "photorealistic 35mm documentary cinema, ARRI Alexa natural lighting, "
        "physically accurate architecture and materials, no plastic CGI, no cartoon glow"
    )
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
        if era_cls == "modern_contemporary":
            return (
                f"ultra-detailed {photoreal}, crisp authentic 2026 architecture and modern vehicles, "
                "natural golden-hour lighting, shallow depth of field, sharp focus, no text or watermarks"
            )
        if era_cls == "future_scifi":
            return (
                f"ultra-detailed {photoreal}, precision clean scientific engineering and environmental architecture, "
                "natural daylight, sharp focus, no text or watermarks"
            )
        if era_cls == "pre_1900_historical":
            return (
                f"ultra-detailed {photoreal}, authentic historical period architecture, weathered stone and earth textures, "
                "natural golden-hour lighting, sharp focus, no text or watermarks"
            )
        return (
            f"ultra-detailed {photoreal}, natural golden-hour lighting, shallow depth of field, sharp focus, no text or watermarks"
        )
    return f"{clean}, {photoreal}, natural lighting, sharp focus, 8k"


def _pick_local_ollama_model() -> str | None:
    if os.environ.get("RHENIUM_HEADLESS") == "1":
        return None
    try:
        with httpx.Client(timeout=1.5, trust_env=False) as client:
            r = client.get(f"{OLLAMA_BASE}/api/tags")
            if r.status_code != 200:
                return None
            names = [str(m.get("name") or "") for m in r.json().get("models", []) if m.get("name")]
            for pref in ("rhenium-chat:v1", "qwen3:14b", "qwen2.5:14b", "qwen3.5:9b", "qwen2.5:7b", "qwen3:8b", "gemma3"):
                match = next((n for n in names if pref in n.lower() and "coder" not in n.lower()), None)
                if match:
                    return match
            non_coder = [n for n in names if "coder" not in n.lower()]
            return non_coder[0] if non_coder else (names[0] if names else None)
    except (httpx.HTTPError, ValueError, OSError):
        return None


_PHOTO_CUE_MAP: dict[str, str] = {
    "فوتوغرافية": "photorealistic 35mm DSLR photograph",
    "سينمائية": "dramatic cinematic film frame, golden rim light, crisp textures",
    "غروب": "warm golden sunset sky, long shadows",
    "الغروب": "warm golden sunset sky, long shadows",
    "فجر": "soft dawn sunrise mist, morning golden light",
    "ليل": "moody twilight night atmosphere, warm lantern glow",
    "الليل": "moody twilight night atmosphere, warm lantern glow",
    "تاريخية": "authentic historical documentary composition",
    "معمارية": "architectural wide-angle perspective, crisp geometric stonework",
}


def _translate_arabic_anchors_to_english(
    user_prompt: str,
    mode: str,
    anchors: list[str],
) -> tuple[str | None, int]:
    """Fast zero-VRAM bilingual prompt translation from Arabic entities & photographic cues."""
    from rhenium_stack.narrative_compiler import (
        ARABIC_TO_ENGLISH_ENTITY_MAP,
        _normalize_ar,
    )

    norm = _normalize_ar(user_prompt)
    tokens = set(norm.split())
    entity_phrases: list[str] = []
    for a in anchors:
        if a and a not in entity_phrases:
            entity_phrases.append(a)
    for ar_key, en_candidates in ARABIC_TO_ENGLISH_ENTITY_MAP.items():
        k_norm = _normalize_ar(ar_key)
        k_bare = k_norm[2:] if k_norm.startswith("ال") and len(k_norm) > 4 else k_norm
        if (k_norm in norm or (len(k_bare) >= 3 and k_bare in tokens)) and en_candidates:
            phrase = en_candidates[0]
            if phrase not in entity_phrases:
                entity_phrases.append(phrase)

    cues: list[str] = []
    for ar_cue, en_cue in _PHOTO_CUE_MAP.items():
        c_norm = _normalize_ar(ar_cue)
        if c_norm in norm and en_cue not in cues:
            cues.append(en_cue)

    if not entity_phrases:
        return None, 0

    style_prefix = (
        "dramatic high-contrast YouTube thumbnail photograph, sharp focus, no embedded text"
        if mode == "youtube_thumbnail"
        else "ultra-detailed photorealistic 35mm DSLR documentary photograph, sharp focus, no text"
    )
    parts = [style_prefix, *entity_phrases[:6], *(cues[:3] or ["natural golden-hour lighting"])]
    return ", ".join(parts)[:600], len(entity_phrases)


def architect_image_prompt(
    user_prompt: str,
    *,
    has_reference: bool = False,
    ollama_model: str | None = None,
) -> dict[str, Any]:
    """Stage 1: Grounds entities + translates Arabic/English request into diffusion-grade English prompt."""
    from backend.services.entity_grounding import EntityGroundingEngine
    from backend.services.prompt_contract import PromptContractExtractor
    from rhenium_stack import media_learner
    from rhenium_stack.narrative_compiler import elevate_creative_spec
    from rhenium_stack.silicon_governor import get_ollama_ps

    contract = PromptContractExtractor.extract(user_prompt, duration_s=4.0)
    grounding = EntityGroundingEngine().resolve(
        user_prompt,
        allow_online=(os.environ.get("RHENIUM_HEADLESS") != "1"),
        timeout_s=2.5,
        era_classification=contract.era_classification,
    )

    mode = _detect_image_mode(user_prompt, has_reference=has_reference)
    overlay = _extract_requested_overlay(user_prompt, mode)
    elevated = elevate_creative_spec(user_prompt, domain="image")

    if not _has_arabic(user_prompt):
        base_eng = str(elevated.get("elevated_brief") or _fallback_english_prompt(user_prompt, mode, contract=contract))
        grounded_eng = EntityGroundingEngine.compose_grounded_prompt(base_eng, grounding)
        eng = media_learner.enrich_prompt_with_taste(grounded_eng, kind="image")
        return {
            "mode": mode,
            "english_prompt": eng[:2400],
            "overlay_text": overlay,
            "architect_model": "bilingual_anchor_fast",
            "prompt_contract": contract.to_dict(),
            "grounded_entities": grounding["entity_ids"],
        }

    # Avoid cold-loading 4.7 GB Ollama under an evicted Metal state when concrete Arabic anchors translate directly
    translated, anchor_hits = _translate_arabic_anchors_to_english(
        user_prompt, mode, list(elevated.get("anchors") or [])
    )
    if translated and (anchor_hits >= 2 or grounding["entity_ids"]):
        if os.environ.get("RHENIUM_HEADLESS") == "1":
            ps_models: list[dict[str, Any]] = []
        else:
            _, ps_models = get_ollama_ps()
        if not ps_models:
            grounded_tr = EntityGroundingEngine.compose_grounded_prompt(translated, grounding)
            eng = media_learner.enrich_prompt_with_taste(grounded_tr, kind="image")
            return {
                "mode": mode,
                "english_prompt": eng[:2400],
                "overlay_text": overlay,
                "architect_model": "bilingual_anchor_fast",
                "prompt_contract": contract.to_dict(),
                "grounded_entities": grounding["entity_ids"],
            }

    chosen_model = ollama_model or _pick_local_ollama_model()

    if chosen_model and os.environ.get("RHENIUM_HEADLESS") != "1":
        sys_msg = (
            "You are a photographic prompt architect for local diffusion models (FLUX / SDXL-Turbo / InstructPix2Pix). "
            'Return ONLY valid JSON: {"english_prompt": "...", "overlay_arabic": null or "..."}. '
            "Translate the user's request into vivid, concrete photographic English (camera, lens, lighting, textures, composition). "
            "Preserve the exact era and subject. Never include text inside english_prompt."
        )
        with contextlib.suppress(httpx.HTTPError, ValueError, OSError), httpx.Client(timeout=15.0, trust_env=False) as client:
            resp = client.post(
                f"{OLLAMA_BASE}/api/chat",
                json={
                    "model": chosen_model,
                    "stream": False,
                    "think": False,
                    "keep_alive": 0,
                    "format": {
                        "type": "object",
                        "required": ["english_prompt"],
                        "properties": {
                            "english_prompt": {"type": "string"},
                            "overlay_arabic": {"type": ["string", "null"]},
                        },
                    },
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"era={contract.era_classification}\nmode={mode}\nbrief={elevated['elevated_brief']}"},
                    ],
                    "options": {"temperature": 0.2, "num_predict": 70, "num_ctx": 1024},
                },
            )
            if resp.status_code == 200:
                raw = re.sub(r"<think>[\s\S]*?</think>", "", str(resp.json().get("message", {}).get("content", "")), flags=re.IGNORECASE).strip()
                m_json = re.search(r"\{[\s\S]*\}", raw)
                if m_json:
                    parsed = json.loads(m_json.group(0))
                    eng = str(parsed.get("english_prompt") or "").strip()
                    ov = parsed.get("overlay_arabic")
                    if eng:
                        eng = EntityGroundingEngine.compose_grounded_prompt(eng, grounding)
                        eng = media_learner.enrich_prompt_with_taste(eng, kind="image")
                        return {
                            "mode": mode,
                            "english_prompt": eng[:2400],
                            "overlay_text": str(ov).strip() if ov else overlay,
                            "architect_model": chosen_model,
                            "prompt_contract": contract.to_dict(),
                            "grounded_entities": grounding["entity_ids"],
                        }

    fallback_eng = EntityGroundingEngine.compose_grounded_prompt(
        translated or _fallback_english_prompt(user_prompt, mode, contract=contract),
        grounding,
    )
    return {
        "mode": mode,
        "english_prompt": media_learner.enrich_prompt_with_taste(fallback_eng, kind="image"),
        "overlay_text": overlay,
        "architect_model": "deterministic_fallback",
        "prompt_contract": contract.to_dict(),
        "grounded_entities": grounding["entity_ids"],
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
    from mflux.models.common.config.model_config import ModelConfig  # type: ignore
    from mflux.models.flux.variants.txt2img.flux import Flux1  # type: ignore

    flux = Flux1(quantize=4, model_config=ModelConfig.schnell())
    try:
        image = flux.generate_image(
            seed=seed,
            prompt=prompt,
            num_inference_steps=4,
            height=height,
            width=width,
        )
        out_path.unlink(missing_ok=True)
        image.save(path=str(out_path), overwrite=True)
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


_DEFAULT_DIFFUSERS_RUNNER = _run_diffusers_image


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
    scene_ir: Any | None = None,
) -> dict[str, Any]:
    """Executes the 4-stage Neuro-Symbolic Neural Image Ensemble or Cartography v2 without fake cards."""
    from backend.services.metal_memory_guard import (
        apply_thermal_thread_caps,
        thermal_cooldown_if_needed,
    )
    from rhenium_stack import (
        aces_grading,
        cartographic_engine,
        micro_surgery,
        mlx_image_engine,
        synthesis_core,
    )
    from rhenium_stack.silicon_governor import (
        acquire_metal_lease,
        evict_ollama_blocking,
        read_silicon_memory_telemetry,
    )

    if reference_image is None and backend_runner is None and (
        model_id == "cartography-50m-v2" or cartographic_engine.is_cartography_prompt(prompt)
    ):
        map_dims = {"16:9": (1920, 1080), "9:16": (1080, 1920), "1:1": (1440, 1440)}.get(aspect, (1920, 1080))
        if progress_cb:
            progress_cb(35, "Rendering 2x-supersampled 50m Arabic Cartography")
        res_map = cartographic_engine.render_historical_map(
            prompt,
            out_path,
            width=map_dims[0],
            height=map_dims[1],
        )
        if progress_cb:
            progress_cb(96, "Saved 50m Arabic Cartography PNG")
        return {
            "ok": True,
            "mode": "cartography",
            "engine_used": "cartographic_engine_v2",
            "english_prompt": f"Natural Earth 50m cartography: {res_map['title_ar']}",
            "overlay_text": None,
            "architect_model": "cartographic_engine_v2",
            "width": res_map["width"],
            "height": res_map["height"],
            "out_path": str(out_path),
            "cartography": res_map,
        }

    dims_map = SDXL_TURBO_DIMS if model_id == "sdxl-turbo-local" else ASPECT_IMAGE_DIMS
    width, height = dims_map.get(aspect, (768, 432) if model_id == "sdxl-turbo-local" else (1024, 1024))
    if progress_cb:
        progress_cb(18, "Stage 1/3: Architecting photographic diffusion prompt")
    arch = architect_image_prompt(prompt, has_reference=reference_image is not None)
    unload_neural_memory()
    if (
        backend_runner is None
        and os.environ.get("RHENIUM_HEADLESS") != "1"
        and str(arch.get("architect_model") or "") not in {"deterministic_fallback", "bilingual_anchor_fast"}
    ):
        evict_ollama_blocking(timeout_s=8.0)

    if progress_cb:
        label = "FLUX.2-klein-4B Edit" if (reference_image and "flux2" in model_id) else ("Portrait Retouch (Img2Img)" if reference_image else model_id)
        progress_cb(42, f"Stage 2/3: Running neural diffusion ({label})")

    cond_pack = synthesis_core.compile_long_conditioning(arch["english_prompt"], scene_ir=scene_ir)
    conditioned_prompt = cond_pack["t5_prompt"] if scene_ir is not None else arch["english_prompt"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    engine_used = model_id
    apply_thermal_thread_caps(os.environ, max_threads=4)
    ctx = acquire_metal_lease("diffusion", required_gb=6.5) if (manage_memory and backend_runner is None) else contextlib.nullcontext()
    with ctx as lease:
        if backend_runner is not None:
            backend_runner(
                prompt=conditioned_prompt,
                model_id=model_id,
                weights_path=weights_path,
                width=width,
                height=height,
                seed=seed,
                reference_image=reference_image,
                out_path=out_path,
            )
        elif model_id == "flux2-klein-4b-mflux-4bit" and mlx_image_engine.default_mflux_python() is not None:
            engine_used = "flux2_klein_4b_mlx_4bit"
            mlx_image_engine.render_flux2_klein_batch(
                [
                    {
                        "prompt": conditioned_prompt,
                        "width": width,
                        "height": height,
                        "seed": seed,
                        "steps": 4,
                        "reference_image": str(reference_image) if reference_image else None,
                        "out_path": str(out_path),
                    }
                ],
                weights_path,
            )
        elif model_id == "z-image-turbo-mflux-4bit" and mlx_image_engine.default_mflux_python() is not None:
            from rhenium_stack import atomic_model_store

            if reference_image is not None and atomic_model_store.is_model_ready("flux2-klein-4b-mflux-4bit"):
                engine_used = "flux2_klein_4b_mlx_4bit"
                flux2_wdir = atomic_model_store.model_final_dir("flux2-klein-4b-mflux-4bit")
                mlx_image_engine.render_flux2_klein_batch(
                    [
                        {
                            "prompt": conditioned_prompt,
                            "width": width,
                            "height": height,
                            "seed": seed,
                            "steps": 4,
                            "reference_image": str(reference_image),
                            "out_path": str(out_path),
                        }
                    ],
                    flux2_wdir,
                )
            else:
                engine_used = "z_image_turbo_mlx_4bit"
                mlx_image_engine.render_z_image_turbo_batch(
                    [
                        {
                            "prompt": conditioned_prompt,
                            "width": width,
                            "height": height,
                            "seed": seed,
                            "steps": 8,
                            "reference_image": str(reference_image) if reference_image else None,
                            "out_path": str(out_path),
                        }
                    ],
                    weights_path,
                )
        elif model_id == "flux-1-schnell-local" and reference_image is None and mflux_available():
            engine_used = "mflux_flux1_schnell_4bit"
            mlx_image_engine.render_flux_schnell_mlx(
                conditioned_prompt,
                width,
                height,
                seed,
                out_path,
                weights_path=weights_path if weights_path.is_dir() else None,
            )
        elif model_id == "sdxl-turbo-local" and reference_image is None and (weights_path / "model_index.json").is_file() and _run_diffusers_image is _DEFAULT_DIFFUSERS_RUNNER:
            engine_used = "sdxl_turbo_draft"
            wm = (
                float(lease["mps_watermark_ratio"])
                if isinstance(lease, dict) and lease.get("mps_watermark_ratio") is not None
                else float(read_silicon_memory_telemetry()["mps_watermark_ratio"])
            )
            mlx_image_engine.render_sdxl_turbo_batch(
                [{"prompt": conditioned_prompt, "width": width, "height": height, "seed": seed, "out_path": str(out_path)}],
                weights_path,
                watermark_ratio=wm,
            )
        else:
            _run_diffusers_image(
                prompt=conditioned_prompt,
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

    if out_path.is_file() and backend_runner is None:
        from PIL import Image

        with Image.open(out_path) as raw_im:
            surg_im, _ = micro_surgery.run_instance_micro_surgery(raw_im)
            r_mode = scene_ir.optics.realism_mode if scene_ir is not None else "raw_documentary_realism"
            graded_im, _ = aces_grading.apply_acescg_grade(surg_im, realism_mode=r_mode, seed=seed)
            graded_im.save(out_path, format="PNG")

    unload_neural_memory()
    thermal_cooldown_if_needed()
    if out_path.is_file() and os.environ.get("RHENIUM_HEADLESS") != "1":
        with contextlib.suppress(Exception):
            from rhenium_stack import media_learner

            media_learner.record_successful_render("image", prompt=prompt, aspect=aspect, style=arch["mode"])
    if progress_cb:
        progress_cb(96, "Saved neural PNG")
    return {
        "ok": True,
        "mode": arch["mode"],
        "engine_used": engine_used,
        "english_prompt": arch["english_prompt"],
        "overlay_text": arch.get("overlay_text"),
        "architect_model": arch.get("architect_model"),
        "width": width,
        "height": height,
        "out_path": str(out_path),
        "metal_lease": lease if isinstance(lease, dict) else None,
    }
