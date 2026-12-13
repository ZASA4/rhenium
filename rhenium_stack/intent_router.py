"""2-Layer Command-First Intent Router (Zero LLM Refusal & Anti-Hallucination Boundary)."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Literal

import httpx
from pydantic import BaseModel

from rhenium_stack.media_downloader import (
    extract_clean_urls,
    normalize_arabic_numerals,
    parse_quality_selection,
)

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

ActionType = Literal[
    "download_media",
    "select_quality",
    "remove_music",
    "generate_image",
    "edit_image",
    "generate_video",
    "chat",
]


class ActionPlan(BaseModel):
    action: ActionType = "chat"
    url: str | None = None
    quality: str | None = None
    prompt: str = ""
    use_safari_cookies: bool = False
    layer: Literal["deterministic", "classifier", "fallback"] = "deterministic"


_DOWNLOAD_VERBS_RE = re.compile(
    r"(?:^/download\b|حمل|حمّل|تحمل|تحميل|نزل|نزّل|تنزيل|احفظ|هات|جيب|أعطني|اعطني|"
    r"اريد\s*(?:ال)?فيديو|أريد\s*(?:ال)?فيديو|بدي\s*(?:ال)?فيديو|ابغى\s*(?:ال)?فيديو|بجودة|بدقة|"
    r"\b(?:download|save|fetch|grab|rip|mp3|mp4|audio\s*only)\b|"
    r"(?<!\d)(?:144|240|360|480|720|1080|1440|2160)\s*p?(?!\d))",
    re.IGNORECASE,
)
_REMOVE_MUSIC_RE = re.compile(
    r"(?:^/remove-music\b|احذف\s*(?:ال)?موسيقى|شيل\s*(?:ال)?موسيقى|ازالة\s*(?:ال)?موسيقى|إزالة\s*(?:ال)?موسيقى|"
    r"بدون\s*موسيقى|اعزل\s*(?:ال)?صوت|\b(?:remove\s+music|isolate\s+vocals|vocals\s+only|no\s+music)\b)",
    re.IGNORECASE,
)
_IMAGE_CMD_RE = re.compile(
    r"(?:^/image\b|ولد\s*صورة|ولّد\s*صورة|انشئ\s*صورة|أنشئ\s*صورة|صمم\s*صورة|ارسم\s*لي|"
    r"\b(?:generate\s+(?:an?\s+)?image|edit\s+(?:this\s+)?(?:photo|image|portrait))\b)",
    re.IGNORECASE,
)
_VIDEO_CMD_RE = re.compile(
    r"(?:^/video\b|ولد\s*فيديو|ولّد\s*فيديو|انشئ\s*فيديو|أنشئ\s*فيديو|\bgenerate\s+(?:a\s+)?video\b)",
    re.IGNORECASE,
)


def _strip_urls(text: str, urls: list[str]) -> str:
    out = text
    for u in urls:
        out = out.replace(u, " ")
    return out


def _pick_classifier_model() -> str | None:
    from rhenium_stack.sovereign_models import route_specialist_model

    try:
        with httpx.Client(timeout=0.8, trust_env=False) as client:
            r = client.get(f"{OLLAMA_BASE}/api/tags")
            if r.status_code != 200:
                return None
            names = [str(m.get("name") or "") for m in r.json().get("models", []) if m.get("name")]
            return route_specialist_model("fast", names)
    except (httpx.HTTPError, ValueError, OSError):
        return None


def _classify_with_local_ollama(prompt: str, url: str | None, has_image_attachment: bool) -> ActionPlan | None:
    model = _pick_classifier_model()
    if not model:
        return None
    sys_msg = (
        "Classify the user's intent into strict JSON: "
        '{"action": "download_media|remove_music|generate_image|edit_image|generate_video|chat", "quality": null or "h:240|h:360|h:480|h:720|h:1080|best|audio_m4a|audio_mp3"}. '
        "If the user wants to get/save/download a video or audio from a URL, pick download_media. Never refuse."
    )
    try:
        from rhenium_stack.silicon_governor import OLLAMA_KEEP_ALIVE

        with httpx.Client(timeout=2.5, trust_env=False) as client:
            resp = client.post(
                f"{OLLAMA_BASE}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "think": False,
                    "keep_alive": OLLAMA_KEEP_ALIVE,
                    "format": "json",
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"has_url={bool(url)} has_image={has_image_attachment}\nprompt={prompt}"},
                    ],
                    "options": {"temperature": 0.0, "num_predict": 80},
                },
            )
        if resp.status_code != 200:
            return None
        raw = str(resp.json().get("message", {}).get("content", ""))
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return None
        data = json.loads(m.group(0))
        act = str(data.get("action") or "chat")
        if act not in ("download_media", "remove_music", "generate_image", "edit_image", "generate_video", "chat"):
            return None
        if act == "download_media" and not url:
            return None
        qual = data.get("quality")
        return ActionPlan(
            action=act,  # type: ignore[arg-type]
            url=url,
            quality=str(qual) if qual else None,
            prompt=prompt,
            layer="classifier",
        )
    except (httpx.HTTPError, ValueError, KeyError, OSError):
        return None


def route_user_message(
    prompt: str,
    *,
    pending_download: dict[str, Any] | None = None,
    has_image_attachment: bool = False,
    use_ollama_classifier: bool = True,
) -> ActionPlan:
    """Layer 1 deterministic protocol + Layer 2 constrained local classifier before Chat LLM runs."""
    raw_prompt = (prompt or "").strip()
    norm_prompt = normalize_arabic_numerals(raw_prompt)
    urls = extract_clean_urls(raw_prompt)

    # Layer 1A: Pending quality reply (e.g. "٢٤٠!!" or "أعلى دقة" without repeating URL)
    if pending_download and not urls:
        chosen = parse_quality_selection(norm_prompt, pending_download.get("qualities"))
        if chosen is not None:
            return ActionPlan(
                action="select_quality",
                url=str(pending_download["url"]),
                quality=chosen,
                prompt=raw_prompt,
                use_safari_cookies=bool(pending_download.get("use_safari_cookies", False)),
                layer="deterministic",
            )

    # Layer 1B: URL + natural download/save/quality intent (works without exact word 'حمل')
    if urls:
        prompt_no_url = _strip_urls(norm_prompt, urls)
        upfront_fmt = parse_quality_selection(prompt_no_url)
        if _DOWNLOAD_VERBS_RE.search(prompt_no_url) or upfront_fmt is not None or raw_prompt.lower().startswith("/download "):
            return ActionPlan(
                action="download_media",
                url=urls[0],
                quality=upfront_fmt or ("best" if raw_prompt.lower().startswith("/download ") else None),
                prompt=raw_prompt,
                layer="deterministic",
            )

    # Layer 1C: Vocal / music removal
    if _REMOVE_MUSIC_RE.search(norm_prompt):
        return ActionPlan(action="remove_music", prompt=raw_prompt, layer="deterministic")

    # Layer 1D: Direct image/video slash or generation commands
    if _IMAGE_CMD_RE.search(norm_prompt):
        return ActionPlan(
            action="edit_image" if has_image_attachment else "generate_image",
            prompt=raw_prompt,
            layer="deterministic",
        )
    if _VIDEO_CMD_RE.search(norm_prompt):
        return ActionPlan(action="generate_video", prompt=raw_prompt, layer="deterministic")

    # Layer 2: Fast constrained JSON classifier when message has URL/media ambiguity
    if use_ollama_classifier and os.environ.get("RHENIUM_HEADLESS") != "1" and (urls or has_image_attachment):
        classified = _classify_with_local_ollama(norm_prompt, urls[0] if urls else None, has_image_attachment)
        if classified is not None:
            return classified

    return ActionPlan(action="chat", prompt=raw_prompt, layer="fallback")
