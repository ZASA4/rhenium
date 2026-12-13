"""In-App Visual Taste Learner wrapping SQLite media_learning for RHENIUM v1.0."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rhenium_stack.memory_vault import MemoryVault, default_vault_dir

_LIGHTING_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("golden hour studio lighting", re.compile(r"\b(?:golden|sunset|warm|ذهبي)\b", re.IGNORECASE)),
    ("dramatic chiaroscuro studio lighting", re.compile(r"\b(?:dramatic|cinematic|noir|درامي|سينمائي)\b", re.IGNORECASE)),
    ("soft diffused natural daylight", re.compile(r"\b(?:natural|daylight|soft|طبيعي|ناعم)\b", re.IGNORECASE)),
    ("crisp high-key product studio lighting", re.compile(r"\b(?:studio|titanium|product|minimal|استوديو|منتج)\b", re.IGNORECASE)),
)
_STYLE_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("35mm documentary film grain", re.compile(r"\b(?:documentary|historical|وثائقي|تاريخي)\b", re.IGNORECASE)),
    ("8k editorial commercial photography", re.compile(r"\b(?:photorealistic|realistic|8k|dslr|واقعي|احترافي)\b", re.IGNORECASE)),
    ("clean architectural minimalism", re.compile(r"\b(?:minimal|apple|titanium|modern|بسيط|عصري)\b", re.IGNORECASE)),
)


def extract_visual_cues(prompt: str) -> dict[str, str]:
    """Extracts lighting, photographic style, and aspect preferences from a prompt."""
    txt = prompt or ""
    lighting = next((label for label, rx in _LIGHTING_CUES if rx.search(txt)), "balanced natural studio lighting")
    style = next((label for label, rx in _STYLE_CUES if rx.search(txt)), "photorealistic 35mm DSLR")
    return {"lighting": lighting, "style": style}


def record_successful_render(
    kind: str,
    *,
    prompt: str,
    aspect: str = "",
    style: str = "",
    motion: str = "",
    vault_dir: Path | None = None,
) -> dict[str, Any]:
    """Persists successful visual parameters in SQLite media_learning."""
    cues = extract_visual_cues(prompt)
    merged_style = f"{style or cues['style']} | {cues['lighting']}".strip(" |")
    vault = MemoryVault(vault_dir=(vault_dir or default_vault_dir()))
    try:
        return vault.record_media_learning(
            kind="video" if kind == "video" else "image",
            style=merged_style[:80],
            aspect=aspect[:16],
            motion=motion[:32],
            prompt_sample=prompt[:240],
        )
    finally:
        vault.checkpoint_and_close()


def build_taste_context(kind: str = "image", *, vault_dir: Path | None = None, limit: int = 5) -> str:
    """Summarizes recent preferred visual cues from SQLite media_learning."""
    vault = MemoryVault(vault_dir=(vault_dir or default_vault_dir()))
    try:
        rows = vault.get_media_learning_preferences(kind="video" if kind == "video" else "image", limit=limit)
    finally:
        vault.checkpoint_and_close()
    if not rows:
        return ""
    styles: list[str] = []
    aspects: list[str] = []
    for r in rows:
        st = str(r.get("style") or "").strip()
        asp = str(r.get("aspect") or "").strip()
        if st and st not in styles:
            styles.append(st)
        if asp and asp not in aspects:
            aspects.append(asp)
    parts: list[str] = []
    if styles:
        parts.append(f"preferred aesthetics: {', '.join(styles[:2])}")
    if aspects:
        parts.append(f"recent aspect: {aspects[0]}")
    return "; ".join(parts)


def enrich_prompt_with_taste(
    english_prompt: str,
    kind: str = "image",
    *,
    vault_dir: Path | None = None,
) -> str:
    """Injects learned lighting/style cues subtly into Stage-1 diffusion prompts."""
    base = (english_prompt or "").strip()
    if not base:
        return base
    vault = MemoryVault(vault_dir=(vault_dir or default_vault_dir()))
    try:
        rows = vault.get_media_learning_preferences(kind="video" if kind == "video" else "image", limit=3)
    finally:
        vault.checkpoint_and_close()
    if not rows:
        return base
    top_style = str(rows[0].get("style") or "").strip()
    if "|" in top_style:
        lighting = top_style.split("|", 1)[1].strip()
    else:
        lighting = top_style
    if lighting and lighting.lower() not in base.lower() and len(base) < 480:
        return f"{base}, {lighting}"
    return base
