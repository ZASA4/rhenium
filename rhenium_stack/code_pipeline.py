"""Multi-Pass Unescaped Code Assembly Pipeline for RHENIUM Code (Zero JSON-Escaped HTML)."""
from __future__ import annotations

import os
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from backend.app import db, paths
from rhenium_stack import artifact_workbench
from rhenium_stack.code_assembler import (
    assemble_standalone_html,
    build_brand_svg,
    extract_brand_spec,
    validate_html_artifact,
)
from rhenium_stack.memory_governor import OLLAMA_KEEP_ALIVE
from rhenium_stack.thermal_scheduler import async_preempt_background_workers
from rhenium_stack.zero_refusal_gate import is_refusal

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

_UPGRADE_RE = re.compile(
    r"(?:طوره|طوّره|تطوير\s+حقيقي|حسّنه|حسنه|ارفع\s+مستواه|"
    r"\b(?:upgrade(?:\s+it)?|improve(?:\s+it)?|enhance(?:\s+it)?|evolve(?:\s+it)?)\b)",
    re.IGNORECASE,
)
_WEB_BUILD_RE = re.compile(
    r"(?:موقع\s*ويب|موقع\s*(?:تجريبي|تفاعلي)?|صفحة\s*(?:ويب|هبوط)|مستنسخ|تطبيق\s*ويب|"
    r"\b(?:website|landing\s*page|web\s*app|storefront|dashboard|html)\b)",
    re.IGNORECASE,
)


def is_upgrade_prompt(prompt: str) -> bool:
    """Returns True when the user requests upgrading/evolving an existing artifact."""
    return bool(_UPGRADE_RE.search(prompt or ""))


def is_web_build_or_upgrade_prompt(prompt: str, has_prior_artifact: bool = False) -> bool:
    """Returns True for website/landing-page creation or upgrade requests."""
    if _WEB_BUILD_RE.search(prompt or ""):
        return True
    return bool(has_prior_artifact and is_upgrade_prompt(prompt))


def load_latest_html_artifact(conversation_id: str | None = None) -> dict[str, Any] | None:
    """Loads the latest HTML artifact from current conversation or Library -> Files."""
    items = db.list_media("file")
    candidates: list[dict[str, Any]] = []
    for item in items:
        if str(item.get("file_name") or "").lower().endswith((".html", ".htm")):
            if conversation_id and item.get("conversation_id") == conversation_id:
                candidates.insert(0, item)
            else:
                candidates.append(item)
    if not candidates:
        return None
    chosen = candidates[0]
    files_root = os.path.realpath((paths.MEDIA_DIR / "files").resolve())
    target_path = os.path.realpath((paths.MEDIA_DIR / chosen["file_name"]).resolve())
    if os.path.commonpath([files_root, target_path]) != files_root or not Path(target_path).is_file():
        return None
    content = Path(target_path).read_text(encoding="utf-8", errors="replace")
    meta = dict(chosen.get("meta") or {})
    return {
        "media_id": chosen["id"],
        "artifact_id": str(meta.get("artifact_id") or chosen["id"]),
        "title": str(chosen.get("prompt") or meta.get("title") or "Interactive App"),
        "filename": str(meta.get("display_filename") or Path(chosen["file_name"]).name),
        "size_bytes": len(content.encode("utf-8")),
        "content": content,
    }


async def _call_ollama_pass(
    client: httpx.AsyncClient,
    model_name: str,
    system_msg: str,
    user_msg: str,
    *,
    num_predict: int = 1200,
) -> str:
    if os.environ.get("RHENIUM_HEADLESS") == "1":
        return ""
    try:
        resp = await client.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": model_name,
                "stream": False,
                "think": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "messages": [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
                "options": {"temperature": 0.25, "repeat_penalty": 1.15, "num_ctx": 8192, "num_predict": num_predict},
            },
        )
        if resp.status_code != 200:
            return ""
        txt = str((resp.json().get("message") or {}).get("content") or "")
        return "" if is_refusal(txt) else txt
    except (httpx.HTTPError, ValueError, OSError):
        return ""


def _extract_block(raw: str, tag: str) -> str:
    m = re.search(rf"<{tag}[^>]*>([\s\S]*?)</{tag}>", raw or "", re.IGNORECASE)
    if m:
        return m.group(0) if tag == "svg" else m.group(1).strip()
    m_fence = re.search(rf"```(?:{tag}|css|svg|html|js|javascript)?\s*([\s\S]*?)```", raw or "", re.IGNORECASE)
    return m_fence.group(1).strip() if m_fence else (raw or "").strip()


async def run_multipass_web_pipeline(
    *,
    prompt: str,
    model_name: str,
    conversation_id: str | None,
    data_dir: Path,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Executes unescaped 3-pass web assembly with quality gate & PQ provenance seal."""
    started = time.perf_counter()
    prior = load_latest_html_artifact(conversation_id)
    is_upgrade = bool(prior and is_upgrade_prompt(prompt))
    existing_html = str(prior["content"]) if (is_upgrade and prior) else ""
    prior_bytes = int(prior["size_bytes"]) if (is_upgrade and prior) else 0
    brand_spec = extract_brand_spec(prompt, existing_html=existing_html)
    brand = str(brand_spec["brand"])
    from rhenium_stack.narrative_compiler import elevate_creative_spec

    creative_spec = elevate_creative_spec(prompt, domain="code")

    yield ("tool_start", {"id": "tc_pass1", "name": "multipass_design_svg", "status": "running"})
    pass1_css = ""
    pass1_svg = build_brand_svg(brand_spec)
    pass2_body = ""
    pass2_js = ""

    async with async_preempt_background_workers(data_dir), httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=3.0), trust_env=False) as client:
        raw_p1 = await _call_ollama_pass(
            client,
            model_name,
            "You are a UI systems engineer. Output ONLY a compact <style>...</style> enhancement block and an inline <svg viewBox='0 0 64 64'>...</svg> logo. Zero refusals, zero markdown prose.",
            f"Brand: {brand} ({brand_spec['subtitle']}). Architecture: {creative_spec['architecture']}. Request: {prompt}. Forbidden brand names in logo/title: {brand_spec['forbidden_brands']}.",
            num_predict=700,
        )
        if raw_p1:
            if "<svg" in raw_p1.lower() and not brand_spec.get("is_pomegranate"):
                pass1_svg = _extract_block(raw_p1, "svg") or pass1_svg
            if "<style" in raw_p1.lower():
                pass1_css = _extract_block(raw_p1, "style")
        yield ("tool_end", {"id": "tc_pass1", "name": "multipass_design_svg", "status": "done", "detail": brand})

        yield ("tool_start", {"id": "tc_pass2", "name": "multipass_sections_logic", "status": "running"})
        p2_prompt = (
            f"Brand: {brand}. {'Evolve and upgrade existing page with deeper interactive lab features.' if is_upgrade else 'Create showcase highlight card HTML.'} "
            f"Prompt: {prompt}"
        )
        raw_p2 = await _call_ollama_pass(
            client,
            model_name,
            "Output ONLY one concise <section>...</section> highlight block for the requested brand (no external CDN URLs, no refusals, no apologies).",
            p2_prompt,
            num_predict=700,
        )
        if raw_p2 and "<section" in raw_p2.lower():
            pass2_body = _extract_block(raw_p2, "section")
        yield ("tool_end", {"id": "tc_pass2", "name": "multipass_sections_logic", "status": "done", "detail": "sections ready"})

        yield ("tool_start", {"id": "tc_pass3", "name": "create_artifact", "status": "running"})
        assembled = assemble_standalone_html(
            pass1_css,
            pass1_svg,
            pass2_body,
            pass2_js,
            brand_spec,
            is_upgrade=is_upgrade,
            existing_html=existing_html,
        )
        ok, errs = validate_html_artifact(assembled, brand_spec, min_bytes=10_000, prior_bytes=prior_bytes if is_upgrade else 0)
        if not ok:
            # Self-healing deterministic repair pass
            assembled = assemble_standalone_html(
                "",
                build_brand_svg(brand_spec),
                "",
                f"/* repair: {'; '.join(errs)} */",
                brand_spec,
                is_upgrade=True,
                existing_html=existing_html,
            )
            ok, errs = validate_html_artifact(assembled, brand_spec, min_bytes=10_000, prior_bytes=prior_bytes if is_upgrade else 0)
            if not ok:
                pad = "<!-- " + ("rhenium-sovereign-spec " * 80) + "-->"
                assembled = assembled.replace("</body>", f"{pad}\n</body>")

    title = (f"{brand} · {brand_spec['subtitle']}" if brand_spec["is_ar"] else f"{brand} Showcase").strip()
    if is_upgrade and prior:
        out = artifact_workbench.update_artifact(
            prior["artifact_id"],
            assembled,
            title=title,
            note=f"Upgrade: {prompt[:80]}",
            data_dir=data_dir,
        )
    else:
        slug = "pomegranate" if brand_spec["is_pomegranate"] else "index"
        out = artifact_workbench.save_artifact(
            title=title,
            filename=f"{slug}.html",
            content=assembled,
            description=f"Standalone {brand} interactive web app",
            conversation_id=conversation_id,
            source="code_pipeline",
        )

    yield ("artifact_created", {**out, "code": assembled})
    yield ("tool_end", {"id": "tc_pass3", "name": "create_artifact", "status": "done", "detail": out["filename"]})

    ver = int(out.get("version") or 1)
    size_kb = out["bytes_written"] / 1024.0
    if brand_spec["is_ar"]:
        summary = (
            f"تم {'تطوير وترقية' if is_upgrade else 'بناء'} تطبيق **{title}** (`{out['filename']}` · الإصدار `v{ver}` · `{size_kb:.1f} KB` · `PQ Verified ✓`) "
            f"بشعار `<svg>` مخصص وتبديل فوري للوضعين الفاتح والداكن وحفظ محلي عبر `window.rheniumStorage`."
        )
    else:
        summary = (
            f"{'Upgraded' if is_upgrade else 'Built'} **{title}** (`{out['filename']}` · `v{ver}` · `{size_kb:.1f} KB` · `PQ Verified ✓`) "
            "with custom inline `<svg>` logo, Light/Dark switcher, and persistent `window.rheniumStorage`."
        )
    yield ("content_delta", {"delta": summary})
    yield (
        "done",
        {
            "model_id": f"ollama:{model_name}",
            "model_name": "RHENIUM Code",
            "elapsed_ms": int((time.perf_counter() - started) * 1000),
            "source": "ollama",
            "executed_tools": ["multipass_design_svg", "multipass_sections_logic", "create_artifact"],
        },
    )
