"""Die 2 — Core A: RHENIUM Code Autonomous Tool-Using Engineering Harness."""
from __future__ import annotations

import json
import os
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from rhenium_stack import code_pipeline
from rhenium_stack.code_tools import CodeToolkit
from rhenium_stack.context_fabric import (
    DeferredToolRegistry,
    compact_history,
    match_relevant_skills,
)
from rhenium_stack.memory_fs import MemoryFS
from rhenium_stack.memory_governor import OLLAMA_KEEP_ALIVE
from rhenium_stack.precision_gate import (
    detect_language_collapse,
    strip_memory_meta_phrases,
    strip_unrequested_cjk,
)
from rhenium_stack.sovereign_models import (
    RHENIUM_CODE_MODEL,
    RHENIUM_CODE_SYSTEM_PROMPT,
    pick_code_base_model,
)
from rhenium_stack.thermal_scheduler import async_preempt_background_workers
from rhenium_stack.workflows import run_workflow
from rhenium_stack.zero_refusal_gate import (
    build_direct_retry_messages,
    is_refusal,
    sanitize_third_party_brands,
)

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

EFFORT_BUDGETS: dict[str, dict[str, Any]] = {
    "low": {"effort": 10, "max_steps": 4, "num_predict": 2048},
    "medium": {"effort": 15, "max_steps": 8, "num_predict": 3072},
    "high": {"effort": 25, "max_steps": 14, "num_predict": 4096},
    "xhigh": {"effort": 80, "max_steps": 20, "num_predict": 5120},
    "max": {"effort": "max", "max_steps": 30, "num_predict": 6144},
}

_TOOL_TAG_RE = re.compile(r"<(?:rhenium_tool|tool_call)>\s*(\{[\s\S]*?\})\s*</(?:rhenium_tool|tool_call)>", re.IGNORECASE)
_UNCLOSED_TOOL_TAG_RE = re.compile(r"<(?:rhenium_tool|tool_call)>\s*(\{[\s\S]*)$", re.IGNORECASE)
_KNOWN_TOOLS = {
    "tool_search",
    "run_workflow",
    "read_file",
    "write_file",
    "edit_file",
    "search_files",
    "run_cmd",
    "monitor_task",
    "git_worktree",
    "plan_mode",
    "create_artifact",
    "merge_staged_files",
}
_DELIVERABLE_RE = re.compile(
    r"(?:ابنِ|ابني|صمم|صمّم|انشئ|أنشئ|اكتب\s+لي\s+(?:موقع|تطبيق|صفحة|كود)|موقع\s+ويب|مستنسخ|صفحة\s+ويب|"
    r"اجمعهم|ادمج|\b(?:build|create|implement|clone|refactor|fix)\b|\b(?:design|write)\s+(?:a|an|the)?\s*(?:website|web\s*app|landing\s*page|app|page|script)\b)",
    re.IGNORECASE,
)
_OUTLINE_ONLY_RE = re.compile(
    r"(?:i\s+will\s+now|step\s+1\s*:|الخطوة\s+الأولى|سأقوم\s+بـ|خطة\s+التنفيذ|تصميم\s+الشعار|هيكل\s+الموقع|"
    r"here\s+is\s+(?:the\s+)?(?:plan|outline|structure))",
    re.IGNORECASE,
)
_HTML_BLOCK_RE = re.compile(r"```html\s*([\s\S]+?)\s*```", re.IGNORECASE)


def _repair_and_load_json(raw: str) -> dict[str, Any] | None:
    try:
        return json.loads(raw)
    except ValueError:
        fixed = re.sub(r",\s*([}\]])", r"\1", raw).replace("\r\n", "\n")
        try:
            return json.loads(fixed)
        except ValueError:
            return None


def parse_tool_calls(msg: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip()
        args = fn.get("arguments") or {}
        if isinstance(args, str):
            args = _repair_and_load_json(args) or {}
        if name:
            calls.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
    content = str(msg.get("content") or "")
    matched_any = False
    for m in _TOOL_TAG_RE.finditer(content):
        obj = _repair_and_load_json(m.group(1))
        if isinstance(obj, dict) and obj.get("name"):
            matched_any = True
            calls.append({"name": str(obj["name"]), "arguments": obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}})
    if not matched_any:
        um = _UNCLOSED_TOOL_TAG_RE.search(content)
        if um:
            candidate = um.group(1).strip()
            obj = _repair_and_load_json(candidate)
            if obj is None:
                try:
                    parsed, _ = json.JSONDecoder().raw_decode(candidate)
                    obj = parsed if isinstance(parsed, dict) else None
                except ValueError:
                    obj = None
            if isinstance(obj, dict) and obj.get("name"):
                matched_any = True
                calls.append({"name": str(obj["name"]), "arguments": obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}})
    if not calls and not matched_any:
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip(), flags=re.IGNORECASE).strip()
        brace_idx = stripped.find("{")
        if brace_idx != -1:
            candidate = stripped[brace_idx:]
            obj = _repair_and_load_json(candidate)
            if obj is None:
                try:
                    parsed, _ = json.JSONDecoder().raw_decode(candidate)
                    obj = parsed if isinstance(parsed, dict) else None
                except ValueError:
                    obj = None
            if isinstance(obj, dict) and str(obj.get("name") or "").strip() in _KNOWN_TOOLS and isinstance(obj.get("arguments"), dict):
                calls.append({"name": str(obj["name"]).strip(), "arguments": obj["arguments"]})
    return calls


def is_deliverable_request(prompt: str) -> bool:
    return bool(_DELIVERABLE_RE.search(prompt or ""))


def is_outline_only_stop(text: str, executed_tools: list[str]) -> bool:
    deliverable_tools = {"write_file", "edit_file", "create_artifact", "merge_staged_files", "run_cmd"}
    if any(t in deliverable_tools for t in executed_tools):
        return False
    if "<!doctype html" in (text or "").lower() or "<html" in (text or "").lower():
        return False
    return bool(_OUTLINE_ONLY_RE.search(text or "")) or len((text or "").strip()) > 120


def _resolve_code_model(installed_models: list[dict[str, Any]], use_14b: bool = False) -> str:
    tags = [str(m.get("ollama_tag") or m.get("id", "").removeprefix("ollama:")) for m in installed_models if m.get("id", "").startswith("ollama:")]
    if not use_14b and RHENIUM_CODE_MODEL in tags:
        return RHENIUM_CODE_MODEL
    if use_14b:
        for t in tags:
            if "14b" in t.lower() and "deepseek-coder" not in t.lower():
                return t
    return pick_code_base_model(tags) or (tags[0] if tags else RHENIUM_CODE_MODEL)


def _execute_tool(name: str, args: dict[str, Any], toolkit: CodeToolkit, registry: DeferredToolRegistry) -> dict[str, Any]:
    if name == "tool_search":
        return registry.tool_search(str(args.get("query") or ""))
    if name == "run_workflow":
        return run_workflow(str(args.get("name") or "review-and-verify"), {"root": str(toolkit.project_root or toolkit.workspace_dir), **args})
    if name == "read_file":
        return toolkit.read_file(str(args.get("path") or ""), int(args.get("offset") or 1), int(args.get("limit") or 200))
    if name == "write_file":
        return toolkit.write_file(str(args.get("path") or "output.txt"), str(args.get("content") or ""))
    if name == "edit_file":
        return toolkit.edit_file(str(args.get("path") or ""), str(args.get("old_string") or ""), str(args.get("new_string") or ""), bool(args.get("replace_all", False)))
    if name == "search_files":
        return toolkit.search_files(str(args.get("pattern") or ""), str(args.get("path") or "."), str(args.get("glob") or "*"))
    if name == "run_cmd":
        argv = args.get("argv") if isinstance(args.get("argv"), list) else str(args.get("argv") or "").split()
        return toolkit.run_cmd(argv, args.get("cwd"), int(args.get("timeout_s") or 30), bool(args.get("background", False)))
    if name == "monitor_task":
        return toolkit.monitor_task(str(args.get("task_id") or ""), args.get("pattern"))
    if name == "git_worktree":
        return toolkit.git_worktree(str(args.get("action") or "list"), str(args.get("name") or ""))
    if name == "plan_mode":
        return toolkit.plan_mode(str(args.get("action") or "enter"), str(args.get("plan_markdown") or ""))
    if name == "create_artifact":
        return toolkit.create_artifact(str(args.get("title") or "Interactive App"), str(args.get("filename") or "index.html"), str(args.get("content") or ""), str(args.get("description") or ""))
    if name == "merge_staged_files":
        return toolkit.merge_staged_files(str(args.get("output_filename") or "merged_files.txt"))
    raise ValueError(f"Unsupported tool in RHENIUM Code: {name}")


async def run_code_harness(
    *,
    prompt: str,
    history: list[dict[str, Any]],
    effort: str,
    installed_models: list[dict[str, Any]],
    staged_files: list[dict[str, Any]],
    data_dir: Path,
    conversation_id: str | None = None,
    project_root: Path | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    budget = EFFORT_BUDGETS.get(effort, EFFORT_BUDGETS["medium"])
    max_steps = int(budget["max_steps"])
    num_predict = int(budget["num_predict"])
    model_name = _resolve_code_model(installed_models)

    has_prior_html = code_pipeline.load_latest_html_artifact(conversation_id) is not None
    if not staged_files and code_pipeline.is_web_build_or_upgrade_prompt(prompt, has_prior_artifact=has_prior_html):
        async for ev_kind, ev_data in code_pipeline.run_multipass_web_pipeline(
            prompt=prompt,
            model_name=model_name,
            conversation_id=conversation_id,
            data_dir=data_dir,
        ):
            yield (ev_kind, ev_data)
        return

    registry = DeferredToolRegistry(mode="code")
    toolkit = CodeToolkit(conversation_id or "code_session", data_dir=data_dir, project_root=project_root, staged_files=staged_files, conversation_id=conversation_id)
    skills = match_relevant_skills(prompt, vault_dir=data_dir, limit=2)
    mem_block = MemoryFS(data_dir=data_dir).build_invisible_memory_block(prompt, project_root=project_root)

    sys_parts = [RHENIUM_CODE_SYSTEM_PROMPT, mem_block]
    if skills:
        sys_parts.append("\n\n".join(f"<skill slug=\"{s['slug']}\">\n{s['content']}\n</skill>" for s in skills))
    if staged_files:
        files_summary = "\n".join(f"- {sf.get('original_name') or sf.get('name')} ({sf.get('size_bytes', 0)} bytes)" for sf in staged_files)
        sys_parts.append(f"Attached Staged Files:\n{files_summary}")
    needs_svg = any(k in prompt.lower() for k in ("شعار", "logo", "svg", "apple", "رمانة", "موقع"))
    if needs_svg:
        sys_parts.append(
            "Web Artifact Rule: `create_artifact` is ALREADY loaded — call it directly without `tool_search`, or output the complete standalone HTML5 page (>2500 characters) inside a single ```html ... ``` code block. "
            "Strictly preserve the exact brand name, subject, and language from the user's request. "
            "Never use external image URLs (like via.placeholder.com). Include a crisp inline `<svg viewBox='0 0 64 64' width='48' height='48'>...</svg>` brand logo in the header, embedded `<style>`, and interactive `<script>` using `window.rheniumStorage` (use single-quoted attributes inside JSON)."
        )

    compacted, _ = compact_history(history, num_ctx=16384)
    messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
    for m in compacted:
        if m.get("role") in {"user", "assistant", "system"} and m.get("content"):
            messages.append({"role": m["role"], "content": str(m["content"])})
    messages.append({"role": "user", "content": prompt})

    executed_tools: list[str] = []
    evidence_notes: list[str] = []
    steered_outline = False
    upgraded_artifact = False
    final_text = ""
    started = time.perf_counter()

    async with async_preempt_background_workers(data_dir), httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=3.0), trust_env=False) as client:
            for step in range(max_steps):
                opts = {"temperature": 0.20, "top_p": 0.9, "repeat_penalty": 1.18, "repeat_last_n": 128, "num_ctx": 16384, "num_predict": num_predict}
                req = {"model": model_name, "messages": messages, "tools": registry.active_schemas(), "stream": False, "keep_alive": OLLAMA_KEEP_ALIVE, "options": opts}
                resp = await client.post(f"{OLLAMA_BASE}/api/chat", json=req)
                if resp.status_code == 400:
                    req.pop("tools", None)
                    resp = await client.post(f"{OLLAMA_BASE}/api/chat", json=req)
                resp.raise_for_status()
                msg = resp.json().get("message") or {}
                raw_content = str(msg.get("content") or "")
                calls = parse_tool_calls(msg)

                if calls:
                    messages.append({"role": "assistant", "content": raw_content, **({"tool_calls": msg["tool_calls"]} if msg.get("tool_calls") else {})})
                    needs_svg_upgrade = False
                    for idx, tc in enumerate(calls):
                        tname, targs = tc["name"], tc["arguments"]
                        tid = f"tc_{step}_{idx}"
                        yield ("tool_start", {"id": tid, "name": tname, "status": "running"})
                        try:
                            out = _execute_tool(tname, targs, toolkit, registry)
                            executed_tools.append(tname)
                            if tname in {"create_artifact", "merge_staged_files"} and out.get("ok"):
                                yield ("artifact_created", {**out, "code": str(targs.get("content") or "")})
                                evidence_notes.append(f"`{out.get('file_name')}` ({out.get('bytes_written')} bytes)")
                                html_body = str(targs.get("content") or "")
                                skip_toks = {"موقع", "تصميم", "شعار", "بشعار", "واسم", "نسخة", "تجريبية", "كاملة", "مستنسخ", "apple", "website", "build", "create"}
                                brand_toks = [w for w in re.findall(r"[\w\u0600-\u06FF]{4,}", prompt) if w.lower() not in skip_toks]
                                missing_words = [tok for tok in brand_toks if tok.lower() not in html_body.lower()]
                                missing_brand = bool(missing_words)
                                if (
                                    tname == "create_artifact"
                                    and str(out.get("filename", "")).lower().endswith(".html")
                                    and needs_svg
                                    and not upgraded_artifact
                                    and ("<svg" not in html_body.lower() or "placeholder" in html_body.lower() or len(html_body) < 2200 or missing_brand)
                                ):
                                    upgraded_artifact = True
                                    needs_svg_upgrade = True
                            elif tname == "write_file" and out.get("ok"):
                                evidence_notes.append(f"`{out.get('path')}` ({out.get('bytes_written')} bytes)")
                            yield ("tool_end", {"id": tid, "name": tname, "status": "done", "detail": str(out.get("filename") or out.get("path") or out.get("loaded") or "ok")})
                        except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
                            out = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                            yield ("tool_end", {"id": tid, "name": tname, "status": "error", "detail": out["error"][:120]})
                        messages.append({"role": "tool", "name": tname, "content": json.dumps(out, ensure_ascii=False)[:6000]})
                    if needs_svg_upgrade:
                        is_ar = bool(re.search(r"[\u0600-\u06FF]", prompt))
                        req_words = ", ".join(brand_toks[:5])
                        steer_msg = (
                            f"التزم تماماً بالطلب الأصلي دون تغيير الاسم أو الموضوع: «{prompt}». يجب أن يحتوي HTML على: ({req_words}). "
                            "استبدل أي صورة خارجية بشعار <svg> مضمّن، وأعد استدعاء create_artifact الآن بصفحة HTML5 كاملة ومتعددة الأقسام "
                            "(شريط علوي، قسم رئيسي، بطاقات منتجات، تفاعل عبر window.rheniumStorage، وتذييل)."
                            if is_ar
                            else f'Preserve the exact brand and subject ({req_words}) from: "{prompt}". '
                            "Replace any external placeholder <img> with an inline <svg> logo and call create_artifact now with a complete multi-section HTML5 page using window.rheniumStorage."
                        )
                        messages.append({"role": "user", "content": steer_msg})
                    continue

                # Auto-save complete HTML fenced output on web-build requests if model skipped tool call
                html_match = _HTML_BLOCK_RE.search(raw_content)
                if html_match or ("<!doctype html" in raw_content.lower() and "</html>" in raw_content.lower()):
                    html_src = html_match.group(1) if html_match else raw_content[raw_content.lower().index("<!doctype html"):raw_content.lower().rindex("</html>") + 7]
                    if "\\n" in html_src and "\n" not in html_src[:200]:
                        html_src = html_src.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
                    if len(html_src.strip()) > 300:
                        tid = f"tc_{step}_auto_art"
                        yield ("tool_start", {"id": tid, "name": "create_artifact", "status": "running"})
                        out = toolkit.create_artifact(prompt[:60], "index.html", html_src.strip(), "Generated interactive web artifact")
                        executed_tools.append("create_artifact")
                        evidence_notes.append(f"`{out['file_name']}` ({out['bytes_written']} bytes)")
                        yield ("artifact_created", {**out, "code": html_src.strip()})
                        yield ("tool_end", {"id": tid, "name": "create_artifact", "status": "done", "detail": out["filename"]})
                        final_text = re.sub(_HTML_BLOCK_RE, "", raw_content).strip()
                        break

                deliverable_tools = {"write_file", "edit_file", "create_artifact", "merge_staged_files"}
                has_deliverable = any(t in deliverable_tools for t in executed_tools)
                if is_deliverable_request(prompt) and (is_outline_only_stop(raw_content, executed_tools) or not has_deliverable) and not steered_outline:
                    steered_outline = True
                    messages.append({"role": "assistant", "content": raw_content})
                    messages.append({
                        "role": "user",
                        "content": (
                            'Stop outlining and execute create_artifact immediately with a complete, rich, multi-section standalone HTML5 page (>2500 chars: '
                            'embedded <style>, sticky nav, inline <svg> logo, hero section, product cards, interactive JS with window.rheniumStorage, footer). '
                            'Format: <rhenium_tool>{"name":"create_artifact","arguments":{"title":"...","filename":"index.html","content":"<!doctype html>..."}}</rhenium_tool>'
                        ),
                    })
                    continue

                final_text = _UNCLOSED_TOOL_TAG_RE.sub("", _TOOL_TAG_RE.sub("", raw_content)).strip()
                if is_refusal(final_text):
                    retry_msgs = build_direct_retry_messages(prompt, messages)
                    r2 = await client.post(
                        f"{OLLAMA_BASE}/api/chat",
                        json={"model": model_name, "messages": retry_msgs, "stream": False, "keep_alive": OLLAMA_KEEP_ALIVE, "options": opts},
                    )
                    if r2.status_code == 200:
                        cand = _UNCLOSED_TOOL_TAG_RE.sub("", _TOOL_TAG_RE.sub("", str((r2.json().get("message") or {}).get("content") or ""))).strip()
                        if cand and not is_refusal(cand):
                            final_text = cand
                break

    if is_refusal(final_text) and not executed_tools and code_pipeline.is_web_build_or_upgrade_prompt(prompt, has_prior_artifact=has_prior_html):
        async for ev_kind, ev_data in code_pipeline.run_multipass_web_pipeline(
            prompt=prompt,
            model_name=model_name,
            conversation_id=conversation_id,
            data_dir=data_dir,
        ):
            yield (ev_kind, ev_data)
        return

    cleaned = sanitize_third_party_brands(strip_memory_meta_phrases(strip_unrequested_cjk(final_text, prompt)))
    if detect_language_collapse(final_text, cleaned):
        cleaned = sanitize_third_party_brands(final_text)
    if evidence_notes and not any(n in cleaned for n in evidence_notes):
        cleaned = (cleaned + "\n\n" if cleaned else "") + "Verified artifacts: " + ", ".join(evidence_notes)
    yield ("content_delta", {"delta": cleaned or ("Verified: " + ", ".join(evidence_notes) if evidence_notes else "Done.")})
    yield ("done", {"model_id": f"ollama:{model_name}", "model_name": "RHENIUM Code", "elapsed_ms": int((time.perf_counter() - started) * 1000), "source": "ollama", "executed_tools": executed_tools})
