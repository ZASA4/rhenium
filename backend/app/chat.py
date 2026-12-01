"""Honest 60/120fps SSE streaming chat engine — ONLY real local runtimes (Ollama / Apple MLX).
Zero canned responses, zero fake thinking generators.
Supports true mid-generation Mind-Map steering via edited_thinking_prefix & steering_constraints.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Any, AsyncIterator

import httpx

from . import db
from .models import OLLAMA_BASE, list_all_models

EFFORT_OPTIONS: dict[str, dict[str, Any]] = {
    "low": {"num_predict": 512, "temperature": 0.4},
    "medium": {"num_predict": 1024, "temperature": 0.55},
    "high": {"num_predict": 2048, "temperature": 0.65},
    "max": {"num_predict": 4096, "temperature": 0.7},
}


def _sse(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _build_system_prompt(
    effort: str,
    cited_research: bool,
    edited_thinking_prefix: str | None,
    steering_constraints: list[str],
    draft_response_prefix: str | None,
    skills: list[dict[str, Any]],
    memory: list[dict[str, Any]],
) -> str:
    parts = [
        "You are RHENIUM v1.0, running strictly locally on Apple Silicon.",
        f"Reasoning effort level: {effort}. Think clearly inside <think>...</think> before answering when helpful.",
    ]
    if cited_research:
        parts.append("Only cite sources or file paths you can ground directly; never fabricate citations.")

    enabled_skills = [s for s in skills if s.get("enabled")]
    if enabled_skills:
        parts.append("Active Local Skills:\n" + "\n".join(f"- {s['name']}: {s['instruction']}" for s in enabled_skills))
    if memory:
        parts.append("Persisted Local Memory:\n" + "\n".join(f"- {m['content']}" for m in memory[:12]))

    if edited_thinking_prefix and edited_thinking_prefix.strip():
        parts.append(
            "MID-GENERATION STEERING INTERVENTION:\n"
            "The user paused your reasoning and edited your thought chain. "
            "Accept the following reasoning nodes as authoritative and continue strictly from them:\n"
            + edited_thinking_prefix.strip()
        )
    if steering_constraints:
        cleaned = [c.strip() for c in steering_constraints if c and c.strip()]
        if cleaned:
            parts.append(
                "HARD STEERING CONSTRAINTS (MUST OBEY):\n" + "\n".join(f"- {c}" for c in cleaned)
            )
    if draft_response_prefix and draft_response_prefix.strip():
        parts.append(
            "USER-EDITED DRAFT RESPONSE PREFIX (continue seamlessly from or refine this draft):\n"
            + draft_response_prefix.strip()
        )
    return "\n\n".join(parts)


async def _stream_ollama_live(
    model_name: str,
    messages: list[dict[str, str]],
    effort: str,
) -> AsyncIterator[tuple[str, str]]:
    """Yields tuples of ('thinking' | 'content', delta_text) directly from local Ollama."""
    opts = EFFORT_OPTIONS.get(effort, EFFORT_OPTIONS["medium"])
    in_think_tag = False
    tag_buf = ""

    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=2.5)) as client:
        async with client.stream(
            "POST",
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": model_name,
                "messages": messages,
                "stream": True,
                "options": opts,
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = chunk.get("message") or {}

                # Native Ollama thinking field (Qwen3 / DeepSeek-R1 / GPT-OSS)
                native_think = msg.get("thinking")
                if native_think:
                    yield ("thinking", str(native_think))

                content = str(msg.get("content") or "")
                if content:
                    tag_buf += content
                    while tag_buf:
                        if not in_think_tag:
                            idx = tag_buf.find("<think>")
                            if idx == -1:
                                # Keep potential partial tag tail
                                safe_len = max(0, len(tag_buf) - 7)
                                if safe_len > 0:
                                    yield ("content", tag_buf[:safe_len])
                                    tag_buf = tag_buf[safe_len:]
                                break
                            if idx > 0:
                                yield ("content", tag_buf[:idx])
                            tag_buf = tag_buf[idx + len("<think>"):]
                            in_think_tag = True
                        else:
                            idx = tag_buf.find("</think>")
                            if idx == -1:
                                safe_len = max(0, len(tag_buf) - 8)
                                if safe_len > 0:
                                    yield ("thinking", tag_buf[:safe_len])
                                    tag_buf = tag_buf[safe_len:]
                                break
                            if idx > 0:
                                yield ("thinking", tag_buf[:idx])
                            tag_buf = tag_buf[idx + len("</think>"):]
                            in_think_tag = False

                if chunk.get("done"):
                    if tag_buf:
                        yield ("thinking" if in_think_tag else "content", tag_buf)
                        tag_buf = ""
                    break


async def _stream_mlx_live(repo_id: str, prompt_text: str) -> AsyncIterator[tuple[str, str]]:
    """Streams real tokens from local mlx_lm if installed."""
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "mlx_lm.generate",
        "--model",
        repo_id,
        "--prompt",
        prompt_text,
        "--max-tokens",
        "512",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert proc.stdout is not None
    while True:
        chunk = await proc.stdout.read(64)
        if not chunk:
            break
        yield ("content", chunk.decode("utf-8", errors="ignore"))
    await proc.wait()


async def stream_chat_events(payload: dict[str, Any]) -> AsyncIterator[str]:
    prompt = str(payload.get("prompt", "")).strip()
    model_id = str(payload.get("model_id", "")).strip()
    effort = str(payload.get("effort", "medium"))
    cited_research = bool(payload.get("cited_research", False))
    edited_thinking_prefix = payload.get("edited_thinking_prefix") or payload.get("edited_thinking")
    steering_constraints = list(payload.get("steering_constraints") or [])
    draft_response_prefix = payload.get("draft_response_prefix")
    parent_branch_id = payload.get("parent_branch_id")
    history = payload.get("history") or []

    catalog = list_all_models()
    live_chat_models = [m for m in catalog["chat_models"] if m.get("status") == "live"]

    # Resolve model strictly from live local runtimes — NEVER invent or mock a response
    if not model_id or not any(m["id"] == model_id for m in live_chat_models):
        if live_chat_models:
            model_id = live_chat_models[0]["id"]
        else:
            yield _sse(
                "offline",
                {
                    "reason": "no_local_runtime",
                    "ollama_online": catalog["ollama_online"],
                    "mlx_runtime_installed": catalog["mlx_runtime_installed"],
                    "message": "No local LLM runtime is currently running. Start Ollama or install mlx_lm to stream real responses.",
                    "commands": [
                        "ollama serve",
                        "ollama pull qwen3:8b",
                        "ollama pull deepseek-r1:8b",
                    ],
                },
            )
            yield _sse("done", {"model_id": None, "source": "offline", "elapsed_ms": 0})
            return

    skills = db.list_skills()
    memory = db.list_memory()
    sys_prompt = _build_system_prompt(
        effort=effort,
        cited_research=cited_research,
        edited_thinking_prefix=edited_thinking_prefix,
        steering_constraints=steering_constraints,
        draft_response_prefix=draft_response_prefix,
        skills=skills,
        memory=memory,
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for msg in history[-10:]:
        role = msg.get("role")
        content = str(msg.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": prompt})

    started = time.perf_counter()
    steered = bool(edited_thinking_prefix or steering_constraints or draft_response_prefix)
    yield _sse(
        "thinking_start",
        {
            "model_id": model_id,
            "effort": effort,
            "steered": steered,
            "parent_branch_id": parent_branch_id,
        },
    )

    # Emit preserved steered prefix nodes immediately if resuming from edited Mind-Map
    step_idx = 0
    if edited_thinking_prefix and str(edited_thinking_prefix).strip():
        for ln in str(edited_thinking_prefix).strip().splitlines():
            clean = ln.strip()
            if clean:
                yield _sse("thinking_delta", {"index": step_idx, "step": clean, "steered": True})
                step_idx += 1

    think_line_buf = ""
    emitted_thinking_end = False

    try:
        if model_id.startswith("ollama:"):
            ollama_name = model_id[len("ollama:"):]
            async for kind, delta in _stream_ollama_live(ollama_name, messages, effort):
                if kind == "thinking":
                    think_line_buf += delta
                    while "\n" in think_line_buf:
                        line, think_line_buf = think_line_buf.split("\n", 1)
                        cleaned = line.strip()
                        if cleaned:
                            yield _sse("thinking_delta", {"index": step_idx, "step": cleaned, "live": True})
                            step_idx += 1
                    # Also emit live raw token delta for smooth real-time node updates
                    yield _sse("thinking_token", {"delta": delta})
                else:
                    if not emitted_thinking_end:
                        if think_line_buf.strip():
                            yield _sse("thinking_delta", {"index": step_idx, "step": think_line_buf.strip(), "live": True})
                            step_idx += 1
                            think_line_buf = ""
                        yield _sse("thinking_end", {"elapsed_ms": int((time.perf_counter() - started) * 1000)})
                        emitted_thinking_end = True
                    yield _sse("content_delta", {"delta": delta})
        elif model_id.startswith("mlx:"):
            repo_id = model_id[len("mlx:"):]
            combined = f"{sys_prompt}\n\nUser: {prompt}\nAssistant:"
            yield _sse("thinking_end", {"elapsed_ms": int((time.perf_counter() - started) * 1000)})
            emitted_thinking_end = True
            async for _, delta in _stream_mlx_live(repo_id, combined):
                yield _sse("content_delta", {"delta": delta})

        if not emitted_thinking_end:
            if think_line_buf.strip():
                yield _sse("thinking_delta", {"index": step_idx, "step": think_line_buf.strip(), "live": True})
            yield _sse("thinking_end", {"elapsed_ms": int((time.perf_counter() - started) * 1000)})

        yield _sse(
            "done",
            {
                "model_id": model_id,
                "elapsed_ms": int((time.perf_counter() - started) * 1000),
                "source": "ollama" if model_id.startswith("ollama:") else "mlx",
                "steered": steered,
            },
        )
    except Exception as exc:
        yield _sse(
            "offline",
            {
                "reason": "runtime_error",
                "message": f"Local runtime error on {model_id}: {exc}",
                "commands": ["ollama serve", "ollama list"],
            },
        )
        yield _sse("done", {"model_id": model_id, "source": "error", "elapsed_ms": int((time.perf_counter() - started) * 1000)})
