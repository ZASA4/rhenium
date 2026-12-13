"""Die 1 — Context Fabric: Deferred ToolSearch, Progressive SKILL.md Loader & Rolling Auto-Compactor."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rhenium_stack.skills_and_evolution import SkillsAndEvolutionEngine
from rhenium_stack.sovereign_models import estimate_prompt_tokens

SKILLS_LIB_DIR = Path(__file__).resolve().parent / "skills_library"


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    tags: tuple[str, ...]
    core_modes: tuple[str, ...] = ()

    def to_ollama_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _obj(props: dict[str, Any], req: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": req or []}


TOOL_CATALOG: tuple[ToolSpec, ...] = (
    ToolSpec("read_file", "Read numbered lines from workspace or attached staged file.", _obj({"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, ["path"]), ("file", "read", "code"), ("code",)),
    ToolSpec("write_file", "Write or overwrite a file inside session workspace or project dir.", _obj({"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]), ("file", "write", "code"), ("code",)),
    ToolSpec("edit_file", "Exact unique-match text replacement in an existing file.", _obj({"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}}, ["path", "old_string", "new_string"]), ("file", "edit", "patch"), ("code",)),
    ToolSpec("run_cmd", "Run a local command via shell=False argv list.", _obj({"argv": {"type": "array", "items": {"type": "string"}}, "cwd": {"type": "string"}, "timeout_s": {"type": "integer"}, "background": {"type": "boolean"}}, ["argv"]), ("bash", "shell", "cmd", "test", "verify"), ("code",)),
    ToolSpec("create_artifact", "Save runnable HTML/SVG/code/text artifact to Library Files with live preview.", _obj({"title": {"type": "string"}, "filename": {"type": "string"}, "content": {"type": "string"}, "description": {"type": "string"}}, ["title", "filename", "content"]), ("artifact", "html", "web", "ui", "website", "svg"), ("code", "chat")),
    ToolSpec("memory_read", "Read Markdown files from Memory FS.", _obj({"paths": {"type": "array", "items": {"type": "string"}}}, ["paths"]), ("memory", "profile", "preferences"), ("chat",)),
    ToolSpec("web_search", "Search public web locally (zero-API DuckDuckGo + Wikipedia).", _obj({"query": {"type": "string"}, "max_results": {"type": "integer"}}, ["query"]), ("web", "search", "news", "lookup"), ("chat",)),
    ToolSpec("conversation_search", "FTS5 search across past non-private conversations.", _obj({"query": {"type": "string"}, "within_conversation_id": {"type": "string"}, "max_results": {"type": "integer"}}, ["query"]), ("history", "past", "chats", "recall"), ("chat",)),
    ToolSpec("tool_search", "Search and load deferred specialized tools on demand.", _obj({"query": {"type": "string"}}, ["query"]), ("discover", "deferred", "search"), ("code", "chat")),
    # Deferred specialized tools (loaded on demand via tool_search)
    ToolSpec("search_files", "Regex search across project or workspace files.", _obj({"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}}, ["pattern"]), ("grep", "search", "files", "regex")),
    ToolSpec("git_worktree", "Create, list, or remove isolated git worktrees.", _obj({"action": {"type": "string"}, "name": {"type": "string"}}, ["action"]), ("git", "worktree", "branch", "isolate")),
    ToolSpec("monitor_task", "Inspect background command stdout/stderr and failure signatures.", _obj({"task_id": {"type": "string"}, "pattern": {"type": "string"}}, ["task_id"]), ("monitor", "background", "logs", "task")),
    ToolSpec("merge_staged_files", "Deterministically merge all attached staged files verbatim into one .txt file.", _obj({"output_filename": {"type": "string"}}, ["output_filename"]), ("merge", "concat", "staged", "txt")),
    ToolSpec("web_fetch", "Fetch and extract readable content from a public URL (15m cached, SSRF-guarded).", _obj({"url": {"type": "string"}}, ["url"]), ("url", "fetch", "web", "page")),
    ToolSpec("memory_write", "Write a Memory FS Markdown file with optional optimistic if_version.", _obj({"path": {"type": "string"}, "content": {"type": "string"}, "if_version": {"type": "string"}}, ["path", "content"]), ("memory", "write")),
    ToolSpec("memory_str_replace", "Replace unique text in Memory FS with optimistic if_version guard.", _obj({"path": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}, "if_version": {"type": "string"}}, ["path", "old_str", "new_str"]), ("memory", "edit", "replace")),
    ToolSpec("memory_append", "Append [stated] facts to a Memory FS Markdown file.", _obj({"path": {"type": "string"}, "content": {"type": "string"}, "if_version": {"type": "string"}}, ["path", "content"]), ("memory", "append")),
    ToolSpec("memory_delete", "Delete a Memory FS Markdown file.", _obj({"path": {"type": "string"}, "if_version": {"type": "string"}}, ["path"]), ("memory", "delete")),
    ToolSpec("recent_chats", "List recent non-private conversations with timestamps.", _obj({"n": {"type": "integer"}, "before": {"type": "string"}, "after": {"type": "string"}}), ("recent", "chats", "yesterday")),
    ToolSpec("read_conversation", "Read turns from a past conversation around a search hit.", _obj({"conversation_id": {"type": "string"}, "page_token": {"type": "integer"}, "max_turns": {"type": "integer"}}, ["conversation_id"]), ("read", "conversation", "turns")),
    ToolSpec("media_probe", "Probe available resolutions/formats for a public media URL.", _obj({"url": {"type": "string"}}, ["url"]), ("media", "youtube", "probe")),
    ToolSpec("media_download", "Download video/audio from a public URL into Library Downloads.", _obj({"url": {"type": "string"}, "format_id": {"type": "string"}}, ["url"]), ("media", "download", "yt-dlp")),
    ToolSpec("remove_music", "Remove background music and isolate vocals in a Library video.", _obj({"media_id": {"type": "string"}}, ["media_id"]), ("audio", "demucs", "vocals", "music")),
    ToolSpec("plan_mode", "Enter or exit structured multi-file engineering plan mode.", _obj({"action": {"type": "string"}, "plan_markdown": {"type": "string"}}, ["action"]), ("plan", "architecture", "design")),
    ToolSpec("run_workflow", "Run deterministic multi-step workflow (explore, review-and-verify).", _obj({"name": {"type": "string"}, "path": {"type": "string"}}, ["name"]), ("workflow", "review", "verify", "explore")),
)
TOOL_BY_NAME: dict[str, ToolSpec] = {t.name: t for t in TOOL_CATALOG}


class DeferredToolRegistry:
    """Keeps active prompt lean with core tools only and resolves deferred tools via tool_search."""

    def __init__(self, mode: str = "code") -> None:
        self.mode = mode if mode in {"code", "chat"} else "code"
        self.loaded_deferred: set[str] = set()

    def core_tools(self) -> list[ToolSpec]:
        return [t for t in TOOL_CATALOG if self.mode in t.core_modes and t.name != "tool_search"]

    def deferred_tools(self) -> list[ToolSpec]:
        return [t for t in TOOL_CATALOG if self.mode not in t.core_modes]

    def active_tools(self, include_tool_search: bool = True) -> list[ToolSpec]:
        active = list(self.core_tools())
        if include_tool_search and "tool_search" in TOOL_BY_NAME:
            active.append(TOOL_BY_NAME["tool_search"])
        for name in sorted(self.loaded_deferred):
            spec = TOOL_BY_NAME.get(name)
            if spec and spec not in active:
                active.append(spec)
        return active

    def active_schemas(self, include_tool_search: bool = True) -> list[dict[str, Any]]:
        return [t.to_ollama_schema() for t in self.active_tools(include_tool_search=include_tool_search)]

    def tool_search(self, query: str, limit: int = 5) -> dict[str, Any]:
        toks = set(re.findall(r"[a-z0-9_]+", (query or "").lower()))
        scored: list[tuple[int, ToolSpec]] = []
        for spec in self.deferred_tools():
            hay = f"{spec.name} {spec.description} {' '.join(spec.tags)}".lower()
            score = sum(3 if tok in spec.name else (2 if tok in spec.tags else 1) for tok in toks if tok in hay)
            if score > 0:
                scored.append((score, spec))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        matched = [spec for _, spec in scored[:limit]]
        for spec in matched:
            self.loaded_deferred.add(spec.name)
        return {
            "query": query,
            "loaded": [s.name for s in matched],
            "schemas": [s.to_ollama_schema() for s in matched],
        }


def list_builtin_skills() -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if not SKILLS_LIB_DIR.is_dir():
        return out
    for sk_file in sorted(SKILLS_LIB_DIR.glob("*/SKILL.md")):
        raw = sk_file.read_text(encoding="utf-8")
        slug = sk_file.parent.name
        desc = ""
        trigs = ""
        for line in raw.splitlines():
            if line.startswith("description:"):
                desc = line.split(":", 1)[1].strip()
            elif line.startswith("triggers:"):
                trigs = line.split(":", 1)[1].strip()
        out.append({"slug": slug, "description": desc, "triggers": trigs, "path": str(sk_file)})
    return out


def load_skill(slug: str, vault_dir: Path | None = None) -> dict[str, Any] | None:
    clean = re.sub(r"[^a-z0-9_-]", "", (slug or "").strip().lower())
    if clean:
        sk_file = SKILLS_LIB_DIR / clean / "SKILL.md"
        if sk_file.is_file():
            return {"slug": clean, "source": "builtin", "content": sk_file.read_text(encoding="utf-8").strip()}
    evo = SkillsAndEvolutionEngine(vault_dir=vault_dir)
    for sk in evo.list_skills(enabled_only=True):
        if sk["slug"] == clean or sk["name"].lower() == (slug or "").strip().lower():
            return {"slug": sk["slug"], "source": "vault", "content": sk["instructions"]}
    return None


def match_relevant_skills(prompt: str, vault_dir: Path | None = None, limit: int = 2) -> list[dict[str, Any]]:
    low = (prompt or "").lower()
    matched: list[dict[str, Any]] = []
    for meta in list_builtin_skills():
        trigs = [t.strip().lower() for t in meta["triggers"].split(",") if t.strip()]
        if any(tr in low for tr in trigs) or meta["slug"] in low:
            loaded = load_skill(meta["slug"], vault_dir=vault_dir)
            if loaded:
                matched.append(loaded)
        if len(matched) >= limit:
            break
    if len(matched) < limit:
        for sk in SkillsAndEvolutionEngine(vault_dir=vault_dir).match_skills(prompt, limit=limit - len(matched)):
            matched.append({"slug": sk["slug"], "source": "vault", "content": sk["instructions"]})
    return matched[:limit]


def compact_history(
    history: list[dict[str, Any]],
    *,
    num_ctx: int = 16384,
    threshold_ratio: float = 0.65,
    keep_recent: int = 6,
) -> tuple[list[dict[str, Any]], bool]:
    """Summarizes older turns into <compacted_context> when estimated tokens exceed 65% of num_ctx."""
    if not history or len(history) <= keep_recent:
        return list(history), False
    total_tokens = sum(estimate_prompt_tokens(str(m.get("content", ""))) for m in history)
    if total_tokens <= int(num_ctx * threshold_ratio):
        return list(history), False
    older = history[:-keep_recent]
    recent = list(history[-keep_recent:])
    bullets: list[str] = []
    paths_seen: list[str] = []
    for msg in older:
        role = str(msg.get("role", "user"))
        text = re.sub(r"\s+", " ", str(msg.get("content", "")).strip())
        if not text:
            continue
        for p in re.findall(r"[\w./-]+\.(?:py|ts|tsx|js|html|md|txt|json|cpp|swift)\b", text):
            if p not in paths_seen:
                paths_seen.append(p)
        bullets.append(f"- {role}: {text[:220]}")
    files_line = f"Files referenced: {', '.join(paths_seen[:12])}\n" if paths_seen else ""
    summary = "<compacted_context>\n" + files_line + "\n".join(bullets[-12:]) + "\n</compacted_context>"
    return [{"role": "system", "content": summary}, *recent], True
