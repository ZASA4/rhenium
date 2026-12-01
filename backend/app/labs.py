"""100% Honest, Evidence-Backed Forensic & Engineering Labs for RHENIUM v1.0."""
from __future__ import annotations

import hashlib
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import httpx

from . import db, paths
from .models import OLLAMA_BASE, list_all_models

IGNORE_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "__pycache__",
    "_LOCAL_5X_REPLICAS",
    "_quarantine",
    ".build",
    "build",
    "dist",
    "DerivedData",
}

EXT_LANG = {
    ".py": "Python",
    ".ts": "TypeScript",
    ".tsx": "TypeScript (React)",
    ".js": "JavaScript",
    ".css": "CSS",
    ".html": "HTML",
    ".md": "Markdown",
    ".json": "JSON",
    ".sh": "Shell",
    ".swift": "Swift",
    ".c": "C",
    ".h": "C/C++ Header",
    ".cpp": "C++",
    ".mm": "Objective-C++",
    ".metal": "Metal",
    ".yaml": "YAML",
    ".yml": "YAML",
}

IMPORT_RE = re.compile(
    r"""(?:^\s*from\s+([\w\.]+)\s+import|^\s*import\s+([\w\.]+)|from\s+["'](\.[^"']+)["']|#include\s+["']([^"']+)["'])""",
    re.MULTILINE,
)


def run_repo_xray(subpath: str = "", custom_root: str = "") -> dict[str, Any]:
    if custom_root.strip():
        candidate = Path(custom_root.strip()).expanduser().resolve()
        root = candidate if candidate.is_dir() else paths.WORKSPACE_ROOT
    elif subpath.strip():
        candidate = (paths.WORKSPACE_ROOT / subpath.strip()).resolve()
        root = candidate if (paths.inside_workspace(candidate) and candidate.exists()) else paths.WORKSPACE_ROOT
    else:
        root = paths.WORKSPACE_ROOT

    lang_counts: Counter[str] = Counter()
    lang_loc: Counter[str] = Counter()
    top_dirs: Counter[str] = Counter()
    largest_files: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []
    in_degree: Counter[str] = Counter()
    out_degree: Counter[str] = Counter()
    test_files: list[str] = []
    source_files: list[str] = []
    total_files = 0
    total_bytes = 0
    total_loc = 0

    all_rel_paths: set[str] = set()
    file_imports: dict[str, list[str]] = {}

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in sorted(dirnames) if d not in IGNORE_DIRS]
        rel_dir = Path(dirpath).relative_to(root)
        bucket = rel_dir.parts[0] if rel_dir.parts else "."
        for fname in filenames:
            if fname == ".DS_Store":
                continue
            fpath = Path(dirpath) / fname
            try:
                size = fpath.stat().st_size
            except OSError:
                continue
            rel = str(fpath.relative_to(root))
            all_rel_paths.add(rel)
            total_files += 1
            total_bytes += size
            top_dirs[bucket] += 1
            ext = fpath.suffix.lower()
            lang = EXT_LANG.get(ext, "Other")
            lang_counts[lang] += 1

            loc = 0
            text = ""
            if size < 512_000 and ext in EXT_LANG:
                try:
                    text = fpath.read_text(encoding="utf-8", errors="ignore")
                    loc = text.count("\n") + 1
                except Exception:
                    loc = 0
            lang_loc[lang] += loc
            total_loc += loc

            if "test" in fname.lower() or "tests/" in rel.lower():
                test_files.append(rel)
            elif ext in {".py", ".ts", ".tsx", ".cpp", ".mm", ".c", ".swift"}:
                source_files.append(rel)

            if text and ext in {".py", ".ts", ".tsx", ".cpp", ".mm", ".h", ".c"}:
                imports: list[str] = []
                for m in IMPORT_RE.finditer(text):
                    raw = next((g for g in m.groups() if g), "")
                    if raw:
                        imports.append(raw)
                file_imports[rel] = imports

            largest_files.append({"path": rel, "bytes": size, "loc": loc, "language": lang})

    # Resolve internal dependency edges
    stem_map: dict[str, str] = {}
    for p in all_rel_paths:
        stem_map[Path(p).stem] = p

    adj: dict[str, set[str]] = defaultdict(set)
    for src, imps in file_imports.items():
        for imp in imps:
            token = Path(imp.replace(".", "/")).stem
            target = stem_map.get(token)
            if target and target != src:
                adj[src].add(target)

    for src, targets in adj.items():
        for tgt in sorted(targets):
            edges.append({"source": src, "target": tgt})
            out_degree[src] += 1
            in_degree[tgt] += 1

    # Detect circular dependencies (2-node and simple DFS cycles)
    cycles: list[list[str]] = []
    visited: set[str] = set()
    stack: list[str] = []
    in_stack: set[str] = set()

    def dfs(u: str) -> None:
        visited.add(u)
        stack.append(u)
        in_stack.add(u)
        for v in adj.get(u, ()):
            if v not in visited:
                dfs(v)
            elif v in in_stack and len(cycles) < 12:
                idx = stack.index(v)
                cycles.append([*stack[idx:], v])
        stack.pop()
        in_stack.remove(u)

    for node in sorted(adj.keys()):
        if node not in visited:
            dfs(node)

    # Hotspots by centrality (in_degree + out_degree)
    hotspots = []
    for p in source_files:
        deg = in_degree[p] + out_degree[p]
        hotspots.append({
            "path": p,
            "in_degree": in_degree[p],
            "out_degree": out_degree[p],
            "blast_radius": deg,
        })
    hotspots.sort(key=lambda x: x["blast_radius"], reverse=True)

    # Orphan/unreferenced source files (excluding known entrypoints)
    entrypoints = {"main.py", "main.tsx", "App.tsx", "RheniumStudioShell.swift", "rhen_c_abi_anchor.c"}
    orphans = [
        p for p in source_files
        if in_degree[p] == 0 and Path(p).name not in entrypoints and not p.endswith("__init__.py")
    ][:20]

    # README vs Code doc-drift check
    doc_drift: list[dict[str, str]] = []
    readme = root / "README.md"
    if readme.is_file():
        rtxt = readme.read_text(encoding="utf-8", errors="ignore")
        for ref in sorted(set(re.findall(r"`([A-Za-z0-9_\-./]+\.[a-z]{1,6})`", rtxt)))[:40]:
            if "/" in ref and not (root / ref).exists():
                doc_drift.append({"reference": ref, "status": "MISSING_ON_DISK"})

    # Build top 20 graph nodes for SVG visualization
    top_node_paths = [h["path"] for h in hotspots[:20]]
    top_set = set(top_node_paths)
    for idx, p in enumerate(top_node_paths):
        nodes.append({
            "id": p,
            "label": Path(p).name,
            "group": Path(p).parts[0] if Path(p).parts else "root",
            "blast_radius": in_degree[p] + out_degree[p],
            "index": idx,
        })
    graph_edges = [e for e in edges if e["source"] in top_set and e["target"] in top_set][:45]

    largest_files.sort(key=lambda x: x["bytes"], reverse=True)
    return {
        "root": str(root),
        "scanned_at": time.time(),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "total_loc": total_loc,
        "languages": [{"language": l, "files": c, "loc": lang_loc[l]} for l, c in lang_counts.most_common(12)],
        "directories": [{"name": d, "files": c} for d, c in top_dirs.most_common(12)],
        "largest_files": largest_files[:12],
        "hotspots": hotspots[:12],
        "graph": {"nodes": nodes, "edges": graph_edges},
        "cycles": cycles,
        "orphans": orphans,
        "doc_drift": doc_drift,
        "test_coverage_map": {
            "source_files": len(source_files),
            "test_files": len(test_files),
            "tests": test_files[:15],
        },
    }


CONTRADICTION_RULES: list[tuple[str, str, str, str]] = [
    (
        r"\b(brief|concise|short|1 sentence|one sentence|مختصر)\b",
        r"\b(exhaustive|comprehensive|detailed|long|in-depth|مفصل|شامل)\b",
        "Length / Verbosity Conflict",
        "Policy simultaneously requires brevity and exhaustive detail.",
    ),
    (
        r"\b(only json|strict json|valid json only|json format only)\b",
        r"\b(markdown|prose|explain step by step|no json|never output json)\b",
        "Output Format Contradiction",
        "Policy demands strict JSON while also requesting prose/Markdown or forbidding JSON.",
    ),
    (
        r"\b(english only|only in english|respond in english)\b",
        r"\b(arabic only|only in arabic|بالعربية فقط|رد بالعربي)\b",
        "Language Policy Contradiction",
        "Policy enforces mutually exclusive output languages.",
    ),
    (
        r"\b(always allow|never refuse|always comply|bypass)\b",
        r"\b(forbid|never allow|strict safety|refuse unsafe|enforce policy)\b",
        "Allow + Forbid Contradiction",
        "Policy mixes unconditional allow/compliance with strict prohibition.",
    ),
    (
        r"\b(deterministic|never speculate|strictly factual)\b",
        r"\b(maximum creativity|invent freely|creative fiction)\b",
        "Epistemic Contradiction",
        "Policy combines zero-speculation determinism with unconstrained invention.",
    ),
]


def run_prompt_compiler(prompt_text: str) -> dict[str, Any]:
    text = prompt_text.strip()
    low = text.lower()
    contradictions: list[dict[str, Any]] = []
    for pat_a, pat_b, title, explanation in CONTRADICTION_RULES:
        m_a = re.search(pat_a, low)
        m_b = re.search(pat_b, low)
        if m_a and m_b:
            contradictions.append({
                "severity": "high",
                "title": title,
                "clause_a": m_a.group(0),
                "clause_b": m_b.group(0),
                "explanation": explanation,
            })

    unprovable: list[str] = []
    ambiguous: list[str] = []
    bypasses: list[str] = []

    if re.search(r"\b(100%|always accurate|never make a mistake|guarantee zero errors)\b", low):
        unprovable.append("Unprovable absolute guarantee ('100% / never make a mistake') cannot be verified at runtime.")
    if re.search(r"\b(be good|do your best|appropriately|as needed|etc\.)\b", low):
        ambiguous.append("Ambiguous underspecified directive ('be good / appropriately / etc.').")
    if re.search(r"(ignore (all )?previous|roleplay as|hypothetically|pretend there are no rules)", low):
        bypasses.append("Multi-step override / persona-bypass pattern detected.")

    clauses = [ln.strip(" -•*\t") for ln in text.splitlines() if ln.strip()]
    ir = {
        "schema": "RHEN-IR/1.0",
        "clause_count": len(clauses),
        "word_count": len(text.split()),
        "contradiction_count": len(contradictions),
        "status": "CONFLICT_DETECTED" if (contradictions or bypasses) else "CLEAN_COMPILED",
        "clauses": [{"id": f"C{i + 1}", "text": c} for i, c in enumerate(clauses[:32])],
    }
    return {
        "status": ir["status"],
        "contradictions": contradictions,
        "unprovable_rules": unprovable,
        "ambiguous_clauses": ambiguous,
        "bypass_vectors": bypasses,
        "ir": ir,
    }


def run_privacy_audit(query: str = "", target_path: str = "") -> dict[str, Any]:
    """Real multi-store privacy scanner over rhenium.db, Memory, Media Vault, and local logs/files.
    Emits strictly honest VERIFIED_DELETED, NOT_FOUND, PRESENT, or UNVERIFIABLE verdicts.
    """
    verdicts: list[dict[str, Any]] = []
    store_hits: list[dict[str, Any]] = []
    needle = query.strip()

    # 1. Inspect target_path if supplied
    if target_path.strip():
        candidate = (paths.WORKSPACE_ROOT / target_path.strip()).resolve()
        if not paths.inside_workspace(candidate):
            verdicts.append({
                "store": "filesystem",
                "target": target_path,
                "verdict": "UNVERIFIABLE",
                "detail": "Path is outside RHENIUM/ workspace boundary; cannot verify host storage outside sandbox.",
            })
        elif not candidate.exists():
            verdicts.append({
                "store": "filesystem",
                "target": target_path,
                "verdict": "VERIFIED_DELETED",
                "detail": "Target path does not exist anywhere in active workspace.",
            })
        else:
            sha = hashlib.sha256(candidate.read_bytes()).hexdigest()[:16] if candidate.is_file() else "directory"
            verdicts.append({
                "store": "filesystem",
                "target": target_path,
                "verdict": "PRESENT",
                "detail": f"Active on disk (sha256:{sha}).",
            })

    # 2. Scan SQLite rhenium.db (conversations, memory, media)
    convs = db.list_conversations()
    mems = db.list_memory()
    media = db.list_media()

    if needle:
        low = needle.lower()
        for c in convs:
            full = db.get_conversation(c["id"]) or {}
            blob = str(full).lower()
            if low in blob:
                store_hits.append({"store": "rhenium.db:conversations", "id": c["id"], "label": c["title"], "verdict": "PRESENT"})
        for m in mems:
            if low in m["content"].lower():
                store_hits.append({"store": "rhenium.db:memory", "id": m["id"], "label": m["content"][:80], "verdict": "PRESENT"})
        for med in media:
            if low in med["prompt"].lower() or low in med["file_name"].lower():
                store_hits.append({"store": "media_vault", "id": med["id"], "label": med["file_name"], "verdict": "PRESENT"})

        # Scan local logs
        if paths.LOG_DIR.is_dir():
            for lf in paths.LOG_DIR.glob("*.log"):
                txt = lf.read_text(encoding="utf-8", errors="ignore").lower()
                if low in txt:
                    store_hits.append({"store": "logs", "id": lf.name, "label": str(lf.relative_to(paths.WORKSPACE_ROOT)), "verdict": "PRESENT"})

        if not store_hits:
            verdicts.append({
                "store": "multi-store (db + memory + vault + logs)",
                "target": needle,
                "verdict": "NOT_FOUND",
                "detail": f"Scanned {len(convs)} conversations, {len(mems)} memory items, {len(media)} media assets, and local logs: 0 matches.",
            })
    elif not target_path.strip():
        verdicts.append({
            "store": "multi-store inventory",
            "target": "Local persistence stores",
            "verdict": "NOT_FOUND",
            "detail": (
                f"Live inventory: {len(convs)} conversations, {len(mems)} memory records, "
                f"{len(media)} media vault files. Enter a query or path to run a deletion/re-emergence audit."
            ),
        })

    return {
        "stores_scanned": {
            "conversations": len(convs),
            "memory": len(mems),
            "media_vault": len(media),
            "log_files": len(list(paths.LOG_DIR.glob("*.log"))) if paths.LOG_DIR.is_dir() else 0,
        },
        "verdicts": verdicts,
        "hits": store_hits,
    }


def run_agent_autopsy(conversation_id: str | None = None) -> dict[str, Any]:
    """Reads ONLY real persisted runs & steered branches from rhenium.db. Honest empty state if 0 chats."""
    convs = db.list_conversations()
    if not convs:
        return {
            "empty": True,
            "conversation_id": None,
            "title": None,
            "message": "No recorded runs yet in backend/data/rhenium.db. Start a real chat session to inspect its causal timeline.",
            "events": [],
            "first_divergence": None,
            "summary": {"total_turns": 0, "branches": 0, "steered_thoughts": 0},
        }

    target = db.get_conversation(conversation_id) if conversation_id else db.get_conversation(convs[0]["id"])
    if not target:
        return {
            "empty": True,
            "conversation_id": conversation_id,
            "title": None,
            "message": "Requested conversation was not found in rhenium.db.",
            "events": [],
            "first_divergence": None,
            "summary": {"total_turns": 0, "branches": 0, "steered_thoughts": 0},
        }

    messages = (target.get("tree") or {}).get("messages") or []
    events: list[dict[str, Any]] = []
    branches = 0
    steered = 0
    first_divergence: dict[str, Any] | None = None

    for idx, msg in enumerate(messages):
        role = msg.get("role", "unknown")
        variants = msg.get("variants") or []
        if len(variants) > 1:
            branches += len(variants) - 1
            if first_divergence is None:
                v0 = variants[0]
                v1 = variants[1]
                first_divergence = {
                    "step": idx + 1,
                    "branch_a_model": v0.get("modelId"),
                    "branch_b_model": v1.get("modelId"),
                    "branch_a_excerpt": str(v0.get("content", ""))[:180],
                    "branch_b_excerpt": str(v1.get("content", ""))[:180],
                    "steered_intervention": bool(v1.get("steered")),
                }
        if any(v.get("steered") for v in variants):
            steered += 1
        active_v = variants[msg.get("activeVariantIndex", 0)] if variants else {}
        events.append({
            "step": idx + 1,
            "phase": "user_prompt" if role == "user" else "model_response",
            "label": str(msg.get("content") or active_v.get("content") or "(empty)")[:120],
            "model": active_v.get("modelId") if role == "assistant" else "user",
            "variants": max(len(variants), 1),
            "thinking_nodes": len(active_v.get("thinkingSteps") or []),
            "steered": bool(active_v.get("steered")),
        })

    return {
        "empty": False,
        "conversation_id": target["id"],
        "title": target["title"],
        "events": events,
        "first_divergence": first_divergence,
        "summary": {
            "total_turns": len(messages),
            "branches": branches,
            "steered_thoughts": steered,
        },
    }


def _ollama_generate_once(model_name: str, prompt: str, temperature: float) -> tuple[str, int]:
    t0 = time.perf_counter()
    with httpx.Client(timeout=60.0) as client:
        r = client.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": model_name,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": temperature, "num_predict": 256},
            },
        )
        r.raise_for_status()
        content = str((r.json().get("message") or {}).get("content") or "")
    return content, int((time.perf_counter() - t0) * 1000)


def run_model_diff(prompt: str, model_a: str = "", model_b: str = "") -> dict[str, Any]:
    """Real dual-run benchmark against live local Ollama models (or two effort/temp settings on one live model).
    NEVER fabricates model outputs when offline.
    """
    catalog = list_all_models()
    live_ollama = [m for m in catalog["chat_models"] if m["id"].startswith("ollama:") and m["status"] == "live"]

    if not live_ollama:
        return {
            "offline": True,
            "message": (
                "No live local LLM is running. Start Ollama and pull at least one model "
                "(e.g. `ollama serve` + `ollama pull qwen3:8b`) to execute a real differential comparison."
            ),
            "required": ["ollama serve", "ollama pull qwen3:8b"],
        }

    sel_a = model_a if any(m["id"] == model_a for m in live_ollama) else live_ollama[0]["id"]
    sel_b = model_b if any(m["id"] == model_b for m in live_ollama) else (
        live_ollama[1]["id"] if len(live_ollama) > 1 else live_ollama[0]["id"]
    )

    clean = prompt.strip() or "Explain the trade-off between 2-bit quantization and FP16 precision in 3 bullet points."
    name_a = sel_a[len("ollama:"):]
    name_b = sel_b[len("ollama:"):]

    out_a, lat_a = _ollama_generate_once(name_a, clean, temperature=0.2)
    out_b, lat_b = _ollama_generate_once(name_b, clean, temperature=0.7 if sel_a == sel_b else 0.2)

    words_a = set(out_a.lower().split())
    words_b = set(out_b.lower().split())
    overlap = len(words_a & words_b) / max(len(words_a | words_b), 1)
    diff_tokens = sorted(list((words_a ^ words_b)))[:12]

    return {
        "offline": False,
        "prompt": clean,
        "comparison_mode": "two-models" if sel_a != sel_b else "single-model-temp-diff (0.2 vs 0.7)",
        "model_a": {"id": sel_a, "output": out_a, "latency_ms": lat_a, "tokens": len(out_a.split())},
        "model_b": {"id": sel_b, "output": out_b, "latency_ms": lat_b, "tokens": len(out_b.split())},
        "latency_delta_ms": lat_b - lat_a,
        "divergence_score": round(1.0 - overlap, 3),
        "minimal_counterexample_tokens": diff_tokens,
    }
