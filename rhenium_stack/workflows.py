"""Die 2 — RAM-Safe Read-Only Parallel Explorer & Sequential Review-and-Verify Workflows."""
from __future__ import annotations

import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_LLM_COMPUTE_SEM = threading.Semaphore(1)


def explore_codebase(root: Path, patterns: list[str], *, max_hits: int = 40) -> dict[str, Any]:
    """0 MB GPU RAM parallel read-only regex fan-out across local source files."""
    base = root.resolve()
    files = [
        fp for fp in sorted(base.rglob("*"))
        if fp.is_file()
        and fp.suffix in {".py", ".ts", ".tsx", ".js", ".cpp", ".hpp", ".swift", ".md"}
        and ".git" not in fp.parts
        and "node_modules" not in fp.parts
        and fp.stat().st_size <= 500_000
    ][:180]
    compiled = [(pat, re.compile(pat)) for pat in patterns if pat]

    def _scan(fp: Path) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        try:
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return found
        for idx, ln in enumerate(lines, start=1):
            for pat, rx in compiled:
                if rx.search(ln):
                    found.append({"file": str(fp.relative_to(base)), "line": idx, "pattern": pat, "text": ln.strip()[:160]})
                    if len(found) >= 8:
                        return found
        return found

    hits: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for res in pool.map(_scan, files):
            hits.extend(res)
            if len(hits) >= max_hits:
                break
    return {"root": str(base), "files_scanned": len(files), "hits": hits[:max_hits]}


def run_workflow(
    name: str,
    context: dict[str, Any],
    *,
    llm_call: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Executes structured engineering workflows through a single sequential LLM slot (max_concurrent_llm=1)."""
    wf = (name or "review-and-verify").strip().lower()
    root = Path(context.get("root") or ".").resolve()

    if wf == "explore":
        patterns = list(context.get("patterns") or [r"def\s+\w+", r"class\s+\w+"])
        return {"workflow": "explore", **explore_codebase(root, patterns)}

    if wf == "plan":
        code_hits = explore_codebase(root, [r"def\s+\w+"], max_hits=15)
        return {
            "workflow": "plan",
            "steps": ["Inspect affected modules", "Apply minimal modular edit", "Run targeted pytest & ruff checks"],
            "evidence": code_hits["hits"][:5],
        }

    # Default: review-and-verify pipeline (review findings -> sequential adversarial verification)
    code_text = str(context.get("code") or "")
    findings: list[dict[str, Any]] = []
    if "shell=True" in code_text:
        findings.append({"severity": "CRITICAL", "issue": "shell=True subprocess invocation", "verified": True})
    if re.search(r"(?:eval|exec)\s*\(", code_text):
        findings.append({"severity": "HIGH", "issue": "Dynamic eval/exec call detected", "verified": True})
    if re.search(r"\bTODO\b|\bpass\b", code_text):
        findings.append({"severity": "LOW", "issue": "Incomplete placeholder detected", "verified": True})

    if llm_call is not None:
        with _LLM_COMPUTE_SEM:
            raw_review = llm_call(f"List bugs only in:\n{code_text[:2500]}")
            if raw_review.strip() and not findings:
                findings.append({"severity": "INFO", "issue": raw_review.strip()[:240], "verified": False})
        verified_findings: list[dict[str, Any]] = []
        for f in findings:
            if f.get("verified"):
                verified_findings.append(f)
                continue
            with _LLM_COMPUTE_SEM:
                verdict = llm_call(f"Adversarially verify if this finding is real (YES/NO): {f['issue']}\nCode:\n{code_text[:2000]}")
            verified_findings.append({**f, "verified": "yes" in verdict.lower()})
        findings = verified_findings

    return {
        "workflow": "review-and-verify",
        "max_concurrent_llm": 1,
        "findings": findings,
        "verified_count": sum(1 for f in findings if f.get("verified")),
    }
