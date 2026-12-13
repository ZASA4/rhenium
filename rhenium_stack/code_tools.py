"""Die 2 — Local Engineering Toolkit for RHENIUM Code (CWE-22 Contained, shell=False)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import subprocess
import time
from pathlib import Path
from typing import Any

from backend.app import paths
from rhenium_stack import artifact_workbench
from rhenium_stack.memory_vault import default_vault_dir

_BG_TASKS: dict[str, dict[str, Any]] = {}
_FAILURE_SIG_RE = re.compile(r"(?:Traceback|Error|FAILED|Killed)", re.MULTILINE)


class CodeToolkit:
    """Deterministic engineering toolset scoped to session workspace and hydrated attachments."""

    def __init__(
        self,
        session_id: str,
        *,
        data_dir: Path | None = None,
        project_root: Path | None = None,
        staged_files: list[dict[str, Any]] | None = None,
        conversation_id: str | None = None,
    ) -> None:
        self.session_id = re.sub(r"[^A-Za-z0-9._-]", "_", session_id or "default")[:64]
        self.data_dir = (data_dir or paths.DATA_DIR or default_vault_dir()).resolve()
        self.workspace_dir = (self.data_dir / "workspaces" / self.session_id).resolve()
        self.scratchpad_dir = (self.data_dir / "scratchpad" / self.session_id).resolve()
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.scratchpad_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = project_root.resolve() if project_root else None
        self.staged_files = list(staged_files or [])
        self.conversation_id = conversation_id

    def _resolve_path(self, raw_path: str, *, allow_project_write: bool = False) -> Path:
        raw = (raw_path or "").strip()
        if not raw or "\x00" in raw or ".." in Path(raw).parts:
            raise ValueError(f"Invalid path: {raw_path}")
        cand = Path(raw) if Path(raw).is_absolute() else (self.workspace_dir / raw)
        real_cand = Path(os.path.realpath(cand))
        allowed_roots = [os.path.realpath(self.workspace_dir), os.path.realpath(self.scratchpad_dir)]
        if self.project_root:
            allowed_roots.append(os.path.realpath(self.project_root))
        for root in allowed_roots:
            if os.path.commonpath([root, str(real_cand)]) == root:
                if root == os.path.realpath(self.project_root or "") and not allow_project_write:
                    return real_cand
                return real_cand
        raise ValueError(f"Path escapes managed workspace: {raw_path}")

    def _run_hooks(self, phase: str, tool_name: str, payload: dict[str, Any]) -> None:
        hooks_path = self.data_dir / "hooks.json"
        if not hooks_path.is_file():
            return
        try:
            cfg = json.loads(hooks_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for hook in cfg.get(phase, []):
            if not isinstance(hook, dict) or hook.get("tool") not in {tool_name, "*"}:
                continue
            argv = hook.get("argv")
            if isinstance(argv, list) and all(isinstance(x, str) for x in argv) and argv:
                subprocess.run(argv, cwd=str(self.workspace_dir), shell=False, capture_output=True, timeout=5, check=False)

    def read_file(self, path: str, offset: int = 1, limit: int = 200) -> dict[str, Any]:
        for sf in self.staged_files:
            if path in {sf.get("name"), sf.get("original_name"), sf.get("staged_id")}:
                lines = str(sf.get("text") or "").splitlines()
                start = max(1, int(offset))
                end = start + max(1, int(limit)) - 1
                numbered = "\n".join(f"{idx:5d}\t{ln}" for idx, ln in enumerate(lines[start - 1:end], start=start))
                return {"ok": True, "path": sf.get("name"), "source": "staged", "total_lines": len(lines), "content": numbered}
        fp = self._resolve_path(path, allow_project_write=False)
        if not fp.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(offset))
        end = start + max(1, int(limit)) - 1
        numbered = "\n".join(f"{idx:5d}\t{ln}" for idx, ln in enumerate(lines[start - 1:end], start=start))
        return {"ok": True, "path": str(fp), "source": "workspace", "total_lines": len(lines), "content": numbered}

    def write_file(self, path: str, content: str) -> dict[str, Any]:
        self._run_hooks("pre_tool", "write_file", {"path": path})
        fp = self._resolve_path(path, allow_project_write=self.project_root is not None)
        fp.parent.mkdir(parents=True, exist_ok=True)
        raw = content.encode("utf-8")
        fp.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        self._run_hooks("post_tool", "write_file", {"path": str(fp), "bytes_written": len(raw)})
        return {"ok": True, "path": str(fp), "bytes_written": len(raw), "sha256": digest}

    def edit_file(self, path: str, old_string: str, new_string: str, replace_all: bool = False) -> dict[str, Any]:
        fp = self._resolve_path(path, allow_project_write=self.project_root is not None)
        if not fp.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        text = fp.read_text(encoding="utf-8")
        cnt = text.count(old_string)
        if cnt == 0:
            raise ValueError(f"old_string not found in {path}")
        if cnt > 1 and not replace_all:
            raise ValueError(f"old_string matched {cnt} times in {path}; supply unique context or replace_all=True")
        updated = text.replace(old_string, new_string) if replace_all else text.replace(old_string, new_string, 1)
        fp.write_text(updated, encoding="utf-8")
        return {"ok": True, "path": str(fp), "replacements": cnt if replace_all else 1, "bytes_written": len(updated.encode("utf-8"))}

    def search_files(self, pattern: str, path: str = ".", glob: str = "*") -> dict[str, Any]:
        base = self.workspace_dir if path in {".", ""} else self._resolve_path(path, allow_project_write=False)
        if not base.is_dir():
            base = self.project_root or self.workspace_dir
        rx = re.compile(pattern)
        hits: list[str] = []
        for fp in sorted(base.rglob(glob or "*")):
            if not fp.is_file() or fp.stat().st_size > 1_000_000:
                continue
            try:
                for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
                    if rx.search(line):
                        hits.append(f"{fp}:{idx}: {line[:180]}")
                        if len(hits) >= 60:
                            return {"ok": True, "hits": hits, "truncated": True}
            except OSError:
                continue
        return {"ok": True, "hits": hits, "truncated": False}

    def run_cmd(self, argv: list[str], cwd: str | None = None, timeout_s: int = 30, background: bool = False) -> dict[str, Any]:
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
            raise ValueError("run_cmd requires a non-empty list[str] argv (shell=False).")
        work_dir = self._resolve_path(cwd, allow_project_write=True) if cwd else self.workspace_dir
        if background:
            tid = f"task_{secrets.token_hex(4)}"
            log_path = self.scratchpad_dir / f"{tid}.log"
            with open(log_path, "w+", encoding="utf-8") as fh:
                proc = subprocess.Popen(argv, cwd=str(work_dir), shell=False, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            _BG_TASKS[tid] = {"proc": proc, "log_path": log_path, "argv": argv, "started_at": time.time()}
            return {"ok": True, "task_id": tid, "pid": proc.pid, "log_path": str(log_path)}
        proc = subprocess.run(argv, cwd=str(work_dir), shell=False, capture_output=True, text=True, timeout=max(1, min(int(timeout_s), 120)), check=False)
        return {"ok": proc.returncode == 0, "exit_code": proc.returncode, "stdout": proc.stdout[:8000], "stderr": proc.stderr[:4000]}

    def monitor_task(self, task_id: str, pattern: str | None = None) -> dict[str, Any]:
        info = _BG_TASKS.get(task_id)
        if not info:
            raise KeyError(f"Unknown task_id: {task_id}")
        proc: subprocess.Popen[Any] = info["proc"]
        rc = proc.poll()
        txt = Path(info["log_path"]).read_text(encoding="utf-8", errors="replace") if Path(info["log_path"]).is_file() else ""
        failures = _FAILURE_SIG_RE.findall(txt)
        pat_hits = re.findall(pattern, txt) if pattern else []
        return {"ok": not bool(failures), "task_id": task_id, "running": rc is None, "exit_code": rc, "failures": failures, "matches": pat_hits[:20], "tail": txt[-2000:]}

    def git_worktree(self, action: str, name: str = "", repo_root: str | None = None) -> dict[str, Any]:
        root = Path(repo_root).resolve() if repo_root else (self.project_root or self.workspace_dir)
        act = (action or "list").lower()
        if act == "list":
            res = subprocess.run(["git", "worktree", "list"], cwd=str(root), shell=False, capture_output=True, text=True, check=False)
            return {"ok": res.returncode == 0, "stdout": res.stdout, "stderr": res.stderr}
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "-", name or f"wt-{secrets.token_hex(3)}")
        wt_dir = self.workspace_dir / "worktrees" / safe_name
        if act == "create":
            wt_dir.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(["git", "worktree", "add", "-b", f"rhenium/{safe_name}", str(wt_dir)], cwd=str(root), shell=False, capture_output=True, text=True, check=False)
            return {"ok": res.returncode == 0, "worktree_path": str(wt_dir), "stdout": res.stdout, "stderr": res.stderr}
        if act == "remove":
            res = subprocess.run(["git", "worktree", "remove", "--force", str(wt_dir)], cwd=str(root), shell=False, capture_output=True, text=True, check=False)
            return {"ok": res.returncode == 0, "stdout": res.stdout, "stderr": res.stderr}
        raise ValueError(f"Unsupported git_worktree action: {action}")

    def plan_mode(self, action: str, plan_markdown: str = "") -> dict[str, Any]:
        plan_file = self.scratchpad_dir / "plan.md"
        act = (action or "enter").lower()
        if act == "enter":
            if plan_markdown.strip():
                plan_file.write_text(plan_markdown.strip() + "\n", encoding="utf-8")
            return {"ok": True, "mode": "plan", "plan_path": str(plan_file), "content": plan_file.read_text(encoding="utf-8") if plan_file.is_file() else ""}
        return {"ok": True, "mode": "execute", "plan_path": str(plan_file), "content": plan_file.read_text(encoding="utf-8") if plan_file.is_file() else ""}

    def create_artifact(self, title: str, filename: str, content: str, description: str = "") -> dict[str, Any]:
        return artifact_workbench.save_artifact(title=title, filename=filename, content=content, description=description, conversation_id=self.conversation_id)

    def merge_staged_files(self, output_filename: str = "merged_files.txt") -> dict[str, Any]:
        if not self.staged_files:
            raise ValueError("No staged or attached files available to merge.")
        chunks: list[str] = []
        for sf in self.staged_files:
            fname = str(sf.get("original_name") or sf.get("name") or sf.get("staged_id") or "file.txt")
            body = str(sf.get("text") or sf.get("raw_text") or "")
            chunks.append(f"=== {fname} ===\n{body.rstrip()}\n")
        merged_text = "\n".join(chunks).rstrip() + "\n"
        out_name = Path(output_filename or "merged_files.txt").name
        if not out_name.endswith(".txt"):
            out_name = f"{Path(out_name).stem}.txt"
        return artifact_workbench.save_artifact(
            title=f"Merged Files ({len(self.staged_files)} files)",
            filename=out_name,
            content=merged_text,
            description=f"Deterministic verbatim merge of {len(self.staged_files)} attached files.",
            conversation_id=self.conversation_id,
            source="merged_files",
        )
