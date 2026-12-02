"""Local Projects: user-selected external files/folders, encrypted chunks, hybrid BM25 retrieval with [n] citations.

Internal RHENIUM/ directories and system / credential locations are hard-blocked.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import db, paths

TEXT_EXT = {".txt", ".md", ".markdown", ".rst", ".py", ".js", ".jsx", ".ts", ".tsx", ".json", ".csv", ".tsv", ".html", ".css",
            ".swift", ".c", ".h", ".cpp", ".hpp", ".rs", ".go", ".java", ".kt", ".yaml", ".yml", ".toml", ".ini", ".sh", ".sql", ".tex", ".xml"}
SKIP_DIRS = {"node_modules", ".git", "__pycache__", "venv", ".venv", "dist", "build", "target", ".build", "Pods", "DerivedData"}
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_FILES_PER_IMPORT = 2000
CHUNK_CHARS, CHUNK_OVERLAP = 900, 150

_BLOCKED_PREFIXES = ("/etc", "/private/etc", "/system", "/library", "/usr", "/bin", "/sbin", "/dev", "/proc", "/opt", "/applications",
                     "/private/var/db", "/private/var/root", "/private/var/log", "/private/var/run", "/var/db", "/var/root", "/var/log", "/volumes")


class PathBlocked(Exception):
    """Raised when a path may not be imported. Message is user-safe (no internal paths)."""


def _resolve(p: str) -> Path:
    return Path(os.path.expanduser(p)).resolve()


def check_path_allowed(path: Path) -> None:
    """Hard-block RHENIUM/ internals, system paths and credential/hidden directories."""
    real = path.resolve()
    s = str(real).lower()
    if paths.inside_workspace(real) or real == paths.WORKSPACE_ROOT:
        raise PathBlocked("That location belongs to the application and can't be added.")
    for ws_name in ("rhenium", "rhenium studio"):
        if any(part.lower() == ws_name for part in real.parts):
            raise PathBlocked("That location belongs to the application and can't be added.")
    if any(s == pre or s.startswith(pre + "/") for pre in _BLOCKED_PREFIXES):
        raise PathBlocked("System locations can't be added.")
    home = Path.home().resolve()
    try:
        rel = real.relative_to(home)
    except ValueError:
        rel = None
    if rel is not None:
        parts = rel.parts
        if parts and (parts[0].startswith(".") or parts[0].lower() == "library"):
            raise PathBlocked("Hidden, credential and Library folders can't be added.")
    if any(part.startswith(".") and part not in {".", ".."} for part in real.parts if part != "/") and rel is None:
        raise PathBlocked("Hidden folders can't be added.")


# ---------------------------------------------------------------- tokenizing / BM25

_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)
_AR_DIAC = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def tokenize(text: str) -> list[str]:
    text = _AR_DIAC.sub("", text.lower()).replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    return [t for t in _TOKEN_RE.findall(text) if len(t) > 1]


def chunk_text(text: str) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur = ""
    for p in paras:
        while len(p) > CHUNK_CHARS:
            cut = p.rfind(" ", 0, CHUNK_CHARS)
            cut = cut if cut > CHUNK_CHARS // 2 else CHUNK_CHARS
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:cut])
            p = p[max(cut - CHUNK_OVERLAP, 1):]
        if len(cur) + len(p) + 2 > CHUNK_CHARS and cur:
            chunks.append(cur)
            cur = cur[-CHUNK_OVERLAP:] + "\n\n" + p if CHUNK_OVERLAP else p
            if len(cur) > CHUNK_CHARS * 1.3:
                cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        chunks.append(cur)
    return chunks


def bm25_rank(query: str, docs: list[str], names: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    q_terms = tokenize(query)
    if not q_terms or not docs:
        return [0.0] * len(docs)
    tokenized = [tokenize(d) for d in docs]
    n = len(docs)
    avgdl = sum(len(t) for t in tokenized) / n or 1.0
    df: Counter[str] = Counter()
    for toks in tokenized:
        df.update(set(toks))
    q_phrase = " ".join(q_terms)
    scores: list[float] = []
    for toks, name in zip(tokenized, names):
        tf = Counter(toks)
        dl = len(toks) or 1
        s = 0.0
        for term in set(q_terms):
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * dl / avgdl))
        if s > 0:
            joined = " ".join(toks)
            if len(q_terms) > 1 and q_phrase in joined:
                s *= 1.35  # exact phrase boost (hybrid lexical signal)
            if any(t in tokenize(name) for t in q_terms):
                s *= 1.1  # filename match boost
        scores.append(s)
    return scores


# ---------------------------------------------------------------- CRUD

def _public(r: dict[str, Any]) -> dict[str, Any]:
    return {"id": r["id"], "name": db.dec("projects", "name", r["id"], r["name"]),
            "instructions": db.dec("projects", "instructions", r["id"], r["instructions"]), "created_at": r["created_at"]}


def list_projects() -> list[dict[str, Any]]:
    out = []
    for r in db.rows("SELECT * FROM projects ORDER BY created_at DESC"):
        pub = _public(r)
        stats = db.rows("SELECT COUNT(*) AS n, COALESCE(SUM(size_bytes),0) AS sz FROM project_files WHERE project_id = ?", (r["id"],))[0]
        pub["file_count"], pub["size_bytes"] = stats["n"], stats["sz"]
        out.append(pub)
    return out


def get_project(pid: str) -> dict[str, Any] | None:
    found = db.rows("SELECT * FROM projects WHERE id = ?", (pid,))
    if not found:
        return None
    pub = _public(found[0])
    files = db.rows("SELECT * FROM project_files WHERE project_id = ? ORDER BY created_at", (pid,))
    pub["files"] = [{"id": f["id"], "name": db.dec("project_files", "display_name", f["id"], f["display_name"]),
                     "size_bytes": f["size_bytes"], "chunks": f["chunk_count"], "sha256": f["sha256"][:12]} for f in files]
    return pub


def create_project(name: str, instructions: str = "") -> dict[str, Any]:
    pid = db.new_id("prj")
    db.execute("INSERT INTO projects (id, name, instructions, created_at) VALUES (?,?,?,?)",
               (pid, db.enc("projects", "name", pid, name.strip()[:80] or "Untitled Project"),
                db.enc("projects", "instructions", pid, instructions[:8000]), time.time()))
    return get_project(pid)  # type: ignore[return-value]


def update_project(pid: str, name: str | None, instructions: str | None) -> dict[str, Any] | None:
    if not get_project(pid):
        return None
    if name is not None:
        db.execute("UPDATE projects SET name = ? WHERE id = ?", (db.enc("projects", "name", pid, name.strip()[:80] or "Untitled Project"), pid))
    if instructions is not None:
        db.execute("UPDATE projects SET instructions = ? WHERE id = ?", (db.enc("projects", "instructions", pid, instructions[:8000]), pid))
    return get_project(pid)


def delete_project(pid: str) -> bool:
    existed = bool(db.rows("SELECT 1 FROM projects WHERE id = ?", (pid,)))
    for t in ("project_chunks", "project_files"):
        db.execute(f"DELETE FROM {t} WHERE project_id = ?", (pid,))
    db.execute("DELETE FROM projects WHERE id = ?", (pid,))
    return existed


def delete_file(pid: str, fid: str) -> bool:
    existed = bool(db.rows("SELECT 1 FROM project_files WHERE id = ? AND project_id = ?", (fid, pid)))
    db.execute("DELETE FROM project_chunks WHERE file_id = ? AND project_id = ?", (fid, pid))
    db.execute("DELETE FROM project_files WHERE id = ? AND project_id = ?", (fid, pid))
    return existed


# ---------------------------------------------------------------- import

def _read_text(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # optional dependency
            return "\n\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
        except Exception:
            return None
    if suffix not in TEXT_EXT:
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def _collect(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for fn in sorted(filenames):
            if fn.startswith("."):
                continue
            found.append(Path(dirpath) / fn)
            if len(found) >= MAX_FILES_PER_IMPORT:
                return found
    return found


def import_paths(pid: str, raw_paths: list[str]) -> dict[str, Any]:
    if not get_project(pid):
        raise KeyError(pid)
    imported, skipped = [], []
    existing_hashes = {f["sha256"] for f in db.rows("SELECT sha256 FROM project_files WHERE project_id = ?", (pid,))}
    for raw in raw_paths[:50]:
        root = _resolve(raw)
        check_path_allowed(root)  # raises PathBlocked -> 403
        if not root.exists():
            skipped.append({"name": root.name, "reason": "not_found"})
            continue
        for f in _collect(root):
            try:
                check_path_allowed(f.resolve())
            except PathBlocked:
                skipped.append({"name": f.name, "reason": "blocked"})
                continue
            if f.is_symlink():
                skipped.append({"name": f.name, "reason": "symlink"})
                continue
            if f.stat().st_size > MAX_FILE_BYTES:
                skipped.append({"name": f.name, "reason": "too_large"})
                continue
            text = _read_text(f)
            if not text or not text.strip():
                skipped.append({"name": f.name, "reason": "unsupported_or_empty" if f.suffix.lower() != ".pdf" else "pdf_reader_unavailable"})
                continue
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in existing_hashes:
                skipped.append({"name": f.name, "reason": "duplicate"})
                continue
            existing_hashes.add(digest)
            chunks = chunk_text(text)
            fid = db.new_id("pf")
            with db.connect() as c:
                c.execute("INSERT INTO project_files (id, project_id, display_name, sha256, size_bytes, chunk_count, created_at) VALUES (?,?,?,?,?,?,?)",
                          (fid, pid, db.enc("project_files", "display_name", fid, f.name), digest, len(text.encode("utf-8")), len(chunks), time.time()))
                for i, ch in enumerate(chunks):
                    cid = db.new_id("pc")
                    c.execute("INSERT INTO project_chunks (id, project_id, file_id, idx, text) VALUES (?,?,?,?,?)",
                              (cid, pid, fid, i, db.enc("project_chunks", "text", cid, ch)))
            imported.append({"id": fid, "name": f.name, "chunks": len(chunks)})
    return {"imported": imported, "skipped": skipped}


# ---------------------------------------------------------------- retrieval & insights

def _load_chunks(pid: str) -> list[dict[str, Any]]:
    names = {f["id"]: db.dec("project_files", "display_name", f["id"], f["display_name"])
             for f in db.rows("SELECT id, display_name FROM project_files WHERE project_id = ?", (pid,))}
    out = []
    for r in db.rows("SELECT * FROM project_chunks WHERE project_id = ? ORDER BY file_id, idx", (pid,)):
        out.append({"file": names.get(r["file_id"], "file"), "file_id": r["file_id"], "idx": r["idx"],
                    "text": db.dec("project_chunks", "text", r["id"], r["text"])})
    return out


def _snippet(text: str, query: str, width: int = 280) -> str:
    terms = tokenize(query)
    low = text.lower()
    pos = min((low.find(t) for t in terms if low.find(t) >= 0), default=0)
    start = max(0, pos - width // 4)
    snippet = text[start:start + width].replace("\n", " ").strip()
    return ("…" if start else "") + snippet + ("…" if start + width < len(text) else "")


def search(pid: str, query: str, k: int = 5) -> list[dict[str, Any]]:
    chunks = _load_chunks(pid)
    scores = bm25_rank(query, [c["text"] for c in chunks], [c["file"] for c in chunks])
    ranked = sorted(((s, c) for s, c in zip(scores, chunks) if s > 0), key=lambda x: -x[0])[:max(1, min(k, 10))]
    return [{"n": i, "file": c["file"], "chunk": c["idx"], "score": round(s, 3), "snippet": _snippet(c["text"], query), "text": c["text"]}
            for i, (s, c) in enumerate(ranked, 1)]


_CONFLICTS = [(r"\b(concise|brief|short)\b", r"\b(detailed|exhaustive|comprehensive|verbose)\b"),
              (r"\balways\b", r"\bnever\b"), (r"\bformal\b", r"\b(casual|informal)\b")]


def insights(pid: str, policy_check: bool = True) -> dict[str, Any] | None:
    proj = get_project(pid)
    if not proj:
        return None
    ext_counts = Counter(Path(f["name"]).suffix.lower() or "(none)" for f in proj["files"])
    out: dict[str, Any] = {
        "files": len(proj["files"]), "chunks": sum(f["chunks"] for f in proj["files"]),
        "total_bytes": sum(f["size_bytes"] for f in proj["files"]),
        "by_type": [{"type": t, "files": n} for t, n in ext_counts.most_common()],
        "largest": sorted(({"name": f["name"], "size_bytes": f["size_bytes"]} for f in proj["files"]), key=lambda x: -x["size_bytes"])[:5],
    }
    if policy_check:
        text = proj["instructions"].lower()
        out["policy_conflicts"] = [{"a": a, "b": b} for a, b in _CONFLICTS if re.search(a, text) and re.search(b, text)]
    return out


def context_block(pid: str, query: str, k: int = 4) -> tuple[str, list[dict[str, Any]]]:
    """System-prompt context + citation list for chat."""
    proj = get_project(pid)
    if not proj:
        return "", []
    hits = search(pid, query, k)
    parts = []
    if proj["instructions"].strip():
        parts.append(f"Project instructions:\n{proj['instructions'].strip()}")
    if hits:
        parts.append("Project sources. Cite them inline as [1], [2]... only when you use them:\n" +
                     "\n\n".join(f"[{h['n']}] ({h['file']})\n{h['text'][:1200]}" for h in hits))
    return "\n\n".join(parts), [{"n": h["n"], "file": h["file"], "snippet": h["snippet"]} for h in hits]
