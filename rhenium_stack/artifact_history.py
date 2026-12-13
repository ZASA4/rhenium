"""Atomic Diff Patcher & Snapshot Time-Travel Rollback for RHENIUM Artifacts."""
from __future__ import annotations

import difflib
import hashlib
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

from backend.app import db, paths
from rhenium_stack import artifact_workbench
from rhenium_stack.memory_vault import default_vault_dir
from rhenium_stack.provenance_seal import seal_artifact_bytes


def _connect_history(data_dir: Path | None = None) -> sqlite3.Connection:
    root = (data_dir or paths.DATA_DIR or default_vault_dir()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(root / "vault.db", timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS artifact_versions (
            artifact_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            title TEXT NOT NULL,
            filename TEXT NOT NULL,
            content TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            diff_from_prev TEXT NOT NULL DEFAULT '',
            note TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            PRIMARY KEY (artifact_id, version)
        )
        """
    )
    return conn


def compute_unified_diff(
    old_text: str,
    new_text: str,
    filename: str = "index.html",
    prev_ver: int = 1,
    new_ver: int = 2,
) -> str:
    """Computes deterministic unified diff between two artifact snapshots."""
    old_lines = (old_text or "").splitlines(keepends=True)
    new_lines = (new_text or "").splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{filename} (v{prev_ver})",
            tofile=f"b/{filename} (v{new_ver})",
            n=2,
        )
    )
    return "".join(diff_lines)


def _diff_stats(diff_text: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for ln in (diff_text or "").splitlines():
        if ln.startswith(("+++", "---")):
            continue
        if ln.startswith("+"):
            added += 1
        elif ln.startswith("-"):
            removed += 1
    return added, removed


def record_version(
    artifact_id: str,
    title: str,
    filename: str,
    content: str,
    *,
    note: str = "",
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Stores an immutable snapshot in artifact_versions and computes unified diff vs previous version."""
    now = time.time()
    raw = content.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    with _connect_history(data_dir) as conn:
        prev = conn.execute(
            "SELECT version, content FROM artifact_versions WHERE artifact_id = ? ORDER BY version DESC LIMIT 1",
            (artifact_id,),
        ).fetchone()
        next_ver = int(prev["version"]) + 1 if prev else 1
        diff_txt = compute_unified_diff(str(prev["content"]), content, filename, next_ver - 1, next_ver) if prev else ""
        conn.execute(
            """
            INSERT OR REPLACE INTO artifact_versions
            (artifact_id, version, title, filename, content, sha256, size_bytes, diff_from_prev, note, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (artifact_id, next_ver, title, filename, content, digest, len(raw), diff_txt, note, now),
        )
    added, removed = _diff_stats(diff_txt)
    return {
        "artifact_id": artifact_id,
        "version": next_ver,
        "title": title,
        "filename": filename,
        "sha256": digest,
        "size_bytes": len(raw),
        "diff_from_prev": diff_txt,
        "added_lines": added,
        "removed_lines": removed,
        "note": note,
        "created_at": now,
    }


def get_history(artifact_id: str, *, data_dir: Path | None = None) -> list[dict[str, Any]]:
    """Lists version snapshots for an artifact ordered newest-first."""
    with _connect_history(data_dir) as conn:
        rows = conn.execute(
            """
            SELECT artifact_id, version, title, filename, sha256, size_bytes, diff_from_prev, note, created_at
            FROM artifact_versions
            WHERE artifact_id = ?
            ORDER BY version DESC
            """,
            (artifact_id,),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        added, removed = _diff_stats(str(item.get("diff_from_prev") or ""))
        item["added_lines"] = added
        item["removed_lines"] = removed
        out.append(item)
    return out


def get_version(artifact_id: str, version: int, *, data_dir: Path | None = None) -> dict[str, Any] | None:
    """Returns full snapshot row including content for a specific version."""
    with _connect_history(data_dir) as conn:
        row = conn.execute(
            "SELECT * FROM artifact_versions WHERE artifact_id = ? AND version = ?",
            (artifact_id, int(version)),
        ).fetchone()
    return dict(row) if row else None


def rollback_artifact(
    artifact_id: str,
    target_version: int,
    *,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Restores an artifact file on disk to a prior snapshot version and re-seals provenance."""
    item = artifact_workbench.find_artifact_item(artifact_id)
    if not item:
        raise KeyError(f"Artifact not found: {artifact_id}")
    meta = dict(item.get("meta") or {})
    canonical_art_id = str(meta.get("artifact_id") or item["id"])
    snap = get_version(canonical_art_id, target_version, data_dir=data_dir)
    if not snap and canonical_art_id != artifact_id:
        snap = get_version(artifact_id, target_version, data_dir=data_dir)
    if not snap:
        raise KeyError(f"Version {target_version} not found for artifact {artifact_id}")

    files_root = os.path.realpath((paths.MEDIA_DIR / "files").resolve())
    rel_name = str(item["file_name"])
    target_path = os.path.realpath((paths.MEDIA_DIR / rel_name).resolve())
    if os.path.commonpath([files_root, target_path]) != files_root:
        raise ValueError("Artifact path escapes managed files directory.")

    restored_text = str(snap["content"])
    if rel_name.lower().endswith((".html", ".htm")):
        restored_text = artifact_workbench.inject_rhenium_storage_bridge(restored_text, canonical_art_id)

    raw_bytes = restored_text.encode("utf-8")
    Path(target_path).parent.mkdir(parents=True, exist_ok=True)
    Path(target_path).write_bytes(raw_bytes)

    digest = hashlib.sha256(raw_bytes).hexdigest()
    disp_name = str(meta.get("display_filename") or snap["filename"])
    pq_seal = seal_artifact_bytes(
        raw_bytes,
        artifact_id=canonical_art_id,
        filename=disp_name,
        media_kind="file",
        title=str(snap["title"]),
    )
    db.update_media_meta(
        item["id"],
        {
            "size_bytes": len(raw_bytes),
            "version": int(snap["version"]),
            "restored_from_version": int(snap["version"]),
            "pq_seal": pq_seal,
            "pq_verified": True,
        },
    )
    return {
        "ok": True,
        "artifact_id": canonical_art_id,
        "media_id": item["id"],
        "restored_version": int(snap["version"]),
        "filename": disp_name,
        "size_bytes": len(raw_bytes),
        "sha256": digest,
        "content": restored_text,
        "pq_seal": pq_seal,
        "pq_verified": True,
    }
