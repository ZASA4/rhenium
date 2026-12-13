"""Content-Addressed Library Serving & CWE-22 Path Containment for RHENIUM v1.0."""
from __future__ import annotations

import hashlib
import os
import urllib.parse
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from fastapi.responses import FileResponse

from . import paths


def compute_content_sha256(file_path: Path, length: int = 12) -> str:
    """Computes truncated hex SHA-256 of a media file for immutable `?sha=` cache-busting."""
    if not file_path.is_file():
        return ""
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[: max(8, length)]


def build_library_file_url(item_id: str, content_sha256: str = "") -> str:
    base = f"/api/library/{urllib.parse.quote(item_id, safe='._-')}/file"
    return f"{base}?sha={urllib.parse.quote(content_sha256, safe='')}" if content_sha256 else base


def resolve_library_file_path(item: dict[str, Any]) -> Path:
    """Strict CWE-22 realpath containment inside managed MEDIA_DIR (or MEDIA_DIR/files)."""
    fname = str(item.get("file_name") or "")
    if not fname or "\x00" in fname or ".." in fname:
        raise HTTPException(status_code=403, detail="Forbidden")
    is_artifact_file = fname.startswith("files/")
    base_dir = (paths.MEDIA_DIR / "files") if is_artifact_file else paths.MEDIA_DIR
    rel = fname[6:] if is_artifact_file else fname
    if "/" in rel or "\\" in rel or rel.startswith("."):
        raise HTTPException(status_code=403, detail="Forbidden")
    real_base = os.path.realpath(base_dir)
    real_file = os.path.realpath(os.path.join(real_base, rel))
    if os.path.commonpath([real_base, real_file]) != real_base or real_file == real_base:
        raise HTTPException(status_code=403, detail="Forbidden")
    target = Path(real_file)
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return target


def serve_library_file_response(item: dict[str, Any], requested_sha: str | None = None) -> FileResponse:
    """Serves library files with immutable cache headers when `?sha=` matches `content_sha256`."""
    target = resolve_library_file_path(item)
    actual_sha = str(item.get("content_sha256") or "") or compute_content_sha256(target)
    clean_req_sha = requested_sha.split("?", 1)[0] if requested_sha else None
    headers: dict[str, str] = {}
    if actual_sha:
        headers["ETag"] = f'"{actual_sha}"'
    if clean_req_sha and actual_sha and clean_req_sha == actual_sha:
        headers["Cache-Control"] = "public, max-age=31536000, immutable"
    else:
        headers["Cache-Control"] = "no-store"
    return FileResponse(target, headers=headers)
