"""Post-Quantum ML-DSA-65 + Ed25519 Provenance Seal & 1-Click Export Bundle for RHENIUM v1.0."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rhenium_stack.pqc_bridge import canonical_json_bytes, sign_payload, verify_payload

ARTIFACT_SEAL_DOMAIN = "rhenium.artifact.provenance.v1"


@contextmanager
def _preserve_headless_env() -> Iterator[None]:
    prev = os.environ.get("RHENIUM_HEADLESS")
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("RHENIUM_HEADLESS", None)
        else:
            os.environ["RHENIUM_HEADLESS"] = prev


def seal_artifact_bytes(
    raw_bytes: bytes,
    *,
    artifact_id: str,
    filename: str,
    media_kind: str,
    title: str = "",
) -> dict[str, Any]:
    """Signs artifact/media SHA-256 claim with Hybrid FIPS 204 ML-DSA-65 + Ed25519."""
    t0 = time.perf_counter()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    claim = {
        "artifact_id": str(artifact_id),
        "filename": Path(filename).name,
        "media_kind": str(media_kind),
        "title": str(title or Path(filename).name)[:160],
        "size_bytes": len(raw_bytes),
        "sha256": digest,
        "version": "1.0",
    }
    payload = canonical_json_bytes(claim)
    with _preserve_headless_env():
        envelope = sign_payload(payload, domain=ARTIFACT_SEAL_DOMAIN)
    sign_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "valid": True,
        "algorithm": "ML-DSA-65 + Ed25519",
        "domain": ARTIFACT_SEAL_DOMAIN,
        "claim": claim,
        "envelope": envelope,
        "signed_at": datetime.now(UTC).isoformat(),
        "sign_ms": sign_ms,
    }


def seal_file(
    path: Path,
    *,
    artifact_id: str,
    media_kind: str,
    title: str = "",
) -> dict[str, Any]:
    """Reads file bytes on disk and seals them with ML-DSA-65 + Ed25519."""
    raw = path.read_bytes()
    return seal_artifact_bytes(
        raw,
        artifact_id=artifact_id,
        filename=path.name,
        media_kind=media_kind,
        title=title or path.stem,
    )


def verify_artifact_seal(raw_bytes: bytes, seal: dict[str, Any] | None) -> dict[str, Any]:
    """Verifies raw file bytes against a stored ML-DSA-65 provenance seal."""
    t0 = time.perf_counter()
    if not isinstance(seal, dict) or not seal.get("claim") or not seal.get("envelope"):
        return {
            "valid": False,
            "sha256_match": False,
            "pqc_valid": False,
            "algorithm": "ML-DSA-65 + Ed25519",
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "verify_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "reason": "missing_seal",
        }
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    claim = dict(seal["claim"])
    sha_match = (actual_sha == str(claim.get("sha256") or "")) and (len(raw_bytes) == int(claim.get("size_bytes") or -1))
    payload = canonical_json_bytes(claim)
    domain = str(seal.get("domain") or ARTIFACT_SEAL_DOMAIN)
    with _preserve_headless_env():
        pqc_res = verify_payload(payload, seal["envelope"], expected_domain=domain, pin_local_identity=True)
    pqc_valid = bool(pqc_res.get("valid"))
    valid = bool(sha_match and pqc_valid)
    reason = "verified" if valid else ("sha256_mismatch" if not sha_match else str(pqc_res.get("reason") or "pqc_invalid"))
    return {
        "valid": valid,
        "sha256_match": sha_match,
        "pqc_valid": pqc_valid,
        "algorithm": str(seal.get("algorithm") or "ML-DSA-65 + Ed25519"),
        "sha256": actual_sha,
        "verify_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        "reason": reason,
    }


def build_export_bundle_zip(item: dict[str, Any], file_path: Path) -> tuple[bytes, str]:
    """Packages a Library artifact or media file into a signed standalone .zip bundle."""
    raw_bytes = file_path.read_bytes()
    meta = dict(item.get("meta") or {})
    art_id = str(meta.get("artifact_id") or item.get("id") or file_path.stem)
    display_name = str(meta.get("display_filename") or Path(str(item.get("file_name") or file_path.name)).name)
    is_html = display_name.lower().endswith((".html", ".htm"))
    entry_name = "index.html" if is_html else display_name

    seal = meta.get("pq_seal")
    if not isinstance(seal, dict) or not seal.get("envelope"):
        seal = seal_artifact_bytes(
            raw_bytes,
            artifact_id=art_id,
            filename=entry_name,
            media_kind=str(item.get("kind") or "file"),
            title=str(item.get("prompt") or display_name),
        )
    verification = verify_artifact_seal(raw_bytes, seal)

    manifest = {
        "name": str(item.get("prompt") or display_name),
        "rhenium_version": "1.0",
        "artifact_id": art_id,
        "media_id": item.get("id"),
        "entry_file": entry_name,
        "original_filename": display_name,
        "media_domain": item.get("media_domain") or meta.get("media_domain") or "files",
        "version": int(meta.get("version") or 1),
        "size_bytes": len(raw_bytes),
        "sha256": verification["sha256"],
        "pq_verified": verification["valid"],
        "exported_at": datetime.now(UTC).isoformat(),
    }
    readme = (
        f"# {manifest['name']}\n\n"
        f"- **Artifact ID:** `{art_id}`\n"
        f"- **Entry File:** `{entry_name}`\n"
        f"- **Size:** {len(raw_bytes):,} bytes\n"
        f"- **SHA-256:** `{verification['sha256']}`\n"
        f"- **Post-Quantum Provenance:** `{verification['algorithm']}` (Verified: `{verification['valid']}`)\n\n"
        "Generated and sealed locally by **RHENIUM v1.0**.\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(entry_name, raw_bytes)
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
        zf.writestr("provenance.sig.json", json.dumps({"seal": seal, "verification": verification}, indent=2, ensure_ascii=False))
        zf.writestr("README.md", readme)

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(display_name).stem).strip("._-") or "rhenium_bundle"
    return buf.getvalue(), f"{safe_stem}_rhenium_bundle.zip"
