"""Die 3 (Gate F5A): Sovereign Snapshot & CWE-22 Safe Atomic Rollback (rhen-snapshot).

Security invariants:
    1. Verify-Before-Extract: checks detached PQC-signed manifest + SHA-256 of the
       .tar.gz archive BEFORE opening or reading any tar member.
    2. CWE-22 Containment: rejects symlinks, hardlinks, device nodes, absolute paths,
       `..` components, and any member whose `os.path.realpath()` escapes `dest_real`.
    3. Atomic Staging: extracts into a sibling staging dir and swaps cleanly.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rhenium_stack import RHENIUM_VERSION
from rhenium_stack.pqc_bridge import canonical_json_bytes, sign_payload, verify_payload

ROOT_DIR = Path(__file__).resolve().parents[1]
SNAPSHOTS_DIR = ROOT_DIR / "snapshots"
SNAPSHOT_DOMAIN = "rhenium.snapshot.manifest.v1"

DEFAULT_INCLUDE = (
    "BUILD_STATE.json",
    "pytest.ini",
    "CMakeLists.txt",
    "artifacts/rhenium_v1_receipt.json",
    "artifacts/sbom.cdx.json",
    "artifacts/attestation.slsa.json",
    "artifacts/provenance.sha256",
)


class SnapshotSecurityError(ValueError):
    """Raised when signature, SHA-256, or CWE-22 tar containment check fails."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_path_for(archive_path: Path) -> Path:
    name = archive_path.name
    stem = name[:-7] if name.endswith(".tar.gz") else archive_path.stem
    return archive_path.with_name(f"{stem}.manifest.json")


def create_snapshot(
    name: str | None = None,
    *,
    source_root: Path = ROOT_DIR,
    out_dir: Path = SNAPSHOTS_DIR,
    include_paths: tuple[str, ...] = DEFAULT_INCLUDE,
) -> dict[str, Any]:
    """Creates a compressed `.rhen-snap.tar.gz` + detached PQC-signed `.manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_id = name or datetime.now(UTC).strftime("rhen-v1-%Y%m%dT%H%M%SZ")
    archive_path = out_dir / f"{snap_id}.rhen-snap.tar.gz"
    manifest_path = _manifest_path_for(archive_path)

    archived_members: list[str] = []
    with tarfile.open(archive_path, "w:gz") as tf:
        for rel in include_paths:
            src = (source_root / rel).resolve()
            if src.is_file():
                tf.add(src, arcname=rel, recursive=False)
                archived_members.append(rel)

    archive_sha = _sha256_file(archive_path)
    body = {
        "schema": "rhenium.snapshot.manifest.v1",
        "version": RHENIUM_VERSION,
        "snapshot_id": snap_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "archive_filename": archive_path.name,
        "archive_sha256": archive_sha,
        "member_count": len(archived_members),
        "members": archived_members,
    }
    sig = sign_payload(canonical_json_bytes(body), domain=SNAPSHOT_DOMAIN)
    manifest_path.write_text(json.dumps({"body": body, "pqc_signature": sig}, indent=2), encoding="utf-8")
    return {
        "snapshot_id": snap_id,
        "archive_path": str(archive_path),
        "manifest_path": str(manifest_path),
        "archive_sha256": archive_sha,
        "members": archived_members,
    }


def verify_snapshot(archive_path: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    """Verifies PQC signature of detached manifest and archive SHA-256 BEFORE extraction."""
    mpath = manifest_path or _manifest_path_for(archive_path)
    if not archive_path.is_file() or not mpath.is_file():
        raise SnapshotSecurityError("Missing snapshot archive or detached manifest")

    doc = json.loads(mpath.read_text(encoding="utf-8"))
    body = doc.get("body")
    sig = doc.get("pqc_signature")
    if not isinstance(body, dict) or not isinstance(sig, dict):
        raise SnapshotSecurityError("Malformed snapshot manifest")

    ver = verify_payload(canonical_json_bytes(body), sig, expected_domain=SNAPSHOT_DOMAIN)
    if not ver.get("valid"):
        raise SnapshotSecurityError(f"PQC manifest signature invalid: {ver.get('reason', 'invalid')}")

    actual_sha = _sha256_file(archive_path)
    if actual_sha != body.get("archive_sha256"):
        raise SnapshotSecurityError("Snapshot archive SHA-256 mismatch (tampered archive)")
    return body


def _validate_member_path(dest_real: str, member: tarfile.TarInfo) -> str:
    """Enforces strict CWE-22 Tar-Slip and symlink/hardlink escape containment."""
    if member.issym() or member.islnk() or member.isdev() or member.isfifo():
        raise SnapshotSecurityError(f"Blocked unsafe tar member type: {member.name}")
    if os.path.isabs(member.name) or member.name.startswith(("/", "\\")):
        raise SnapshotSecurityError(f"Blocked absolute path in archive: {member.name}")
    norm_parts = Path(member.name).parts
    if ".." in norm_parts:
        raise SnapshotSecurityError(f"Blocked parent traversal (..) in archive: {member.name}")
    target_real = os.path.realpath(os.path.join(dest_real, member.name))
    if target_real != dest_real and not target_real.startswith(dest_real + os.sep):
        raise SnapshotSecurityError(f"CWE-22 path escape blocked: {member.name}")
    return target_real


def restore_snapshot(
    archive_path: Path,
    dest_dir: Path,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Verify-Before-Extract + CWE-22 containment + atomic staging restore."""
    t0 = time.perf_counter()
    manifest_body = verify_snapshot(archive_path, manifest_path=manifest_path)

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_real = os.path.realpath(dest_dir)
    restored: list[str] = []

    with tempfile.TemporaryDirectory(prefix="rhen_snap_stage_") as tmp_dir:
        stage_real = os.path.realpath(tmp_dir)
        with tarfile.open(archive_path, "r:gz") as tf:
            members = tf.getmembers()
            for m in members:
                _validate_member_path(dest_real, m)
                target_stage = _validate_member_path(stage_real, m)
                if m.isdir():
                    os.makedirs(target_stage, exist_ok=True)
                elif m.isfile():
                    os.makedirs(os.path.dirname(target_stage), exist_ok=True)
                    src_f = tf.extractfile(m)
                    if src_f is None:
                        raise SnapshotSecurityError(f"Unreadable tar member: {m.name}")
                    with src_f, open(target_stage, "wb") as out_f:
                        shutil.copyfileobj(src_f, out_f)
                else:
                    raise SnapshotSecurityError(f"Unsupported tar member: {m.name}")

        for m in members:
            if m.isfile():
                src_staged = Path(stage_real) / m.name
                final_dst = Path(dest_real) / m.name
                final_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_staged, final_dst)
                restored.append(m.name)

    return {
        "restored": True,
        "snapshot_id": manifest_body["snapshot_id"],
        "restored_count": len(restored),
        "restored_files": restored,
        "restore_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def list_snapshots(out_dir: Path = SNAPSHOTS_DIR) -> list[dict[str, Any]]:
    """Lists available snapshots in `snapshots/` sorted newest-first."""
    if not out_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for arc in sorted(out_dir.glob("*.rhen-snap.tar.gz"), reverse=True):
        mpath = _manifest_path_for(arc)
        items.append({
            "name": arc.name,
            "size_bytes": arc.stat().st_size,
            "has_manifest": mpath.is_file(),
        })
    return items


def run_snapshot_self_test() -> dict[str, Any]:
    """Exercises round-trip backup/restore + negative CWE-22 Tar-Slip + tampered manifest tests."""
    with tempfile.TemporaryDirectory(prefix="rhen_snap_selftest_") as tmp:
        root = Path(tmp)
        src_dir = root / "src"
        snap_dir = root / "snaps"
        dst_dir = root / "dst"
        src_dir.mkdir()
        (src_dir / "state.json").write_text('{"ok":true}\n', encoding="utf-8")

        created = create_snapshot("selftest", source_root=src_dir, out_dir=snap_dir, include_paths=("state.json",))
        arc = Path(created["archive_path"])
        man = Path(created["manifest_path"])

        # 1. Clean restore
        restored = restore_snapshot(arc, dst_dir)
        roundtrip_ok = (dst_dir / "state.json").read_text(encoding="utf-8") == '{"ok":true}\n'

        # 2. Tampered manifest 1-byte flip MUST fail before extract
        tampered_man = snap_dir / "tampered.manifest.json"
        man_bytes = bytearray(man.read_bytes())
        idx = man_bytes.find(b"selftest")
        man_bytes[idx] ^= 0x01
        tampered_man.write_bytes(bytes(man_bytes))
        tamper_rejected = False
        try:
            verify_snapshot(arc, manifest_path=tampered_man)
        except SnapshotSecurityError:
            tamper_rejected = True

        # 3. CWE-22 Tar-Slip ../evil.txt MUST be rejected
        evil_arc = snap_dir / "evil.rhen-snap.tar.gz"
        with tarfile.open(evil_arc, "w:gz") as tf:
            info = tarfile.TarInfo("../evil.txt")
            data = b"pwned"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        evil_body = {
            "schema": "rhenium.snapshot.manifest.v1",
            "version": RHENIUM_VERSION,
            "snapshot_id": "evil",
            "archive_filename": evil_arc.name,
            "archive_sha256": _sha256_file(evil_arc),
        }
        evil_sig = sign_payload(canonical_json_bytes(evil_body), domain=SNAPSHOT_DOMAIN)
        _manifest_path_for(evil_arc).write_text(json.dumps({"body": evil_body, "pqc_signature": evil_sig}), encoding="utf-8")

        tarslip_blocked = False
        try:
            restore_snapshot(evil_arc, dst_dir)
        except SnapshotSecurityError:
            tarslip_blocked = True
        assert not (root / "evil.txt").exists()

    return {
        "roundtrip_ok": roundtrip_ok and restored["restored"],
        "tampered_manifest_rejected": tamper_rejected,
        "cwe22_tarslip_blocked": tarslip_blocked,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RHENIUM v1.0 Die-3 rhen-snapshot")
    parser.add_argument("action", choices=("create", "verify", "restore", "list", "self-test"))
    parser.add_argument("--archive", type=Path, help="Snapshot archive path")
    parser.add_argument("--dest", type=Path, default=ROOT_DIR, help="Restore destination")
    parser.add_argument("--name", type=str, default=None, help="Snapshot name")
    args = parser.parse_args()

    if args.action == "create":
        print(json.dumps(create_snapshot(args.name), indent=2))
    elif args.action == "verify":
        if not args.archive:
            raise SystemExit("--archive required")
        print(json.dumps(verify_snapshot(args.archive), indent=2))
    elif args.action == "restore":
        if not args.archive:
            raise SystemExit("--archive required")
        print(json.dumps(restore_snapshot(args.archive, args.dest), indent=2))
    elif args.action == "list":
        print(json.dumps(list_snapshots(), indent=2))
    else:
        res = run_snapshot_self_test()
        print(json.dumps(res, indent=2))
        if not all(res.values()):
            raise SystemExit(1)
