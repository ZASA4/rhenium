"""Comprehensive Verification Suite for RHENIUM v1.0 Gates F4 & F5 (Die 0..4)."""
from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from rhenium_stack import RHENIUM_VERSION
from rhenium_stack.auth import (
    SESSION_TOKEN,
    current_totp,
    generate_pairing_svg,
    is_authorized,
    origin_is_allowed,
)
from rhenium_stack.cockpit_server import app
from rhenium_stack.lut_gemm import (
    quantize_fp32_to_ternary,
    run_lut_benchmark,
    verify_lut_parity,
)
from rhenium_stack.pqc_bridge import canonical_json_bytes, sign_payload
from rhenium_stack.receipt import generate_signed_receipt, verify_receipt
from rhenium_stack.snapshot import (
    SNAPSHOT_DOMAIN,
    SnapshotSecurityError,
    create_snapshot,
    restore_snapshot,
    run_snapshot_self_test,
    verify_snapshot,
)
from rhenium_stack.verify import ARTIFACTS_DIR, run_rhen_verify, simulate_1byte_tamper


def test_die0_lut_gemm_v2_compression_parity_and_quality():
    rng = np.random.default_rng(11)
    w = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=(64, 256))
    packed, _, _ = quantize_fp32_to_ternary(w, group_size=128)
    assert w.nbytes / packed.nbytes == 16.0

    parity = verify_lut_parity(rows=256, cols=512, group_size=128)
    assert parity["max_abs_err_neon_vs_ref"] <= 1e-5
    assert parity["determinism_max_diff"] == 0.0
    assert parity["nan_or_inf"] is False
    assert parity["cosine_similarity_vs_fp32"] > 0.995
    assert parity["parity_pass"] is True and parity["quality_pass"] is True

    bench = run_lut_benchmark(shapes=((256, 256),), runs=2)
    assert bench["benchmarks"][0]["compression_ratio"] == 16.0
    assert "shader_sha256" in bench["metal_toolchain"]


def test_die1_die2_rhen_verify_5_proofs_and_tamper_rejection():
    code, report = run_rhen_verify()
    assert code == 0
    assert report["version"] == RHENIUM_VERSION
    assert report["status"] == "VERIFIED"
    assert report["proofs_passed"] == "5/5"
    assert (ARTIFACTS_DIR / "sbom.cdx.json").is_file()
    assert (ARTIFACTS_DIR / "attestation.slsa.json").is_file()
    assert (ARTIFACTS_DIR / "provenance.sha256").is_file()

    tamper = simulate_1byte_tamper()
    assert tamper["all_tamper_modes_rejected"] is True
    assert tamper["receipt_1byte_rejected"] is True
    assert tamper["mldsa65_sig_1byte_rejected"] is True
    assert tamper["weight_tile_1byte_rejected"] is True
    assert tamper["kernel_hash_1byte_rejected"] is True


def test_die3_signed_receipt_and_1byte_tamper():
    receipt = generate_signed_receipt(write_disk=False)
    ok, reason = verify_receipt(receipt)
    assert ok is True and reason == "verified"

    bad = json.loads(json.dumps(receipt))
    bad["body"]["rhen_verify_proofs"] = "0/5"
    ok_bad, _ = verify_receipt(bad)
    assert ok_bad is False


def test_die3_snapshot_roundtrip_and_cwe22_security(tmp_path: Path):
    res = run_snapshot_self_test()
    assert all(res.values())

    # Additional explicit symlink-escape negative test (CWE-22 / CWE-59)
    snap_dir = tmp_path / "snaps"
    dst_dir = tmp_path / "dst"
    snap_dir.mkdir()
    sym_arc = snap_dir / "symlink.rhen-snap.tar.gz"
    with tarfile.open(sym_arc, "w:gz") as tf:
        info = tarfile.TarInfo("escape_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    body = {
        "schema": "rhenium.snapshot.manifest.v1",
        "version": RHENIUM_VERSION,
        "snapshot_id": "symlink_test",
        "archive_filename": sym_arc.name,
        "archive_sha256": hashlib.sha256(sym_arc.read_bytes()).hexdigest(),
    }
    sig = sign_payload(canonical_json_bytes(body), domain=SNAPSHOT_DOMAIN)
    man = sym_arc.with_name("symlink.rhen-snap.manifest.json")
    man.write_text(json.dumps({"body": body, "pqc_signature": sig}), encoding="utf-8")

    with pytest.raises(SnapshotSecurityError):
        restore_snapshot(sym_arc, dst_dir, manifest_path=man)

    # Also test tampered archive SHA-256 rejection before extraction
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "ok.txt").write_text("clean\n", encoding="utf-8")
    created = create_snapshot("clean", source_root=src_dir, out_dir=snap_dir, include_paths=("ok.txt",))
    arc_path = Path(created["archive_path"])
    raw = bytearray(arc_path.read_bytes())
    raw[-1] ^= 0xFF
    arc_path.write_bytes(bytes(raw))
    with pytest.raises(SnapshotSecurityError):
        verify_snapshot(arc_path)


def test_die4_zero_trust_rest_and_websocket_auth():
    assert is_authorized(SESSION_TOKEN) is True
    assert is_authorized(None, current_totp()) is True
    assert is_authorized("invalid", "000000") is False
    assert origin_is_allowed("http://127.0.0.1:8420", "127.0.0.1:8420") is True
    assert origin_is_allowed("https://evil.example", "127.0.0.1:8420") is False
    assert "<svg" in generate_pairing_svg("http://127.0.0.1:8420/mobile", current_totp())

    with TestClient(app, base_url="http://127.0.0.1:8420") as client:
        # Unauthenticated REST endpoints MUST return 401
        for path in ("/api/status", "/api/pair-info", "/api/snapshot/list"):
            assert client.get(path).status_code == 401
        for path in ("/api/verify", "/api/tamper-sim", "/api/lut-bench"):
            assert client.post(path).status_code == 401

        # Authenticated via per-boot token + TOTP PIN
        hdr_tok = {"X-Rhenium-Token": SESSION_TOKEN}
        hdr_pin = {"X-Rhenium-Pin": current_totp()}
        assert client.get("/api/status", headers=hdr_tok).status_code == 200
        assert client.get("/api/pair-info", headers=hdr_pin).status_code == 200

        tamper_res = client.post("/api/tamper-sim", headers=hdr_tok)
        assert tamper_res.status_code == 200
        assert tamper_res.json()["all_tamper_modes_rejected"] is True

        # Cross-origin REST rejected with 403
        assert client.get("/api/status", headers={**hdr_tok, "Origin": "https://attacker.tld"}).status_code == 403

        # Root UI / health endpoint returns security + integrity headers cleanly
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "X-Rhenium-Integrity-SHA256" in root_resp.headers

        # Unauthenticated WebSocket MUST close with 4401
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect("/ws"),
        ):
            pass
        assert exc_info.value.code == 4401

        # Evil-Origin WebSocket MUST close with 4401
        with (
            pytest.raises(WebSocketDisconnect) as exc_bad_orig,
            client.websocket_connect(f"/ws?token={SESSION_TOKEN}", headers={"Origin": "https://evil.tld"}),
        ):
            pass
        assert exc_bad_orig.value.code == 4401

        # Authenticated WebSocket succeeds
        with client.websocket_connect(f"/ws?token={SESSION_TOKEN}", headers={"Origin": "http://127.0.0.1:8420"}) as ws:
            msg = ws.receive_json()
            assert msg["type"] == "telemetry" and msg["version"] == RHENIUM_VERSION
            ws.send_text("ping")
            assert ws.receive_json()["type"] == "pong"
