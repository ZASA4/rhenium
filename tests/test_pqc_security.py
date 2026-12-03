"""NIST Post-Quantum Cryptography (PQC), Secure Enclave, Content Credentials & Crypto-Shredding Tests (`P0.5`)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import secrets

import pytest

os.environ.setdefault("RHENIUM_HEADLESS", "1")

from backend.app import crypto_store, incognito, personalizer, pqc_crypto
from model_forge.rhen_packer.packer import (
    build_and_verify_proof_bundle,
    pack_rhen_trunk,
    quantize_matrix_bitplanes,
)
from model_forge.vertical_stack.pack_format import CANONICAL_PACK_SPECS, load_delta_pack, synthesize_canonical_pack
from model_forge.vertical_stack.stack_engine import VerticalModelStack


def test_hybrid_mlkem768_and_mlkem1024_roundtrip_and_tamper():
    for kem_alg in ("ML-KEM-768", "ML-KEM-1024"):
        pub, sec = pqc_crypto.generate_hybrid_kem_keypair(kem_alg)
        secret_payload = secrets.token_bytes(64)
        envelope = pqc_crypto.hybrid_seal_bytes(secret_payload, pub, aad=b"vault-header-v1")
        assert envelope["kem_alg"] == kem_alg
        recovered = pqc_crypto.hybrid_open_bytes(envelope, sec, aad=b"vault-header-v1")
        assert recovered == secret_payload

        # Wrong AAD must be rejected
        with pytest.raises(pqc_crypto.PQCError):
            pqc_crypto.hybrid_open_bytes(envelope, sec, aad=b"wrong-aad")

        # 1-bit flip in ML-KEM ciphertext changes derived HKDF-SHA3-256 key -> AEAD authentication fails
        bad_env = dict(envelope)
        ct_raw = bytearray(pqc_crypto._b64d(bad_env["mlkem_ct"]))
        ct_raw[len(ct_raw) // 2] ^= 0x01
        bad_env["mlkem_ct"] = pqc_crypto._b64e(bytes(ct_raw))
        with pytest.raises(pqc_crypto.PQCError):
            pqc_crypto.hybrid_open_bytes(bad_env, sec, aad=b"vault-header-v1")

        # Zeroize secret keys via memset_s and confirm reopening raises CryptoShreddedError
        pqc_crypto.zeroize_hybrid_kem_secret(sec)
        assert all(b == 0 for b in sec["x25519_sec"])
        assert all(b == 0 for b in sec["mlkem_sec"])
        with pytest.raises(pqc_crypto.CryptoShreddedError):
            pqc_crypto.hybrid_open_bytes(envelope, sec, aad=b"vault-header-v1")


def test_hybrid_mldsa65_ed25519_and_slh_dsa_signatures_and_1bit_tamper():
    kp = pqc_crypto.generate_hybrid_sig_keypair(include_slh_dsa=True)
    payload = b"RHENIUM v1.0 AI Supply Chain Manifest: Qwen3 + .rhen-pack + Skill Vault"
    sig = pqc_crypto.sign_hybrid_manifest(
        payload,
        domain="rhenium.test.supply-chain",
        include_slh_dsa=True,
        keypair=kp,
    )
    ver = pqc_crypto.verify_hybrid_manifest(
        payload,
        sig,
        expected_domain="rhenium.test.supply-chain",
        require_slh_dsa=True,
    )
    assert ver["valid"] is True
    assert ver["ed25519_valid"] is True
    assert ver["mldsa65_valid"] is True
    assert ver["slh_dsa_valid"] is True

    # 1-bit payload tamper rejected
    bad_payload = bytearray(payload)
    bad_payload[7] ^= 0x01
    assert pqc_crypto.verify_hybrid_manifest(bytes(bad_payload), sig)["valid"] is False

    # 1-bit ML-DSA-65 signature tamper rejected (even when Ed25519 signature is untouched!)
    bad_mldsa = dict(sig)
    raw_mldsa = bytearray(pqc_crypto._b64d(bad_mldsa["mldsa65_sig"]))
    raw_mldsa[42] ^= 0x01
    bad_mldsa["mldsa65_sig"] = pqc_crypto._b64e(bytes(raw_mldsa))
    res_mldsa = pqc_crypto.verify_hybrid_manifest(payload, bad_mldsa)
    assert res_mldsa["valid"] is False
    assert res_mldsa["ed25519_valid"] is True
    assert res_mldsa["mldsa65_valid"] is False

    # 1-bit SLH-DSA signature tamper rejected
    bad_slh = dict(sig)
    raw_slh = bytearray(pqc_crypto._b64d(bad_slh["slh_dsa_sig"]))
    raw_slh[100] ^= 0x01
    bad_slh["slh_dsa_sig"] = pqc_crypto._b64e(bytes(raw_slh))
    res_slh = pqc_crypto.verify_hybrid_manifest(payload, bad_slh, require_slh_dsa=True)
    assert res_slh["valid"] is False
    assert res_slh["slh_dsa_valid"] is False


def test_pq_content_credentials_c2pa_provenance():
    clip_bytes = b"\x00\x00\x00\x18ftypmp42RHENIUM_LOCAL_CLIP_PAYLOAD_BYTES"
    cred = pqc_crypto.issue_content_credential(
        clip_bytes,
        asset_kind="video",
        title="Desert falcon cinematic shot",
        claims={"fps": 24, "duration_sec": 8.0, "engine": "FramePack + mlx-video"},
    )
    ver = pqc_crypto.verify_content_credential(clip_bytes, cred)
    assert ver["valid"] is True
    assert ver["local_origin"] is True

    # 1-bit flip in media bytes invalidates C2PA credential
    tampered_clip = bytearray(clip_bytes)
    tampered_clip[-1] ^= 0x01
    ver_bad = pqc_crypto.verify_content_credential(bytes(tampered_clip), cred)
    assert ver_bad["valid"] is False
    assert ver_bad["reason"] == "asset_tampered_digest_mismatch"


def test_quantum_safe_crypto_shredding_and_private_chat_wipe():
    cid = incognito.new_id()
    incognito.upsert(cid, "سرّي للغاية", {"messages": [{"id": "m1", "role": "user", "content": "معلومات حساسة"}]})
    # Capture raw ciphertext copy before wipe
    raw_entry_cipher = bytes(incognito._store[cid]["payload"])
    key_id = incognito._store[cid]["key_id"]
    assert b"\xd9\x85\xd8\xb9\xd9\x84\xd9\x88\xd9\x85\xd8\xa7\xd8\xaa" not in raw_entry_cipher

    loaded = incognito.get(cid)
    assert loaded is not None
    assert loaded["title"] == "سرّي للغاية"

    assert incognito.wipe(cid) is True
    assert incognito.get(cid) is None
    assert pqc_crypto.shred_vault.is_shredded(key_id) is True

    # Even with captured ciphertext, decrypting after shred raises CryptoShreddedError
    with pytest.raises(pqc_crypto.CryptoShreddedError):
        pqc_crypto.shred_vault.decrypt(key_id, raw_entry_cipher, aad=cid.encode("utf-8"))


def test_pq_signed_rhen_supply_chain_and_personal_profile(tmp_path: Path):
    # 1. .rhen trunk + rhen-verify PQC envelope interop + .rhen-pack ML-DSA-65 signature + crypto-shredding unlearning
    trunk = tmp_path / "trunk.rhen"
    packs_dir = tmp_path / "packs"
    packs_dir.mkdir()
    q0 = quantize_matrix_bitplanes([0.05 * ((i % 7) - 3) for i in range(16 * 16)], 16, 16)
    pack_rhen_trunk(trunk, [q0], seal_readonly=True)

    proof_path = tmp_path / "trunk.rhen-proof"
    proof_res = build_and_verify_proof_bundle(trunk, proof_path)
    assert proof_res["overall_valid"] is True
    proof_doc = json.loads(proof_path.read_text(encoding="utf-8"))
    assert "pqc_envelope" in proof_doc

    pack_path, saved_pack = synthesize_canonical_pack(packs_dir, CANONICAL_PACK_SPECS[0], rows=16, cols=16, rank=4)
    reloaded = load_delta_pack(pack_path)
    assert reloaded.provenance is not None
    assert reloaded.provenance.get("pqc_verified") is True

    stack = VerticalModelStack(trunk, packs_dir)
    base_w = stack.compose_effective_weights()
    stack.mount_pack(reloaded.pack_id)
    unlearn_res = stack.unlearn_pack(
        reloaded.pack_id,
        baseline_trunk_bytes=trunk.read_bytes(),
        baseline_weights_without_pack=base_w,
    )
    assert unlearn_res["status"] == "VERIFIED_DELETED"
    assert unlearn_res["trunk_memcmp_zero"] is True
    assert unlearn_res["weights_memcmp_zero"] is True
    assert unlearn_res["pqc_crypto_shredded"] is True

    # 2. Signed /dev Personal Profile export & tamper-rejecting import
    exported = personalizer.export_signed_profile()
    imported = personalizer.import_signed_profile(exported)
    assert imported["pqc_verified"] is True

    forged = json.loads(json.dumps(exported))
    forged["profile"]["reading_width_px"] = 860
    with pytest.raises(ValueError):
        personalizer.import_signed_profile(forged)


def test_vault_lock_and_live_pqc_selftest():
    selftest = pqc_crypto.run_live_pqc_selftest()
    assert selftest["ok"] is True
    assert selftest["tamper_1bit_rejected"] is True
    assert selftest["memset_s_verified"] is True

    lock_res = crypto_store.lock_vault_memory()
    assert lock_res["locked"] is True
    with pytest.raises(crypto_store.CryptoError):
        crypto_store.get_key()
    unlock_res = crypto_store.unlock_vault()
    assert unlock_res["locked"] is False
    assert len(crypto_store.get_key()) == 32
