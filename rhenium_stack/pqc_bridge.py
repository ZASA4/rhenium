"""NIST PQC Cryptographic Binding Bridge (Die 2).

Wraps `backend.app.pqc_crypto` (FIPS 204 ML-DSA-65 + Ed25519 Hybrid backed by
native liboqs `librhen_pqc.{dylib,so}`) without modifying or replacing it.
Adds key-pinning verification so an attacker cannot substitute a rogue pubkey.
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from backend.app import pqc_crypto

ROOT_DIR = Path(__file__).resolve().parents[1]


@contextmanager
def _preserve_headless() -> Iterator[None]:
    prev = os.environ.get("RHENIUM_HEADLESS")
    if prev is None:
        os.environ["RHENIUM_HEADLESS"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("RHENIUM_HEADLESS", None)


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic canonical JSON serialization (sorted keys, compact separators)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def get_pqc_status() -> dict[str, Any]:
    """Returns active NIST PQC backend details."""
    with _preserve_headless():
        identity = pqc_crypto.get_or_create_signing_identity(include_slh_dsa=False)
        return {
            "suite": "Ed25519 + FIPS 204 ML-DSA-65",
            "liboqs_version": pqc_crypto.liboqs_version(),
            "ed25519_pub_b64": pqc_crypto._b64e(identity["ed25519_pub"]),
            "mldsa65_pub_b64": pqc_crypto._b64e(identity["mldsa65_pub"]),
        }


def sign_payload(payload: bytes, domain: str = "rhenium.v1.stack") -> dict[str, Any]:
    """Signs canonical payload bytes with local Hybrid Ed25519 + ML-DSA-65 identity."""
    with _preserve_headless():
        return pqc_crypto.sign_hybrid_manifest(payload, domain=domain, include_slh_dsa=False)


def verify_payload(
    payload: bytes,
    envelope: dict[str, Any],
    *,
    expected_domain: str = "rhenium.v1.stack",
    pin_local_identity: bool = True,
) -> dict[str, Any]:
    """Verifies Hybrid Ed25519 + ML-DSA-65 signature and optionally pins local identity pubkeys."""
    with _preserve_headless():
        if pin_local_identity:
            ident = pqc_crypto.get_or_create_signing_identity(include_slh_dsa=False)
            if envelope.get("ed25519_pub") != pqc_crypto._b64e(ident["ed25519_pub"]):
                return {"valid": False, "reason": "untrusted_ed25519_pubkey"}
            if envelope.get("mldsa65_pub") != pqc_crypto._b64e(ident["mldsa65_pub"]):
                return {"valid": False, "reason": "untrusted_mldsa65_pubkey"}
        return pqc_crypto.verify_hybrid_manifest(payload, envelope, expected_domain=expected_domain)
