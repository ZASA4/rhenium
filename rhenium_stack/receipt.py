"""Die 3 (Gate F5A): NIST PQC-Signed Execution Receipts for RHENIUM v1.0."""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any

from rhenium_stack import RHENIUM_VERSION
from rhenium_stack.lut_gemm import get_thermal_and_rss, run_lut_benchmark
from rhenium_stack.pqc_bridge import canonical_json_bytes, sign_payload, verify_payload
from rhenium_stack.verify import ARTIFACTS_DIR, run_rhen_verify

RECEIPT_PATH = ARTIFACTS_DIR / "rhenium_v1_receipt.json"
RECEIPT_DOMAIN = "rhenium.receipt.v1"


def generate_signed_receipt(
    bench_data: dict[str, Any] | None = None,
    verify_data: dict[str, Any] | None = None,
    write_disk: bool = True,
) -> dict[str, Any]:
    """Builds and PQC-signs a deterministic v1.0 execution receipt."""
    t0 = time.perf_counter()
    if verify_data is None:
        code, verify_data = run_rhen_verify()
        if code != 0:
            raise RuntimeError(f"Cannot issue v1.0 receipt: rhen-verify failed ({code})")
    if bench_data is None:
        bench_data = run_lut_benchmark()

    proofs = verify_data["proofs"]
    body = {
        "schema": "rhenium.execution.receipt.v1",
        "version": RHENIUM_VERSION,
        "issued_at_utc": datetime.now(UTC).isoformat(),
        "merkle_root_sha256": proofs["1_merkle_tree"]["merkle_root_sha256"],
        "sbom_sha256": proofs["5_supply_chain_bundle"]["sbom_sha256"],
        "rhen_verify_status": verify_data["status"],
        "rhen_verify_proofs": verify_data["proofs_passed"],
        "lut_gemm_v2": {
            "backend": bench_data["parity"]["backend"],
            "weight_compression_vs_fp32": bench_data["parity"]["weight_compression_vs_fp32"],
            "max_abs_err": bench_data["parity"]["max_abs_err_neon_vs_ref"],
            "cosine_similarity_vs_fp32": bench_data["parity"]["cosine_similarity_vs_fp32"],
            "metal_toolchain": bench_data["metal_toolchain"],
            "benchmarks": bench_data["benchmarks"],
        },
        "telemetry": get_thermal_and_rss(),
        "die3_receipt_us": round((time.perf_counter() - t0) * 1e6, 2),
    }
    sig = sign_payload(canonical_json_bytes(body), domain=RECEIPT_DOMAIN)
    receipt = {"body": body, "pqc_signature": sig}

    if write_disk:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def verify_receipt(receipt: dict[str, Any], *, pin_local_identity: bool = True) -> tuple[bool, str]:
    """Verifies PQC signature & binding of a v1.0 execution receipt."""
    body = receipt.get("body")
    sig = receipt.get("pqc_signature")
    if not isinstance(body, dict) or not isinstance(sig, dict):
        return False, "malformed_receipt_structure"
    if body.get("version") != RHENIUM_VERSION:
        return False, "version_mismatch"
    res = verify_payload(
        canonical_json_bytes(body),
        sig,
        expected_domain=RECEIPT_DOMAIN,
        pin_local_identity=pin_local_identity,
    )
    if not res.get("valid"):
        return False, str(res.get("reason", "pqc_signature_invalid"))
    return True, "verified"
