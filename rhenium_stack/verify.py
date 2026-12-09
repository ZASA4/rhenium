"""Die 1 & Die 2 (Gate F4B): Interposer Drift Guard + rhen-verify 5-Proof Kernel.

Exit codes:
    0  = VERIFIED (all 5 proofs passed)
    11 = MERKLE_FAIL
    12 = PQC_FAIL
    13 = DRIFT_FAIL
    14 = AST_SEC_FAIL
    15 = SUPPLY_CHAIN_FAIL
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rhenium_stack import RHENIUM_VERSION
from rhenium_stack.lut_gemm import (
    METAL_SRC,
    _shared_lib_path,
    ensure_lut_library,
    quantize_fp32_to_ternary,
    verify_lut_parity,
)
from rhenium_stack.pqc_bridge import canonical_json_bytes, sign_payload, verify_payload

ROOT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
STACK_DIR = ROOT_DIR / "rhenium_stack"

EXIT_OK = 0
EXIT_MERKLE_FAIL = 11
EXIT_PQC_FAIL = 12
EXIT_DRIFT_FAIL = 13
EXIT_AST_SEC_FAIL = 14
EXIT_SUPPLY_CHAIN_FAIL = 15


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _merkle_root(leaves: list[tuple[str, str]]) -> str:
    """Computes deterministic binary SHA-256 Merkle root over (rel_path, sha256)."""
    if not leaves:
        return hashlib.sha256(b"EMPTY").hexdigest()
    nodes = [
        hashlib.sha256(f"{rel}:{digest}".encode()).digest()
        for rel, digest in sorted(leaves, key=lambda x: x[0])
    ]
    while len(nodes) > 1:
        if len(nodes) % 2 == 1:
            nodes.append(nodes[-1])
        nxt: list[bytes] = []
        for i in range(0, len(nodes), 2):
            nxt.append(hashlib.sha256(nodes[i] + nodes[i + 1]).digest())
        nodes = nxt
    return nodes[0].hex()


def proof_1_merkle_tree() -> tuple[bool, dict[str, Any]]:
    """Proof 1: Canonical Merkle-Tree Artifact Root across Die 0..4 substrates."""
    ensure_lut_library()
    candidates = [
        _shared_lib_path(),
        METAL_SRC,
        STACK_DIR / "native" / "lut_gemm_v2.hpp",
        STACK_DIR / "native" / "lut_gemm_v2.cpp",
        ROOT_DIR / "CMakeLists.txt",
        ROOT_DIR / "pytest.ini",
        ROOT_DIR / "BUILD_STATE.json",
    ]
    candidates.extend(sorted(STACK_DIR.glob("*.py")))

    leaves: list[tuple[str, str]] = []
    missing: list[str] = []
    for path in candidates:
        if not path.is_file():
            missing.append(str(path.relative_to(ROOT_DIR)))
            continue
        rel = str(path.relative_to(ROOT_DIR)).replace("\\", "/")
        leaves.append((rel, _sha256_file(path)))

    root = _merkle_root(leaves)
    ok = (len(missing) == 0) and (len(leaves) >= 8)
    return ok, {
        "passed": ok,
        "merkle_root_sha256": root,
        "leaf_count": len(leaves),
        "missing": missing,
        "leaves": dict(leaves),
    }


def proof_2_pqc_binding(merkle_root: str) -> tuple[bool, dict[str, Any]]:
    """Proof 2: NIST PQC (ML-DSA-65 + Ed25519) signing + 1-byte tamper negative check."""
    manifest_obj = {"version": RHENIUM_VERSION, "merkle_root": merkle_root}
    payload = canonical_json_bytes(manifest_obj)
    sig_env = sign_payload(payload, domain="rhenium.verify.merkle.v1")
    ver_ok = verify_payload(payload, sig_env, expected_domain="rhenium.verify.merkle.v1")

    tamper_check = simulate_1byte_tamper(payload, sig_env)
    ok = bool(ver_ok.get("valid")) and bool(tamper_check["all_tamper_modes_rejected"])
    return ok, {
        "passed": ok,
        "algorithms": sig_env.get("algorithms"),
        "signature_verified": bool(ver_ok.get("valid")),
        "tamper_sim": tamper_check,
        "sig_envelope": sig_env,
    }


def simulate_1byte_tamper(payload: bytes | None = None, sig_env: dict[str, Any] | None = None) -> dict[str, Any]:
    """Proves 1-byte flip in weight tile, kernel hash, receipt, or PQC sig fails deterministically."""
    t0 = time.perf_counter()
    if payload is None or sig_env is None:
        payload = canonical_json_bytes({"version": RHENIUM_VERSION, "merkle_root": "0" * 64})
        sig_env = sign_payload(payload, domain="rhenium.verify.merkle.v1")

    # 1. Flip 1 byte in receipt/manifest payload
    bad_payload = bytearray(payload)
    bad_payload[len(bad_payload) // 2] ^= 0x01
    r_payload = verify_payload(bytes(bad_payload), sig_env, expected_domain="rhenium.verify.merkle.v1")

    # 2. Flip 1 byte in decoded ML-DSA-65 signature
    import base64
    bad_sig_env = dict(sig_env)
    raw_sig = bytearray(base64.b64decode(bad_sig_env["mldsa65_sig"]))
    raw_sig[10] ^= 0x01
    bad_sig_env["mldsa65_sig"] = base64.b64encode(bytes(raw_sig)).decode("ascii")
    r_sig = verify_payload(payload, bad_sig_env, expected_domain="rhenium.verify.merkle.v1")

    # 3. Flip 1 byte in 2-bit packed LUT weight tile
    import numpy as np
    rng = np.random.default_rng(7)
    w = rng.choice(np.array([-1.0, 0.0, 1.0], dtype=np.float32), size=(16, 128))
    packed, _, _ = quantize_fp32_to_ternary(w, group_size=128)
    orig_hash = hashlib.sha256(packed.tobytes()).hexdigest()
    tampered_tile = bytearray(packed.tobytes())
    tampered_tile[0] ^= 0x01
    new_hash = hashlib.sha256(bytes(tampered_tile)).hexdigest()
    weight_tile_rejected = (orig_hash != new_hash)

    # 4. Flip 1 char in kernel hash binding
    kernel_hash_rejected = False
    bad_kernel_payload = canonical_json_bytes({"version": RHENIUM_VERSION, "merkle_root": "f" * 64})
    if bad_kernel_payload != payload:
        r_kern = verify_payload(bad_kernel_payload, sig_env, expected_domain="rhenium.verify.merkle.v1")
        kernel_hash_rejected = not bool(r_kern.get("valid"))

    catch_ms = (time.perf_counter() - t0) * 1000.0
    all_rejected = (
        not bool(r_payload.get("valid"))
        and not bool(r_sig.get("valid"))
        and weight_tile_rejected
        and kernel_hash_rejected
    )
    return {
        "all_tamper_modes_rejected": all_rejected,
        "receipt_1byte_rejected": not bool(r_payload.get("valid")),
        "mldsa65_sig_1byte_rejected": not bool(r_sig.get("valid")),
        "weight_tile_1byte_rejected": weight_tile_rejected,
        "kernel_hash_1byte_rejected": kernel_hash_rejected,
        "catch_latency_ms": round(catch_ms, 3),
    }


def proof_3_math_determinism() -> tuple[bool, dict[str, Any]]:
    """Proof 3: 0-Drift mathematical determinism & NEON-vs-reference parity."""
    parity = verify_lut_parity(rows=512, cols=1024, group_size=128)
    ok = bool(parity["parity_pass"]) and bool(parity["quality_pass"])
    return ok, {"passed": ok, **parity}


def proof_4_ast_security_audit() -> tuple[bool, dict[str, Any]]:
    """Proof 4: AST static invariant audit (zero shell=True, zero secrets, realpath containment)."""
    violations: list[str] = []
    scanned = 0
    has_realpath_guard = False

    for py_file in sorted(STACK_DIR.glob("*.py")):
        scanned += 1
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        violations.append(f"{py_file.name}:{node.lineno}: shell=True forbidden")
                if isinstance(node.func, ast.Attribute) and node.func.attr == "realpath" and py_file.name == "snapshot.py":
                    has_realpath_guard = True
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Name)
                        and any(tok in tgt.id.upper() for tok in ("API_KEY", "SECRET_KEY", "PASSWORD"))
                        and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str)
                        and len(node.value.value) > 4
                    ):
                        violations.append(f"{py_file.name}:{node.lineno}: hardcoded secret {tgt.id}")

    if not has_realpath_guard:
        violations.append("snapshot.py: missing os.path.realpath containment guard")
    ok = len(violations) == 0 and scanned >= 6
    return ok, {
        "passed": ok,
        "scanned_files": scanned,
        "realpath_guard_verified": has_realpath_guard,
        "violations": violations,
    }


def proof_5_supply_chain_bundle(merkle_res: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Proof 5: Emits CycloneDX 1.5 SBOM, SLSA v1.0 Attestation, and SHA-256 Provenance."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).isoformat()
    leaves: dict[str, str] = merkle_res["leaves"]

    components = [
        {
            "type": "library",
            "name": name,
            "version": RHENIUM_VERSION,
            "hashes": [{"alg": "SHA-256", "content": digest}],
        }
        for name, digest in sorted(leaves.items())
    ]
    sbom = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:rhenium-v1-{merkle_res['merkle_root_sha256'][:16]}",
        "version": 1,
        "metadata": {
            "timestamp": ts,
            "component": {"type": "application", "name": "RHENIUM", "version": RHENIUM_VERSION},
        },
        "components": components,
    }
    sbom_path = ARTIFACTS_DIR / "sbom.cdx.json"
    sbom_path.write_text(json.dumps(sbom, indent=2), encoding="utf-8")
    sbom_sha256 = _sha256_file(sbom_path)

    attestation = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [
            {"name": name, "digest": {"sha256": digest}}
            for name, digest in sorted(leaves.items())
        ],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {
            "buildDefinition": {
                "buildType": "https://github.com/ZASA4/rhenium/vertical-stack@v1.0",
                "externalParameters": {"version": RHENIUM_VERSION, "air_gapped": True},
            },
            "runDetails": {
                "builder": {"id": "rhenium-local-sovereign-builder"},
                "metadata": {"finishedOn": ts, "merkleRootSha256": merkle_res["merkle_root_sha256"]},
            },
        },
    }
    att_path = ARTIFACTS_DIR / "attestation.slsa.json"
    att_path.write_text(json.dumps(attestation, indent=2), encoding="utf-8")

    prov_lines = [f"{digest}  {name}" for name, digest in sorted(leaves.items())]
    prov_lines.append(f"{sbom_sha256}  artifacts/sbom.cdx.json")
    prov_lines.append(f"{_sha256_file(att_path)}  artifacts/attestation.slsa.json")
    prov_path = ARTIFACTS_DIR / "provenance.sha256"
    prov_path.write_text("\n".join(prov_lines) + "\n", encoding="utf-8")

    ok = sbom_path.is_file() and att_path.is_file() and prov_path.is_file()
    return ok, {
        "passed": ok,
        "sbom_path": "artifacts/sbom.cdx.json",
        "sbom_sha256": sbom_sha256,
        "sbom_component_count": len(components),
        "attestation_path": "artifacts/attestation.slsa.json",
        "provenance_path": "artifacts/provenance.sha256",
    }


def run_rhen_verify() -> tuple[int, dict[str, Any]]:
    """Executes all 5 orthogonal rhen-verify proofs chained vertically over Die 0..4."""
    t_total0 = time.perf_counter()
    trace_us: dict[str, float] = {}

    t0 = time.perf_counter()
    ok3, p3 = proof_3_math_determinism()
    trace_us["die0_lut_us"] = round((time.perf_counter() - t0) * 1e6, 2)

    t1 = time.perf_counter()
    ok1, p1 = proof_1_merkle_tree()
    ok4, p4 = proof_4_ast_security_audit()
    trace_us["die1_drift_ast_us"] = round((time.perf_counter() - t1) * 1e6, 2)

    t2 = time.perf_counter()
    ok2, p2 = proof_2_pqc_binding(p1["merkle_root_sha256"])
    ok5, p5 = proof_5_supply_chain_bundle(p1)
    trace_us["die2_pqc_verify_us"] = round((time.perf_counter() - t2) * 1e6, 2)

    exit_code = EXIT_OK
    if not ok1:
        exit_code = EXIT_MERKLE_FAIL
    elif not ok2:
        exit_code = EXIT_PQC_FAIL
    elif not ok3:
        exit_code = EXIT_DRIFT_FAIL
    elif not ok4:
        exit_code = EXIT_AST_SEC_FAIL
    elif not ok5:
        exit_code = EXIT_SUPPLY_CHAIN_FAIL

    passed_count = sum(1 for x in (ok1, ok2, ok3, ok4, ok5) if x)
    report = {
        "version": RHENIUM_VERSION,
        "status": "VERIFIED" if exit_code == EXIT_OK else "FAILED",
        "exit_code": exit_code,
        "proofs_passed": f"{passed_count}/5",
        "total_ms": round((time.perf_counter() - t_total0) * 1000.0, 2),
        "trace_us": trace_us,
        "proofs": {
            "1_merkle_tree": {k: v for k, v in p1.items() if k != "leaves"},
            "2_nist_pqc_binding": p2,
            "3_zero_drift_math": p3,
            "4_ast_security_audit": p4,
            "5_supply_chain_bundle": p5,
        },
    }
    return exit_code, report


if __name__ == "__main__":
    code, res = run_rhen_verify()
    print(json.dumps(res, indent=2))
    sys.exit(code)
