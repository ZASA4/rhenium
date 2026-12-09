# RHENIUM v1.0 — Security & Supply-Chain Card

## 1. Cryptographic Root of Trust (NIST PQC + Ed25519)
- **Hybrid Signatures:** `Ed25519 + FIPS 204 ML-DSA-65` backed by `liboqs 0.16.0` (`build/librhen_pqc.dylib` on macOS, `build/librhen_pqc.so` on Linux CI) with key-identity pinning in `rhenium_stack/pqc_bridge.py`.
- **Tamper Rejection:** Flipping 1 byte in a weight tile, kernel hash, execution receipt, or ML-DSA-65 signature fails verification in `0.307 ms`.

## 2. CWE-22 Safe Atomic Snapshots (`rhen-snapshot`)
- **Verify-Before-Extract:** Detached `.manifest.json` PQC signature and archive SHA-256 are verified before opening `.rhen-snap.tar.gz`.
- **Containment Guard:** Rejects symlinks, hardlinks, device nodes, absolute paths, `..` traversal, and any member whose `os.path.realpath()` escapes the destination root.
- **Negative Tests Proven in `pytest`:** `../evil.txt` Tar-Slip blocked, symlink `/etc/passwd` escape blocked, 1-byte tampered manifest rejected.

## 3. Zero-Trust LAN Cockpit (`rhenium_stack/cockpit_server.py`)
- **REST Endpoints:** Per-boot 256-bit `X-Rhenium-Token` or rotating 6-digit RFC 6238 HMAC-TOTP PIN (`X-Rhenium-Pin`) required (`401` on missing/invalid auth, `403` on bad `Origin`).
- **WebSocket `/ws`:** Strictly validates auth + `Origin` (`4401` close code on rejection).
- **Subprocess & AST Invariant:** Zero `shell=True` calls across `rhenium_stack/*.py` enforced statically by `rhen-verify` Proof 4.

## 4. Supply-Chain Attestation
- Emits CycloneDX 1.5 SBOM (`artifacts/sbom.cdx.json`), SLSA v1.0 Attestation (`artifacts/attestation.slsa.json`), and SHA-256 Provenance (`artifacts/provenance.sha256`).
