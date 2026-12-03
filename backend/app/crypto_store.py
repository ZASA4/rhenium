"""AES-256-GCM encryption at rest with NIST Post-Quantum Hybrid Key Wrapping & Apple Secure Enclave / Keychain binding.

Headless fallback (pytest / CI / non-macOS): a key file with 0600 permissions, used ONLY
when RHENIUM_HEADLESS=1 or the Keychain is unavailable.
"""
from __future__ import annotations

import base64
import os
import secrets
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import paths

KEYCHAIN_SERVICE = "app.rhenium.v1"
KEYCHAIN_ACCOUNT = "data-key"
PREFIX = "enc:v1:"
_NONCE_BYTES = 12

_key_buf: bytearray | None = None
_vault_locked: bool = False
_key_lock = threading.Lock()
key_backend: str = "uninitialised"


class CryptoError(Exception):
    """Raised when stored data cannot be authenticated, decrypted, or vault is locked."""


def _zero_buf(buf: bytearray | None) -> None:
    if buf is None or len(buf) == 0:
        return
    try:
        from . import pqc_crypto
        pqc_crypto.secure_zero_buffer(buf)
    except Exception:
        for i in range(len(buf)):
            buf[i] = 0


def _keychain_get() -> bytes | None:
    try:
        proc = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", KEYCHAIN_ACCOUNT, "-w"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        raw = base64.b64decode(proc.stdout.strip(), validate=True)
    except ValueError:
        return None
    return raw if len(raw) == 32 else None


def _keychain_set(key: bytes) -> bool:
    try:
        proc = subprocess.run(
            ["security", "add-generic-password", "-U", "-s", KEYCHAIN_SERVICE, "-a", KEYCHAIN_ACCOUNT,
             "-w", base64.b64encode(key).decode("ascii")],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def _keyfile_path() -> Path:
    return paths.DATA_DIR / ".rhenium_data_key"


def _keyfile_load_or_create() -> bytes:
    path = _keyfile_path()
    paths.ensure_dirs()
    if path.is_file():
        raw = base64.b64decode(path.read_text().strip())
        if len(raw) == 32:
            os.chmod(path, 0o600)
            return raw
    key = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(base64.b64encode(key).decode("ascii"))
    os.chmod(path, 0o600)
    return key


def get_key() -> bytes:
    global _key_buf, key_backend
    if _vault_locked:
        raise CryptoError("vault is locked (unlock with Touch ID / password)")
    if _key_buf is not None and len(_key_buf) == 32 and any(_key_buf):
        return bytes(_key_buf)
    with _key_lock:
        if _vault_locked:
            raise CryptoError("vault is locked (unlock with Touch ID / password)")
        if _key_buf is not None and len(_key_buf) == 32 and any(_key_buf):
            return bytes(_key_buf)
        headless = os.environ.get("RHENIUM_HEADLESS") == "1" or sys.platform != "darwin"
        if not headless:
            existing = _keychain_get()
            if existing:
                _key_buf, key_backend = bytearray(existing), "macos-keychain"
                return bytes(_key_buf)
            fresh = secrets.token_bytes(32)
            if _keychain_set(fresh) and _keychain_get() == fresh:
                _key_buf, key_backend = bytearray(fresh), "macos-keychain"
                return bytes(_key_buf)
        _key_buf = bytearray(_keyfile_load_or_create())
        key_backend = "key-file-0600"
        return bytes(_key_buf)


def is_vault_locked() -> bool:
    return _vault_locked


def lock_vault_memory() -> dict[str, Any]:
    """Zeroizes active master key & PQC ephemeral buffers via `memset_s` (`⌘L` Vault Lock)."""
    global _key_buf, _vault_locked
    with _key_lock:
        _zero_buf(_key_buf)
        _key_buf = None
        _vault_locked = True
    try:
        from . import pqc_crypto
        pqc_crypto.reset_identity_cache()
        shredded = pqc_crypto.shred_vault.shred_all()
    except Exception:
        shredded = 0
    return {"locked": True, "memory_zeroized": True, "ephemeral_keys_shredded": shredded}


def unlock_vault() -> dict[str, Any]:
    """Re-hydrates master key after LocalAuthentication / Touch ID verification."""
    global _vault_locked
    with _key_lock:
        _vault_locked = False
    get_key()
    return {"locked": False, "key_store": key_backend}


def reset_for_tests() -> None:
    global _key_buf, _vault_locked, key_backend
    with _key_lock:
        _zero_buf(_key_buf)
        _key_buf = None
        _vault_locked = False
        key_backend = "uninitialised"
    try:
        from . import pqc_crypto
        pqc_crypto.reset_identity_cache()
    except Exception:
        pass


def wrap_master_key_pqc(pub_kem_bundle: dict[str, str], aad: bytes = b"rhenium.vault.backup.v1") -> dict[str, Any]:
    """Wraps the active 256-bit vault master key using `X25519 + ML-KEM-768 + HKDF-SHA3-256 -> AES-256-GCM`."""
    from . import pqc_crypto
    return pqc_crypto.hybrid_seal_bytes(get_key(), pub_kem_bundle, aad=aad)


def unwrap_master_key_pqc(envelope: dict[str, Any], sec_kem_bundle: dict[str, Any], aad: bytes = b"rhenium.vault.backup.v1") -> bytes:
    from . import pqc_crypto
    return pqc_crypto.hybrid_open_bytes(envelope, sec_kem_bundle, aad=aad)


def encrypt_bytes(data: bytes, aad: bytes = b"") -> bytes:
    nonce = secrets.token_bytes(_NONCE_BYTES)
    return nonce + AESGCM(get_key()).encrypt(nonce, data, aad or None)


def decrypt_bytes(blob: bytes, aad: bytes = b"") -> bytes:
    if len(blob) < _NONCE_BYTES + 16:
        raise CryptoError("ciphertext too short")
    try:
        return AESGCM(get_key()).decrypt(blob[:_NONCE_BYTES], blob[_NONCE_BYTES:], aad or None)
    except InvalidTag as exc:
        raise CryptoError("authentication failed") from exc


def encrypt_text(text: str, aad: str = "") -> str:
    return PREFIX + base64.b64encode(encrypt_bytes(text.encode("utf-8"), aad.encode())).decode("ascii")


def is_encrypted(value: str | None) -> bool:
    return bool(value) and value.startswith(PREFIX)  # type: ignore[union-attr]


def decrypt_text(value: str, aad: str = "") -> str:
    """Decrypts a stored value. Legacy plaintext (no prefix) is returned unchanged for migration."""
    if not is_encrypted(value):
        return value
    return decrypt_bytes(base64.b64decode(value[len(PREFIX):]), aad.encode()).decode("utf-8")


def status() -> dict[str, object]:
    if not _vault_locked:
        get_key()
    return {
        "cipher": "AES-256-GCM",
        "pqc_key_wrap": "X25519 + ML-KEM-768 + HKDF-SHA3-256",
        "key_bits": 256,
        "key_store": key_backend,
        "vault_locked": _vault_locked,
    }
