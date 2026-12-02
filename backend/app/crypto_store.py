"""AES-256-GCM encryption at rest. The 256-bit key lives in the macOS Keychain.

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

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import paths

KEYCHAIN_SERVICE = "app.rhenium.v1"
KEYCHAIN_ACCOUNT = "data-key"
PREFIX = "enc:v1:"
_NONCE_BYTES = 12

_key: bytes | None = None
_key_lock = threading.Lock()
key_backend: str = "uninitialised"


class CryptoError(Exception):
    """Raised when stored data cannot be authenticated or decrypted."""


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
    global _key, key_backend
    if _key is not None:
        return _key
    with _key_lock:
        if _key is not None:
            return _key
        headless = os.environ.get("RHENIUM_HEADLESS") == "1" or sys.platform != "darwin"
        if not headless:
            existing = _keychain_get()
            if existing:
                _key, key_backend = existing, "macos-keychain"
                return _key
            fresh = secrets.token_bytes(32)
            if _keychain_set(fresh) and _keychain_get() == fresh:
                _key, key_backend = fresh, "macos-keychain"
                return _key
        _key = _keyfile_load_or_create()
        key_backend = "key-file-0600"
        return _key


def reset_for_tests() -> None:
    global _key, key_backend
    _key, key_backend = None, "uninitialised"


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
    get_key()
    return {"cipher": "AES-256-GCM", "key_bits": 256, "key_store": key_backend}
