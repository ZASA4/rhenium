"""Zero-Trust LAN Auth: Per-Boot 256-bit Token, Rotating 6-Digit HMAC-TOTP & Origin Guard."""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import socket
import struct
import time
from urllib.parse import urlsplit

SESSION_TOKEN: str = os.environ.get("RHENIUM_COCKPIT_TOKEN") or secrets.token_urlsafe(32)
TOTP_SECRET: bytes = secrets.token_bytes(20)
TOTP_STEP_SECONDS = 30
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def current_totp(offset_steps: int = 0, now: float | None = None) -> str:
    """Computes RFC 6238 6-digit HMAC-SHA1 TOTP PIN for the current 30s window."""
    ts = time.time() if now is None else now
    counter = int(ts // TOTP_STEP_SECONDS) + offset_steps
    msg = struct.pack(">Q", counter)
    digest = hmac.new(TOTP_SECRET, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = (struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF) % 1_000_000
    return f"{code:06d}"


def verify_totp(candidate: str | None) -> bool:
    """Verifies a 6-digit TOTP PIN allowing +-1 step clock skew."""
    if not candidate or len(candidate) != 6 or not candidate.isdigit():
        return False
    return any(hmac.compare_digest(candidate, current_totp(skew)) for skew in (-1, 0, 1))


def verify_session_token(candidate: str | None) -> bool:
    """Constant-time check against the per-boot 256-bit session token."""
    return bool(candidate) and hmac.compare_digest(candidate.encode("utf-8"), SESSION_TOKEN.encode("utf-8"))


def is_authorized(token: str | None, pin: str | None = None) -> bool:
    """Authorizes either a valid per-boot session token or a rotating 6-digit TOTP PIN."""
    return verify_session_token(token) or verify_totp(pin)


def detect_lan_ip() -> str:
    """Discovers the primary LAN IPv4 address without sending external traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def origin_is_allowed(origin: str | None, host_header: str | None) -> bool:
    """Anti-CSWSH / DNS-rebinding Origin validation for REST and WebSocket."""
    if origin is None:
        return True
    if origin == "null":
        return False
    try:
        parsed_origin = urlsplit(origin)
        o_host = parsed_origin.hostname
    except ValueError:
        return False
    if parsed_origin.scheme not in {"http", "https"} or not o_host:
        return False

    allowed = set(LOCAL_HOSTS)
    allowed.add(detect_lan_ip())
    if host_header:
        try:
            h_host = urlsplit(f"//{host_header}").hostname
            if h_host:
                allowed.add(h_host)
        except ValueError:
            return False
    return o_host in allowed


def generate_pairing_svg(pair_url: str, pin: str) -> str:
    """Generates a deterministic geometric SVG pairing matrix (zero external deps)."""
    digest = hashlib.sha256(f"{pair_url}|{pin}".encode()).digest()
    cells = []
    size = 13
    cell_px = 10
    for r in range(size):
        for c in range(size):
            # Finder squares at 3 corners for clean optical calibration mark
            in_tl = r < 3 and c < 3
            in_tr = r < 3 and c >= size - 3
            in_bl = r >= size - 3 and c < 3
            if in_tl or in_tr or in_bl:
                on = not ((r == 1 and c == 1) or (r == 1 and c == size - 2) or (r == size - 2 and c == 1))
            else:
                bit_idx = (r * size + c) % (len(digest) * 8)
                on = bool((digest[bit_idx // 8] >> (bit_idx % 8)) & 1)
            if on:
                x = 12 + c * cell_px
                y = 12 + r * cell_px
                cells.append(f'<rect x="{x}" y="{y}" width="8" height="8" rx="1.5" fill="#E8F1FF"/>')
    total = 24 + size * cell_px
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" width="156" height="156">'
        f'<rect width="{total}" height="{total}" rx="12" fill="#0B111C" stroke="rgba(255,255,255,0.16)"/>'
        + "".join(cells)
        + "</svg>"
    )
