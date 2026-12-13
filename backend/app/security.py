"""Zero-exposure local transport: per-launch token, Host/Origin validation, CSP, sanitized errors.

The API only ever binds to 127.0.0.1. Every /api/* request must carry the random 256-bit
per-launch X-Rhenium-Token (injected by the native shell). Browsers cannot attach headers to
<video>/<img> tags, so GET /api/media/file/* and /api/exports/file/* also accept ?rt=<token>.
"""
from __future__ import annotations

import hmac
import json
import os
import secrets
from urllib.parse import parse_qs, urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send

TOKEN_HEADER = "x-rhenium-token"
LOCAL_HOSTS = {"127.0.0.1", "localhost"}
QUERY_TOKEN_PREFIXES = ("/api/media/file/", "/api/library/", "/api/exports/file/", "/api/uploads/file/", "/api/artifacts/")

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; media-src 'self' blob:; font-src 'self' data:; "
    "connect-src 'self'; frame-src 'self' blob: data:; worker-src 'self' blob:; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)

SECURITY_HEADERS = {
    "content-security-policy": CSP,
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
    "permissions-policy": "geolocation=(), camera=(), microphone=(self)",
}


def _new_token() -> str:
    return secrets.token_urlsafe(32)  # 32 random bytes = 256 bits


TOKEN: str = os.environ.get("RHENIUM_TOKEN") or _new_token()


def _expected_port() -> int | None:
    raw = os.environ.get("RHENIUM_PORT")
    return int(raw) if raw and raw.isdigit() else None


def host_allowed(host_header: str) -> bool:
    try:
        parts = urlsplit(f"//{host_header}")
        host, port = parts.hostname, parts.port
    except ValueError:
        return False
    if host not in LOCAL_HOSTS:
        return False
    expected = _expected_port()
    return expected is None or port == expected


def origin_allowed(origin: str) -> bool:
    if origin == "null":
        return False
    try:
        parts = urlsplit(origin)
        host, port = parts.hostname, parts.port
    except ValueError:
        return False
    if parts.scheme not in {"http", "https"} or host not in LOCAL_HOSTS:
        return False
    expected = _expected_port()
    return expected is None or port == expected


def token_valid(candidate: str | None) -> bool:
    return bool(candidate) and hmac.compare_digest(candidate.encode(), TOKEN.encode())  # type: ignore[union-attr]


class SecurityMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
                return
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        path: str = scope["path"]

        if not host_allowed(headers.get("host", "")):
            await self._reject(send, 403, "Forbidden")
            return
        origin = headers.get("origin")
        if origin is not None and not origin_allowed(origin):
            await self._reject(send, 403, "Forbidden")
            return

        raw = (scope.get("raw_path") or path.encode()).lower()
        if b".." in raw or b"%2e" in raw or b"%2f" in raw or b"%5c" in raw or b"\\" in raw or b"\x00" in raw or b"%00" in raw:
            await self._reject(send, 403, "Forbidden")
            return

        is_api = path.startswith("/api/") or path == "/api"
        if is_api:
            supplied = headers.get(TOKEN_HEADER)
            if supplied is None and scope["method"] == "GET" and path.startswith(QUERY_TOKEN_PREFIXES):
                raw_qs = scope.get("query_string", b"").decode("latin-1")
                supplied = (parse_qs(raw_qs).get("rt") or [None])[0]
                if supplied is None and "rt=" in raw_qs:
                    supplied = raw_qs.rsplit("rt=", 1)[-1].split("&", 1)[0] or None
            if not token_valid(supplied):
                await self._reject(send, 401, "Authentication required")
                return

        is_artifact_preview = path.startswith("/api/artifacts/") and path.endswith("/preview")

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                hdrs = [(k, v) for k, v in message.get("headers", []) if k.decode().lower() not in SECURITY_HEADERS]
                for k, v in SECURITY_HEADERS.items():
                    if is_artifact_preview and k == "content-security-policy":
                        val = v.replace("script-src 'self'", "script-src 'self' 'unsafe-inline'").replace("frame-ancestors 'none'", "frame-ancestors 'self'")
                    elif is_artifact_preview and k == "x-frame-options":
                        val = "SAMEORIGIN"
                    else:
                        val = v
                    hdrs.append((k.encode(), val.encode()))
                if is_api and not any(k.decode().lower() == "cache-control" for k, _ in hdrs):
                    hdrs.append((b"cache-control", b"no-store"))
                message = {**message, "headers": hdrs}
            await send(message)

        await self.app(scope, receive, send_wrapper)

    @staticmethod
    async def _reject(send: Send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode()
        hdrs = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        hdrs += [(k.encode(), v.encode()) for k, v in SECURITY_HEADERS.items()]
        await send({"type": "http.response.start", "status": status, "headers": hdrs})
        await send({"type": "http.response.body", "body": body})
