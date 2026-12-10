"""Die 4 (Gate F5B): Zero-Trust Multi-Device Optical Glass Cockpit Server."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import (
    FastAPI,
    Header,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from rhenium_stack import RHENIUM_VERSION
from rhenium_stack.auth import (
    TOTP_STEP_SECONDS,
    current_totp,
    detect_lan_ip,
    generate_pairing_svg,
    is_authorized,
    origin_is_allowed,
)
from rhenium_stack.lut_gemm import get_thermal_and_rss, run_lut_benchmark
from rhenium_stack.memory_vault import MemoryVault
from rhenium_stack.pqc_bridge import get_pqc_status
from rhenium_stack.precision_gate import (
    build_integrity_headers,
    verify_output_grounding,
)
from rhenium_stack.receipt import RECEIPT_PATH, generate_signed_receipt
from rhenium_stack.snapshot import (
    SNAPSHOTS_DIR,
    SnapshotSecurityError,
    create_snapshot,
    list_snapshots,
    restore_snapshot,
    verify_snapshot,
)
from rhenium_stack.verify import ARTIFACTS_DIR, run_rhen_verify, simulate_1byte_tamper

ROOT_DIR = Path(__file__).resolve().parents[1]
ORIG_UI_DIST = ROOT_DIR / "web_studio" / "dist"

app = FastAPI(title="RHENIUM v1.0 Sovereign Stack", docs_url=None, redoc_url=None)

_STATE_CACHE: dict[str, Any] = {"verify": None, "bench": None, "receipt": None}
_VAULT_INSTANCE: MemoryVault | None = None


def get_vault() -> MemoryVault:
    global _VAULT_INSTANCE
    if _VAULT_INSTANCE is None:
        _VAULT_INSTANCE = MemoryVault()
    return _VAULT_INSTANCE


class AccountRegisterBody(BaseModel):
    username: str
    display_name: str = ""
    passcode: str


class AccountLoginBody(BaseModel):
    username: str
    passcode: str


class FoundationUpsertBody(BaseModel):
    id: str | None = None
    title: str
    content: str
    category: str = "directive"


class ChatCreateBody(BaseModel):
    title: str = "New Sovereign Session"


class ChatMessageBody(BaseModel):
    prompt: str


class SnapshotCreateBody(BaseModel):
    name: str | None = None


class SnapshotArchiveBody(BaseModel):
    archive_name: str


def _require_auth(
    request: Request,
    x_rhenium_token: str | None = None,
    x_rhenium_pin: str | None = None,
    token: str | None = None,
    pin: str | None = None,
) -> None:
    origin = request.headers.get("origin")
    host = request.headers.get("host")
    if not origin_is_allowed(origin, host):
        raise HTTPException(status_code=403, detail="Origin forbidden")
    tok = x_rhenium_token or token
    p = x_rhenium_pin or pin
    if not is_authorized(tok, p):
        raise HTTPException(status_code=401, detail="Authentication required (token or rotating TOTP PIN)")


@app.middleware("http")
async def _security_headers(request: Request, call_next: Any) -> Any:
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Cache-Control"] = "no-store"
    verify_state = "VERIFIED" if _STATE_CACHE.get("verify") else "READY"
    for hk, hv in build_integrity_headers(request.url.path.encode(), verify_status=verify_state).items():
        resp.headers[hk] = hv
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; connect-src 'self' ws: wss:; object-src 'none'; frame-ancestors 'none'"
    )
    return resp


@app.get("/health")
def get_health() -> dict[str, str]:
    return {"status": "ok", "version": RHENIUM_VERSION}


@app.get("/")
def get_original_ui_index() -> Any:
    index_file = ORIG_UI_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return JSONResponse({"name": "RHENIUM v1.0", "status": "ok"})


@app.get("/assets/{asset_path:path}")
def get_original_ui_asset(asset_path: str) -> FileResponse:
    assets_real = os.path.realpath(ORIG_UI_DIST / "assets")
    target = os.path.realpath(os.path.join(assets_real, asset_path))
    if not target.startswith(assets_real + os.sep) or not os.path.isfile(target):
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(target)


@app.get("/api/status")
def api_status(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
    token: str | None = Query(default=None),
    pin: str | None = Query(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin, token, pin)
    if _STATE_CACHE["verify"] is None:
        _, _STATE_CACHE["verify"] = run_rhen_verify()
    if _STATE_CACHE["bench"] is None:
        _STATE_CACHE["bench"] = run_lut_benchmark(runs=3)
    return {
        "version": RHENIUM_VERSION,
        "pqc": get_pqc_status(),
        "telemetry": get_thermal_and_rss(),
        "verify": _STATE_CACHE["verify"],
        "bench": _STATE_CACHE["bench"],
        "snapshots": list_snapshots(),
    }


@app.post("/api/verify")
def api_verify(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    code, ver = run_rhen_verify()
    _STATE_CACHE["verify"] = ver
    receipt = generate_signed_receipt(bench_data=_STATE_CACHE.get("bench"), verify_data=ver)
    _STATE_CACHE["receipt"] = receipt
    return {"exit_code": code, "verify": ver, "receipt_issued": True}


@app.post("/api/tamper-sim")
def api_tamper_sim(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return simulate_1byte_tamper()


@app.post("/api/lut-bench")
def api_lut_bench(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    bench = run_lut_benchmark(runs=5)
    _STATE_CACHE["bench"] = bench
    return bench


@app.get("/api/snapshot/list")
def api_snapshot_list(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return {"snapshots": list_snapshots()}


@app.post("/api/snapshot/create")
def api_snapshot_create(
    body: SnapshotCreateBody,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return create_snapshot(body.name)


@app.post("/api/snapshot/verify")
def api_snapshot_verify(
    body: SnapshotArchiveBody,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    snap_real = os.path.realpath(SNAPSHOTS_DIR)
    target = os.path.realpath(os.path.join(snap_real, body.archive_name))
    if not target.startswith(snap_real + os.sep):
        raise HTTPException(status_code=403, detail="Invalid snapshot path")
    try:
        return {"verified": True, "manifest": verify_snapshot(Path(target))}
    except SnapshotSecurityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/snapshot/restore")
def api_snapshot_restore(
    body: SnapshotArchiveBody,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    snap_real = os.path.realpath(SNAPSHOTS_DIR)
    target = os.path.realpath(os.path.join(snap_real, body.archive_name))
    if not target.startswith(snap_real + os.sep):
        raise HTTPException(status_code=403, detail="Invalid snapshot path")
    try:
        return restore_snapshot(Path(target), ROOT_DIR / "snapshots" / "_restored_check")
    except SnapshotSecurityError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/artifacts/receipt")
def api_get_receipt(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
    token: str | None = Query(default=None),
    pin: str | None = Query(default=None),
) -> JSONResponse:
    _require_auth(request, x_rhenium_token, x_rhenium_pin, token, pin)
    if not RECEIPT_PATH.is_file():
        generate_signed_receipt()
    return JSONResponse(content=json.loads(RECEIPT_PATH.read_text("utf-8")))


@app.get("/api/artifacts/sbom")
def api_get_sbom(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
    token: str | None = Query(default=None),
    pin: str | None = Query(default=None),
) -> FileResponse:
    _require_auth(request, x_rhenium_token, x_rhenium_pin, token, pin)
    sbom = ARTIFACTS_DIR / "sbom.cdx.json"
    if not sbom.is_file():
        run_rhen_verify()
    return FileResponse(sbom, filename="sbom.cdx.json", media_type="application/json")


@app.get("/api/pair-info")
def api_pair_info(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    lan_ip = detect_lan_ip()
    port = request.url.port or 8420
    pin = current_totp()
    mobile_url = f"http://{lan_ip}:{port}/mobile"
    ipad_url = f"http://{lan_ip}:{port}/"
    ttl = TOTP_STEP_SECONDS - int(time.time() % TOTP_STEP_SECONDS)
    return {
        "lan_ip": lan_ip,
        "port": port,
        "mobile_url": mobile_url,
        "ipad_url": ipad_url,
        "totp_pin": pin,
        "ttl_seconds": ttl,
        "pairing_svg": generate_pairing_svg(mobile_url, pin),
    }


@app.get("/api/auth/me")
def api_auth_me(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return {"account": get_vault().get_active_account()}


@app.post("/api/auth/register")
def api_auth_register(
    body: AccountRegisterBody,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    try:
        return {"account": get_vault().create_account(body.username, body.display_name, body.passcode)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/auth/login")
def api_auth_login(
    body: AccountLoginBody,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    acct = get_vault().login_account(body.username, body.passcode)
    if acct is None:
        raise HTTPException(status_code=401, detail="Invalid username or passcode")
    return {"account": acct}


@app.post("/api/auth/logout")
def api_auth_logout(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, bool]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    get_vault().logout_account()
    return {"logged_out": True}


@app.get("/api/memory/foundation")
def api_memory_foundation(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return {"rules": get_vault().list_foundation()}


@app.post("/api/memory/foundation")
def api_memory_foundation_upsert(
    body: FoundationUpsertBody,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return {"rule": get_vault().upsert_foundation(body.title, body.content, body.category, body.id)}


@app.delete("/api/memory/foundation/{rule_id}")
def api_memory_foundation_delete(
    rule_id: str,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, bool]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return {"deleted": get_vault().delete_foundation(rule_id)}


@app.get("/api/memory/telemetry")
def api_memory_telemetry(
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return get_vault().get_memory_telemetry()


@app.get("/api/memory/recall")
def api_memory_recall(
    request: Request,
    q: str = Query(default=""),
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return get_vault().recall(q)


@app.get("/api/chats")
def api_chats_list(
    request: Request,
    q: str = Query(default=""),
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return {"conversations": get_vault().list_conversations(q)}


@app.post("/api/chats")
def api_chats_create(
    body: ChatCreateBody,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return {"conversation": get_vault().create_conversation(body.title)}


@app.get("/api/chats/{chat_id}/messages")
def api_chat_messages(
    chat_id: str,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    return {"messages": get_vault().get_messages(chat_id)}


@app.post("/api/chats/{chat_id}/message")
def api_chat_send(
    chat_id: str,
    body: ChatMessageBody,
    request: Request,
    x_rhenium_token: str | None = Header(default=None),
    x_rhenium_pin: str | None = Header(default=None),
) -> dict[str, Any]:
    _require_auth(request, x_rhenium_token, x_rhenium_pin)
    vault = get_vault()
    res = vault.reply_with_memory(chat_id, body.prompt)
    res["grounding"] = verify_output_grounding(res["message"]["content"], vault.list_foundation())
    return res


@app.websocket("/ws")
async def websocket_telemetry(
    websocket: WebSocket,
    token: str | None = Query(default=None),
    pin: str | None = Query(default=None),
) -> None:
    origin = websocket.headers.get("origin")
    host = websocket.headers.get("host")
    tok = token or websocket.headers.get("x-rhenium-token")
    p = pin or websocket.headers.get("x-rhenium-pin")
    if not origin_is_allowed(origin, host) or not is_authorized(tok, p):
        await websocket.close(code=4401)
        return
    await websocket.accept()
    try:
        while True:
            await websocket.send_json({
                "type": "telemetry",
                "version": RHENIUM_VERSION,
                "telemetry": get_thermal_and_rss(),
                "ts": int(time.time()),
            })
            msg = await websocket.receive_text()
            if msg == "ping":
                await websocket.send_json({"type": "pong", "ts": int(time.time())})
    except WebSocketDisconnect:
        return


if __name__ == "__main__":
    import uvicorn

    from rhenium_stack.auth import SESSION_TOKEN

    parser = argparse.ArgumentParser(description="RHENIUM v1.0 Optical Glass Cockpit")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8420)
    args = parser.parse_args()
    lan_ip = detect_lan_ip()
    print(f"RHENIUM v1.0 Desktop: http://127.0.0.1:{args.port}/#token={SESSION_TOKEN}")
    print(f"RHENIUM v1.0 iPad M5: http://{lan_ip}:{args.port}/ (Auth PIN: {current_totp()})")
    print(f"RHENIUM v1.0 iPhone : http://{lan_ip}:{args.port}/mobile (Auth PIN: {current_totp()})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
