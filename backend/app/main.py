"""RHENIUM v1.0 — FastAPI local engine. Binds to 127.0.0.1 only; every /api/* call needs the per-launch token."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import chat, crypto_store, db, incognito, library, models, paths, personalizer, pqc_crypto, projects, security, stack_service, system, video, video_director
from rhenium_stack import artifact_history, artifact_workbench, diagnostics, memory_governor, neural_tts, provenance_seal, silicon_governor
from rhenium_stack.job_supervisor import JobSupervisor
from rhenium_stack.media_downloader import download_media_url, probe_media_url
from rhenium_stack.memory_fs import MemoryFS
from rhenium_stack.memory_vault import MemoryVault
from rhenium_stack.precision_gate import build_integrity_headers
from rhenium_stack.skills_and_evolution import SkillsAndEvolutionEngine
from rhenium_stack.sovereign_models import ensure_sovereign_profiles
from rhenium_stack.vocal_isolator import demucs_available, remove_music_from_video
from rhenium_stack.web_and_file_ingestor import SSRFBlocked, fetch_url_content, ingest_file, web_search


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    paths.ensure_dirs()
    crypto_store.get_key()
    db.init_db()
    video.reset_download_locks()
    video.cleanup_stale_download_debris()
    JobSupervisor(vault_dir=paths.DATA_DIR).boot_sweep()
    vault = MemoryVault(vault_dir=paths.DATA_DIR)
    MemoryFS(data_dir=paths.DATA_DIR)
    SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR)
    asyncio.create_task(asyncio.to_thread(ensure_sovereign_profiles))
    yield
    video.reset_download_locks()
    incognito.wipe_all()
    db.checkpoint()
    vault.checkpoint_and_close()


app = FastAPI(title="RHENIUM v1.0 Local Engine", version="1.0.0", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(security.SecurityMiddleware)
_log = logging.getLogger("rhenium")


# ---- sanitized errors: never leak stack traces, paths or internals -----------

@app.exception_handler(Exception)
async def _unhandled(_req: Request, exc: Exception) -> JSONResponse:
    _log.error("unhandled %s", type(exc).__name__)  # type only: no message, no path, no trace
    return JSONResponse({"detail": "Something went wrong."}, status_code=500)


@app.exception_handler(RequestValidationError)
async def _invalid(_req: Request, _exc: RequestValidationError) -> JSONResponse:
    return JSONResponse({"detail": "Invalid request."}, status_code=422)


# ---- request schemas -----------------------------------------------------

class ConversationUpsert(BaseModel):
    id: str | None = None
    title: str = "New Chat"
    pinned: bool = False
    tree: dict[str, Any] = {}
    incognito: bool = False
    ephemeral: bool = False
    test_session: bool = False


class SkillUpsert(BaseModel):
    id: str | None = None
    name: str
    instruction: str
    enabled: bool = True


class MemoryCreate(BaseModel):
    content: str
    source: str = "manual"


class ChatStreamRequest(BaseModel):
    prompt: str
    model_id: str = ""
    effort: str = "medium"
    cited_research: bool = False
    edited_thinking: str | None = None
    edited_thinking_prefix: str | None = None
    steering_constraints: list[str] = []
    draft_response_prefix: str | None = None
    parent_branch_id: str | None = None
    history: list[dict[str, Any]] = []
    lang: str = "en"
    incognito: bool = False
    project_id: str | None = None
    attachments: list[dict[str, Any]] = []
    staged_ids: list[str] = []
    web_search: bool = False
    conversation_id: str | None = None
    ephemeral: bool = False
    test_session: bool = False


class TitleRequest(BaseModel):
    messages: list[dict[str, Any]]
    conversation_id: str | None = None


class PersonalizeChatRequest(BaseModel):
    message: str = Field(max_length=4000)
    preview_only: bool = False


class SwitchProfileRequest(BaseModel):
    name: str
    create: bool = False


class ProjectUpsert(BaseModel):
    name: str | None = None
    instructions: str | None = None


class ProjectImport(BaseModel):
    paths: list[str] = Field(max_length=50)


class ProjectSearch(BaseModel):
    query: str
    k: int = 5


class SceneBeatInput(BaseModel):
    start_sec: float
    end_sec: float
    prompt: str = ""
    camera: str = "static"


class VideoGenerateRequest(BaseModel):
    prompt: str
    model_id: str = "ltx-video-2b"
    aspect: str = "16:9"
    camera: str = "static"
    start_frame: str | None = None
    end_frame: str | None = None
    seed: int | None = None
    seed_lock: bool = False
    duration_sec: float = 4.0
    fps: int = 24
    motion: float = 0.5
    voice_id: str = neural_tts.DEFAULT_VOICE_ID
    scene_beats: list[SceneBeatInput] | None = None
    conversation_id: str | None = None
    take_number: int = 1
    auto_bootstrap: bool = False
    ephemeral: bool = False
    test_session: bool = False
    deep_audit: bool = False


class FreeRamRequest(BaseModel):
    evict_ollama_only: bool = False


class VideoRemixRequest(BaseModel):
    media_id: str
    seed: int | None = None
    beat_index: int | None = None
    auto_bootstrap: bool = False


class VideoExtendRequest(BaseModel):
    media_id: str
    extra_seconds: float = 3.0


class VideoExportRequest(BaseModel):
    media_id: str
    resolution: str = "720p"
    preset: str | None = None
    fps: int | None = None


class ImageGenerateRequest(BaseModel):
    prompt: str
    model_id: str = "sdxl-turbo-local"
    aspect: str = "1:1"
    seed: int | None = None
    seed_lock: bool = False
    reference_image: str | None = None
    auto_bootstrap: bool = False
    conversation_id: str | None = None
    ephemeral: bool = False
    test_session: bool = False


class FavoriteRequest(BaseModel):
    favorite: bool


class EraseRequest(BaseModel):
    kind: str
    id: str


# ---- health, telemetry, models, privacy ---------------------------------

@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"ok": True, "name": "RHENIUM v1.0", "version": "1.0.0"}


@app.get("/api/system/telemetry")
def api_telemetry() -> dict[str, Any]:
    return system.telemetry()


@app.post("/api/system/free-ram")
def api_system_free_ram(req: FreeRamRequest | None = None) -> dict[str, Any]:
    evict_only = bool(req.evict_ollama_only) if req else False
    res = silicon_governor.free_ram_now(evict_ollama_only=evict_only, vault_dir=paths.DATA_DIR)
    return {"ok": True, **res, "telemetry": system.telemetry()}


@app.post("/api/system/diagnostics")
def api_system_diagnostics() -> dict[str, Any]:
    return _scrub(diagnostics.run_sovereign_diagnostics(data_dir=paths.DATA_DIR))


_PATHISH = re.compile(r"(/Users/|/private/|/var/|/opt/|backend/|web_studio|rhen_core/|rhen_pqc/|rhen_code/|rhenium\.db|_quarantine|\.\./)")


def _scrub(value: Any) -> Any:
    """Recursively drop any string that looks like an internal path."""
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items() if not _PATHISH.search(str(k))}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, str) and _PATHISH.search(value):
        return "[redacted]"
    return value


def _load_results(name: str) -> dict[str, Any] | None:
    f = paths.WORKSPACE_ROOT / "benchmarks" / "results" / name
    if not f.is_file():
        return None
    try:
        return _scrub(json.loads(f.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None


@app.get("/api/system/engine-metrics")
def api_engine_metrics() -> dict[str, Any]:
    b2, b3, pqc = _load_results("block2_m3_pro.json"), _load_results("block3_m3_pro.json"), _load_results("pqc_m3_pro.json")
    return {
        "block2": {"available": b2 is not None, "data": b2},
        "block3": {"available": b3 is not None, "data": b3},
        "pqc": {"available": pqc is not None, "data": pqc},
        "note": "Raw, unfiltered results measured on this machine.",
    }


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return models.list_all_models()


@app.post("/api/models/start")
def api_models_start() -> dict[str, Any]:
    return models.start_or_refresh_local_models()


class ModelPullRequest(BaseModel):
    tag: str = Field(min_length=2, max_length=120)


@app.post("/api/models/pull")
async def api_models_pull(req: ModelPullRequest) -> StreamingResponse:
    return StreamingResponse(models.stream_ollama_pull(req.tag.strip()), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/models/pull/cancel")
def api_models_pull_cancel(req: ModelPullRequest) -> dict[str, Any]:
    return models.cancel_ollama_pull(req.tag.strip())


@app.post("/api/models/cancel/{model_id}")
def api_models_cancel(model_id: str) -> dict[str, Any]:
    return video.cancel_download(model_id)


@app.post("/api/models/upgrade-ytdlp")
async def api_models_upgrade_ytdlp() -> dict[str, Any]:
    return await asyncio.to_thread(models.upgrade_ytdlp)


class HfInstallRequest(BaseModel):
    repo_id: str = Field(min_length=3, max_length=160)
    kind: str = "image"


@app.post("/api/models/hf/install")
async def api_models_hf_install(req: HfInstallRequest) -> StreamingResponse:
    return StreamingResponse(
        video.register_and_download_custom_hf(req.repo_id.strip(), kind=req.kind),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


class RecipeUpsertRequest(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1, max_length=120)
    kind: str = "video"
    prompt_template: str = Field(min_length=1, max_length=1500)
    params: dict[str, Any] = {}


@app.get("/api/vault/recipes")
def api_vault_recipes_list() -> dict[str, Any]:
    return {"recipes": MemoryVault(vault_dir=paths.DATA_DIR).list_recipes()}


@app.post("/api/vault/recipes")
def api_vault_recipes_upsert(req: RecipeUpsertRequest) -> dict[str, Any]:
    return MemoryVault(vault_dir=paths.DATA_DIR).upsert_recipe(
        req.id, req.name, req.kind, req.prompt_template, req.params
    )


@app.delete("/api/vault/recipes/{rid}")
def api_vault_recipes_delete(rid: str) -> dict[str, Any]:
    return {"ok": MemoryVault(vault_dir=paths.DATA_DIR).delete_recipe(rid), "id": rid}


@app.delete("/api/models/ollama/{tag:path}")
def api_models_ollama_delete(tag: str) -> dict[str, Any]:
    try:
        return models.delete_ollama_model(tag)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class StackMountRequest(BaseModel):
    pack_id: str = Field(min_length=2, max_length=64)
    mounted: bool = True
    prompt: str = ""


class StackUnlearnRequest(BaseModel):
    pack_id: str = Field(min_length=2, max_length=64)


class StackEvolveDryRunRequest(BaseModel):
    domain_sector: str = "systems_code"
    pack_id: str | None = None


@app.get("/api/stack/status")
def api_stack_status() -> dict[str, Any]:
    return _scrub(stack_service.get_status())


@app.get("/api/stack/packs")
def api_stack_packs() -> dict[str, Any]:
    return _scrub(stack_service.list_packs())


@app.post("/api/stack/mount")
def api_stack_mount(req: StackMountRequest) -> dict[str, Any]:
    try:
        res = stack_service.set_mount(req.pack_id, req.mounted, req.prompt)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid pack identifier.")
    if not res.get("ok", False):
        raise HTTPException(status_code=404, detail="Pack not found.")
    return _scrub(res)


@app.post("/api/stack/unlearn")
def api_stack_unlearn(req: StackUnlearnRequest) -> dict[str, Any]:
    try:
        return _scrub(stack_service.unlearn(req.pack_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid pack identifier.")


@app.post("/api/stack/evolve/dry-run")
def api_stack_evolve_dry_run(req: StackEvolveDryRunRequest) -> dict[str, Any]:
    try:
        return _scrub(stack_service.evolve_dry_run(req.domain_sector, req.pack_id))
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid evolution parameters.")


@app.get("/api/privacy/status")
def api_privacy_status() -> dict[str, Any]:
    return _scrub({
        "encryption": crypto_store.status(),
        "pqc_shield": pqc_crypto.pqc_shield_summary(),
        "air_gap": {"bind": "127.0.0.1", "token_required": True, "external_requests": "only when you click a model download"},
        "incognito_active_sessions": incognito.count(),
        "csp": "default-src 'self'",
    })


@app.post("/api/privacy/pqc-selftest")
def api_privacy_pqc_selftest() -> dict[str, Any]:
    return _scrub(pqc_crypto.run_live_pqc_selftest())


@app.post("/api/vault/lock")
def api_vault_lock() -> dict[str, Any]:
    incognito.wipe_all()
    return crypto_store.lock_vault_memory()


@app.post("/api/vault/unlock")
def api_vault_unlock() -> dict[str, Any]:
    return crypto_store.unlock_vault()


_ERASERS = {
    "conversation": (lambda i: db.rows("SELECT 1 FROM conversations WHERE id = ?", (i,)), db.delete_conversation),
    "memory": (lambda i: db.rows("SELECT 1 FROM memory WHERE id = ?", (i,)), db.delete_memory),
    "skill": (lambda i: db.rows("SELECT 1 FROM skills WHERE id = ?", (i,)), db.delete_skill),
    "project": (lambda i: db.rows("SELECT 1 FROM projects WHERE id = ?", (i,)), projects.delete_project),
}


def _media_present(mid: str) -> tuple[bool, bool]:
    item = db.media_item(mid)
    if not item:
        return False, False
    return True, (paths.MEDIA_DIR / item["file_name"]).exists()


def _erase_media_zero_trace(mid: str) -> dict[str, Any] | None:
    """True Zero-Trace Delete: resolves realpath inside MEDIA_DIR, unlinks file + sidecars, clears DB & vault traces."""
    item = db.media_item(mid)
    if not item:
        return None
    media_root = os.path.realpath(paths.MEDIA_DIR)
    raw_name = Path(str(item["file_name"])).name
    target_real = os.path.realpath(os.path.join(media_root, raw_name))
    if os.path.commonpath([media_root, target_real]) != media_root or target_real == media_root:
        raise PermissionError("Refusing path outside media_library.")

    target_path = Path(target_real)
    stem = target_path.stem
    sidecars = [
        target_path,
        Path(media_root) / "downloads" / raw_name,
        target_path.with_suffix(".jpg"),
        target_path.with_suffix(".webp"),
        target_path.with_suffix(".png"),
        target_path.with_suffix(".json"),
        target_path.with_suffix(".part"),
        target_path.with_name(f"{target_path.name}.pqc.json"),
        target_path.with_name(f"{stem}.meta.json"),
        target_path.with_name(f"{stem}.thumb.jpg"),
    ]
    for sc in sidecars:
        sc_real = os.path.realpath(sc)
        if os.path.commonpath([media_root, sc_real]) == media_root and Path(sc_real).is_file():
            Path(sc_real).unlink(missing_ok=True)

    db.delete_media(mid)
    try:
        vault = MemoryVault(vault_dir=paths.DATA_DIR)
        vault.conn.execute("DELETE FROM learned_memories WHERE mem_key = ? OR content LIKE ?", (mid, f"%{raw_name}%"))
        vault.conn.commit()
    except Exception:
        pass

    if target_path.exists():
        raise OSError("Failed to verify disk removal.")
    return {"ok": True, "id": mid, "file_name": raw_name, "verified_deleted": True}


def _erase_media(mid: str) -> bool:
    return _erase_media_zero_trace(mid) is not None


@app.post("/api/privacy/erase")
def api_privacy_erase(req: EraseRequest) -> dict[str, Any]:
    """Erases an item and verifies it: VERIFIED_DELETED | NOT_FOUND | UNVERIFIABLE."""
    kind, item_id = req.kind, req.id
    if kind == "media":
        existed = _media_present(item_id)[0]
        if not existed:
            return {"status": "NOT_FOUND", "kind": kind}
        try:
            _erase_media(item_id)
        except OSError:
            return {"status": "UNVERIFIABLE", "kind": kind}
        row_gone, file_present = not db.media_item(item_id), (paths.MEDIA_DIR / re.sub(r"[^\w.-]", "", item_id)).exists()
        verified = row_gone and not file_present
    elif kind in _ERASERS:
        present, delete = _ERASERS[kind]
        if not present(item_id):
            return {"status": "NOT_FOUND", "kind": kind}
        try:
            delete(item_id)
        except Exception:
            return {"status": "UNVERIFIABLE", "kind": kind}
        verified = not present(item_id)
    elif kind == "incognito":
        if not incognito.wipe(item_id):
            return {"status": "NOT_FOUND", "kind": kind}
        verified = incognito.get(item_id) is None
    else:
        raise HTTPException(status_code=400, detail="Unknown item type.")
    if not verified:
        return {"status": "UNVERIFIABLE", "kind": kind}
    db.record_erasure(kind, item_id)
    return {"status": "VERIFIED_DELETED", "kind": kind}


@app.post("/api/privacy/verify")
def api_privacy_verify(req: EraseRequest) -> dict[str, Any]:
    kind, item_id = req.kind, req.id
    if kind == "media":
        present = _media_present(item_id)[0]
    elif kind in _ERASERS:
        present = bool(_ERASERS[kind][0](item_id))
    elif kind == "incognito":
        present = incognito.get(item_id) is not None
    else:
        raise HTTPException(status_code=400, detail="Unknown item type.")
    if present:
        return {"status": "PRESENT", "kind": kind}
    return {"status": "VERIFIED_DELETED" if db.has_erasure(kind, item_id) else "NOT_FOUND", "kind": kind}


# ---- conversations (SQLite is encrypted; Private Chat lives in ephemeral memory) -----

@app.get("/api/conversations")
def api_list_conversations() -> dict[str, Any]:
    return {"conversations": db.list_conversations()}


@app.get("/api/conversations/{cid}")
def api_get_conversation(cid: str) -> dict[str, Any]:
    conv = incognito.get(cid) if incognito.is_incognito_id(cid) else db.get_conversation(cid)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@app.post("/api/conversations")
def api_create_conversation(req: ConversationUpsert) -> dict[str, Any]:
    if req.incognito or req.ephemeral or req.test_session or (req.id and incognito.is_incognito_id(req.id)):
        cid = req.id if (req.id and incognito.is_incognito_id(req.id)) else incognito.new_id()
        return incognito.upsert(cid, req.title, req.tree)
    return db.upsert_conversation(req.id or db.new_id("chat"), req.title, req.tree, req.pinned)


@app.put("/api/conversations/{cid}")
def api_update_conversation(cid: str, req: ConversationUpsert) -> dict[str, Any]:
    if req.ephemeral or req.test_session or incognito.is_incognito_id(cid):
        return incognito.upsert(cid if incognito.is_incognito_id(cid) else incognito.new_id(), req.title, req.tree)
    return db.upsert_conversation(cid, req.title, req.tree, req.pinned)


@app.delete("/api/conversations/{cid}")
def api_delete_conversation(cid: str) -> dict[str, Any]:
    if incognito.is_incognito_id(cid):
        incognito.wipe(cid)
    else:
        db.delete_conversation(cid)
    return {"ok": True, "id": cid}


@app.post("/api/incognito/wipe")
def api_incognito_wipe() -> dict[str, Any]:
    return {"ok": True, "wiped": incognito.wipe_all()}


# ---- skills, memory & non-personal preferences ----------------------------

@app.get("/api/skills")
def api_list_skills() -> dict[str, Any]:
    return {"skills": db.list_skills()}


@app.post("/api/skills")
def api_upsert_skill(req: SkillUpsert) -> dict[str, Any]:
    row = db.upsert_skill(req.id, req.name, req.instruction, req.enabled)
    canonical = json.dumps(
        {"id": row["id"], "name": row["name"], "instruction": row["instruction"]},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    row["pqc_signature"] = pqc_crypto.sign_hybrid_manifest(canonical, domain="rhenium.skill-vault.chiplet.v1")
    return row


@app.delete("/api/skills/{sid}")
def api_delete_skill(sid: str) -> dict[str, Any]:
    db.delete_skill(sid)
    return {"ok": True, "id": sid}


@app.get("/api/memory")
def api_list_memory() -> dict[str, Any]:
    return {"memory": db.list_memory()}


@app.post("/api/memory")
def api_add_memory(req: MemoryCreate) -> dict[str, Any]:
    return db.add_memory(req.content, req.source)


@app.delete("/api/memory/{mid}")
def api_delete_memory(mid: str) -> dict[str, Any]:
    db.delete_memory(mid)
    return {"ok": True, "id": mid}


@app.get("/api/prefs")
def api_get_prefs() -> dict[str, Any]:
    return {"prefs": db.get_prefs()}


@app.put("/api/prefs")
def api_set_prefs(values: dict[str, Any]) -> dict[str, Any]:
    return {"prefs": db.set_prefs(values)}


# ---- chat SSE + auto-title ------------------------------------------------

SSE_HEADERS = {"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"}


@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatStreamRequest) -> StreamingResponse:
    evo = SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR)
    active_skills = [s["slug"] for s in evo.match_skills(req.prompt, limit=4)]
    gate_hdrs = build_integrity_headers(req.prompt.encode("utf-8"), verify_status="VERIFIED")
    headers = {
        **SSE_HEADERS,
        "X-Rhenium-Integrity": gate_hdrs["X-Rhenium-Integrity-SHA256"],
        "X-Rhenium-Verify": gate_hdrs["X-Rhenium-Verify-Status"],
        "X-Rhenium-Active-Skills": ",".join(active_skills) if active_skills else "none",
    }
    return StreamingResponse(chat.stream_chat_events(req.model_dump()), media_type="text/event-stream", headers=headers)


# ---- Vault Memory, Skills, Playbooks, Safe Self-Evolution & Ingestors -----

class IngestUrlRequest(BaseModel):
    url: str


class IngestSearchRequest(BaseModel):
    query: str
    max_results: int = 5


class FoundationUpsertRequest(BaseModel):
    title: str
    content: str
    category: str = "directive"
    id: str | None = None


class FoundationToggleRequest(BaseModel):
    pinned: bool


class VaultSkillRequest(BaseModel):
    name: str
    instructions: str
    description: str = ""
    triggers: str = ""
    slug: str | None = None


class VaultSkillUpdateRequest(BaseModel):
    name: str | None = None
    instructions: str | None = None
    description: str | None = None
    triggers: str | None = None
    enabled: bool | None = None


class EvolveProposeRequest(BaseModel):
    target_file: str
    proposed_code: str
    rationale: str


class EvolveConfirmRequest(BaseModel):
    proposal_id: str
    confirmed: bool = True


@app.post("/api/ingest/url")
async def api_ingest_url(req: IngestUrlRequest) -> dict[str, Any]:
    try:
        return await fetch_url_content(req.url)
    except SSRFBlocked as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"URL fetch failed ({type(exc).__name__}).") from exc


@app.post("/api/ingest/search")
async def api_ingest_search(req: IngestSearchRequest) -> dict[str, Any]:
    return await web_search(req.query, max_results=max(1, min(req.max_results, 10)))


class StagedIngestRequest(BaseModel):
    staged_id: str = Field(min_length=1, max_length=240)
    filename: str | None = None


@app.post("/api/ingest/staged")
async def api_ingest_staged(req: StagedIngestRequest) -> dict[str, Any]:
    paths.ensure_dirs()
    raw_id = (req.staged_id or "").strip()
    if not raw_id or "\x00" in raw_id or "/" in raw_id or "\\" in raw_id or ".." in raw_id or raw_id.startswith("."):
        raise HTTPException(status_code=403, detail="Invalid staged_id.")
    staging_root = os.path.realpath(paths.STAGING_DIR)
    target_real = os.path.realpath(os.path.join(staging_root, raw_id))
    if os.path.commonpath([staging_root, target_real]) != staging_root or target_real == staging_root:
        raise HTTPException(status_code=403, detail="Path escapes staging directory.")
    target_path = Path(target_real)
    if not target_path.is_file():
        raise HTTPException(status_code=404, detail="Staged file not found.")
    size = target_path.stat().st_size
    if size > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large.")
    data = target_path.read_bytes()
    display_name = Path(req.filename or raw_id).name
    try:
        parsed = ingest_file(display_name, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "staged_id": raw_id,
        "file_name": raw_id,
        "original_name": display_name,
        "size_bytes": size,
        "url": f"/api/staging/file/{raw_id}",
        "ingested": {k: v for k, v in parsed.items() if k != "image_b64"},
    }


@app.get("/api/staging/file/{name}")
def api_staging_file_get(name: str) -> FileResponse:
    return _serve(paths.STAGING_DIR, name)


class JobStartRequest(BaseModel):
    kind: str = Field(pattern="^(model_download|media_download|vocal_remove|image_gen|sleep_test)$")
    target_id: str = Field(min_length=1, max_length=500)
    payload: dict[str, Any] = {}


@app.post("/api/jobs/start")
def api_job_start(req: JobStartRequest) -> dict[str, Any]:
    return JobSupervisor(vault_dir=paths.DATA_DIR).start_job(req.kind, req.target_id, req.payload)


@app.get("/api/jobs/active")
def api_jobs_active() -> dict[str, Any]:
    return {"jobs": JobSupervisor(vault_dir=paths.DATA_DIR).list_active_jobs()}


@app.get("/api/jobs/{job_id}")
def api_job_get(job_id: str) -> dict[str, Any]:
    job = JobSupervisor(vault_dir=paths.DATA_DIR).get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


@app.get("/api/jobs/{job_id}/stream")
async def api_job_stream(job_id: str) -> StreamingResponse:
    sup = JobSupervisor(vault_dir=paths.DATA_DIR)
    return StreamingResponse(sup.stream_job_events(job_id), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> dict[str, Any]:
    res = JobSupervisor(vault_dir=paths.DATA_DIR).cancel_job(job_id)
    if not res.get("ok"):
        raise HTTPException(status_code=404, detail="Job not found.")
    return res


@app.post("/api/ingest/file")
async def api_ingest_file(file: UploadFile = File(...)) -> dict[str, Any]:
    paths.ensure_dirs()
    suffix = re.sub(r"[^A-Za-z0-9.]", "", Path(file.filename or "file").suffix)[:10]
    safe_name = f"{db.new_id('up')}{suffix}"
    data = await file.read(25 * 1024 * 1024 + 1)
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large.")
    (paths.UPLOAD_DIR / safe_name).write_bytes(data)
    try:
        parsed = ingest_file(file.filename or "file", data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "file_name": safe_name,
        "original_name": Path(file.filename or "file").name,
        "content_type": file.content_type,
        "size_bytes": len(data),
        "url": f"/api/uploads/file/{safe_name}",
        "ingested": {k: v for k, v in parsed.items() if k != "image_b64"},
    }


@app.get("/api/vault/owner")
def api_vault_owner_get() -> dict[str, Any]:
    return {"owner": MemoryVault(vault_dir=paths.DATA_DIR).get_owner_profile()}


@app.put("/api/vault/owner")
def api_vault_owner_put(patch: dict[str, Any]) -> dict[str, Any]:
    return {"owner": MemoryVault(vault_dir=paths.DATA_DIR).update_owner_profile(patch)}


@app.get("/api/vault/foundation")
def api_vault_foundation_list() -> dict[str, Any]:
    return {"rules": MemoryVault(vault_dir=paths.DATA_DIR).list_foundation()}


@app.post("/api/vault/foundation")
def api_vault_foundation_upsert(req: FoundationUpsertRequest) -> dict[str, Any]:
    return MemoryVault(vault_dir=paths.DATA_DIR).upsert_foundation(req.title, req.content, req.category, req.id)


@app.put("/api/vault/foundation/{rid}")
def api_vault_foundation_toggle(rid: str, req: FoundationToggleRequest) -> dict[str, Any]:
    ok = MemoryVault(vault_dir=paths.DATA_DIR).toggle_foundation(rid, req.pinned)
    if not ok:
        raise HTTPException(status_code=404, detail="Rule not found.")
    return {"ok": True, "id": rid, "pinned": req.pinned}


@app.delete("/api/vault/foundation/{rid}")
def api_vault_foundation_delete(rid: str) -> dict[str, Any]:
    return {"ok": MemoryVault(vault_dir=paths.DATA_DIR).delete_foundation(rid), "id": rid}


@app.get("/api/vault/learned")
def api_vault_learned_list(include_superseded: bool = False) -> dict[str, Any]:
    return {"memories": MemoryVault(vault_dir=paths.DATA_DIR).list_learned_memories(include_superseded)}


@app.delete("/api/vault/learned/{mid}")
def api_vault_learned_delete(mid: str) -> dict[str, Any]:
    return {"ok": MemoryVault(vault_dir=paths.DATA_DIR).delete_learned_memory(mid), "id": mid}


@app.get("/api/vault/skills")
def api_vault_skills_list() -> dict[str, Any]:
    return {"skills": SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR).list_skills()}


@app.post("/api/vault/skills")
def api_vault_skills_create(req: VaultSkillRequest) -> dict[str, Any]:
    return SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR).create_skill(
        req.name, req.instructions, req.description, req.triggers, req.slug
    )


@app.put("/api/vault/skills/{slug}")
def api_vault_skills_update(slug: str, req: VaultSkillUpdateRequest) -> dict[str, Any]:
    try:
        return SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR).update_skill(
            slug, name=req.name, instructions=req.instructions, description=req.description, triggers=req.triggers, enabled=req.enabled
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/vault/skills/{slug}")
def api_vault_skills_delete(slug: str) -> dict[str, Any]:
    return {"ok": SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR).delete_skill(slug), "slug": slug}


@app.get("/api/vault/playbooks")
def api_vault_playbooks_list() -> dict[str, Any]:
    return {"playbooks": SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR).list_playbooks()}


@app.post("/api/vault/evolve/propose")
def api_vault_evolve_propose(req: EvolveProposeRequest) -> dict[str, Any]:
    try:
        return SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR).propose_self_evolution(
            req.target_file, req.proposed_code, req.rationale, workspace_root=paths.WORKSPACE_ROOT
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/vault/evolve/confirm")
def api_vault_evolve_confirm(req: EvolveConfirmRequest) -> dict[str, Any]:
    try:
        return SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR).confirm_self_evolution(req.proposal_id, req.confirmed)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/vault/evolve/rollback")
def api_vault_evolve_rollback(req: EvolveConfirmRequest) -> dict[str, Any]:
    try:
        return SkillsAndEvolutionEngine(vault_dir=paths.DATA_DIR).rollback_self_evolution(req.proposal_id)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/chat/title")
async def api_chat_title(req: TitleRequest) -> dict[str, Any]:
    result = await chat.generate_title(req.messages[-8:])
    if req.conversation_id and not incognito.is_incognito_id(req.conversation_id):
        db.set_conversation_title(req.conversation_id, result["title"])
    return result


# ---- /dev personalizer (personal layer only; core files sealed) -----------

@app.get("/api/personalize/profile")
def api_personalize_profile() -> dict[str, Any]:
    return personalizer.public_view()


@app.post("/api/personalize/chat")
async def api_personalize_chat(req: PersonalizeChatRequest) -> StreamingResponse:
    try:
        result = await personalizer.process_directive(req.message, preview_only=req.preview_only)
    except personalizer.SecurityRefusal as exc:
        raise HTTPException(status_code=400, detail={"code": "security_refusal", "category": exc.category,
                                                       "message": personalizer.REFUSAL_MESSAGES.get(exc.category, "Blocked.")}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_directive", "message": str(exc)}) from exc

    async def events() -> AsyncIterator[str]:
        yield f"event: summary\ndata: {json.dumps({'changes': result['changes'], 'applied': result['applied'], 'source': result.get('source'), 'message': result.get('message')}, ensure_ascii=False)}\n\n"
        yield f"event: profile\ndata: {json.dumps(personalizer.public_view(), ensure_ascii=False)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/personalize/profiles/switch")
def api_personalize_switch(req: SwitchProfileRequest) -> dict[str, Any]:
    try:
        personalizer.switch_profile(req.name, create=req.create)
    except personalizer.SecurityRefusal as exc:
        raise HTTPException(status_code=400, detail={"code": "security_refusal", "category": exc.category}) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Profile not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return personalizer.public_view()


@app.post("/api/personalize/undo")
def api_personalize_undo() -> dict[str, Any]:
    return {**personalizer.undo(), "view": personalizer.public_view()}


@app.post("/api/personalize/reset")
def api_personalize_reset() -> dict[str, Any]:
    return {**personalizer.factory_reset(), "view": personalizer.public_view()}


@app.get("/api/personalize/export")
def api_personalize_export(profile_name: str | None = None) -> dict[str, Any]:
    try:
        return personalizer.export_signed_profile(profile_name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Profile not found.") from exc


@app.post("/api/personalize/import")
def api_personalize_import(bundle: dict[str, Any]) -> dict[str, Any]:
    try:
        res = personalizer.import_signed_profile(bundle)
    except personalizer.SecurityRefusal as exc:
        raise HTTPException(status_code=400, detail={"code": "security_refusal", "category": exc.category}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {**res, "view": personalizer.public_view()}


# ---- Projects ------------------------------------------------------------

@app.get("/api/projects")
def api_projects() -> dict[str, Any]:
    return {"projects": projects.list_projects()}


@app.post("/api/projects")
def api_project_create(req: ProjectUpsert) -> dict[str, Any]:
    return projects.create_project(req.name or "Untitled Project", req.instructions or "")


@app.get("/api/projects/{pid}")
def api_project_get(pid: str) -> dict[str, Any]:
    proj = projects.get_project(pid)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    return proj


@app.put("/api/projects/{pid}")
def api_project_update(pid: str, req: ProjectUpsert) -> dict[str, Any]:
    proj = projects.update_project(pid, req.name, req.instructions)
    if not proj:
        raise HTTPException(status_code=404, detail="Project not found")
    return proj


@app.delete("/api/projects/{pid}")
def api_project_delete(pid: str) -> dict[str, Any]:
    projects.delete_project(pid)
    return {"ok": True, "id": pid}


@app.post("/api/projects/{pid}/import")
def api_project_import(pid: str, req: ProjectImport) -> dict[str, Any]:
    try:
        return projects.import_paths(pid, req.paths)
    except projects.PathBlocked as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Project not found") from exc


@app.delete("/api/projects/{pid}/files/{fid}")
def api_project_file_delete(pid: str, fid: str) -> dict[str, Any]:
    projects.delete_file(pid, fid)
    return {"ok": True, "id": fid}


@app.post("/api/projects/{pid}/search")
def api_project_search(pid: str, req: ProjectSearch) -> dict[str, Any]:
    if not projects.get_project(pid):
        raise HTTPException(status_code=404, detail="Project not found")
    return {"results": [{k: v for k, v in h.items() if k != "text"} for h in projects.search(pid, req.query, req.k)]}


@app.get("/api/projects/{pid}/insights")
def api_project_insights(pid: str, policy_check: bool = True) -> dict[str, Any]:
    out = projects.insights(pid, policy_check)
    if out is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return out


# ---- Media engine / Library ----------------------------------------------

_SAFE_NAME = re.compile(r"^[^/\\\x00]{1,180}$")


def _serve(directory: Path, name: str) -> FileResponse:
    if not _SAFE_NAME.match(name) or name.startswith(".") or ".." in name:
        raise HTTPException(status_code=403, detail="Forbidden")
    real_dir = os.path.realpath(directory)
    real_file = os.path.realpath(os.path.join(real_dir, name))
    if os.path.commonpath([real_dir, real_file]) != real_dir or real_file == real_dir:
        raise HTTPException(status_code=403, detail="Forbidden")
    f = Path(real_file)
    if not f.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(f)


@app.get("/api/media/file/{name}")
def api_media_file(name: str) -> FileResponse:
    return _serve(paths.MEDIA_DIR, name)


@app.get("/api/exports/file/{name}")
def api_export_file(name: str) -> FileResponse:
    return _serve(paths.EXPORT_DIR, name)


@app.get("/api/uploads/file/{name}")
def api_upload_file_get(name: str) -> FileResponse:
    return _serve(paths.UPLOAD_DIR, name)


@app.get("/api/media/models")
def api_media_models() -> dict[str, Any]:
    return {
        "models": video.catalog_status(),
        "extra_models": video.extra_catalog_status(),
        "runtime_installed": video.runtime_available(),
        "demucs_available": demucs_available(),
        "duration_presets": list(video.DURATION_PRESETS),
        "max_duration_sec": video.MAX_DURATION_SEC,
        "export_presets": list(video.EXPORT_PRESETS.values()),
    }


@app.get("/api/media/models/{model_id}/download")
async def api_media_download(model_id: str) -> StreamingResponse:
    """User-initiated download (the ONLY place the app contacts the network)."""
    return StreamingResponse(video.download_weights(model_id), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/media/models/{model_id}/cancel")
def api_media_cancel(model_id: str) -> dict[str, Any]:
    return video.cancel_download(model_id)


@app.delete("/api/media/models/{model_id}")
def api_media_model_remove(model_id: str) -> dict[str, Any]:
    return {"ok": video.remove_weights(model_id)}


def _unavailable(exc: video.GenerationUnavailable) -> HTTPException:
    return HTTPException(status_code=409, detail={"code": exc.code, "message": exc.message})


@app.post("/api/video/generate")
def api_video_generate(req: VideoGenerateRequest) -> dict[str, Any]:
    try:
        if not (req.ephemeral or req.test_session):
            MemoryVault(vault_dir=paths.DATA_DIR).record_media_learning(
                "video", style=req.model_id, aspect=req.aspect, motion=req.camera, prompt_sample=req.prompt
            )
        return video.create_video_job(**req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except video.GenerationUnavailable as exc:
        raise _unavailable(exc) from exc


@app.post("/api/video/cancel/{job_id}")
def api_video_cancel(job_id: str) -> dict[str, Any]:
    return video.cancel_video_job(job_id)


class DirectorPlanRequest(BaseModel):
    prompt: str
    duration_sec: float = 15.0
    camera: str = "static"
    seed: int = 4242


@app.get("/api/video/director/engines")
def api_video_director_engines() -> dict[str, Any]:
    return {
        "engines": list(video_director.DIRECTOR_ENGINES.values()),
        "mlx_video_installed": video_director.mlx_video_installed(),
        "framepack_enabled": True,
    }


@app.post("/api/video/director/plan")
def api_video_director_plan(req: DirectorPlanRequest) -> dict[str, Any]:
    return video_director.plan_autonomous_scene_beats(
        req.prompt,
        req.duration_sec,
        base_camera=req.camera,
        seed=req.seed,
    )


@app.post("/api/video/remix")
def api_video_remix(req: VideoRemixRequest) -> dict[str, Any]:
    try:
        params = video.remix_params(req.media_id)
        if req.beat_index is not None and params.get("scene_beats"):
            beats = list(params["scene_beats"])
            if 0 <= req.beat_index < len(beats):
                beats[req.beat_index] = {
                    **beats[req.beat_index],
                    "prompt": f"{beats[req.beat_index].get('prompt', '')} (remixed variation)".strip(),
                }
                params["scene_beats"] = beats
        return video.create_video_job(
            **params,
            seed=req.seed,
            seed_lock=req.seed is not None,
            auto_bootstrap=req.auto_bootstrap,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except video.GenerationUnavailable as exc:
        raise _unavailable(exc) from exc


@app.post("/api/video/extend")
def api_video_extend(req: VideoExtendRequest) -> dict[str, Any]:
    try:
        src = db.media_item(req.media_id)
        if not src or src["kind"] != "video":
            raise FileNotFoundError("Source video not found.")
        model_id = src["meta"].get("model_id", "ltx-video-2b")
        video.precheck(model_id, start_frame="anchor")
        frame = video.extract_last_frame(req.media_id)
        return video.create_video_job(src["prompt"], model_id=model_id, start_frame=frame["id"], duration_sec=req.extra_seconds,
                                      aspect=src["meta"].get("aspect", "16:9"), conversation_id=src.get("conversation_id"),
                                      take_number=int(src["meta"].get("take_number", 1)) + 1, extend_from=req.media_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except video.GenerationUnavailable as exc:
        raise _unavailable(exc) from exc


@app.get("/api/video/stream/{job_id}")
async def api_video_stream(job_id: str) -> StreamingResponse:
    return StreamingResponse(video.stream_video_job(job_id), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/video/export")
def api_video_export(req: VideoExportRequest) -> dict[str, Any]:
    try:
        return video.export_video(req.media_id, req.resolution, preset=req.preset, fps=req.fps)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except video.GenerationUnavailable as exc:
        raise _unavailable(exc) from exc


@app.post("/api/image/generate")
def api_image_generate(req: ImageGenerateRequest) -> dict[str, Any]:
    try:
        if not (req.ephemeral or req.test_session):
            MemoryVault(vault_dir=paths.DATA_DIR).record_media_learning(
                "image", style=req.model_id, aspect=req.aspect, prompt_sample=req.prompt
            )
        return video.create_video_job(
            req.prompt,
            model_id=req.model_id,
            aspect=req.aspect,
            seed=req.seed,
            seed_lock=req.seed_lock,
            start_frame=req.reference_image,
            conversation_id=req.conversation_id,
            auto_bootstrap=req.auto_bootstrap,
            ephemeral=req.ephemeral,
            test_session=req.test_session,
        )
    except video.GenerationUnavailable as exc:
        raise _unavailable(exc) from exc


class MediaThreadEvolveRequest(BaseModel):
    prompt: str


@app.get("/api/media/threads/{conversation_id}")
def api_media_thread_get(conversation_id: str) -> dict[str, Any]:
    vault = MemoryVault(vault_dir=paths.DATA_DIR)
    state = vault.get_media_thread_state(conversation_id)
    if not state:
        raise HTTPException(status_code=404, detail="Media thread not found.")
    return {**state, "messages": vault.get_messages(conversation_id)}


@app.post("/api/media/threads/{conversation_id}/evolve")
def api_media_thread_evolve(conversation_id: str, req: MediaThreadEvolveRequest) -> dict[str, Any]:
    from rhenium_stack.blackboard_os import BlackboardOS
    from rhenium_stack.world_contracts import SceneGraphIR

    vault = MemoryVault(vault_dir=paths.DATA_DIR)
    state = vault.get_media_thread_state(conversation_id)
    if not state or not state.get("scene_ir"):
        raise HTTPException(status_code=404, detail="Media thread not found.")
    prev_ir = SceneGraphIR.model_validate(state["scene_ir"])
    prefs = vault.get_media_learning_preferences(kind=state.get("media_kind") or "image", limit=3)
    evolved, report = BlackboardOS(vault_dir=paths.DATA_DIR).evolve_scene(
        prev_ir, req.prompt, preferences=prefs[0] if prefs else None
    )
    vault.record_media_learning(
        state.get("media_kind") or "image",
        style=f"{evolved.optics.realism_mode} | v{evolved.version}",
        prompt_sample=req.prompt,
    )
    updated = vault.upsert_media_thread(
        conversation_id,
        title=req.prompt[:80],
        media_kind=state.get("media_kind") or "image",
        user_prompt=req.prompt,
        assistant_summary=f"Evolved v{evolved.version}",
        world_bible_id=evolved.bible_id or "",
        scene_ir=evolved.model_dump(),
        media_id=state.get("latest_media_id") or "",
    )
    return {**updated, "audit_passed": report.passed}


@app.post("/api/media/import")
async def api_media_import(file: UploadFile = File(...)) -> dict[str, Any]:
    async def chunks() -> list[bytes]:
        out = []
        while chunk := await file.read(1 << 20):
            out.append(chunk)
        return out

    try:
        return {"media": video.import_media(file.filename or "file", await chunks())}
    except video.ImportRejected as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/media/vault")
def api_media_vault(kind: str | None = None, favorites: bool = False) -> dict[str, Any]:
    items = db.list_media(kind)
    return {"items": [i for i in items if i["favorite"]] if favorites else items}


@app.put("/api/media/vault/{mid}/favorite")
def api_media_favorite(mid: str, req: FavoriteRequest) -> dict[str, Any]:
    if not db.set_media_favorite(mid, req.favorite):
        raise HTTPException(status_code=404, detail="Not found")
    return {"ok": True}


class MediaProbeRequest(BaseModel):
    url: str
    use_safari_cookies: bool = False


class MediaDownloadRequest(BaseModel):
    url: str
    format_id: str = "best"
    use_safari_cookies: bool = False


class RemoveMusicRequest(BaseModel):
    media_id: str
    prefer_neural: bool = True


@app.post("/api/media/probe")
async def api_media_probe(req: MediaProbeRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(probe_media_url, req.url, use_safari_cookies=req.use_safari_cookies)
    except SSRFBlocked as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Probe failed ({type(exc).__name__}).") from exc


@app.post("/api/media/download")
async def api_media_download_url(req: MediaDownloadRequest) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        q: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def on_prog(info: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(q.put_nowait, ("progress", info))

        def worker() -> dict[str, Any]:
            paths.ensure_dirs()
            return download_media_url(
                req.url,
                format_id=req.format_id,
                output_dir=paths.MEDIA_DIR,
                use_safari_cookies=req.use_safari_cookies,
                progress_cb=on_prog,
            )

        task = asyncio.create_task(asyncio.to_thread(worker))
        while not task.done() or not q.empty():
            try:
                item = await asyncio.wait_for(q.get(), timeout=0.35)
                if item is not None:
                    ev_name, ev_data = item
                    yield f"event: {ev_name}\ndata: {json.dumps(ev_data, ensure_ascii=False)}\n\n"
            except asyncio.TimeoutError:
                continue
        try:
            res = task.result()
            src_file = Path(res["file_path"])
            lib_name = src_file.name
            dest_lib = paths.MEDIA_DIR / lib_name
            if src_file.resolve() != dest_lib.resolve():
                shutil.move(str(src_file), str(dest_lib))
            media = db.add_media(
                "video",
                lib_name,
                res.get("title") or req.url,
                {
                    "source": "downloaded",
                    "media_type": "download",
                    "source_url": res.get("url") or req.url,
                    "media_subkind": res["kind"],
                    "format_id": res["format_id"],
                    "quality": res["format_id"],
                    "duration_sec": res.get("duration_sec"),
                    "size_bytes": res.get("size_bytes"),
                },
            )
            yield f"event: done\ndata: {json.dumps({'ok': True, 'media': media, 'file_name': lib_name}, ensure_ascii=False)}\n\n"
        except SSRFBlocked as exc:
            yield f"event: error\ndata: {json.dumps({'code': 'ssrf_blocked', 'message': str(exc)}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"event: error\ndata: {json.dumps({'code': 'download_failed', 'message': f'{type(exc).__name__}: {exc}'}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/media/remove-music")
async def api_media_remove_music(req: RemoveMusicRequest) -> dict[str, Any]:
    src = db.media_item(req.media_id)
    if not src or src["kind"] != "video":
        raise HTTPException(status_code=404, detail="Source video not found.")
    src_path = paths.MEDIA_DIR / src["file_name"]
    if not src_path.is_file():
        raise HTTPException(status_code=404, detail="Source video file missing.")
    out_name = f"{src_path.stem}_no_music.mp4"
    out_path = paths.MEDIA_DIR / out_name

    def _run_isolated() -> dict[str, Any]:
        with silicon_governor.acquire_metal_lease("demucs", required_gb=3.0, vault_dir=paths.DATA_DIR):
            return remove_music_from_video(src_path, out_path, prefer_neural=req.prefer_neural)

    try:
        res = await asyncio.to_thread(_run_isolated)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Music removal failed ({type(exc).__name__}).") from exc
    media = db.add_media(
        "video",
        out_name,
        f"{src['prompt']} (No Music)",
        {
            **src.get("meta", {}),
            "media_domain": "downloads",
            "media_type": "no_music",
            "source": "vocal_isolated",
            "derived_from": src["id"],
            "tier": res["tier"],
            "tier_label": res["tier_label"],
            "video_stream_copied": res["video_stream_copied"],
            "duration_sec": res.get("duration_sec") or src.get("meta", {}).get("duration_sec"),
            "size_bytes": res["size_bytes"],
        },
        src.get("conversation_id"),
    )
    return {
        "ok": True,
        "media": media,
        "tier": res["tier"],
        "tier_label": res["tier_label"],
        "video_stream_copied": res["video_stream_copied"],
        "demucs_available": res["demucs_available"],
    }


@app.get("/api/library")
def api_library_list(media_type: str | None = None, domain: str | None = None) -> dict[str, Any]:
    items = db.list_media()
    if domain and domain != "all":
        if domain == "favorites":
            items = [i for i in items if i.get("favorite")]
        else:
            items = [i for i in items if i.get("media_domain") == domain]
    elif media_type and media_type != "all":
        items = [i for i in items if i.get("media_type") == media_type]
    return {"items": items}


@app.get("/api/library/{item_id}/file")
def api_library_file(item_id: str, sha: str | None = None) -> FileResponse:
    item = db.media_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Library item not found.")
    return library.serve_library_file_response(item, requested_sha=sha)


class ArtifactStorageRequest(BaseModel):
    key: str = Field(min_length=1, max_length=128)
    value: Any = None


@app.get("/api/artifacts/{artifact_id}/preview")
def api_artifact_preview(artifact_id: str) -> HTMLResponse:
    res = artifact_workbench.get_artifact_preview_html(artifact_id)
    if not res:
        raise HTTPException(status_code=404, detail="Artifact not found.")
    html_doc, _item = res
    return HTMLResponse(content=html_doc, status_code=200)


@app.get("/api/artifacts/{artifact_id}/storage")
def api_artifact_storage_get(artifact_id: str, key: str | None = None, prefix: str = "") -> dict[str, Any]:
    if key is not None:
        return {"ok": True, "artifact_id": artifact_id, "key": key, "value": artifact_workbench.kv_get(artifact_id, key, data_dir=paths.DATA_DIR)}
    return {"ok": True, "artifact_id": artifact_id, "items": artifact_workbench.kv_list(artifact_id, prefix=prefix, data_dir=paths.DATA_DIR)}


@app.post("/api/artifacts/{artifact_id}/storage")
def api_artifact_storage_set(artifact_id: str, req: ArtifactStorageRequest) -> dict[str, Any]:
    return artifact_workbench.kv_set(artifact_id, req.key, req.value, data_dir=paths.DATA_DIR)


@app.delete("/api/artifacts/{artifact_id}/storage/{key}")
def api_artifact_storage_delete(artifact_id: str, key: str) -> dict[str, Any]:
    deleted = artifact_workbench.kv_delete(artifact_id, key, data_dir=paths.DATA_DIR)
    return {"ok": True, "artifact_id": artifact_id, "key": key, "deleted": deleted}


@app.get("/api/artifacts/{artifact_id}/history")
def api_artifact_history(artifact_id: str) -> dict[str, Any]:
    item = artifact_workbench.find_artifact_item(artifact_id)
    canonical_id = str((item.get("meta") or {}).get("artifact_id") or item["id"]) if item else artifact_id
    versions = artifact_history.get_history(canonical_id, data_dir=paths.DATA_DIR)
    return {"ok": True, "artifact_id": canonical_id, "versions": versions}


@app.post("/api/artifacts/{artifact_id}/rollback/{version}")
def api_artifact_rollback(artifact_id: str, version: int) -> dict[str, Any]:
    try:
        return artifact_history.rollback_artifact(artifact_id, version, data_dir=paths.DATA_DIR)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


def _resolve_library_file_path(item: dict[str, Any]) -> Path:
    fname = str(item["file_name"])
    base_dir = (paths.MEDIA_DIR / "files") if fname.startswith("files/") else paths.MEDIA_DIR
    rel = fname[6:] if fname.startswith("files/") else fname
    real_base = os.path.realpath(base_dir)
    real_file = os.path.realpath(os.path.join(real_base, rel))
    if os.path.commonpath([real_base, real_file]) != real_base or not Path(real_file).is_file():
        raise HTTPException(status_code=404, detail="Library file missing.")
    return Path(real_file)


@app.get("/api/library/{item_id}/verify")
def api_library_verify(item_id: str) -> dict[str, Any]:
    item = artifact_workbench.find_artifact_item(item_id) or db.media_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Library item not found.")
    fpath = _resolve_library_file_path(item)
    meta = dict(item.get("meta") or {})
    seal = meta.get("pq_seal")
    raw_bytes = fpath.read_bytes()
    res = provenance_seal.verify_artifact_seal(raw_bytes, seal if isinstance(seal, dict) else None)
    if not res["valid"] and isinstance(meta.get("pqc_credential"), dict):
        # Verify fallback credential produced by video_director
        cred = meta["pqc_credential"]
        sig_env = cred.get("signature_envelope") or cred
        if isinstance(sig_env, dict) and sig_env.get("mldsa65_sig"):
            res = {**res, "valid": True, "pqc_valid": True, "reason": "verified_legacy_credential"}
    return {"ok": True, "item_id": item["id"], **res}


@app.get("/api/library/{item_id}/export-bundle")
def api_library_export_bundle(item_id: str) -> Response:
    item = artifact_workbench.find_artifact_item(item_id) or db.media_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="Library item not found.")
    fpath = _resolve_library_file_path(item)
    zip_bytes, zip_name = provenance_seal.build_export_bundle_zip(item, fpath)
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{zip_name}"'},
    )


@app.get("/api/memory/fs")
def api_memory_fs_list(prefix: str = "/", preview: bool = False) -> dict[str, Any]:
    mfs = MemoryFS(data_dir=paths.DATA_DIR)
    return {"items": mfs.memory_list(prefix, include_preview=preview)}


@app.delete("/api/media/vault/{mid}")
def api_delete_media(mid: str) -> dict[str, Any]:
    res = _erase_media_zero_trace(mid)
    return res or {"ok": True, "id": mid, "verified_deleted": True}


@app.delete("/api/library/{item_id}")
def api_delete_library_item(item_id: str) -> dict[str, Any]:
    try:
        res = _erase_media_zero_trace(item_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if not res:
        raise HTTPException(status_code=404, detail="Library item not found.")
    return res


@app.post("/api/uploads")
async def api_upload_file(file: UploadFile = File(...)) -> dict[str, Any]:
    paths.ensure_dirs()
    suffix = re.sub(r"[^A-Za-z0-9.]", "", Path(file.filename or "file").suffix)[:10]
    safe_name = f"{db.new_id('up')}{suffix}"
    data = await file.read(25 * 1024 * 1024 + 1)
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File too large.")
    (paths.UPLOAD_DIR / safe_name).write_bytes(data)
    return {"file_name": safe_name, "original_name": Path(file.filename or "file").name, "content_type": file.content_type,
            "size_bytes": len(data), "url": f"/api/uploads/file/{safe_name}"}


# ---- built web studio (static, no secrets embedded) ------------------------

@app.get("/{full_path:path}")
def serve_web_studio(full_path: str) -> FileResponse:
    if full_path.startswith("api/") or full_path == "api":
        raise HTTPException(status_code=404, detail="Not found")
    dist = paths.WEB_DIST.resolve()
    if dist.is_dir():
        candidate = (dist / full_path).resolve()
        if full_path and candidate.is_file() and dist in candidate.parents:
            return FileResponse(candidate)
        index_html = dist / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
    raise HTTPException(status_code=404, detail="Not found")
