"""RHENIUM v1.0 — FastAPI Local Backend (127.0.0.1:8765)."""
from __future__ import annotations

import json
import shutil
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import chat, db, labs, models, paths, self_edit, system, video


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    paths.ensure_dirs()
    db.init_db()
    yield


app = FastAPI(title="RHENIUM v1.0 Local Engine", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Request Schemas -----------------------------------------------------

class ConversationUpsert(BaseModel):
    id: str | None = None
    title: str = "New Chat"
    pinned: bool = False
    tree: dict[str, Any] = {}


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


class VideoGenerateRequest(BaseModel):
    prompt: str
    model_id: str = "ltx-video-2b"
    aspect: str = "16:9"
    camera: str = "static"
    anchor_image: str | None = None
    duration_sec: float = 4.0
    conversation_id: str | None = None
    take_number: int = 1


class VideoExtendRequest(BaseModel):
    media_id: str
    extra_seconds: float = 3.0


class VideoExportRequest(BaseModel):
    media_id: str
    resolution: str = "720p"


class ImageGenerateRequest(BaseModel):
    prompt: str
    model_id: str = "flux-1-schnell-local"
    aspect: str = "1:1"
    conversation_id: str | None = None


class PromptCompilerRequest(BaseModel):
    prompt: str


class PrivacyAuditRequest(BaseModel):
    query: str = ""
    target_path: str = ""


class RepoXRayRequest(BaseModel):
    subpath: str = ""
    custom_root: str = ""


class AgentAutopsyRequest(BaseModel):
    conversation_id: str | None = None


class ModelDiffRequest(BaseModel):
    prompt: str
    model_a: str = ""
    model_b: str = ""


class SelfEditApplyRequest(BaseModel):
    relative_path: str
    content: str
    reason: str = "UI self-edit"
    auto_heal: bool = True


class QuarantineFileRequest(BaseModel):
    relative_path: str


# ---- Health, Telemetry & Models ------------------------------------------

@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"ok": True, "name": "RHENIUM v1.0", "version": "1.0.0"}


@app.get("/api/system/telemetry")
def api_telemetry() -> dict[str, Any]:
    return system.telemetry()


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    return models.list_all_models()


# ---- Conversations -------------------------------------------------------

@app.get("/api/conversations")
def api_list_conversations() -> dict[str, Any]:
    return {"conversations": db.list_conversations()}


@app.get("/api/conversations/{cid}")
def api_get_conversation(cid: str) -> dict[str, Any]:
    conv = db.get_conversation(cid)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return conv


@app.post("/api/conversations")
def api_create_conversation(req: ConversationUpsert) -> dict[str, Any]:
    cid = req.id or db.new_id("chat")
    return db.upsert_conversation(cid, req.title, req.tree, req.pinned)


@app.put("/api/conversations/{cid}")
def api_update_conversation(cid: str, req: ConversationUpsert) -> dict[str, Any]:
    return db.upsert_conversation(cid, req.title, req.tree, req.pinned)


@app.delete("/api/conversations/{cid}")
def api_delete_conversation(cid: str) -> dict[str, Any]:
    db.delete_conversation(cid)
    return {"ok": True, "id": cid}


# ---- Skills, Memory & Preferences ----------------------------------------

@app.get("/api/skills")
def api_list_skills() -> dict[str, Any]:
    return {"skills": db.list_skills()}


@app.post("/api/skills")
def api_upsert_skill(req: SkillUpsert) -> dict[str, Any]:
    return db.upsert_skill(req.id, req.name, req.instruction, req.enabled)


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


# ---- Chat SSE Stream -----------------------------------------------------

@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatStreamRequest) -> StreamingResponse:
    return StreamingResponse(
        chat.stream_chat_events(req.model_dump()),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


# ---- Video Studio, Image & Media Vault -----------------------------------

@app.post("/api/video/generate")
def api_video_generate(req: VideoGenerateRequest) -> dict[str, Any]:
    return video.create_video_job(
        prompt=req.prompt,
        model_id=req.model_id,
        aspect=req.aspect,
        camera=req.camera,
        anchor_image=req.anchor_image,
        duration_sec=req.duration_sec,
        conversation_id=req.conversation_id,
        take_number=req.take_number,
    )


@app.get("/api/video/stream/{job_id}")
async def api_video_stream(job_id: str) -> StreamingResponse:
    return StreamingResponse(
        video.stream_video_job(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@app.post("/api/video/extend")
def api_video_extend(req: VideoExtendRequest) -> dict[str, Any]:
    try:
        return {"media": video.extend_video(req.media_id, req.extra_seconds)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/video/export")
def api_video_export(req: VideoExportRequest) -> dict[str, Any]:
    try:
        return video.export_video(req.media_id, req.resolution)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/image/generate")
def api_image_generate(req: ImageGenerateRequest) -> dict[str, Any]:
    return {"media": video.generate_image(req.prompt, req.model_id, req.aspect, req.conversation_id)}


@app.get("/api/media/vault")
def api_media_vault(kind: str | None = None) -> dict[str, Any]:
    return {"items": db.list_media(kind)}


@app.delete("/api/media/vault/{mid}")
def api_delete_media(mid: str) -> dict[str, Any]:
    item = db.media_item(mid)
    if item:
        fpath = paths.MEDIA_DIR / item["file_name"]
        if fpath.exists():
            paths.QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.move(str(fpath), str(paths.QUARANTINE_DIR / f"media_{item['file_name']}"))
        db.delete_media(mid)
    return {"ok": True, "id": mid}


@app.post("/api/uploads")
async def api_upload_file(file: UploadFile = File(...)) -> dict[str, Any]:
    paths.ensure_dirs()
    safe_name = f"{db.new_id('up')}_{Path(file.filename or 'file').name}"
    dest = paths.UPLOAD_DIR / safe_name
    data = await file.read()
    dest.write_bytes(data)
    return {
        "file_name": safe_name,
        "original_name": file.filename,
        "content_type": file.content_type,
        "size_bytes": len(data),
        "url": f"/uploads/{safe_name}",
    }


# ---- Engineering Labs ----------------------------------------------------

@app.post("/api/labs/repo-xray")
def api_lab_repo_xray(req: RepoXRayRequest) -> dict[str, Any]:
    return labs.run_repo_xray(req.subpath, req.custom_root)


@app.post("/api/labs/prompt-compiler")
def api_lab_prompt_compiler(req: PromptCompilerRequest) -> dict[str, Any]:
    return labs.run_prompt_compiler(req.prompt)


@app.post("/api/labs/privacy-audit")
def api_lab_privacy_audit(req: PrivacyAuditRequest) -> dict[str, Any]:
    return labs.run_privacy_audit(req.query, req.target_path)


@app.post("/api/labs/agent-autopsy")
def api_lab_agent_autopsy(req: AgentAutopsyRequest) -> dict[str, Any]:
    return labs.run_agent_autopsy(req.conversation_id)


@app.post("/api/labs/model-diff")
def api_lab_model_diff(req: ModelDiffRequest) -> dict[str, Any]:
    return labs.run_model_diff(req.prompt, req.model_a, req.model_b)


# ---- Self-Edit Architecture Map & 5x APFS Replicas -----------------------

@app.get("/api/self-edit/doctor")
def api_self_edit_doctor() -> dict[str, Any]:
    return self_edit.run_doctor()


@app.get("/api/self-edit/topology")
def api_self_edit_topology() -> dict[str, Any]:
    return self_edit.get_architecture_topology()


@app.get("/api/self-edit/file")
def api_self_edit_file(path: str) -> dict[str, Any]:
    try:
        return self_edit.read_workspace_file(path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/self-edit/apply")
def api_self_edit_apply(req: SelfEditApplyRequest) -> dict[str, Any]:
    try:
        return self_edit.apply_safe_edit(req.relative_path, req.content, req.reason, req.auto_heal)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/self-edit/quarantine")
def api_self_edit_quarantine(req: QuarantineFileRequest) -> dict[str, Any]:
    try:
        return self_edit.quarantine_workspace_file(req.relative_path)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/replicas")
def api_replicas() -> dict[str, Any]:
    return {"slots": system.replica_status()}


@app.get("/api/replicas/diff")
def api_replicas_diff() -> dict[str, Any]:
    return self_edit.diff_vs_golden_master()


@app.post("/api/replicas/{action}")
def api_replicas_action(action: str) -> dict[str, Any]:
    try:
        return system.run_replica_command(action)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---- Core Engine & Block 2 Hardware Benchmarks ---------------------------

@app.get("/api/core/benchmarks")
def api_core_benchmarks() -> dict[str, Any]:
    res_path = paths.WORKSPACE_ROOT / "benchmarks" / "results" / "block2_m3_pro.json"
    md_path = paths.WORKSPACE_ROOT / "benchmarks" / "results" / "BLOCK2_M3_PRO_REPORT.md"
    bin_path = paths.WORKSPACE_ROOT / "build" / "block2_rhen_core_bench"
    if not res_path.is_file():
        return {
            "available": False,
            "binary_built": bin_path.is_file(),
            "message": "Block 2 hardware benchmark has not been executed yet.",
            "data": None,
            "report_markdown": None,
        }
    return {
        "available": True,
        "binary_built": bin_path.is_file(),
        "data": json.loads(res_path.read_text(encoding="utf-8")),
        "report_markdown": md_path.read_text(encoding="utf-8") if md_path.is_file() else None,
    }


@app.post("/api/core/benchmarks/run")
def api_core_benchmarks_run() -> dict[str, Any]:
    bin_path = paths.WORKSPACE_ROOT / "build" / "block2_rhen_core_bench"
    if not bin_path.is_file():
        raise HTTPException(status_code=404, detail="build/block2_rhen_core_bench binary not built yet.")
    proc = subprocess.run([str(bin_path)], cwd=paths.WORKSPACE_ROOT, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise HTTPException(status_code=500, detail=(proc.stdout + proc.stderr)[-2000:])
    return api_core_benchmarks()


# ---- Static Media, Exports & Built Web Studio ----------------------------

paths.ensure_dirs()
app.mount("/media", StaticFiles(directory=str(paths.MEDIA_DIR)), name="media")
app.mount("/exports", StaticFiles(directory=str(paths.EXPORT_DIR)), name="exports")
app.mount("/uploads", StaticFiles(directory=str(paths.UPLOAD_DIR)), name="uploads")


@app.get("/{full_path:path}")
def serve_web_studio(full_path: str) -> FileResponse:
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API endpoint not found")
    dist = paths.WEB_DIST
    if dist.is_dir():
        candidate = (dist / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(dist.resolve())):
            return FileResponse(candidate)
        index_html = dist / "index.html"
        if index_html.is_file():
            return FileResponse(index_html)
    raise HTTPException(status_code=404, detail="RHENIUM Web Studio build not found. Run npm run build in web_studio/.")
