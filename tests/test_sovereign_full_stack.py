"""Offline-deterministic full-stack verification for RHENIUM v1.0 Sovereign Completion Contract."""
from __future__ import annotations

import io
import struct
import time
import zipfile
import zlib
from pathlib import Path

import httpx
import pytest

from backend.app import db
from rhenium_stack.memory_vault import MemoryVault
from rhenium_stack.precision_gate import sanitize_title, strip_unrequested_cjk
from rhenium_stack.skills_and_evolution import (
    SkillsAndEvolutionEngine,
    ast_safety_check,
)
from rhenium_stack.web_and_file_ingestor import (
    SSRFBlocked,
    fetch_url_content,
    ingest_file,
    parse_youtube_timedtext,
    validate_public_url,
    web_search,
)


def _mini_png() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw = b"\x00\xff\x00\x00\x00\xff\x00\x00\x00\x00\xff\x00\xff\xff\xff"

    def ch(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", ihdr) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")


def _mini_docx(text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            f'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>',
        )
    return buf.getvalue()


def test_cjk_anti_bleed_and_db_title_cleanup(tmp_path: Path, data_dir: Path) -> None:
    assert strip_unrequested_cjk("见面交流 محادثة أولى", "مرحباً رينيوم") == "محادثة أولى"
    assert sanitize_title("见面交流 محادثة أولى", "مرحباً") == "محادثة أولى"
    # If user explicitly writes CJK, keep it
    assert strip_unrequested_cjk("你好世界", "你好") == "你好世界"

    # Seed a corrupted CJK conversation title in backend DB & verify cleanup
    db.upsert_conversation("chat_cjk_test", "见面交流 محادثة أولى", {"messages": [{"role": "user", "content": "اختبار العربية"}]})
    fixed = db.sanitize_corrupted_titles()
    assert fixed >= 1
    conv = db.get_conversation("chat_cjk_test")
    assert conv is not None
    assert "见面" not in conv["title"]
    assert "محادثة أولى" in conv["title"]

    # Also verify MemoryVault startup cleans CJK titles
    v = MemoryVault(vault_dir=tmp_path)
    c = v.create_conversation("见面交流 جلسة قديمة")
    v.add_message(c["id"], "user", "خطة المشروع")
    v2 = MemoryVault(vault_dir=tmp_path)
    titles = {x["id"]: x["title"] for x in v2.list_conversations()}
    assert "见面" not in titles[c["id"]]


def test_living_memory_skills_evolution_and_private_mode(tmp_path: Path) -> None:
    vault = MemoryVault(vault_dir=tmp_path)
    owner = vault.get_owner_profile()
    assert "Zaid Al-Hashimi" in owner["name"]

    # Layer 2 + Layer 3 learning & Correction Ledger
    vault.learn_from_turn("احفظ كأساس: التزم باللغة العربية الفصحى والسرية التامة")
    vault.learn_from_turn("تذكر أنني أفضل لغة بايثون لبناء الخدمات")
    vault.learn_from_turn("صحح: أفضل بايثون مع FastAPI بدلاً من Flask")
    active = vault.list_learned_memories(include_superseded=False)
    all_mems = vault.list_learned_memories(include_superseded=True)
    assert len(active) == 1
    assert "FastAPI" in active[0]["content"]
    assert len(all_mems) >= 2

    # Private Chat must produce ZERO disk writes
    before_cnt = len(all_mems)
    vault.learn_from_turn("تذكر سري: رقم سري 9999", private=True)
    assert len(vault.list_learned_memories(include_superseded=True)) == before_cnt

    # Skills + Level 1 Playbook + Level 2 Safe Self-Evolution
    evo = SkillsAndEvolutionEngine(vault_dir=tmp_path)
    res_c = evo.handle_skill_command("/skill create SecAudit: Check SSRF and shell=True in every PR.")
    assert res_c and res_c["action"] == "created"
    res_u = evo.handle_skill_command("/skill update secaudit: Check SSRF, CWE-22, and shell=True in every PR.")
    assert res_u and res_u["skill"]["version"] == 2
    matched = evo.match_skills("Please run SecAudit on my code")
    assert matched and matched[0]["slug"] == "secaudit"

    pb_upd = evo.auto_refine_from_turn("في ردودك مستقبلاً: اذكر المخرجات في نقاط موجزة")
    assert pb_upd and pb_upd["version"] >= 2

    # Safe Self-Evolution: AST blocks shell=True; valid patch requires confirm & supports rollback
    ws = tmp_path / "ws"
    ws.mkdir()
    target = ws / "module.py"
    target.write_text("def greet():\n    return 'v1'\n", encoding="utf-8")

    ok_bad, issues = ast_safety_check("import subprocess\nsubprocess.run('ls', shell=True)\n", "module.py")
    assert not ok_bad and "forbidden_kwarg:shell=True" in issues
    with pytest.raises(ValueError, match="AST safety check failed"):
        evo.propose_self_evolution("module.py", "import os\nos.system('id')\n", "unsafe", workspace_root=ws)

    prop = evo.propose_self_evolution("module.py", "def greet():\n    return 'v2'\n", "upgrade greeting", workspace_root=ws)
    assert prop["status"] == "pending_confirmation"
    assert "v1" in target.read_text(encoding="utf-8")  # NOT written until confirmed

    evo.confirm_self_evolution(prop["id"], confirmed=True)
    assert "v2" in target.read_text(encoding="utf-8")
    evo.rollback_self_evolution(prop["id"])
    assert "v1" in target.read_text(encoding="utf-8")

    # Simulate Cmd+Q WAL checkpoint & reopen persistence
    vault.checkpoint_and_close()
    reopened_vault = MemoryVault(vault_dir=tmp_path)
    reopened_evo = SkillsAndEvolutionEngine(vault_dir=tmp_path)
    ctx, _ = reopened_vault.build_memory_context_block("FastAPI")
    assert "FastAPI" in ctx
    assert len(reopened_evo.match_skills("SecAudit")) == 1


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://127.0.0.1:8420",
        "http://169.254.169.254/latest/meta-data",
        "http://192.168.0.1/admin",
        "http://10.0.0.5/",
        "file:///etc/passwd",
        "http://localhost:8000",
    ],
)
def test_ssrf_guard_blocks_internal_targets(bad_url: str) -> None:
    with pytest.raises(SSRFBlocked):
        validate_public_url(bad_url)


async def test_web_search_youtube_x_and_article_mocked() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "lite.duckduckgo.com" in u:
            html_body = '<a class="result__a" href="https://example.org/rhenium">RHENIUM Local Engine</a><a class="result__snippet">Sovereign M3 Pro engine.</a>'
            return httpx.Response(200, text=html_body)
        if "wikipedia.org" in u:
            return httpx.Response(200, json={"title": "Rhenium", "extract": "Rhenium is a chemical element.", "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Rhenium"}}})
        if "youtube.com/oembed" in u:
            return httpx.Response(200, json={"title": "M3 Pro Demo", "author_name": "Rhenium Lab"})
        if "youtube.com/watch" in u:
            return httpx.Response(200, text='"captionTracks":[{"baseUrl":"https://video.example.com/timedtext?v=abc"}]')
        if "timedtext" in u:
            return httpx.Response(200, text="<transcript><text>Welcome to RHENIUM.</text><text>Running locally.</text></transcript>")
        if "publish.twitter.com/oembed" in u:
            return httpx.Response(200, json={"author_name": "Zaid", "html": "<blockquote><p>RHENIUM v1.0 ships locally!</p></blockquote>"})
        if "example.com/article" in u:
            return httpx.Response(200, text="<html><head><title>Article Title</title><script>alert(1)</script></head><body><main><p>Clean body text here.</p></main></body></html>")
        if "example.com/walled" in u:
            return httpx.Response(403, text="Forbidden")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    sr = await web_search("rhenium", transport=transport)
    assert len(sr["results"]) >= 1
    assert "<untrusted_external_source" in sr["wrapped_context"]

    yt = await fetch_url_content("https://www.youtube.com/watch?v=abc", transport=transport)
    assert yt["captions_available"] is True
    assert "Welcome to RHENIUM" in yt["transcript"]
    assert "<untrusted_external_source" in yt["wrapped_context"]

    xp = await fetch_url_content("https://x.com/zaid/status/123", transport=transport)
    assert xp["author"] == "Zaid"
    assert "ships locally" in xp["text"]

    art = await fetch_url_content("https://example.com/article", transport=transport)
    assert art["title"] == "Article Title"
    assert "alert(1)" not in art["text"]

    walled = await fetch_url_content("https://example.com/walled", transport=transport)
    assert walled["login_walled"] is True
    assert "Welcome" in parse_youtube_timedtext("<transcript><text>Welcome</text></transcript>")


def test_file_code_docx_and_image_ingestion(client) -> None:
    py_ing = ingest_file("app.py", b"def hello():\n    return 42\n")
    assert py_ing["kind"] == "text" and py_ing["lines"] == 2
    assert "<untrusted_external_source" in py_ing["wrapped_context"]

    docx_ing = ingest_file("spec.docx", _mini_docx("Sovereign Spec Content"))
    assert docx_ing["kind"] == "docx" and "Sovereign Spec Content" in docx_ing["text"]

    png_ing = ingest_file("frame.png", _mini_png())
    assert png_ing["kind"] == "image" and png_ing["width"] == 2 and png_ing["height"] == 2

    # Upload via live FastAPI /api/ingest/file
    r = client.post("/api/ingest/file", files={"file": ("hello.py", b"print('ok')\n", "text/x-python")})
    assert r.status_code == 200
    assert r.json()["ingested"]["kind"] == "text"


def test_direct_text_to_video_and_image_without_import(client, data_dir: Path, monkeypatch, tmp_path: Path) -> None:
    from backend.app import video

    monkeypatch.setattr(video, "weights_root", lambda: tmp_path / "weights")
    wdir = video.weights_dir("sdxl-turbo-local")
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / video.MARKER).write_text('{"license":"openrail","repo":"stabilityai/sdxl-turbo"}', encoding="utf-8")

    def _fake_runner(*, width, height, out_path, **_kwargs):
        from PIL import Image

        Image.new("RGB", (width, height), (42, 95, 130)).save(out_path, format="PNG")
        return out_path

    monkeypatch.setattr("rhenium_stack.neural_image_ensemble._run_diffusers_image", _fake_runner)
    monkeypatch.setattr("rhenium_stack.neural_image_ensemble.mflux_available", lambda: False)
    monkeypatch.setattr("backend.app.video.runtime_available", lambda: True)

    # Direct Text-to-Video with rhenium-cinema-stack (NO imported media!)
    vr = client.post("/api/video/generate", json={"prompt": "Golden desert sunrise over Riyadh", "model_id": "rhenium-cinema-stack", "duration_sec": 2.0, "aspect": "16:9"})
    assert vr.status_code == 200
    job_id = vr.json()["job_id"]
    with client.stream("GET", f"/api/video/stream/{job_id}") as stream:
        body = "".join(stream.iter_text())
    assert "event: done" in body

    # Direct Text-to-Image with sdxl-turbo-local (real neural pipeline)
    ir = client.post("/api/image/generate", json={"prompt": "Minimalist geometric badge", "model_id": "sdxl-turbo-local", "aspect": "1:1", "auto_bootstrap": False})
    assert ir.status_code == 200
    ijob = ir.json()["job_id"]
    with client.stream("GET", f"/api/video/stream/{ijob}") as stream:
        ibody = "".join(stream.iter_text())
    assert "event: done" in ibody

    vault_items = client.get("/api/media/vault").json()["items"]
    vid_item = next(i for i in vault_items if i["kind"] == "video")
    img_item = next(i for i in vault_items if i["kind"] == "image")
    assert vid_item["file_name"].endswith(".mp4")
    assert img_item["file_name"].endswith(".png")
    assert vid_item["meta"]["tier_label"] == "RHENIUM Cinema Stack"
    assert (data_dir / "media_library" / vid_item["file_name"]).stat().st_size > 0
    assert (data_dir / "media_library" / img_item["file_name"]).stat().st_size > 0

    # Verify Instant media survives init_db() / restart (not purged by purge_procedural_media)
    db.init_db()
    assert len(client.get("/api/media/vault").json()["items"]) >= 2

    # Verify precision gate headers on /api/chat/stream
    with client.stream("POST", "/api/chat/stream", json={"prompt": "/skills", "incognito": False}) as cs:
        assert cs.headers.get("x-rhenium-verify") == "VERIFIED"
        assert cs.headers.get("x-rhenium-integrity")
        chat_body = "".join(cs.iter_text())
    assert "Persistent Skills" in chat_body
    time.sleep(0.01)
