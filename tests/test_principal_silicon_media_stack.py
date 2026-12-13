"""Principal Systems Architecture Verification Suite for RHENIUM v1.0."""
from __future__ import annotations

import http.server
import json
import os
import re
import socketserver
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("RHENIUM_HEADLESS", "1")

from backend.app import db, library, main, paths, security
from rhenium_stack import (
    cartographic_engine,
    cinema_video_stack,
    narrative_compiler,
    neural_image_ensemble,
    neural_tts,
    silicon_governor,
    vocal_isolator,
)

ROOT = Path(__file__).resolve().parents[1]


def _setup_tmp_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RHENIUM_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RHENIUM_VAULT_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paths, "MEDIA_DIR", tmp_path / "media_library")
    monkeypatch.setattr(paths, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(paths, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(paths, "EXPORT_DIR", tmp_path / "exports")
    monkeypatch.setattr(paths, "DB_PATH", tmp_path / "rhenium.db")
    paths.ensure_dirs()
    db.init_db()


def test_zero_macos_say_and_zero_dom_scraping_hacks():
    # Static check: zero macOS say / Siri voice usage anywhere in backend or rhenium_stack
    banned_say_re = re.compile(r"\b(?:say_bin|Majed|Maged|Laila|_detect_arabic_say_voice)\b|shutil\.which\(\s*['\"]say['\"]\s*\)")
    for folder in ("rhenium_stack", "backend/app"):
        for fp in (ROOT / folder).rglob("*.py"):
            txt = fp.read_text(encoding="utf-8")
            assert not banned_say_re.search(txt), f"Banned macOS say reference in {fp}"

    # Static check: zero querySelectorAll DOM scraping in Single-Owner Media FSM UI
    for rel in (
        "web_studio/src/lib/mediaSessionController.ts",
        "web_studio/src/components/VideoStudioPanel.tsx",
        "web_studio/src/components/LibraryView.tsx",
        "web_studio/src/store.ts",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "querySelectorAll" not in txt, f"Banned querySelectorAll hack in {rel}"

    ctrl_ts = (ROOT / "web_studio/src/lib/mediaSessionController.ts").read_text(encoding="utf-8")
    assert "registerMedia" in ctrl_ts and "unregisterMedia" in ctrl_ts and "claimPlayback" in ctrl_ts

    vsp_tsx = (ROOT / "web_studio/src/components/VideoStudioPanel.tsx").read_text(encoding="utf-8")
    assert "content_sha256" in vsp_tsx
    assert "isJobRunning" in vsp_tsx and "isImageMode" in vsp_tsx
    assert "bg-black" not in vsp_tsx and "bg-[#0a0a0c]" not in vsp_tsx


def test_architecture1_content_addressed_library_and_cwe22(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _setup_tmp_env(tmp_path, monkeypatch)
    sample = paths.MEDIA_DIR / "sample_clip.mp4"
    sample.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + os.urandom(256))
    expected_sha = library.compute_content_sha256(sample)
    assert len(expected_sha) == 12

    item = db.add_media("video", "sample_clip.mp4", "Sample", {"media_domain": "generated_video"})
    assert item["content_sha256"] == expected_sha
    assert f"?sha={expected_sha}" in item["url"]

    port = os.environ.get("RHENIUM_PORT", "8765")
    with TestClient(main.app, base_url=f"http://127.0.0.1:{port}", headers={"X-Rhenium-Token": security.TOKEN}) as client:
        r_ok = client.get(item["url"])
        assert r_ok.status_code == 200
        assert "immutable" in r_ok.headers.get("cache-control", "")
        assert expected_sha in r_ok.headers.get("etag", "")

        r_stale = client.get(f"/api/library/{item['id']}/file?sha=deadbeef0000")
        assert r_stale.status_code == 200
        assert "no-store" in r_stale.headers.get("cache-control", "")

    from fastapi import HTTPException

    with pytest.raises(HTTPException):
        library.resolve_library_file_path({"file_name": "../secret.mp4"})


def test_architecture2_narrative_compiler_anti_echo_and_entity_grounding():
    prompt = "قصة بناء الملوية في سامراء العباسية"
    spec = narrative_compiler.elevate_creative_spec(prompt, domain="video")
    assert "samarra" in " ".join(spec["anchors"]).lower()

    # Well-formed StoryGraph passes
    good_graph = narrative_compiler.compile_story_graph(prompt, duration_s=30.0)
    assert good_graph["verification"]["ok"] is True
    assert good_graph["verification"]["echo_ratio"] < 0.50
    assert good_graph["verification"]["entity_grounding_pass"] is True
    assert len(good_graph["scenes"]) >= 4

    # Echoed narration must fail verification
    echoed_graph = {
        "title_ar": prompt,
        "scenes": [
            {
                "beat": "hook",
                "narration_ar": "قصة بناء الملوية في سامراء العباسية الجميلة القديمة جداً في التاريخ",
                "key_entities": ["سامراء", "الملوية"],
                "visual_prompt_en": "Wide sunset shot of Samarra Malwiya spiral minaret in golden hour light",
                "engine": "neural_fast",
                "camera_motion": "zoom_in",
            },
            *good_graph["scenes"][1:],
        ],
    }
    bad_report = narrative_compiler.verify_story_graph(echoed_graph, prompt)
    assert bad_report["ok"] is False
    assert any("prompt_echo" in r for r in bad_report["reasons"])

    # Ungrounded visual prompt must fail verification
    ungrounded = {
        "title_ar": "سامراء",
        "scenes": [
            {
                **good_graph["scenes"][0],
                "key_entities": ["سامراء", "دجلة"],
                "visual_prompt_en": "Abstract neon cybernetic mountain landscape with purple mist",
            },
            *good_graph["scenes"][1:],
        ],
    }
    ug_report = narrative_compiler.verify_story_graph(ungrounded, prompt)
    assert ug_report["ok"] is False
    assert any("entity_ungrounded" in r for r in ug_report["reasons"])

    # Mocked Ollama returning echoed narration must raise StoryGraphVerificationError (ZERO silent fallback!)
    class _EchoHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"models": [{"name": "rhenium-chat:v1"}]}).encode())

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"message": {"content": json.dumps(echoed_graph, ensure_ascii=False)}}).encode())

        def log_message(self, *_args):
            return

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _Srv(("127.0.0.1", 0), _EchoHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with pytest.raises(narrative_compiler.StoryGraphVerificationError):
            narrative_compiler.compile_story_graph(
                prompt,
                duration_s=30.0,
                ollama_base=f"http://127.0.0.1:{srv.server_address[1]}",
                require_ollama=True,
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_architecture3_50m_cartography_v2_and_routing(tmp_path: Path):
    assert cartographic_engine.is_cartography_prompt("خريطة الخلافة العباسية والعراق وسامراء وبغداد والكوفة ودمشق") is True
    # Must NOT hijack YouTube thumbnail prompts
    assert cartographic_engine.is_cartography_prompt('صورة مصغرة لليوتيوب مع نص "فتح الأندلس"') is False

    out_png = tmp_path / "abbasid_map.png"
    res = cartographic_engine.render_historical_map(
        "خريطة الخلافة العباسية والعراق وسامراء وبغداد والكوفة ودمشق",
        out_png,
        width=1920,
        height=1080,
    )
    assert res["ok"] is True
    assert res["dataset"] == "natural_earth_50m"
    assert res["supersample_factor"] == 2
    assert res["width"] == 1920 and res["height"] == 1080
    assert res["overlap_count"] == 0
    assert res["land_polygons_drawn"] >= 5
    assert out_png.is_file() and out_png.stat().st_size > 100_000
    assert "بغداد" in res["placed_labels"] and "سامراء" in res["placed_labels"]

    # Image ensemble auto-routes maps without needing diffusion weights
    routed_png = tmp_path / "routed_map.png"
    ens_res = neural_image_ensemble.generate_neural_image(
        prompt="خريطة بلاد الشام ودمشق والقدس",
        model_id="sdxl-turbo-local",
        weights_path=tmp_path,
        out_path=routed_png,
        aspect="16:9",
    )
    assert ens_res["mode"] == "cartography" and routed_png.is_file()


def test_architecture4_neural_tts_arabic_normalization():
    cleaned = neural_tts.preprocess_arabic_for_tts("في عام ٨٤٨ هجرياً **بُنيت** سامراء عام 2026!")
    assert "*" not in cleaned
    assert "848" not in cleaned and "٨٤٨" not in cleaned
    assert "ثمانمئة" in cleaned
    assert "ألفان" in cleaned
    assert len(neural_tts.NARRATOR_VOICES) >= 4
    assert hasattr(cinema_video_stack, "_video_encode_args")


def test_architecture5_silicon_governor_metal_lease_and_free_ram(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _setup_tmp_env(tmp_path, monkeypatch)

    wm_high = silicon_governor.compute_dynamic_mps_watermark(12000.0, 18432.0, pressure_level=1, swap_used_mb=512.0)
    wm_warn = silicon_governor.compute_dynamic_mps_watermark(4000.0, 18432.0, pressure_level=2, swap_used_mb=5000.0)
    assert 0.35 <= wm_warn < wm_high <= 0.58

    with silicon_governor.acquire_metal_lease("diffusion", required_gb=6.5, vault_dir=tmp_path) as lease:
        assert lease["role"] == "diffusion"
        assert (tmp_path / silicon_governor.METAL_LOCK_FILENAME).is_file()
        assert 0.35 <= lease["mps_watermark_ratio"] <= 0.58

    # Demucs segment 5 invariant
    iso_src = Path(vocal_isolator.__file__).read_text(encoding="utf-8")
    assert '"--segment", "5"' in iso_src

    port = os.environ.get("RHENIUM_PORT", "8765")
    with TestClient(main.app, base_url=f"http://127.0.0.1:{port}", headers={"X-Rhenium-Token": security.TOKEN}) as client:
        res = client.post("/api/system/free-ram", json={"evict_ollama_only": False})
        assert res.status_code == 200
        body = res.json()
        assert body["ok"] is True
        tel = body["telemetry"]
        assert tel["keep_alive"] == "90s"
        assert tel["memory_pressure"] in {"normal", "warn", "critical"}
        assert "app_rss_mb" in tel and "mps_watermark_ratio" in tel
