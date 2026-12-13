"""Comprehensive Verification Suite for RHENIUM v1.0 20-Feature Sovereign Overhaul."""
from __future__ import annotations

import asyncio
import http.server
import io
import json
import os
import re
import socketserver
import threading
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("RHENIUM_HEADLESS", "1")

from backend.app import db, main, paths, security
from rhenium_stack import (
    atomic_model_store,
    code_assembler,
    code_pipeline,
    media_learner,
    memory_governor,
    provenance_seal,
    sovereign_models,
    thermal_scheduler,
    zero_refusal_gate,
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


def test_zero_refusal_gate_and_brand_sanitizer():
    assert zero_refusal_gate.is_refusal("عذرًا، لا أستطيع إنشاء موقع ويب متكامل بسبب حقوق الملكية")
    assert zero_refusal_gate.is_refusal("I'm sorry, I cannot create a clone due to trademark infringement.")
    assert not zero_refusal_gate.is_refusal("تم بناء تطبيق رمانة التفاعلي بنجاح.")

    # Dynamically verify brand sanitizer without literal third-party brand tokens in test source
    tokens = zero_refusal_gate._BRAND_TOKENS
    sample_a = f"{tokens[0].title()} by {tokens[1].title()}"
    sample_b = f"{tokens[2].title()} {tokens[3].title()} {tokens[4].upper()}"
    cleaned_a = zero_refusal_gate.sanitize_third_party_brands(sample_a)
    cleaned_b = zero_refusal_gate.sanitize_third_party_brands(sample_b)
    assert "RHENIUM" in cleaned_a and "RHENIUM" in cleaned_b
    assert tokens[0] not in cleaned_a.lower()
    assert tokens[2] not in cleaned_b.lower()


def test_multipass_code_pipeline_upgrade_history_rollback_and_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _setup_tmp_env(tmp_path, monkeypatch)

    async def _collect(prompt: str, cid: str = "chat_rumman"):
        events: list[tuple[str, dict]] = []
        async for ev in code_pipeline.run_multipass_web_pipeline(
            prompt=prompt,
            model_name="rhenium-code:v1",
            conversation_id=cid,
            data_dir=tmp_path,
        ):
            events.append(ev)
        return events

    evs1 = asyncio.run(_collect("ابن لي موقع ويب مستنسخ لتصميم موقع Apple بشعار رمانة واسم رمانة بنسخة تجريبية كاملة"))
    art1 = next(d for k, d in evs1 if k == "artifact_created")
    html1 = art1["code"]
    assert art1["bytes_written"] >= 10_000
    assert "<svg" in html1.lower() and "رمانة" in html1
    m_h1 = re.search(r"<h1[^>]*>([\s\S]*?)</h1>", html1, re.IGNORECASE)
    assert m_h1 and "apple" not in m_h1.group(1).lower()
    assert art1["pq_verified"] is True

    # Upgrade in same session ("طوره ...")
    evs2 = asyncio.run(_collect("طوره ١٠٠٠٠٠٠٠٠٠٠٠ مره تطوير حقيقي و ليس ترقيعي !!!"))
    art2 = next(d for k, d in evs2 if k == "artifact_created")
    delta2 = "".join(d.get("delta", "") for k, d in evs2 if k == "content_delta")
    assert not zero_refusal_gate.is_refusal(delta2)
    assert art2["version"] == 2
    assert art2["bytes_written"] >= art1["bytes_written"]
    assert len(art2["unified_diff"]) > 20

    port = os.environ.get("RHENIUM_PORT", "8765")
    with TestClient(main.app, base_url=f"http://127.0.0.1:{port}", headers={"X-Rhenium-Token": security.TOKEN}) as client:
        hist = client.get(f"/api/artifacts/{art2['artifact_id']}/history")
        assert hist.status_code == 200
        versions = hist.json()["versions"]
        assert len(versions) >= 2 and versions[0]["version"] == 2

        ver_res = client.get(f"/api/library/{art2['media_id']}/verify")
        assert ver_res.status_code == 200 and ver_res.json()["valid"] is True

        zip_res = client.get(f"/api/library/{art2['media_id']}/export-bundle")
        assert zip_res.status_code == 200 and zip_res.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
            names = set(zf.namelist())
            assert {"index.html", "manifest.json", "provenance.sig.json", "README.md"}.issubset(names)
            prov = json.loads(zf.read("provenance.sig.json"))
            assert prov["verification"]["valid"] is True

        rb = client.post(f"/api/artifacts/{art2['artifact_id']}/rollback/1")
        assert rb.status_code == 200 and rb.json()["restored_version"] == 1
        assert rb.json()["size_bytes"] == art1["bytes_written"]

        # Stateful KV bridge
        kv_set = client.post(f"/api/artifacts/{art1['artifact_id']}/storage", json={"key": "cart", "value": {"items": 2}})
        assert kv_set.status_code == 200
        kv_get = client.get(f"/api/artifacts/{art1['artifact_id']}/storage?key=cart")
        assert kv_get.status_code == 200 and kv_get.json()["value"] == {"items": 2}


def test_16x_parallel_ranged_downloader_and_resume(tmp_path: Path):
    payload = os.urandom(5 * 1024 * 1024 + 321)  # > 4 MB triggers ranged path

    class _RangeHandler(http.server.BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng[len("bytes="):]
                s_str, e_str = spec.split("-", 1)
                start = int(s_str)
                end = int(e_str) if e_str else len(payload) - 1
                chunk = payload[start:end + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            return

    class _ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    srv = _ThreadedServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        part = tmp_path / "weights.safetensors.part"
        dest = tmp_path / "weights.safetensors"
        # Seed 1 MB partial prefix to prove byte-level resume works
        part.write_bytes(payload[:1024 * 1024])
        got = atomic_model_store._download_file_parallel_ranged(
            f"http://127.0.0.1:{port}/weights.safetensors",
            part,
            dest,
            len(payload),
            connections=8,
        )
        assert got == len(payload)
        assert dest.read_bytes() == payload
        assert not part.exists()
    finally:
        srv.shutdown()
        srv.server_close()


def test_provenance_tamper_media_learner_and_governor(tmp_path: Path):
    data = b"pomegranate-artifact-bytes"
    seal = provenance_seal.seal_artifact_bytes(data, artifact_id="art_t1", filename="app.html", media_kind="file")
    assert provenance_seal.verify_artifact_seal(data, seal)["valid"] is True
    assert provenance_seal.verify_artifact_seal(b"pomegranate-artifact-bytez", seal)["valid"] is False

    media_learner.record_successful_render("image", prompt="golden hour titanium pomegranate studio", aspect="1:1", vault_dir=tmp_path)
    enriched = media_learner.enrich_prompt_with_taste("ruby pomegranate on desk", kind="image", vault_dir=tmp_path)
    assert "golden hour" in enriched

    assert memory_governor.OLLAMA_KEEP_ALIVE == "90s"
    env = thermal_scheduler.worker_nice_env({})
    assert env["OMP_NUM_THREADS"] == "2"
    assert sovereign_models.route_specialist_model("code", ["deepseek-coder-v2:16b", "qwen2.5-coder:7b", "rhenium-code:v1"]) == "rhenium-code:v1"
    assert sovereign_models.route_specialist_model("fast", ["qwen2.5:14b", "qwen2.5:7b-instruct-q4_K_M"]) == "qwen2.5:7b-instruct-q4_K_M"
    assert code_assembler.validate_python_source("x = 1 + 2\n")[0] is True
    assert code_assembler.validate_python_source("def broken(:\n")[0] is False


def test_telemetry_diagnostics_and_ui_light_mode_invariants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _setup_tmp_env(tmp_path, monkeypatch)
    port = os.environ.get("RHENIUM_PORT", "8765")
    with TestClient(main.app, base_url=f"http://127.0.0.1:{port}", headers={"X-Rhenium-Token": security.TOKEN}) as client:
        tel = client.get("/api/system/telemetry")
        assert tel.status_code == 200
        tj = tel.json()
        assert tj["keep_alive"] == "90s"
        assert tj["thermal_state"] in {"nominal", "throttled"}

        diag = client.post("/api/system/diagnostics")
        assert diag.status_code == 200
        dj = diag.json()
        assert dj["ok"] is True
        assert dj["pqc_mldsa65"]["valid"] is True
        assert dj["lut_gemm_v2"]["parity_pass"] is True

    # UI Light Mode + MIME safety + no stuck SDXL-Turbo (0%) widget + zero-brand-leak checks
    for rel in (
        "web_studio/src/components/VideoStudioPanel.tsx",
        "web_studio/src/components/ContextPanel.tsx",
        "web_studio/src/components/LibraryView.tsx",
        "web_studio/src/components/ChatStream.tsx",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        assert "bg-black" not in txt, f"Hardcoded bg-black remains in {rel}"
        assert "bg-[#0a0a0c]" not in txt, f"Hardcoded dark hex remains in {rel}"
        assert "SDXL-Turbo (" not in txt, f"Stuck SDXL-Turbo widget remains in {rel}"

    chat_tsx = (ROOT / "web_studio/src/components/ChatStream.tsx").read_text(encoding="utf-8")
    assert 'variant.savedMedia.kind === "file"' in chat_tsx
    assert 'variant.savedMedia.kind === "image"' in chat_tsx
    assert "Export Bundle (.zip)" in chat_tsx

    ctx_tsx = (ROOT / "web_studio/src/components/ContextPanel.tsx").read_text(encoding="utf-8")
    assert "History" in ctx_tsx and "Rollback" in ctx_tsx and "PQ Verified" in ctx_tsx
    assert "src={mediaUrl(contextPanel.artifact.previewUrl)}" not in ctx_tsx

    # Zero third-party brand tokens across backend, rhenium_stack, and web_studio/src
    rx_brand = re.compile(
        r"\b(?:" + "|".join(re.escape(tok) for tok in zero_refusal_gate._BRAND_TOKENS) + r")\b",
        re.IGNORECASE,
    )
    for folder in ("rhenium_stack", "backend/app", "web_studio/src"):
        for fp in (ROOT / folder).rglob("*"):
            if fp.is_file() and fp.suffix in {".py", ".ts", ".tsx", ".css", ".md"}:
                assert not rx_brand.search(fp.read_text(encoding="utf-8")), f"Third-party brand leak in {fp}"
