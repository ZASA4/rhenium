"""Deterministic tests for RHENIUM v1.0 Model Hub, Zero-Fail Downloader & In-App Library Gallery."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import chat, db, paths, video
from rhenium_stack.media_downloader import (
    extract_clean_urls,
    normalize_arabic_numerals,
    parse_quality_selection,
    sanitize_media_url,
    sort_qualities_smallest_to_largest,
)
from rhenium_stack.memory_vault import MemoryVault


def test_url_sanitization_and_arabic_extraction():
    raw = "[https://youtu.be/O9hcGdxMGUa]حمل هذا الفيديو"
    urls = extract_clean_urls(raw)
    assert urls == ["https://youtu.be/O9hcGdxMGUa"]
    assert sanitize_media_url(" (https://youtu.be/O9hcGdxMGUa)؟ ") == "https://youtu.be/O9hcGdxMGUa"


def test_storyboard_and_junk_formats_filtered():
    raw_formats = [
        {"format_id": "sb0", "ext": "mhtml", "format_note": "storyboard", "vcodec": "none", "height": 45},
        {"format_id": "sb1", "ext": "mhtml", "format": "27p storyboard", "vcodec": "images", "height": 27},
        {"format_id": "thumb", "ext": "mp4", "vcodec": "h264", "height": 90},
        {"format_id": "18", "ext": "mp4", "vcodec": "avc1", "acodec": "mp4a", "height": 360, "filesize": 5_000_000},
        {"format_id": "137", "ext": "mp4", "vcodec": "avc1", "acodec": "none", "height": 1080, "filesize": 20_000_000},
        {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a", "filesize": 2_000_000},
    ]
    ladder = sort_qualities_smallest_to_largest(raw_formats, duration_sec=60.0)
    heights = [q["height"] for q in ladder if q["kind"] == "video" and q["format_id"].startswith("h:")]
    assert heights == [360, 1080]
    assert all("storyboard" not in q["label"].lower() for q in ladder)


def test_arabic_numerals_and_persistent_pending_download(data_dir: Path, monkeypatch):
    paths.ensure_dirs()
    db.init_db()

    assert normalize_arabic_numerals("٢٤٠!!") == "240!!"
    assert parse_quality_selection("٢٤٠!!") == "h:240"
    assert parse_quality_selection("١٠٨٠") == "h:1080"

    vault = MemoryVault(vault_dir=data_dir)
    vault.set_pending_download(
        "conv-ar-1",
        "https://youtu.be/O9hcGdxMGUa",
        "اختبار الفيديو",
        [{"format_id": "h:240", "label": "240p", "height": 240, "kind": "video"}],
        arabic=True,
    )
    # Re-open vault from disk to verify persistence across reloads
    vault2 = MemoryVault(vault_dir=data_dir)
    pending = vault2.get_pending_download("conv-ar-1")
    assert pending is not None
    assert pending["url"] == "https://youtu.be/O9hcGdxMGUa"
    assert pending["arabic"] is True

    called_ollama = {"yes": False}

    async def _fail_if_ollama(*_a, **_kw):
        called_ollama["yes"] = True
        raise AssertionError("Ollama must NOT be called for deterministic quality reply")

    def _fake_download(url: str, *, format_id: str = "best", output_dir: Path | None = None, **_kw):
        out = (output_dir or paths.MEDIA_DIR) / "Test Arabic Video.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 256)
        return {
            "ok": True,
            "url": url,
            "title": "Test Arabic Video",
            "duration_sec": 12.0,
            "file_path": str(out),
            "file_name": out.name,
            "kind": "video",
            "format_id": format_id,
            "size_bytes": out.stat().st_size,
        }

    monkeypatch.setattr(chat, "_stream_ollama_live", _fail_if_ollama)
    monkeypatch.setattr(chat, "download_media_url", _fake_download)

    async def _collect():
        events = []
        async for ev in chat.stream_chat_events({"prompt": "٢٤٠!!", "conversation_id": "conv-ar-1"}):
            events.append(ev)
        return "".join(events)

    streamed = asyncio.run(_collect())
    assert called_ollama["yes"] is False
    assert "event: media_saved" in streamed
    assert vault2.get_pending_download("conv-ar-1") is None
    items = db.list_media()
    saved = next(i for i in items if i["file_name"] == "Test Arabic Video.mp4")
    assert saved["media_type"] == "download"
    assert saved["meta"]["quality"] == "h:240"
    # Clean up test media row & file
    (paths.MEDIA_DIR / saved["file_name"]).unlink(missing_ok=True)
    db.delete_media(saved["id"])


def test_library_range_playback_and_zero_trace_delete(client: TestClient, data_dir: Path):
    paths.ensure_dirs()
    sample = paths.MEDIA_DIR / "Range Sample.mp4"
    sample.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"ABCD" * 64)
    sidecar = sample.with_suffix(".jpg")
    sidecar.write_bytes(b"\xff\xd8\xff\xe0")

    med = db.add_media(
        "video",
        sample.name,
        "Range Sample",
        {"source": "downloaded", "media_type": "download", "size_bytes": sample.stat().st_size},
    )

    lib_res = client.get("/api/library")
    assert lib_res.status_code == 200
    assert any(i["id"] == med["id"] for i in lib_res.json()["items"])

    range_res = client.get(
        f"/api/library/{med['id']}/file",
        headers={"Range": "bytes=0-15"},
    )
    assert range_res.status_code in (200, 206)
    assert len(range_res.content) in (16, sample.stat().st_size)
    assert range_res.headers.get("accept-ranges") == "bytes"

    del_res = client.delete(f"/api/library/{med['id']}")
    assert del_res.status_code == 200
    assert del_res.json()["verified_deleted"] is True

    gone_res = client.get(f"/api/library/{med['id']}/file")
    assert gone_res.status_code == 404

    assert not sample.exists()
    assert not sidecar.exists()
    assert db.media_item(med["id"]) is None


def test_model_registry_filters_onnx_and_cancel_clears_lock(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path / "weights")

    sdxl = video._get_spec("sdxl-turbo-local")
    flux = video._get_spec("flux-1-schnell-local")
    pix2pix = video._get_spec("instruct-pix2pix-local")
    demucs = video._get_spec("htdemucs-vocal")
    cinema = video._get_spec("rhenium-cinema-stack")

    assert all(s is not None for s in (sdxl, flux, pix2pix, demucs, cinema))
    assert sdxl is not None
    assert video._matches_patterns("onnx/model.onnx", sdxl) is False
    assert video._matches_patterns("unet/diffusion_pytorch_model.safetensors", sdxl) is False
    assert video._matches_patterns("unet/diffusion_pytorch_model.fp16.safetensors", sdxl) is True
    assert video._matches_patterns("model_index.json", sdxl) is True

    assert demucs is not None
    assert demucs["direct_url"].startswith("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/")
    assert flux is not None
    assert flux["repo"] == "dhairyashil/FLUX.1-schnell-mflux-4bit"

    # Simulate stuck download lock + .part/.onnx debris and verify real cancel clears both
    wdir = video.weights_dir("sdxl-turbo-local")
    wdir.mkdir(parents=True, exist_ok=True)
    part_f = wdir / "unet.fp16.safetensors.part"
    onnx_f = wdir / "model.onnx"
    part_f.write_bytes(b"partial")
    onnx_f.write_bytes(b"bloated")
    video._DOWNLOADING.add("sdxl-turbo-local")
    cancel_res = video.cancel_download("sdxl-turbo-local")
    assert cancel_res["ok"] is True
    assert cancel_res["cancelled"] is True
    assert "sdxl-turbo-local" not in video._DOWNLOADING
    assert not part_f.exists()
    assert not onnx_f.exists()

    # Verify cinema stack is downloadable (never returns unknown_model)
    async def _probe_cinema():
        evts = []
        (wdir / video.MARKER).write_text(json.dumps({"ok": True}))
        async for ev in video.download_weights("rhenium-cinema-stack"):
            evts.append(ev)
        return "".join(evts)

    out = asyncio.run(_probe_cinema())
    assert "unknown_model" not in out
    assert "event: done" in out
