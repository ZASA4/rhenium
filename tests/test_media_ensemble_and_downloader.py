"""Offline-safe comprehensive tests for RHENIUM v1.0 media ensemble, bundled ffmpeg, interactive downloader, and zero-trace delete."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from backend.app import chat, db, paths, video
from rhenium_stack import cinema_video_stack, neural_image_ensemble
from rhenium_stack.ffmpeg_env import get_ffmpeg_bin, get_ffprobe_bin
from rhenium_stack.media_downloader import (
    parse_quality_selection,
    sanitize_media_filename,
)
from rhenium_stack.precision_gate import (
    clean_orphaned_punctuation,
    sanitize_title,
    strip_unrequested_cjk,
)
from rhenium_stack.vocal_isolator import remove_music_from_video


def test_ffmpeg_bin_resolves_under_stripped_gui_path(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    ff = get_ffmpeg_bin()
    fp = get_ffprobe_bin()
    assert ff is not None and Path(ff).is_file()
    if Path("/opt/homebrew/bin/ffprobe").is_file() or Path("/usr/local/bin/ffprobe").is_file():
        assert fp is not None and Path(fp).is_file()


def test_orphaned_punctuation_arabic_titles_and_qwen14b_preference():
    # Orphaned punctuation after CJK stripping collapsed cleanly while preserving Arabic word spaces
    cleaned = strip_unrequested_cjk("你好، ، السلام عليكم. . يا زيد \"\"", "مرحبا زيد")
    assert "، ،" not in cleaned
    assert ". ." not in cleaned
    assert '""' not in cleaned
    assert "السلام عليكم. يا زيد" in cleaned

    assert clean_orphaned_punctuation("مرحبا، ، يا عالم. .") == "مرحبا، يا عالم."

    # Latin gibberish title rejected when prompt is Arabic
    title = sanitize_title("odal jazbati", "حمل هذا الفيديو https://youtu.be/abc شرح كتاب التوحيد")
    assert title == "شرح كتاب التوحيد"

    # Qwen2.5-14B preferred over 7B in RHENIUM Auto
    installed = [
        {"id": "ollama:qwen2.5:7b-instruct-q4_K_M", "status": "live"},
        {"id": "ollama:qwen2.5:14b-instruct-q4_K_M", "status": "live"},
        {"id": "ollama:deepseek-coder-v2:16b", "status": "live"},
    ]
    mid, _label, _meta = chat.select_smart_model("اشرح لي هذا النص بالعربية", "rhenium:auto", installed)
    assert mid == "ollama:qwen2.5:14b-instruct-q4_K_M"


def test_interactive_chat_downloader_probes_saves_by_real_title_and_zero_trace_deletes(client, monkeypatch, data_dir: Path):
    import yt_dlp

    real_title = "الودعان ينسب ابن عمر للبدع"
    assert sanitize_media_filename(real_title, ".mp4") == f"{real_title}.mp4"
    assert parse_quality_selection("1080p") == "h:1080"
    assert parse_quality_selection("أعلى دقة") == "best"
    assert parse_quality_selection("صوت فقط") == "audio_m4a"

    class _FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            if download:
                out_file = Path(self.opts["outtmpl"].replace("%(ext)s", "mp4"))
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 128)
            return {
                "title": real_title,
                "duration": 64.0,
                "extractor_key": "YouTube",
                "formats": [
                    {"height": 1080, "vcodec": "avc1", "acodec": "none", "filesize": 40_000_000},
                    {"height": 360, "vcodec": "avc1", "acodec": "none", "filesize": 8_000_000},
                    {"vcodec": "none", "acodec": "mp4a", "filesize": 1_500_000},
                ],
            }

        def prepare_filename(self, _info):
            return self.opts["outtmpl"].replace("%(ext)s", "mp4")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYDL)
    monkeypatch.setattr("rhenium_stack.media_downloader._remux_safari_mp4", lambda src, dst: src)

    # Step A: User asks to download without specifying quality -> intercepts BEFORE Ollama, asks quality
    from rhenium_stack.memory_vault import MemoryVault
    MemoryVault(vault_dir=paths.DATA_DIR).clear_pending_download("conv_dl_1")
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"prompt": "حمل هذا الفيديو https://www.youtube.com/watch?v=dQw4w9WgXcQ", "conversation_id": "conv_dl_1"},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(resp.iter_text())
    assert "event: download_options" in body
    assert real_title in body
    assert "360p" in body and "1080p" in body
    assert body.index("360p") < body.index("1080p")

    # Step B: User replies with quality choice -> downloads & saves by sanitized real Arabic title
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"prompt": "1080p", "conversation_id": "conv_dl_1"},
    ) as resp2:
        assert resp2.status_code == 200
        body2 = "".join(resp2.iter_text())
    assert "event: media_saved" in body2
    assert f"{real_title}.mp4" in body2

    items = client.get("/api/media/vault").json()["items"]
    saved = next(i for i in items if i["file_name"] == f"{real_title}.mp4")
    disk_file = paths.MEDIA_DIR / saved["file_name"]
    assert disk_file.is_file()

    # Zero-Trace Delete via DELETE /api/library/{item_id}
    sidecar = disk_file.with_suffix(".jpg")
    sidecar.write_bytes(b"thumb")
    del_res = client.delete(f"/api/library/{saved['id']}")
    assert del_res.status_code == 200
    assert del_res.json()["verified_deleted"] is True
    assert not disk_file.exists()
    assert not sidecar.exists()
    assert db.media_item(saved["id"]) is None
    assert client.delete(f"/api/library/{saved['id']}").status_code == 404


def test_fake_text_grid_removed_and_neural_image_ensemble_routes_cleanly(tmp_path: Path):
    assert "rhenium-instant-canvas" not in video.EXTRA_ENGINES
    assert not hasattr(video, "_draw_editorial_card")
    assert not hasattr(video, "_render_instant_image")

    from PIL import Image

    calls: list[dict[str, object]] = []

    def _fake_backend(*, prompt, model_id, width, height, reference_image, out_path, **_kwargs):
        calls.append({"prompt": prompt, "model_id": model_id, "reference_image": reference_image})
        Image.new("RGB", (width, height), (28, 72, 110)).save(out_path, format="PNG")
        return out_path

    # 1. Text-to-Image Photorealistic
    out1 = tmp_path / "photo.png"
    res1 = neural_image_ensemble.generate_neural_image(
        prompt="صورة واقعية لصحراء العلا وقت الغروب",
        model_id="sdxl-turbo-local",
        weights_path=tmp_path,
        out_path=out1,
        aspect="16:9",
        backend_runner=_fake_backend,
    )
    assert res1["mode"] == "photorealistic" and out1.is_file()
    assert calls[-1]["reference_image"] is None

    # 2. Portrait Edit (Img2Img / InstructPix2Pix) with reference image
    ref = tmp_path / "selfie.png"
    Image.new("RGB", (256, 256), (160, 120, 100)).save(ref, format="PNG")
    out2 = tmp_path / "edited_portrait.png"
    res2 = neural_image_ensemble.generate_neural_image(
        prompt="رتب الشعر وأضف بدلة رسمية مناسبة لاجتماع عمل",
        model_id="instruct-pix2pix-local",
        weights_path=tmp_path,
        out_path=out2,
        aspect="1:1",
        reference_image=ref,
        backend_runner=_fake_backend,
    )
    assert res2["mode"] == "portrait_edit" and out2.is_file()
    assert calls[-1]["reference_image"] == ref

    # 3. YouTube Thumbnail with Arabic Typography Overlay on real neural image
    out3 = tmp_path / "yt_thumb.png"
    res3 = neural_image_ensemble.generate_neural_image(
        prompt='صورة مصغرة لليوتيوب مع نص "فتح الأندلس"',
        model_id="sdxl-turbo-local",
        weights_path=tmp_path,
        out_path=out3,
        aspect="16:9",
        backend_runner=_fake_backend,
    )
    assert res3["mode"] == "youtube_thumbnail"
    assert res3["overlay_text"] == "فتح الأندلس"
    assert out3.is_file() and out3.stat().st_size > 1000


def test_cinema_video_stack_and_vocal_isolator_ffprobe_verified(tmp_path: Path):
    ff = get_ffmpeg_bin()
    fp = get_ffprobe_bin()
    if not ff or not fp:
        pytest.skip("ffmpeg/ffprobe unavailable")

    from PIL import Image

    def _frame_gen(_prompt: str, w: int, h: int, _seed: int, png_path: Path) -> Path:
        Image.new("RGB", (w, h), (48, 84, 120)).save(png_path, format="PNG")
        return png_path

    out_mp4 = tmp_path / "فيلم_وثائقي.mp4"
    res = cinema_video_stack.render_cinema_video(
        prompt="تاريخ الدولة الأموية في الأندلس",
        out_path=out_mp4,
        duration_sec=3.0,
        aspect="16:9",
        fps=24,
        frame_generator=_frame_gen,
    )
    assert res["ok"] is True
    assert out_mp4.is_file()
    assert res["probe"]["codec_name"] == "h264"
    assert res["probe"]["audio_codec"] == "aac"
    assert 2.5 <= float(res["duration_sec"]) <= 3.5

    # Verify ffprobe directly
    p = subprocess.run(
        [fp, "-v", "error", "-show_entries", "stream=codec_name", "-of", "json", str(out_mp4)],
        capture_output=True, text=True, check=True,
    )
    codecs = [s["codec_name"] for s in json.loads(p.stdout)["streams"]]
    assert "h264" in codecs and "aac" in codecs

    # Verify vocal_isolator -c:v copy on the generated master
    no_music = tmp_path / "فيلم_وثائقي_no_music.mp4"
    iso = remove_music_from_video(out_mp4, no_music, prefer_neural=False)
    assert iso["ok"] is True
    assert iso["video_stream_copied"] is True
    assert no_music.is_file()
