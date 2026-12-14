"""Offline-deterministic tests for Arabic stream spacing, H.264 video/image engines, model downloads, yt-dlp downloader & vocal isolator."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from backend.app import paths, video
from rhenium_stack.media_downloader import (
    SSRFBlocked,
    download_media_url,
    probe_media_url,
    sort_qualities_smallest_to_largest,
)
from rhenium_stack.precision_gate import clean_arabic_latin_bleed, strip_unrequested_cjk
from rhenium_stack.vocal_isolator import remove_music_from_video

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg/ffprobe not installed")


def test_arabic_streaming_preserves_every_space_and_fixes_latin_bleed():
    chunks = ["السلام ", "عليكم ", "يا ", "زيد ", "في ", "رينيوم"]
    streamed = "".join(clean_arabic_latin_bleed(strip_unrequested_cjk(c, "مرحباً زيد")) for c in chunks)
    assert streamed == "السلام عليكم يا زيد في رينيوم"

    # Mixed CJK + Arabic chunk preserves trailing space
    assert strip_unrequested_cjk("你好 مرحبا ", "مرحبا") == "مرحبا "
    # Mixed Arabic+Latin cognate bleed fixed without stripping spaces
    assert clean_arabic_latin_bleed("سalam عليكم يا زيد ") == "سلام عليكم يا زيد "


@needs_ffmpeg
def test_cinema_stack_and_neural_image_generation(client, monkeypatch, tmp_path):
    # Prepare minimal local SDXL-Turbo marker in isolated tmp_path + mock neural backend runner
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path / "weights")
    wdir = video.weights_dir("sdxl-turbo-local")
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / video.MARKER).write_text('{"license":"openrail","repo":"stabilityai/sdxl-turbo"}', encoding="utf-8")

    def _fake_runner(*, width, height, out_path, **_kwargs):
        from PIL import Image

        im = Image.new("RGB", (width, height), (34, 82, 118))
        im.save(out_path, format="PNG")
        return out_path

    monkeypatch.setattr("rhenium_stack.neural_image_ensemble._run_diffusers_image", _fake_runner)
    monkeypatch.setattr("rhenium_stack.neural_image_ensemble.mflux_available", lambda: False)
    monkeypatch.setattr("backend.app.video.runtime_available", lambda: True)

    # Cinema Stack H.264/AAC MP4 generation
    vr = client.post(
        "/api/video/generate",
        json={
            "prompt": "رحلة تاريخية عبر صحراء العلا",
            "model_id": "rhenium-cinema-stack",
            "duration_sec": 3.0,
            "aspect": "16:9",
            "camera": "zoom_in",
        },
    )
    assert vr.status_code == 200
    job_id = vr.json()["job_id"]
    with client.stream("GET", f"/api/video/stream/{job_id}") as resp:
        assert resp.status_code == 200
        events = [line for line in resp.iter_lines() if line.startswith("data: ")]
    done_payload = json.loads(events[-1][6:])
    media = done_payload["media"]
    mp4_path = paths.MEDIA_DIR / media["file_name"]
    assert mp4_path.is_file()

    ffprobe = shutil.which("ffprobe")
    assert ffprobe is not None
    probe_out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type,codec_name,pix_fmt:format=duration", "-of", "json", str(mp4_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    pdata = json.loads(probe_out.stdout)
    vstream = next(s for s in pdata["streams"] if s["codec_type"] == "video")
    assert vstream["codec_name"] == "h264"
    assert vstream["pix_fmt"] == "yuv420p"
    assert float(pdata["format"]["duration"]) > 1.5

    # Real Neural Image PNG generation (via SDXL-Turbo pipeline, NOT fake text-on-grid card)
    ir = client.post(
        "/api/image/generate",
        json={"prompt": "خريطة معمارية لمشروع رينيوم", "model_id": "sdxl-turbo-local", "aspect": "1:1", "auto_bootstrap": False},
    )
    assert ir.status_code == 200
    ijob = ir.json()["job_id"]
    with client.stream("GET", f"/api/video/stream/{ijob}") as resp:
        assert resp.status_code == 200
        ievents = [line for line in resp.iter_lines() if line.startswith("data: ")]
    imedia = json.loads(ievents[-1][6:])["media"]
    png_path = paths.MEDIA_DIR / imedia["file_name"]
    assert png_path.is_file() and png_path.stat().st_size > 512
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_universal_downloader_ssrf_quality_ladder_and_streaming(monkeypatch, tmp_path):
    for blocked in (
        "http://127.0.0.1:8080/video.mp4",
        "http://169.254.169.254/latest/meta-data",
        "http://192.168.1.50/cam.mp4",
        "file:///etc/passwd",
    ):
        with pytest.raises(SSRFBlocked):
            probe_media_url(blocked)

    ladder = sort_qualities_smallest_to_largest(
        [
            {"height": 1080, "vcodec": "avc1", "acodec": "none", "filesize": 50_000_000},
            {"height": 360, "vcodec": "avc1", "acodec": "none", "filesize": 12_000_000},
            {"height": 144, "vcodec": "avc1", "acodec": "none", "filesize": 4_000_000},
            {"height": 720, "vcodec": "avc1", "acodec": "none", "filesize": 28_000_000},
            {"vcodec": "none", "acodec": "mp4a", "filesize": 2_000_000},
        ]
    )
    video_heights = [q["height"] for q in ladder if q["kind"] == "video" and q["height"] < 99999]
    assert video_heights == [144, 360, 720, 1080]
    assert [q["format_id"] for q in ladder[-3:]] == ["best", "audio_m4a", "audio_mp3"]

    import yt_dlp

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
                out_file.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 64)
            return {
                "title": "Sample Clip",
                "duration": 12.0,
                "extractor_key": "Generic",
                "formats": [
                    {"height": 720, "vcodec": "avc1", "acodec": "none", "filesize": 10_000_000},
                    {"height": 240, "vcodec": "avc1", "acodec": "none", "filesize": 2_000_000},
                ],
            }

        def prepare_filename(self, _info):
            return self.opts["outtmpl"].replace("%(ext)s", "mp4")

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYDL)
    monkeypatch.setattr("rhenium_stack.media_downloader._remux_safari_mp4", lambda src, dst: src)

    probed = probe_media_url("https://example.com/watch?v=1")
    assert probed["title"] == "Sample Clip"
    assert [q["height"] for q in probed["qualities"][:2]] == [240, 720]

    dl = download_media_url("https://example.com/watch?v=1", format_id="h:240", output_dir=tmp_path)
    assert dl["ok"] is True and dl["size_bytes"] > 0 and Path(dl["file_path"]).is_file()
    assert dl["file_name"] == "Sample Clip.mp4"


@needs_ffmpeg
def test_vocal_isolator_removes_music_with_video_stream_copy(client, tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    src_mp4 = tmp_path / "music_and_voice.mp4"
    # Generate 2s H.264 video + dual-frequency stereo audio (80Hz bass music + 900Hz vocal tone)
    subprocess.run(
        [
            ffmpeg, "-y",
            "-f", "lavfi", "-i", "color=c=0x111827:s=320x180:r=24:d=2",
            "-f", "lavfi", "-i", "sine=frequency=80:sample_rate=44100:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=900:sample_rate=44100:duration=2",
            "-filter_complex", "[1:a][2:a]amix=inputs=2:duration=shortest[aout]",
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
            str(src_mp4),
        ],
        capture_output=True,
        check=True,
    )

    out_mp4 = tmp_path / "music_and_voice_no_music.mp4"
    res = remove_music_from_video(src_mp4, out_mp4, prefer_neural=False)
    assert res["ok"] is True
    assert res["video_stream_copied"] is True
    assert res["tier"] == "ffmpeg_spectral"
    assert res["video_codec"] == "h264"
    assert float(res["duration_sec"]) >= 1.5
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1024


def test_model_manager_verified_ollama_and_hf_repos(client):
    mres = client.get("/api/models")
    assert mres.status_code == 200
    hub_tags = {h["ollama_tag"] for h in mres.json()["hub_catalog"]}
    for expected in (
        "qwen2.5:14b-instruct-q4_K_M",
        "qwen2.5:7b-instruct-q4_K_M",
        "deepseek-coder-v2:16b",
        "gemma3:12b",
        "qwen2.5-coder:7b",
    ):
        assert expected in hub_tags

    mm = client.get("/api/media/models")
    assert mm.status_code == 200
    data = mm.json()
    all_specs = {**video.CATALOG, **video.EXTRA_ENGINES}
    repos = {spec["repo"] for spec in all_specs.values()}
    for repo in (
        "Lightricks/LTX-Video-0.9.5",
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "stabilityai/sdxl-turbo",
        "dl.fbaipublicfiles.com/demucs/htdemucs",
    ):
        assert repo in repos
    assert any(m["id"] == "sdxl-turbo-local" for m in data["extra_models"])
    assert any(m["id"] == "htdemucs-vocal" for m in data["extra_models"])
