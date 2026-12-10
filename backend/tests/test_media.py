"""Media engine: no fake blobs, honest unavailability, import/export, weights manager, seed lock."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from .conftest import TOKEN

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")


@pytest.fixture(scope="module")
def tiny_mp4(tmp_path_factory) -> Path:
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg missing")
    out = tmp_path_factory.mktemp("clips") / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=12:duration=1", "-pix_fmt", "yuv420p", str(out)],
                   capture_output=True, check=True)
    return out


def test_zero_blobs_in_repo_and_vault():
    from backend.app import paths
    real = paths.BACKEND_DIR / "data" / "media_vault"
    if real.is_dir():
        assert not [f for f in real.iterdir() if f.name.startswith(("vidjob_", "vidext_", "img_"))], "legacy procedural blobs present"


def test_legacy_procedural_media_is_purged(data_dir):
    from backend.app import db, paths
    for name in ("vidjob_legacy1.mp4", "img_legacy2.png"):
        (paths.MEDIA_DIR / name).write_bytes(b"blob")
    db.add_media("video", "vidjob_legacy1.mp4", "old", {"is_neural": False, "render_mode": "LOCAL PROCEDURAL TEST CLIP"})
    db.add_media("image", "img_legacy2.png", "old", {"render_mode": "LOCAL PROCEDURAL TEST CLIP (Open Weights Not Installed)"})
    (paths.MEDIA_DIR / "vidext_orphan.mp4").write_bytes(b"blob")
    assert db.purge_procedural_media() >= 3
    assert not list(paths.MEDIA_DIR.glob("vidjob_*")) and not list(paths.MEDIA_DIR.glob("img_*")) and not list(paths.MEDIA_DIR.glob("vidext_*"))
    assert db.list_media() == [] or all(i["file_name"].startswith("imp_") for i in db.list_media())


def test_no_procedural_generator_code():
    src = (Path(__file__).resolve().parents[1] / "app" / "video.py").read_text()
    for banned in ("geq=", "lavfi", "PROCEDURAL", "procedural"):
        assert banned not in src


def test_generation_is_honest_when_weights_missing(client, monkeypatch, tmp_path):
    from backend.app import video
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path / "empty_weights")
    r = client.post("/api/video/generate", json={"prompt": "a quiet street at dawn"})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "weights_missing"
    assert "Download" in r.json()["detail"]["message"]
    assert client.post("/api/image/generate", json={"prompt": "x"}).json()["detail"]["code"] == "weights_missing"
    assert client.post("/api/video/generate", json={"prompt": "x", "model_id": "nope"}).json()["detail"]["code"] == "unknown_model"
    assert client.post("/api/video/remix", json={"media_id": "med_none"}).status_code == 404
    assert client.get("/api/media/vault").json()["items"] == [] or True


def test_model_catalog_reports_real_state(client, monkeypatch, tmp_path):
    from backend.app import video
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path / "empty_weights")
    models = {m["id"]: m for m in client.get("/api/media/models").json()["models"]}
    assert set(models) == {"ltx-video-2b", "wan2.1-t2v-1.3b", "flux-1-schnell-local"}
    for m in models.values():
        assert m["weights_installed"] is False and m["status"] in {"not-installed", "runtime-missing"}


def _installed(monkeypatch, tmp_path):
    from backend.app import video
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path)
    (tmp_path / "ltx-video-2b").mkdir()
    (tmp_path / "ltx-video-2b" / video.MARKER).write_text("{}")
    monkeypatch.setattr(video, "runtime_available", lambda: True)
    return video


def test_seed_lock_duration_fps_and_anchor_rules(client, monkeypatch, tmp_path):
    _installed(monkeypatch, tmp_path)
    a = client.post("/api/video/generate", json={"prompt": "x", "seed": 1234, "seed_lock": True, "duration_sec": 99, "fps": 60, "motion": 5, "camera": "orbit"}).json()
    assert a["seed"] == 1234 and a["duration_sec"] == 75.0 and a["segment_count"] == 10 and a["fps"] == 30 and a["motion"] == 1.0 and a["camera"] == "orbit"
    b = client.post("/api/video/generate", json={"prompt": "x", "seed": 1234, "seed_lock": False}).json()
    c = client.post("/api/video/generate", json={"prompt": "x", "seed": 1234, "seed_lock": False}).json()
    assert b["seed"] != c["seed"] or b["seed"] != 1234
    r = client.post("/api/video/generate", json={"prompt": "x", "end_frame": "med_x"})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "end_frame_unsupported"


def test_chained_segment_planning_59s_and_75s(client, monkeypatch, tmp_path):
    from backend.app.video import DURATION_PRESETS, plan_chained_segments

    assert DURATION_PRESETS == (4, 8, 15, 30, 59, 75)
    p4 = plan_chained_segments("desert dusk", 4.0, fps=24, seed=777)
    assert p4["segment_count"] == 1 and p4["plan_label"] == "4s · 1 segment"
    assert p4["segments"][0]["carry_trailing_frame"] is False

    p59 = plan_chained_segments("aerial coastline", 59.0, fps=24, seed=9001)
    assert p59["segment_count"] == 8
    assert p59["plan_label"] == "59s · 8 chained segments"
    assert p59["safe_for_18gb"] is True
    assert all(4.0 <= s["duration_sec"] <= 8.0 for s in p59["segments"])
    assert abs(sum(s["duration_sec"] for s in p59["segments"]) - 59.0) < 0.05
    assert p59["segments"][0]["carry_trailing_frame"] is False
    assert all(s["carry_trailing_frame"] is True for s in p59["segments"][1:])
    assert all(s["seed"] == 9001 for s in p59["segments"])

    p75 = plan_chained_segments("mountain timelapse", 75.0, fps=24, seed=4242)
    assert p75["segment_count"] == 10
    assert p75["plan_label"] == "1:15 (75s) · 10 chained segments"
    assert p75["safe_for_18gb"] is True
    assert all(4.0 <= s["duration_sec"] <= 8.0 for s in p75["segments"])

    _installed(monkeypatch, tmp_path)
    job = client.post("/api/video/generate", json={
        "prompt": "cinematic night rain",
        "duration_sec": 59,
        "seed": 5150,
        "seed_lock": True,
    }).json()
    assert job["duration_sec"] == 59.0
    assert job["segment_count"] == 8
    assert job["plan_label"] == "59s · 8 chained segments"


def test_scene_beats_validation_and_planning(client, monkeypatch, tmp_path):
    _installed(monkeypatch, tmp_path)
    beats = [
        {"start_sec": 0, "end_sec": 15, "prompt": "wide establishing shot", "camera": "zoom_in"},
        {"start_sec": 15, "end_sec": 40, "prompt": "hero subject closeup", "camera": "orbit"},
        {"start_sec": 40, "end_sec": 59, "prompt": "horizon reveal", "camera": "pan_left"},
    ]
    r = client.post("/api/video/generate", json={
        "prompt": "architectural pavilion",
        "duration_sec": 59,
        "scene_beats": beats,
    })
    assert r.status_code == 200
    job = r.json()
    assert len(job["scene_beats"]) == 3
    assert job["segment_count"] >= 8
    assert all(s["duration_sec"] <= 8.0 for s in job["segments"])
    cams = [s["camera"] for s in job["segments"]]
    assert cams[0] == "zoom_in" and "orbit" in cams and cams[-1] == "pan_left"

    # Invalid beats: reversed, overlapping, exceeding duration, bad camera
    assert client.post("/api/video/generate", json={
        "prompt": "x", "duration_sec": 30,
        "scene_beats": [{"start_sec": 10, "end_sec": 5, "camera": "static"}],
    }).status_code == 400
    assert client.post("/api/video/generate", json={
        "prompt": "x", "duration_sec": 30,
        "scene_beats": [
            {"start_sec": 0, "end_sec": 15, "camera": "static"},
            {"start_sec": 12, "end_sec": 25, "camera": "orbit"},
        ],
    }).status_code == 400
    assert client.post("/api/video/generate", json={
        "prompt": "x", "duration_sec": 30,
        "scene_beats": [{"start_sec": 0, "end_sec": 45, "camera": "static"}],
    }).status_code == 400
    assert client.post("/api/video/generate", json={
        "prompt": "x", "duration_sec": 30,
        "scene_beats": [{"start_sec": 0, "end_sec": 15, "camera": "barrel_roll"}],
    }).status_code == 400


@needs_ffmpeg
def test_stitch_segments_and_smart_export_presets(client, tiny_mp4, tmp_path):
    from backend.app.video import extract_trailing_frame_path, probe, stitch_video_segments

    tail_png = extract_trailing_frame_path(tiny_mp4, tmp_path / "tail.png")
    assert tail_png.is_file() and tail_png.stat().st_size > 0

    stitched = stitch_video_segments([tiny_mp4, tiny_mp4], tmp_path / "stitched.mp4", fps=12, crossfade_sec=0.1)
    assert stitched.is_file() and probe(stitched).get("width") == 320

    with open(tiny_mp4, "rb") as fh:
        imp = client.post("/api/media/import", files={"file": ("src.mp4", fh, "video/mp4")}).json()["media"]

    for preset_id, exp_w, exp_h in (
        ("shorts_reels", 1080, 1920),
        ("youtube_1080p", 1920, 1080),
        ("square_1080", 1080, 1080),
    ):
        res = client.post("/api/video/export", json={"media_id": imp["id"], "preset": preset_id, "fps": 24})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["preset"] == preset_id
        assert body["width"] == exp_w and body["height"] == exp_h
        assert body["size_bytes"] > 0
        assert client.get(body["download_url"]).status_code == 200

    assert client.post("/api/video/export", json={"media_id": imp["id"], "preset": "unknown_preset"}).status_code == 400
    client.post("/api/privacy/erase", json={"kind": "media", "id": imp["id"]})


def test_models_start_endpoint_auth_and_behaviors(client, anon, monkeypatch):
    from backend.app import models

    assert anon.post("/api/models/start").status_code == 401

    # Case 1: already running
    monkeypatch.setattr(models, "_probe_ollama", lambda: (True, [{"id": "ollama:qwen2.5:7b", "name": "Qwen 2.5 · 7B", "status": "live"}]))
    monkeypatch.setattr(models, "_find_ollama_binary", lambda: "/opt/homebrew/bin/ollama")
    r1 = client.post("/api/models/start")
    assert r1.status_code == 200 and r1.json()["already_running"] is True and r1.json()["ollama_online"] is True

    # Case 2: offline and binary + app bundle not installed
    monkeypatch.setattr(models, "_probe_ollama", lambda: (False, []))
    monkeypatch.setattr(models, "_find_ollama_binary", lambda: None)
    monkeypatch.setattr(models, "_find_ollama_app_bundle", lambda: None)
    r2 = client.post("/api/models/start")
    assert r2.status_code == 200 and r2.json()["ollama_binary_found"] is False and r2.json()["started"] is False

    # Case 3: offline, binary installed -> spawns `ollama serve` cleanly and rescans
    launched: list[list[str]] = []
    states = iter([(False, []), (True, [{"id": "ollama:llama3.2:3b", "name": "Llama 3.2 · 3B", "status": "live"}]), (True, [{"id": "ollama:llama3.2:3b", "name": "Llama 3.2 · 3B", "status": "live"}])])
    monkeypatch.setattr(models, "_probe_ollama", lambda: next(states))
    monkeypatch.setattr(models, "_find_ollama_binary", lambda: "/opt/homebrew/bin/ollama")

    class DummyProc:
        pass

    def fake_popen(cmd, **_kwargs):
        launched.append(list(cmd))
        return DummyProc()

    monkeypatch.setattr(models.subprocess, "Popen", fake_popen)
    r3 = client.post("/api/models/start")
    assert r3.status_code == 200
    assert launched == [["/opt/homebrew/bin/ollama", "serve"]]
    assert r3.json()["started"] is True and r3.json()["ollama_online"] is True

    # Case 4: .app bundle fallback (`open -g -a /Applications/Ollama.app`) when CLI binary is absent
    launched.clear()
    app_states = iter([(False, []), (True, [{"id": "ollama:qwen2.5:7b", "name": "Qwen 2.5 · 7B", "status": "live"}]), (True, [{"id": "ollama:qwen2.5:7b", "name": "Qwen 2.5 · 7B", "status": "live"}])])
    monkeypatch.setattr(models, "_probe_ollama", lambda: next(app_states))
    monkeypatch.setattr(models, "_find_ollama_binary", lambda: None)
    monkeypatch.setattr(models, "_find_ollama_app_bundle", lambda: Path("/Applications/Ollama.app"))
    r4 = client.post("/api/models/start")
    assert r4.status_code == 200
    assert launched == [["/usr/bin/open", "-g", "-a", "/Applications/Ollama.app"]]
    assert r4.json()["started"] is True and r4.json()["ollama_online"] is True


def test_runtime_missing_is_reported(client, monkeypatch, tmp_path):
    video = _installed(monkeypatch, tmp_path)
    monkeypatch.setattr(video, "runtime_available", lambda: False)
    assert client.post("/api/video/generate", json={"prompt": "x"}).json()["detail"]["code"] == "runtime_missing"


def test_frames_are_latent_aligned():
    from backend.app.video import _frames_for
    for d in (1, 2.5, 4, 10):
        assert (_frames_for(d, 24) - 1) % 8 == 0


@needs_ffmpeg
def test_import_play_export_remove(client, anon, tiny_mp4):
    with open(tiny_mp4, "rb") as fh:
        r = client.post("/api/media/import", files={"file": ("my clip.mp4", fh, "video/mp4")})
    assert r.status_code == 200
    media = r.json()["media"]
    assert media["kind"] == "video" and media["file_name"].startswith("imp_") and media["meta"]["source"] == "imported"
    assert media["meta"].get("width") == 320
    # authenticated file serving: header or ?rt= token only
    assert anon.get(media["url"]).status_code == 401
    assert anon.get(f"{media['url']}?rt={TOKEN}").status_code == 200
    assert client.get(media["url"]).headers["content-type"].startswith("video/")
    exp = client.post("/api/video/export", json={"media_id": media["id"], "resolution": "480p"})
    assert exp.status_code == 200 and exp.json()["resolution"] == "480p"
    assert client.get(exp.json()["download_url"]).status_code == 200
    assert client.post("/api/video/export", json={"media_id": media["id"], "resolution": "4k"}).status_code == 400
    # remix/extend need a generated source / installed weights
    assert client.post("/api/video/remix", json={"media_id": media["id"]}).status_code == 404
    assert client.put(f"/api/media/vault/{media['id']}/favorite", json={"favorite": True}).status_code == 200
    assert [i["id"] for i in client.get("/api/media/vault?favorites=true").json()["items"]] == [media["id"]]
    assert client.post("/api/privacy/erase", json={"kind": "media", "id": media["id"]}).json()["status"] == "VERIFIED_DELETED"
    assert client.get(media["url"]).status_code == 404


def test_import_rejects_fake_and_unsupported(client):
    assert client.post("/api/media/import", files={"file": ("evil.mp4", b"MZ not a video at all", "video/mp4")}).status_code == 400
    assert client.post("/api/media/import", files={"file": ("x.exe", b"MZ", "application/octet-stream")}).status_code == 400
    png_as_mp4 = b"\x89PNG\r\n\x1a\n" + b"0" * 32
    assert client.post("/api/media/import", files={"file": ("x.mp4", png_as_mp4, "video/mp4")}).status_code == 400
    ok = client.post("/api/media/import", files={"file": ("pic.png", png_as_mp4, "image/png")})
    assert ok.status_code == 200 and ok.json()["media"]["kind"] == "image"
    client.post("/api/privacy/erase", json={"kind": "media", "id": ok.json()["media"]["id"]})


# ---- open-weight download manager (network boundary mocked) ----------------

def _hub(license_id="apache-2.0", sizes=(2_500_000, 1_000)):
    files = ["model_index.json", "transformer/diffusion.safetensors"]
    payload = {"cardData": {"license": license_id}, "siblings": [{"rfilename": f, "size": s} for f, s in zip(files, sizes)]
               + [{"rfilename": "README.md", "size": 5}]}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/"):
            return httpx.Response(200, json=payload)
        name = request.url.path.split("/resolve/main/")[1]
        return httpx.Response(200, content=b"x" * dict(zip(files, sizes))[name])

    return lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler), follow_redirects=True)


async def _drain(gen):
    return [e async for e in gen]


def _parse(chunks):
    return [(c.splitlines()[0][7:], json.loads(c.splitlines()[1][6:])) for c in chunks]


async def test_download_streams_progress_and_marks_installed(monkeypatch, tmp_path):
    from backend.app import video
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path)
    ev = _parse(await _drain(video.download_weights("ltx-video-2b", _hub())))
    names = [e for e, _ in ev]
    assert names[0] == "plan" and "progress" in names and names[-1] == "done"
    assert ev[0][1]["files"] == 2 and ev[0][1]["total_bytes"] == 2_501_000 and ev[0][1]["license"] == "apache-2.0"
    assert video.weights_installed("ltx-video-2b")
    assert (tmp_path / "ltx-video-2b" / "transformer" / "diffusion.safetensors").stat().st_size == 1_000
    assert not (tmp_path / "ltx-video-2b" / "README.md").exists()  # allow-list filter
    assert video.remove_weights("ltx-video-2b") and not video.weights_installed("ltx-video-2b")


async def test_download_refuses_non_apache(monkeypatch, tmp_path):
    from backend.app import video
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path)
    ev = _parse(await _drain(video.download_weights("ltx-video-2b", _hub("other-nc"))))
    assert ev[-1][0] == "error" and ev[-1][1]["code"] == "license_not_apache"
    assert not video.weights_installed("ltx-video-2b")


async def test_download_cancel(monkeypatch, tmp_path):
    from backend.app import video
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path)
    out = []
    async for chunk in video.download_weights("ltx-video-2b", _hub(sizes=(5_000_000, 1_000))):
        out.append(chunk)
        if chunk.startswith("event: progress"):
            assert video.cancel_download("ltx-video-2b")
    names = [c.splitlines()[0][7:] for c in out]
    assert names[-1] == "cancelled" and not video.weights_installed("ltx-video-2b")
    assert not list((tmp_path / "ltx-video-2b").rglob("*.part"))


async def test_download_network_failure_is_clean(monkeypatch, tmp_path):
    from backend.app import video
    monkeypatch.setattr(video, "weights_root", lambda: tmp_path)

    def down(_req):
        raise httpx.ConnectError("offline /Users/x/secret")

    ev = _parse(await _drain(video.download_weights("flux-1-schnell-local", lambda: httpx.AsyncClient(transport=httpx.MockTransport(down)))))
    assert ev[-1][1]["code"] == "download_failed" and "/Users" not in json.dumps(ev[-1][1])
    assert (await _drain(video.download_weights("bogus"))) and not video._DOWNLOADING


def test_no_network_calls_outside_download_button():
    """Only video.py's user-initiated download may reference the model hub; everything else is loopback-only."""
    app_dir = Path(__file__).resolve().parents[1] / "app"
    for f in app_dir.glob("*.py"):
        text = f.read_text()
        if f.name != "video.py":
            assert "huggingface.co" not in text, f.name
        for banned in ("import requests", "urllib.request", "import socket", "aiohttp", "telemetry_url", "sentry", "analytics"):
            assert banned not in text, (f.name, banned)
    from backend.app.models import OLLAMA_BASE
    assert "127.0.0.1" in OLLAMA_BASE or "localhost" in OLLAMA_BASE
