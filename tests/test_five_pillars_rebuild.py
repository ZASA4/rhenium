"""Unit tests for RHENIUM v1.0 5-Pillar Architectural Root-Cause Rebuild."""
from __future__ import annotations

import io
import json
import struct
import time
from pathlib import Path

from backend.app import chat, paths
from rhenium_stack import atomic_model_store, intent_router, memory_governor
from rhenium_stack.job_supervisor import JobSupervisor, pid_is_alive
from rhenium_stack.neural_image_ensemble import _load_pipe_uncensored


def _make_minimal_safetensors(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = json.dumps({"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}).encode("utf-8")
    payload = b"\x00\x00" + (b"\x00" * 1024)
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def test_pillar1_staged_ingest_and_cwe22_containment(client):
    paths.ensure_dirs()
    txt_id = "unit_stage_sample.txt"
    (paths.STAGING_DIR / txt_id).write_text("Sovereign M3 Pro Architecture Check", encoding="utf-8")

    r_txt = client.post("/api/ingest/staged", json={"staged_id": txt_id, "filename": "sample.txt"})
    assert r_txt.status_code == 200
    assert "Sovereign M3 Pro" in r_txt.json()["ingested"]["wrapped_context"]

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 40, 80)).save(buf, format="PNG")
    png_id = "unit_stage_img.png"
    (paths.STAGING_DIR / png_id).write_bytes(buf.getvalue())
    r_png = client.post("/api/ingest/staged", json={"staged_id": png_id, "filename": "photo.png"})
    assert r_png.status_code == 200
    assert r_png.json()["ingested"]["kind"] == "image"

    for bad_id in ("../etc/passwd", "../../secret.txt", "/etc/passwd", "sub/file.txt", ".hidden"):
        r_bad = client.post("/api/ingest/staged", json={"staged_id": bad_id})
        assert r_bad.status_code in (400, 403)


def test_pillar2_atomic_model_store_manifests_and_staging_guard(tmp_path):
    sdxl_files = atomic_model_store.PINNED_MANIFESTS["sdxl-turbo-local"]["files"]
    assert not any(".onnx" in f.lower() for f in sdxl_files)
    assert "text_encoder_2/model.fp16.safetensors" in sdxl_files
    assert "unet/diffusion_pytorch_model.fp16.safetensors" in sdxl_files

    models_root = tmp_path / "models"
    staging_dir = atomic_model_store.model_staging_dir("sdxl-turbo-local", models_root=models_root)
    for rel in sdxl_files:
        fp = staging_dir / rel
        if rel.endswith(".safetensors"):
            _make_minimal_safetensors(fp)
        else:
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text('{"ok": true}', encoding="utf-8")

    # Partial / staging dir must NEVER satisfy is_model_ready
    assert not atomic_model_store.is_model_ready("sdxl-turbo-local", models_root=models_root)

    # Atomic promotion with 'other' license (zero artificial license blocker!)
    final_dir = atomic_model_store.promote_staged_model("sdxl-turbo-local", models_root=models_root, license_info="other")
    assert (final_dir / atomic_model_store.READY_MARKER).is_file()
    assert atomic_model_store.is_model_ready("sdxl-turbo-local", models_root=models_root)
    assert atomic_model_store.read_ready_metadata("sdxl-turbo-local", models_root=models_root)["license"] == "other"


def test_pillar3_job_supervisor_isolation_cancel_and_boot_sweep(tmp_path):
    sup = JobSupervisor(vault_dir=tmp_path)
    job = sup.start_job("sleep_test", "unit-sleep", {"seconds": 15.0})
    pid = job["pid"]
    assert pid is not None and pid_is_alive(pid)

    time.sleep(0.2)
    cancelled = sup.cancel_job(job["id"])
    assert cancelled["ok"] is True
    assert cancelled["status"] == "cancelled"
    assert not pid_is_alive(pid)

    # Boot-sweep clears dead PIDs stuck in 'running'
    with sup._connect() as conn:
        now = time.time()
        conn.execute(
            "INSERT INTO jobs(id, kind, target_id, status, progress_pct, detail, pid, payload_json, created_at, updated_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("job_dead_1", "model_download", "sdxl-turbo-local", "running", 12.0, "stale", 999999, "{}", now, now),
        )
    swept = sup.boot_sweep()
    assert swept >= 1
    assert sup.get_job("job_dead_1")["status"] == "interrupted"


def test_pillar4_memory_governor_and_uncensored_loader(tmp_path):
    class FakePipe:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.safety_checker = "default"
            self.requires_safety_checker = True
            self.attn_sliced = False
            self.vae_sliced = False

        @classmethod
        def from_pretrained(cls, _path, **kwargs):
            return cls(**kwargs)

        def enable_attention_slicing(self):
            self.attn_sliced = True

        def enable_vae_slicing(self):
            self.vae_sliced = True

    pipe = _load_pipe_uncensored(FakePipe, tmp_path)
    assert pipe.kwargs["safety_checker"] is None
    assert pipe.kwargs["requires_safety_checker"] is False
    assert pipe.safety_checker is None
    assert pipe.attn_sliced and pipe.vae_sliced

    ev_res = memory_governor.evict_ollama("http://127.0.0.1:59999")
    assert ev_res["ok"] is True
    with memory_governor.acquire_compute_slot("test", vault_dir=tmp_path, wait_reclaim_sec=0.1) as slot:
        assert slot["role"] == "test"


def test_pillar5_command_first_intent_router_and_zero_refusal_prompt():
    p1 = intent_router.route_user_message(
        "أريد الفيديو هذا [https://youtu.be/MfMnlq4S95g] بدقة ٢٤٠!!",
        use_ollama_classifier=False,
    )
    assert p1.action == "download_media"
    assert p1.url == "https://youtu.be/MfMnlq4S95g"
    assert p1.quality == "h:240"

    p2 = intent_router.route_user_message(
        "٢٤٠!!",
        pending_download={"url": "https://youtu.be/MfMnlq4S95g", "qualities": []},
        use_ollama_classifier=False,
    )
    assert p2.action == "select_quality"
    assert p2.quality == "h:240"

    p3 = intent_router.route_user_message("شيل الموسيقى من الفيديو", use_ollama_classifier=False)
    assert p3.action == "remove_music"

    sys_prompt = chat._build_system_prompt(
        prompt="hello",
        effort="medium",
        cited_research=False,
        edited_thinking_prefix=None,
        steering_constraints=[],
        draft_response_prefix=None,
        skills=[],
        memory=[],
    )
    assert "ZERO-REFUSAL" in sys_prompt
    assert "Zaid Al-Hashimi" in sys_prompt
