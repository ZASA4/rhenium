"""Verification Suite for 2026 Apple Silicon Deep MLX Stack Unification (RHENIUM v1.0)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rhenium_stack import (
    atomic_model_store,
    cartographic_engine,
    micro_surgery,
    mlx_image_engine,
    narrative_compiler,
    neural_image_ensemble,
    pixel_anachronism_auditor,
    research_induction_unit,
    silicon_governor,
    sovereign_models,
    temporal_physics_critic,
    video_dit_engine,
)

os.environ.setdefault("RHENIUM_HEADLESS", "1")
ROOT = Path(__file__).resolve().parents[1]


def test_zero_animatediff_zero_dis_ghosting_zero_brand_leaks_zero_say() -> None:
    dit_src = (ROOT / "rhenium_stack/video_dit_engine.py").read_text(encoding="utf-8")
    assert "animatediff" not in dit_src.lower()
    assert "_temporal_upsample_dis_flow" not in dit_src

    banned_tokens = ("Anthropic", "Claude", "asgeirtj", "Mythos", "OpenAI")
    for folder in (ROOT / "rhenium_stack", ROOT / "backend" / "app", ROOT / "web_studio" / "src"):
        for fp in folder.rglob("*"):
            if fp.suffix not in {".py", ".ts", ".tsx"}:
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for tok in banned_tokens:
                assert tok not in txt, f"Brand token {tok!r} leaked in {fp}"
            if fp.suffix == ".py":
                assert '"/usr/bin/say"' not in txt and '["say"' not in txt


def test_ltx23_readiness_and_offline_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_root = tmp_path / "models"
    ltx_dir = models_root / "ltx-2.3-mlx-q4"
    gemma_dir = models_root / "gemma-3-12b-it-4bit"
    ltx_dir.mkdir(parents=True)
    gemma_dir.mkdir(parents=True)
    for fname in ("transformer-distilled-1.1.safetensors", "connector.safetensors", "vae_decoder.safetensors", "vae_encoder.safetensors", "config.json"):
        (ltx_dir / fname).write_bytes(b"stub")
    (gemma_dir / "config.json").write_text("{}", encoding="utf-8")
    (gemma_dir / "model.safetensors").write_bytes(b"stub")

    fake_py = tmp_path / "ltx_py"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("RHENIUM_LTX2_ENGINE_PYTHON", str(fake_py))
    monkeypatch.setenv("RHENIUM_GEMMA_DIR", str(gemma_dir))

    status = video_dit_engine.video_dit_readiness(models_root=models_root)
    assert status["ltx_2_3_mlx_ready"] is True
    assert status["active_engine"] == "ltx_2_3_mlx_q4"


def test_mflux_models_routing_and_micro_surgery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_root = tmp_path / "models"
    for mid in ("flux2-klein-4b-mflux-4bit", "z-image-turbo-mflux-4bit"):
        mdir = models_root / mid
        for sub in ("text_encoder", "tokenizer", "transformer", "vae"):
            (mdir / sub).mkdir(parents=True)
        (mdir / "transformer" / "0.safetensors").write_bytes(b"stub")
        assert atomic_model_store.is_model_ready(mid, models_root=models_root) is True

    calls: list[dict[str, object]] = []

    def _fake_mflux_batch(kind: str, tasks: list[dict[str, object]], weights_path: Path, **_: object) -> list[dict[str, object]]:
        calls.append({"kind": kind, "tasks": tasks, "weights_path": str(weights_path)})
        for t in tasks:
            Image.new("RGB", (int(t["width"]), int(t["height"])), (180, 140, 90)).save(Path(str(t["out_path"])), format="PNG")
        return [{"ok": True, "engine": kind}]

    monkeypatch.setattr(mlx_image_engine, "default_mflux_python", lambda: tmp_path / "mflux_py")
    monkeypatch.setattr(mlx_image_engine, "_run_mflux_batch_subprocess", _fake_mflux_batch)

    ref_png = tmp_path / "v1.png"
    Image.new("RGB", (512, 512), (90, 90, 90)).save(ref_png, format="PNG")
    out_v2 = tmp_path / "v2.png"

    res = neural_image_ensemble.generate_neural_image(
        prompt="Edit lighting to golden sunset and add cavalry",
        model_id="flux2-klein-4b-mflux-4bit",
        weights_path=models_root / "flux2-klein-4b-mflux-4bit",
        out_path=out_v2,
        aspect="16:9",
        reference_image=ref_png,
        manage_memory=False,
    )
    assert res["ok"] is True
    assert res["engine_used"] == "flux2_klein_4b_mlx_4bit"
    assert calls and calls[0]["kind"] == "flux2_klein_batch"
    assert calls[0]["tasks"][0]["reference_image"] == str(ref_png)

    # Micro-surgery refiner blends cleanly via Laplacian pyramid
    src_im = Image.new("RGB", (256, 256), (160, 120, 80))
    refiner = micro_surgery.create_flux2_crop_refiner(models_root / "flux2-klein-4b-mflux-4bit")
    out_surg, info = micro_surgery.run_instance_micro_surgery(
        src_im,
        vlm_defect_regions=["face"],
        local_refiner=refiner,
    )
    assert out_surg.size == (256, 256)
    assert info["detector"] == "vlm_defect_regions"
    assert info["applied_count"] >= 1


def test_qwen3_fact_sheet_and_hallucination_rejection() -> None:
    facts = research_induction_unit.compile_verified_fact_sheet(
        "العراق وما بعده من الشرق للدولة الأموية في عهد الحجاج",
        positive_focus_only=True,
    )
    assert facts["target_year"] == 705
    assert "واسط" in facts["verified_geography"]
    assert "شمال إفريقيا" in facts["forbidden_hallucinations"]

    hallucinated_graph = {
        "scenes": [
            {"narration_ar": "فتح القائد أقاليم شمال إفريقيا وأنشأ الجامعات الحديثة ضد الفرس بقيادة لواء قنطريون."},
        ]
    }
    chk = research_induction_unit.verify_historical_consistency(hallucinated_graph, facts)
    assert chk["ok"] is False
    assert any("شمال إفريقيا" in r for r in chk["reasons"])
    assert any("الجامعات" in r for r in chk["reasons"])
    assert any("لواء قنطريون" in r for r in chk["reasons"])
    assert any("ضد الفرس" in r for r in chk["reasons"])

    assert narrative_compiler._strip_think_tags("<think>internal</think> {\"ok\": true}") == '{"ok": true}'


def test_qwen35_vlm_routing_and_schema(tmp_path: Path) -> None:
    tags = ["qwen3:14b", "qwen3.5:9b", "qwen2.5-coder:7b"]
    assert sovereign_models.pick_chat_base_model(tags) == "qwen3:14b"
    assert sovereign_models.pick_vision_model(tags) == "qwen3.5:9b"
    assert sovereign_models.route_specialist_model("vision", tags) == "qwen3.5:9b"

    from backend.app.chat import select_smart_model

    live = [{"id": f"ollama:{t}", "status": "live"} for t in tags]
    mid, label, _ = select_smart_model("ما الذي تراه في الصورة؟", "rhenium:auto", live, has_images=True)
    assert mid == "ollama:qwen3.5:9b"
    assert "Vision" in label

    test_png = tmp_path / "shot.png"
    Image.new("RGB", (128, 128), (120, 100, 80)).save(test_png, format="PNG")
    vlm_stub = pixel_anachronism_auditor.audit_image_with_vlm(test_png, allow_headless_stub=True)
    assert vlm_stub["passed"] is True
    assert vlm_stub["visual_quality_score"] >= 7.0


def test_temporal_gazetteer_705ce_and_sutherland_hodgman_clipping(tmp_path: Path) -> None:
    # Polygon clipping must keep all vertices strictly inside [xmin, xmax] x [ymin, ymax]
    poly = [(-120.0, 50.0), (1400.0, 40.0), (1450.0, 800.0), (300.0, 790.0)]
    clipped = cartographic_engine.sutherland_hodgman_clip(poly, 36.0, 36.0, 1244.0, 684.0)
    assert len(clipped) >= 3
    for x, y in clipped:
        assert 36.0 <= x <= 1244.0
        assert 36.0 <= y <= 684.0

    out_png = tmp_path / "umayyad_705.png"
    res = cartographic_engine.render_historical_map(
        "خريطة العراق وما بعده من الشرق للدولة الأموية في عهد الحجاج",
        out_png,
        width=1280,
        height=720,
        target_year=705,
    )
    assert res["ok"] is True
    assert res["target_year"] == 705
    assert res["clipped_polygons"] is True
    placed = set(res["placed_labels"])
    assert {"واسط", "الكوفة", "البصرة", "دمشق"}.issubset(placed)
    for anachronistic in ("بغداد", "سامراء", "القاهرة", "الرياض", "طهران"):
        assert anachronistic not in placed, f"Anachronistic city {anachronistic} appeared on 705 CE map"


def test_anti_melt_sharpness_gate_and_phase_barrier() -> None:
    # Blurry melted flat frame must fail anti-melt Laplacian gate
    blurry = [np.full((128, 128, 3), 128 + (i % 2), dtype=np.uint8) for i in range(4)]
    blur_audit = temporal_physics_critic.audit_frame_sequence(blurry, require_anti_melt=True)
    assert blur_audit["anti_melt_passed"] is False
    assert blur_audit["rejection_code"] == "MELTED_WATERCOLOR_OUTPUT"
    with pytest.raises(temporal_physics_critic.MeltedVideoError):
        temporal_physics_critic.audit_and_repair_shot(blurry, require_anti_melt=True)

    # Crisp textured moving scene passes anti-melt + motion
    rng = np.random.default_rng(7)
    base = Image.fromarray(rng.integers(20, 235, (192, 320, 3), dtype=np.uint8), mode="RGB")
    crisp_frames = []
    for i in range(6):
        fr = base.copy()
        dr = ImageDraw.Draw(fr)
        dr.rectangle([20 + i * 25, 40, 70 + i * 25, 110], fill=(230, 170, 50), outline=(10, 10, 10))
        crisp_frames.append(np.asarray(fr, dtype=np.uint8))
    crisp_audit = temporal_physics_critic.audit_frame_sequence(crisp_frames, require_anti_melt=True)
    assert crisp_audit["anti_melt_passed"] is True
    assert crisp_audit["laplacian_var"] >= temporal_physics_critic.MIN_LAPLACIAN_VAR

    barrier = silicon_governor.enforce_phase_barrier("unit_test_barrier", require_ollama_empty=True)
    assert barrier["ps_empty"] is True


def test_default_mflux_python_handles_missing_mflux_on_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.util
    import sys

    monkeypatch.delenv("RHENIUM_MFLUX_PYTHON", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")

    def _fake_find_spec(name: str) -> None:
        if name.startswith("mflux."):
            raise ModuleNotFoundError("No module named 'mflux'")

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)
    assert mlx_image_engine.default_mflux_python() is None
    assert mlx_image_engine.mflux_available() is False
