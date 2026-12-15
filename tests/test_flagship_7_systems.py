"""Deterministic unit & contract tests covering all 7 flagship RHENIUM systems."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from backend.services.arabic_tts_normalizer import (
    ArabicTTSNormalizer,
    write_srt_sidecar,
)
from backend.services.entity_grounding import EntityGroundingEngine
from backend.services.metal_memory_guard import (
    CancellationToken,
    GenerationCancelledError,
    MetalStageGuard,
    compute_metal_limits,
    get_active_stage,
)
from backend.services.prompt_contract import (
    CrossShotContinuityGraph,
    PromptContractExtractor,
)
from backend.services.stage_cache import StageCache
from rhenium_stack import (
    cinema_video_stack,
    neural_image_ensemble,
    neural_tts,
    pixel_anachronism_auditor,
    temporal_physics_critic,
)

os.environ.setdefault("RHENIUM_HEADLESS", "1")
ROOT = Path(__file__).resolve().parents[1]


def test_prompt_contract_sovereignty_and_continuity_graph(tmp_path: Path) -> None:
    byd_prompt = "BYD Han L 2026 car. dubai near desert roads"
    c_byd = PromptContractExtractor.extract(byd_prompt, duration_s=15.0)
    assert c_byd.era_classification == "modern_contemporary"
    assert c_byd.era_tag == "modern_contemporary"
    assert c_byd.enforce_pre_1900_audit is False
    assert 2026 in c_byd.explicit_years

    c_byd_ar = PromptContractExtractor.extract("فيديو عن تطور شركة BYD هذا العام", duration_s=28.0)
    assert c_byd_ar.era_classification == "modern_contemporary"
    assert c_byd_ar.enforce_pre_1900_audit is False

    c_hist = PromptContractExtractor.extract(
        "فيديو تاريخي عن الحجاج بن يوسف وبناء واسط عام 83هـ في الدولة الأموية",
        duration_s=30.0,
    )
    assert c_hist.era_classification == "pre_1900_historical"
    assert c_hist.era_tag == "umayyad"
    assert c_hist.enforce_pre_1900_audit is True
    assert 83 in c_hist.explicit_years

    # Verify pixel_anachronism_auditor bypasses pre-1900 rules for modern_contemporary
    kf = tmp_path / "byd_kf.png"
    Image.new("RGB", (128, 128), (40, 48, 60)).save(kf)
    audit = pixel_anachronism_auditor.audit_keyframe_pixels(
        kf, era_tag=c_byd.era_tag, prompt_contract=c_byd
    )
    assert audit["passed"] is True
    assert audit["anachronism_prob"] == 0.0
    assert audit["scorer"] == "contract_era_bypass"

    # Verify CrossShotContinuityGraph shares consistent anchor across shots
    grounding = EntityGroundingEngine(cache_path=tmp_path / "learned.json").resolve(byd_prompt, allow_online=False)
    graph = CrossShotContinuityGraph.build(
        c_byd, shot_count=4, base_seed=777, grounded_entities=grounding["entities"]
    )
    assert len(graph.shot_plans) == 4
    assert len(graph.anchor.seed_lineage) == 4
    assert graph.anchor.era_classification == "modern_contemporary"
    s0 = graph.compose_shot_prompt("Rolling wide shot of sleek sedan", 0)
    s1 = graph.compose_shot_prompt("Close up rear light bar", 1)
    assert "BYD Han L 2026" in s0 and "BYD Han L 2026" in s1


def test_entity_grounding_2026_offline_timeout_and_learned_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    learned_file = tmp_path / "knowledge" / "learned_entities.json"
    engine = EntityGroundingEngine(cache_path=learned_file)

    res_byd = engine.resolve("BYD Han L 2026 car. dubai near desert roads", allow_online=False)
    assert "byd_han_l_2026" in res_byd["entity_ids"]
    han = next(e for e in res_byd["entities"] if e["id"] == "byd_han_l_2026")
    assert "fastback sedan" in han["visual_geometry"]
    assert "Loong Face" in han["visual_geometry"]
    assert "Chinese-knot taillight bar" in han["visual_geometry"]

    composed = EntityGroundingEngine.compose_grounded_prompt("BYD Han L 2026 near Dubai desert road at sunset", res_byd)
    assert "fastback sedan" in composed
    assert "sunset" in composed

    # Test Image Studio prompt architect wires grounding without pre-1900 desert override
    arch = neural_image_ensemble.architect_image_prompt("BYD Han L 2026 in Dubai desert highway")
    assert arch["prompt_contract"]["era_classification"] == "modern_contemporary"
    assert "byd_han_l_2026" in arch["grounded_entities"]
    assert "fastback sedan" in arch["english_prompt"]

    # Test online lookup + atomic persistence + silent timeout fallback
    monkeypatch.setenv("RHENIUM_HEADLESS", "0")
    try:
        def _fake_online_ok(query: str, timeout_s: float = 2.5) -> dict[str, Any]:
            assert timeout_s <= 2.5
            return {
                "id": "learned_rivian_r3x",
                "canonical_name": "Rivian R3X",
                "category": "learned_entity",
                "era": "modern_contemporary",
                "aliases": ["rivian r3x"],
                "visual_geometry": "compact retro-modern electric rally hatchback with vertical stadium LED headlights",
                "lighting_signature": "vertical stadium DRLs",
                "materials": "matte slate cladding",
                "proportions": "compact rally hatchback",
                "source": "online_learned",
            }

        monkeypatch.setattr(engine, "_online_lookup", _fake_online_ok)
        res_online = engine.resolve("Rivian R3X driving on mountain gravel", allow_online=True, timeout_s=2.5)
        assert res_online["online_lookup_used"] is True
        assert "learned_rivian_r3x" in res_online["entity_ids"]
        assert learned_file.is_file()

        # New instance loads learned entity offline without calling online lookup
        engine2 = EntityGroundingEngine(cache_path=learned_file)
        res_offline_hit = engine2.resolve("Rivian R3X at dusk", allow_online=False)
        assert "learned_rivian_r3x" in res_offline_hit["entity_ids"]

        # Silent offline fallback when online lookup returns None (e.g. 2.5s timeout / no network)
        monkeypatch.setattr(engine2, "_online_lookup", lambda q, timeout_s=2.5: None)
        res_miss = engine2.resolve("UnknownConceptXYZ 2026", allow_online=True, timeout_s=2.5)
        assert res_miss["online_lookup_used"] is False
        assert res_miss["entities"] == []
    finally:
        monkeypatch.setenv("RHENIUM_HEADLESS", "1")


def test_stage_cache_hit_miss_and_bounded_lru_eviction(tmp_path: Path) -> None:
    cache = StageCache(cache_dir=tmp_path / "cache", max_bytes=120)
    k1 = cache.make_key("gemma_embeds", {"prompt": "BYD Han L 2026", "seed": 1})
    k2 = cache.make_key("gemma_embeds", {"prompt": "BYD Tang L 2026", "seed": 2})

    assert cache.get_path("gemma_embeds", k1) is None
    cache.put_bytes("gemma_embeds", k1, b"A" * 80, ext=".bin")
    assert cache.get_path("gemma_embeds", k1) is not None

    time.sleep(0.01)
    # Inserting k2 (80 bytes) exceeds 120B cap -> evicts LRU k1
    cache.put_bytes("gemma_embeds", k2, b"B" * 80, ext=".bin")
    assert cache.total_bytes() <= 120
    assert cache.get_path("gemma_embeds", k1) is None
    assert cache.get_path("gemma_embeds", k2) is not None


def test_temporal_physics_critic_no_false_positive_when_entropy_high(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = [np.full((64, 64, 3), 100 + i * 2, dtype=np.uint8) for i in range(6)]
    # Reproduce exact case: residual_non_rigid_flow=0.2154 (<0.22) + spatial_motion_entropy=0.679 (>=0.35)
    monkeypatch.setattr(
        temporal_physics_critic,
        "compute_camera_compensated_residual_flow",
        lambda _a, _b: {
            "residual_non_rigid_flow": 0.2154,
            "p90_residual_flow": 0.45,
            "spatial_motion_entropy": 0.679,
            "method": "mock_valid_neural",
        },
    )
    audit = temporal_physics_critic.audit_frame_sequence(frames, require_non_rigid_motion=True)
    assert audit["passed"] is True
    assert audit["rejection_code"] is None

    # True static shaker: BOTH flow < 0.22 AND entropy < 0.35 -> MUST reject
    monkeypatch.setattr(
        temporal_physics_critic,
        "compute_camera_compensated_residual_flow",
        lambda _a, _b: {
            "residual_non_rigid_flow": 0.05,
            "p90_residual_flow": 0.09,
            "spatial_motion_entropy": 0.12,
            "method": "mock_shaker",
        },
    )
    bad = temporal_physics_critic.audit_frame_sequence(frames, require_non_rigid_motion=True)
    assert bad["passed"] is False
    assert bad["rejection_code"] == "FAKE_STATIC_SHAKER"


def test_metal_memory_guard_18gb_caps_sequential_eviction_and_cancel() -> None:
    limits_18 = compute_metal_limits(total_ram_gb=18.0)
    assert limits_18["memory_limit_gb"] <= 11.5
    assert limits_18["cache_limit_gb"] <= 1.5
    assert limits_18["tier"] == "18gb_zero_swap"

    token = CancellationToken()
    with MetalStageGuard("stage1_gemma", cancel_token=token, total_ram_gb=18.0, apply_limits=False) as g1:
        assert get_active_stage() == "stage1_gemma"
        assert g1.limits["memory_limit_gb"] <= 11.5
    assert get_active_stage() is None

    with MetalStageGuard("stage2_dit", cancel_token=token, total_ram_gb=18.0, apply_limits=False):
        assert get_active_stage() == "stage2_dit"
    assert get_active_stage() is None

    token.cancel()
    with (
        pytest.raises(GenerationCancelledError) as exc_info,
        MetalStageGuard("stage_cancelled", cancel_token=token, total_ram_gb=18.0, apply_limits=False),
    ):
        pass
    assert exc_info.value.code == "CANCELLED"


def test_arabic_tts_normalizer_glossary_and_av_sync(tmp_path: Path) -> None:
    overrides_path = tmp_path / "pronunciation_overrides.json"
    norm = ArabicTTSNormalizer(overrides_path=overrides_path)

    sample = "بنى الحجاج مدينة واسط سنة 702م الموافق 83هـ بارتفاع 52م في الدولة الأموية"
    normalized = norm.normalize(sample)
    assert "702 ميلادي" in normalized
    assert "83 هجري" in normalized
    assert "52 متراً" in normalized
    assert "702 متراً" not in normalized
    assert "وَاسِط" in normalized
    assert "الْحَجَّاج" in normalized
    assert "الْأُمَوِيَّة" in normalized

    # Custom user override
    norm.set_override("رينيوم", "رِينْيُوم")
    assert "رِينْيُوم" in norm.normalize("منصة رينيوم الذكية")

    # Ensure neural_tts preprocess runs normalizer cleanly before number->words
    spoken = neural_tts.preprocess_arabic_for_tts("أسس الحجاج واسط عام 702م", normalizer=norm)
    assert "ميلادي" in spoken
    assert "وَاسِط" in spoken
    assert "متراً" not in spoken

    # Enforce scene_video_duration >= scene_audio_duration + 0.35s & .srt generation
    short_mp4 = tmp_path / "short_scene.mp4"
    frames = []
    for i in range(12):
        im = Image.new("RGB", (160, 96), (30, 40, 60))
        dr = ImageDraw.Draw(im)
        dr.rectangle([10 + i * 5, 20, 40 + i * 5, 60], fill=(200, 160, 80))
        frames.append(np.asarray(im, dtype=np.uint8))
    temporal_physics_critic.encode_frames_mp4(frames, short_mp4, fps=12)  # ~1.0s
    aligned_dur = cinema_video_stack.align_scene_av_duration(short_mp4, audio_dur_s=1.8, tail_pad_s=0.35, fps=12)
    assert aligned_dur >= 1.8 + 0.34

    srt = write_srt_sidecar(
        [
            {"start_sec": 0.0, "end_sec": 2.15, "narration_ar": "المشهد الأول"},
            {"start_sec": 2.15, "end_sec": 4.5, "narration_ar": "المشهد الثاني"},
        ],
        tmp_path / "out.srt",
    )
    srt_txt = srt.read_text(encoding="utf-8")
    assert "00:00:00,000 --> 00:00:02,150" in srt_txt
    assert "المشهد الأول" in srt_txt


def test_api_error_codes_cancel_and_ephemeral_isolation(client: Any) -> None:
    before_convs = client.get("/api/conversations").json()["conversations"]
    before_ids = {c["id"] for c in before_convs}

    # 1. Non-weight error must NOT emit MISSING_WEIGHTS
    r_bad_cam = client.post(
        "/api/video/generate",
        json={
            "prompt": "BYD Han L 2026 on Dubai highway",
            "model_id": "rhenium-cinema-stack",
            "scene_beats": [{"start_sec": 0, "end_sec": 2, "camera": "bad_cam", "prompt": "x"}],
            "ephemeral": True,
            "test_session": True,
        },
    )
    assert r_bad_cam.status_code == 400

    # 2. Ephemeral / test_session video & image jobs NEVER pollute production Chats sidebar
    r_job = client.post(
        "/api/video/generate",
        json={
            "prompt": "BYD Han L 2026 car. dubai near desert roads",
            "model_id": "rhenium-cinema-stack",
            "duration_sec": 8.0,
            "auto_bootstrap": True,
            "ephemeral": True,
            "test_session": True,
        },
    )
    assert r_job.status_code == 200
    job_data = r_job.json()
    assert job_data["prompt_contract"]["era_classification"] == "modern_contemporary"
    assert "byd_han_l_2026" in job_data["grounded_entities"]

    # 3. Cancel endpoint marks job cancelled cleanly
    r_cancel = client.post(f"/api/video/cancel/{job_data['job_id']}")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["cancelled"] is True

    # 4. Ephemeral conversation upsert stays out of production DB list
    r_ephem_chat = client.post(
        "/api/conversations",
        json={"title": "Automated Gate Smoke Test", "ephemeral": True, "test_session": True, "tree": {}},
    )
    assert r_ephem_chat.status_code == 200

    after_convs = client.get("/api/conversations").json()["conversations"]
    after_ids = {c["id"] for c in after_convs}
    assert after_ids == before_ids

    # 5. Frontend VideoStudioPanel guards stale video & honest MISSING_WEIGHTS check
    panel_src = (ROOT / "web_studio/src/components/VideoStudioPanel.tsx").read_text(encoding="utf-8")
    assert 'errorCode === "MISSING_WEIGHTS"' in panel_src
    assert "hasJobOverlay ? null : item" in panel_src
    assert "cancelVideoJob" in panel_src
