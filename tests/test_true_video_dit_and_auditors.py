"""Verification Suite for Real Video DiT, Anti-Shaker Homography, CLIP Pixel Auditor & Animated Cartography."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from rhenium_stack import (
    cartographic_engine,
    narrative_compiler,
    neural_tts,
    pixel_anachronism_auditor,
    temporal_physics_critic,
)

os.environ.setdefault("RHENIUM_HEADLESS", "1")
ROOT = Path(__file__).resolve().parents[1]

AL_HAJJAJ_PROMPT = (
    "أريد أن تقوم بصنع فيديو باللغة العربية عن العراق وما بعده من الشرق للدولة الأموية "
    "في عهد الحجاج وأهم أوثق أشهر قصص إنجازاته فقط لا ما يلام عليه من بلايا فعلها "
    "وأن تكون بلهجة عربية فصيحة دقيقة بلا أخطاء"
)


def test_zero_zoompan_and_zero_depth_parallax_shakers() -> None:
    cinema_src = (ROOT / "rhenium_stack/cinema_video_stack.py").read_text(encoding="utf-8")
    dit_src = (ROOT / "rhenium_stack/video_dit_engine.py").read_text(encoding="utf-8")
    assert "_zoompan_expr" not in cinema_src
    assert "zoompan=" not in cinema_src
    assert "synthesize_depth_parallax_motion" not in dit_src


def test_anti_shaker_homography_rejects_shaken_still_and_accepts_non_rigid_motion() -> None:
    rng = np.random.default_rng(123)
    # Rich textured static scene (mudbrick courtyard pattern)
    tex = rng.integers(35, 220, (240, 384, 3), dtype=np.uint8)
    base = Image.fromarray(tex, mode="RGB")

    # 1) Shaken / zoomed static PNG: global homography aligns it -> residual < 0.22 -> REJECTED
    shaken: list[np.ndarray] = []
    for i in range(10):
        dx = round(3.5 * np.sin(i * 0.9)) + i
        dy = round(2.5 * np.cos(i * 0.8))
        crop = base.crop((8 + dx, 6 + dy, 384 - 16 + dx, 240 - 12 + dy)).resize((320, 192), Image.Resampling.BILINEAR)
        shaken.append(np.asarray(crop, dtype=np.uint8))

    res_shaken = temporal_physics_critic.audit_frame_sequence(shaken, require_non_rigid_motion=True)
    assert res_shaken["passed"] is False
    assert res_shaken["rejection_code"] == "FAKE_STATIC_SHAKER"
    assert res_shaken["residual_non_rigid_flow"] < 0.22

    with pytest.raises(temporal_physics_critic.FakeStaticShakerError):
        temporal_physics_critic.audit_and_repair_shot(shaken, require_non_rigid_motion=True)

    # 2) Articulated non-rigid moving actors + fluttering banners -> PASSES
    living: list[np.ndarray] = []
    bg_320 = base.resize((320, 192), Image.Resampling.BILINEAR)
    for i in range(10):
        t = i / 9.0
        fr = bg_320.copy()
        dr = ImageDraw.Draw(fr)
        # Moving riders + waving crimson banners + rising dust cloud
        rx = int(30 + t * 220)
        dr.ellipse([rx - 22, 110, rx + 22, 160], fill=(212, 162, 68))
        dr.rectangle([rx - 10, 82, rx + 12, 118], fill=(160, 48, 36))
        bx = int(260 - t * 170)
        dr.polygon([(bx, 30), (bx + 48, 42 + int(10 * np.sin(i))), (bx + 36, 76), (bx - 6, 62)], fill=(196, 52, 44))
        dx_dust = int(50 + t * 180)
        dr.ellipse([dx_dust - 28, 146, dx_dust + 28, 184], fill=(204, 186, 152))
        living.append(np.asarray(fr, dtype=np.uint8))

    res_living = temporal_physics_critic.audit_frame_sequence(living, require_non_rigid_motion=True)
    assert res_living["passed"] is True
    assert res_living["rejection_code"] is None
    assert res_living["residual_non_rigid_flow"] >= 0.22
    assert res_living["spatial_motion_entropy"] >= 0.35


def test_clip_pixel_anachronism_auditor_rejects_modern_room_and_passes_historical(tmp_path: Path) -> None:
    modern_png = tmp_path / "modern_tv.png"
    hist_png = tmp_path / "umayyad_gate.png"
    Image.new("RGB", (256, 256), (30, 32, 38)).save(modern_png)
    Image.new("RGB", (256, 256), (196, 162, 110)).save(hist_png)

    def _mock_clip_scorer(path: Path, forbidden: list[str], authentic: list[str]) -> dict[str, object]:
        if "modern" in path.name:
            return {
                "anachronism_prob": 0.91,
                "max_forbidden_prob": 0.62,
                "authentic_prob": 0.09,
                "top_forbidden_concept": forbidden[1],
                "top_authentic_concept": authentic[0],
                "scorer": "mock_clip",
            }
        return {
            "anachronism_prob": 0.06,
            "max_forbidden_prob": 0.02,
            "authentic_prob": 0.94,
            "top_forbidden_concept": forbidden[0],
            "top_authentic_concept": authentic[0],
            "scorer": "mock_clip",
        }

    bad_audit = pixel_anachronism_auditor.audit_keyframe_pixels(
        modern_png, era_tag="umayyad", threshold=0.28, scorer=_mock_clip_scorer
    )
    assert bad_audit["passed"] is False
    assert bad_audit["anachronism_prob"] > 0.28

    rej = pixel_anachronism_auditor.build_anachronism_rejection("scene_0", bad_audit, "umayyad")
    assert rej["event"] == "VisualAnachronismRejection"
    assert "zero modern technology" in rej["tightened_prompt_suffix"]

    good_audit = pixel_anachronism_auditor.audit_keyframe_pixels(
        hist_png, era_tag="umayyad", threshold=0.28, scorer=_mock_clip_scorer
    )
    assert good_audit["passed"] is True
    assert good_audit["anachronism_prob"] < 0.28


def test_animated_50m_vector_cartography_renders_sequential_mp4(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "umayyad_east_map.mp4"
    res = cartographic_engine.render_animated_map_clip(
        "خريطة العراق وما بعده من الشرق للدولة الأموية في عهد الحجاج وواسط والكوفة وخراسان وسمرقند والسند",
        out_mp4,
        duration_s=2.0,
        fps=16,
        width=640,
        height=360,
    )
    assert res["ok"] is True
    assert res["animated"] is True
    assert res["frames"] >= 24
    assert res["overlap_count"] == 0
    assert res["dataset"] == "natural_earth_50m"
    assert out_mp4.is_file() and out_mp4.stat().st_size > 20_000
    assert any(c in res["placed_labels"] for c in ("واسط", "الكوفة", "البصرة", "سمرقند", "دمشق"))

    # Verify the exported MP4 actually animates across frames (not frozen!)
    motion = temporal_physics_critic.verify_mp4_non_rigid_motion(
        out_mp4, min_residual_flow=0.05, min_spatial_entropy=0.10
    )
    assert motion["frame_count"] >= 24
    assert motion["mean_flow_mag"] > 0.02


def test_meta_instruction_splitter_and_anti_echo_gates() -> None:
    split = narrative_compiler.split_meta_instructions(AL_HAJJAJ_PROMPT)
    assert "أريد أن" not in split["topic_clean"]
    assert "بلهجة عربية" not in split["topic_clean"]
    assert "لا ما يلام" not in split["topic_clean"]
    assert "الحجاج" in split["topic_clean"] and "العراق" in split["topic_clean"]
    assert split["positive_focus_only"] is True

    # Meta-instruction leak MUST fail verify_story_graph
    leaked = {
        "title_ar": "إنجازات الحجاج",
        "scenes": [
            {
                "beat": "hook",
                "narration_ar": "أريد أن تقوم بصنع فيديو بلهجة عربية فصيحة عن بناء مدينة واسط الحصينة.",
                "key_entities": ["واسط", "الحجاج"],
                "visual_prompt_en": "Umayyad horsemen approaching fortified mudbrick Wasit citadel at sunrise",
                "engine": "neural_fast",
                "camera_motion": "zoom_in",
            },
            {
                "beat": "context",
                "narration_ar": "امتدت ولاية العراق والمشرق من الكوفة والبصرة نحو خراسان وما وراء النهر.",
                "key_entities": ["العراق", "الكوفة", "خراسان"],
                "visual_prompt_en": "Historical atlas of Iraq Kufa and Khorasan eastern frontier",
                "engine": "cartography",
                "map_focus": {"highlight_empire": "umayyad_east", "highlight_cities": ["الكوفة", "واسط", "خراسان"]},
                "camera_motion": "pan_right",
            },
            {
                "beat": "rising_action",
                "narration_ar": "عُرّبت الدواوين ونُظّمت السجلات الرسمية في قصور الإدارة لتوحيد العمل الإداري.",
                "key_entities": ["الدواوين", "الإدارة"],
                "visual_prompt_en": "Umayyad scribes writing Arabic parchment scrolls in stone diwan administration hall",
                "engine": "neural_fast",
                "camera_motion": "pan_left",
            },
            {
                "beat": "climax",
                "narration_ar": "نُقّطت حروف المصحف الشريف وضُربت العملة الإسلامية الموحدة بدقة متناهية.",
                "key_entities": ["المصحف", "العملة"],
                "visual_prompt_en": "Calligrapher marking diacritics on parchment Quran manuscript beside minted gold dinar coin",
                "engine": "neural_fast",
                "camera_motion": "zoom_in",
            },
            {
                "beat": "resolution",
                "narration_ar": "تقدمت الرايات نحو سمرقند والسند لتزدهر التجارة والزراعة عبر القنوات المائية.",
                "key_entities": ["سمرقند", "السند", "القنوات"],
                "visual_prompt_en": "Umayyad cavalry marching toward Samarkand and Sindh past irrigated palm canals",
                "engine": "neural_fast",
                "camera_motion": "zoom_out",
            },
        ],
    }
    rep_leak = narrative_compiler.verify_story_graph(leaked, AL_HAJJAJ_PROMPT, min_scenes=5)
    assert rep_leak["ok"] is False
    assert any("meta_instruction_leak" in r for r in rep_leak["reasons"])

    # Arabic characters inside visual_prompt_en MUST fail verify_story_graph
    ar_vis = {
        **leaked,
        "scenes": [
            {
                **leaked["scenes"][0],
                "narration_ar": "شُيّدت مدينة واسط الحصينة على ضفاف دجلة لتغدو مركزاً إدارياً وعسكرياً راسخاً.",
                "visual_prompt_en": "Umayyad fortress واسط beside Tigris river",
            },
            *leaked["scenes"][1:],
        ],
    }
    rep_ar = narrative_compiler.verify_story_graph(ar_vis, AL_HAJJAJ_PROMPT, min_scenes=5)
    assert rep_ar["ok"] is False
    assert any("arabic_in_visual_prompt" in r for r in rep_ar["reasons"])


def test_ambient_bed_and_sidechain_ducking(tmp_path: Path) -> None:
    narr = tmp_path / "narr.wav"
    amb = tmp_path / "amb.wav"
    out = tmp_path / "mixed.wav"
    neural_tts.synthesize_scenes_concurrent(
        [{"narration_ar": "مشهد تاريخي وثائقي", "target_sec": 2.0}],
        tmp_path / "tts",
    )
    tts_wav = next((tmp_path / "tts").glob("scene_*.wav"))
    assert tts_wav.is_file()
    neural_tts.generate_ambient_bed_wav(amb, 2.5)
    assert amb.is_file() and amb.stat().st_size > 10_000
    res = neural_tts.mix_narration_with_ambient_bed(tts_wav, amb, out)
    assert res["sidechain_ducked"] is True
    assert out.is_file() and out.stat().st_size > 10_000
    _ = narr
