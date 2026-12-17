"""Regression tests locking all 5 root-cause fixes in RHENIUM v1.0 (Story Architect, Worker Stability, TTS Pace, Duration & Continuity)."""
from __future__ import annotations

from pathlib import Path

from rhenium_stack import arabic_editorial_gate, cinema_video_stack, neural_tts


def test_narrative_compiler_always_runs_universal_story_architect_with_schema() -> None:
    src = Path("rhenium_stack/narrative_compiler.py").read_text(encoding="utf-8")
    assert 'isinstance(schema, dict) and "scenes" in (schema.get("properties") or {})' in src


def test_worker_governor_never_slashes_steps_to_4_or_frames_to_25() -> None:
    src = Path("rhenium_stack/_ltx23_worker.py").read_text(encoding="utf-8")
    assert "active_steps = min(active_steps, 4)" not in src
    assert "max_frames_cap = 25" not in src
    assert "stepdown_grid = (512, 256)" in src


def test_arabic_editorial_and_tts_fix_semantics_eastern_digits_and_pace() -> None:
    bad = "تطور شركات كهربائية سيارات بسرعة تصل إلى ٣٠٠ كيلومتراً وتستخدم الطاقة الشمسية"
    fixed = arabic_editorial_gate.repair_arabic_documentary_script(bad)
    assert "شركات كهربائية" not in fixed
    assert "300 كيلومترٍ" in fixed
    assert "تُسْتَخْدَمُ الطاقة" in fixed

    bad2 = "تستخدم قطارات فائقة السرعة بسرعة تصل إلى 600 كيلومتراً وتنتج شركات طاقة نظيفةً بطاريات"
    fixed2 = arabic_editorial_gate.repair_arabic_documentary_script(bad2)
    assert "السرعة بسرعة" not in fixed2
    assert "600 كيلومترٍ" in fixed2
    assert "بطارياتٍ متقدمةً" in fixed2

    tts_out = neural_tts.preprocess_arabic_for_tts("تصل سرعتها إلى 300 كيلومتراً و 600 كيلومتراً")
    assert "كيلومتراً" not in tts_out
    assert "ثلاثمئة كيلومترٍ" in tts_out or "ثلاثمائة كيلومترٍ" in tts_out
    assert "ستمئة كيلومترٍ" in tts_out or "ستمائة كيلومترٍ" in tts_out

    tts_src = Path("rhenium_stack/neural_tts.py").read_text(encoding="utf-8")
    assert 'edge_tts.Communicate(text, voice=voice, rate="+10%")' in tts_src


def test_explicit_arabic_prompt_duration_honored_over_ui_dropdown() -> None:
    assert cinema_video_stack._extract_prompt_explicit_duration("اصنع فيديو عن النقل، بما يتوافق مع مدة فيديو ١٥ ثانية") == 15.0
    assert cinema_video_stack._extract_prompt_explicit_duration("Create a 12 seconds documentary on Mars") == 12.0
    assert cinema_video_stack._extract_prompt_explicit_duration("تاريخ الحضارة العباسية في عام 836") is None


def test_single_shot_up_to_475s_prevents_vehicle_morphing_and_uses_complementary_broll() -> None:
    single = cinema_video_stack._plan_audio_driven_cutaways(4.5, "Black electric sedan on coastal highway", "Dynamic: ")
    assert len(single) == 1
    assert single[0]["num_frames"] == 81

    dual = cinema_video_stack._plan_audio_driven_cutaways(6.2, "Black electric sedan on coastal highway", "Dynamic: ")
    assert len(dual) == 2
    assert "cockpit" in dual[1]["prompt"]
    assert "EXACT SAME" in dual[1]["prompt"]
