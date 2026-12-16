"""Regression tests for RHENIUM v1.0 Universal Story Architect, Arabic Numeral/Brand Gate & Thermal Relief."""
from __future__ import annotations

from rhenium_stack import (
    _ltx23_worker,
    arabic_editorial_gate,
    cinema_video_stack,
    universal_story_architect,
    video_dit_engine,
)


def test_universal_domain_classifier_covers_all_knowledge_fields() -> None:
    assert universal_story_architect.classify_universal_domain("تاريخ الأندلس وقرطبة")[0] == "historical_civilization"
    assert universal_story_architect.classify_universal_domain("استكشاف المريخ وتلسكوب جيمس ويب")[0] == "space_astronomy"
    assert universal_story_architect.classify_universal_domain("تعديل الجينات بتقنية CRISPR وعلاج الخلايا")[0] == "medicine_biology"
    assert universal_story_architect.classify_universal_domain("الحوسبة الكمية والاندماج النووي")[0] == "hard_science_physics"
    assert universal_story_architect.classify_universal_domain("القطارات المغناطيسية والسيارات الطائرة")[0] == "engineering_transport_ai"
    assert universal_story_architect.classify_universal_domain("تأثير سلاسل الإمداد على اقتصاد العالم")[0] == "economy_geopolitics"
    assert universal_story_architect.classify_universal_domain("البراكين والمحيطات العميقة")[0] == "nature_earth_climate"


def test_arabic_editorial_gate_fixes_hundreds_brands_and_weak_phrasing() -> None:
    s1 = "تطور شركات مثل إربص طائرات تحلق بسرعة 300 كيلومتراً في الساعة"
    f1 = arabic_editorial_gate.repair_arabic_documentary_script(s1)
    assert "إيرباص" in f1
    assert "300 كيلومترٍ" in f1

    s2 = "تصل سرعتها إلى ستمئة كيلومتراً وتختبر سيارات مزودة بمحركات طيارة"
    f2 = arabic_editorial_gate.repair_arabic_documentary_script(s2)
    assert "ستمئةِ كيلومترٍ" in f2
    assert "تُخْتَبَرُ سيارات" in f2
    assert "بمراوحَ كهربائيةٍ عمودية" in f2


def test_thermal_relief_cutaway_budget_and_continuity_lock() -> None:
    # 4.0s scene -> SINGLE 81-frame pass (never splits into 2-3 GPU passes!)
    one_shot = cinema_video_stack._plan_audio_driven_cutaways(4.0, "Silver bullet train on viaduct", "Dynamic: ")
    assert len(one_shot) == 1
    assert one_shot[0]["num_frames"] == 81

    # Even an 8.0s scene is strictly capped at MAX 2 continuity-locked passes (never 3!)
    two_shots = cinema_video_stack._plan_audio_driven_cutaways(8.0, "Silver bullet train on viaduct", "Dynamic: ")
    assert len(two_shots) == 2
    assert "EXACT SAME" in two_shots[1]["prompt"]

    # 3+ shots select cool 576x320 grid (-25% GPU tokens vs 640x384)
    gov = video_dit_engine.TimeBudgetGovernor()
    prof3 = gov.plan_shot_profile(duration_sec=5.0, aspect="16:9", fps=24, n_shots=3)
    assert (prof3["dit_width"], prof3["dit_height"]) == (576, 320)


def test_adaptive_thermal_breathe_scales_with_thermal_state(monkeypatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr(_ltx23_worker.time, "sleep", lambda s: slept.append(float(s)))
    monkeypatch.setattr(_ltx23_worker, "_clear_mlx", lambda: None)

    monkeypatch.setattr(_ltx23_worker, "_read_macos_thermal_level", lambda: 0)
    assert _ltx23_worker._adaptive_thermal_breathe(45.0) == 3.0

    monkeypatch.setattr(_ltx23_worker, "_read_macos_thermal_level", lambda: 1)
    assert _ltx23_worker._adaptive_thermal_breathe(45.0) == 7.5

    monkeypatch.setattr(_ltx23_worker, "_read_macos_thermal_level", lambda: 2)
    assert _ltx23_worker._adaptive_thermal_breathe(45.0) == 14.0
    assert slept == [3.0, 7.5, 14.0]
