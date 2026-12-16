"""Wave 1 verification tests for RHENIUM v1.0 Zero-Freeze Audio-Driven Video Architecture."""
from __future__ import annotations

import numpy as np

from rhenium_stack import arabic_editorial_gate, cinema_video_stack, video_dit_engine


def test_arabic_editorial_gate_repairs_grammar_diacritics_and_numerals() -> None:
    raw1 = "تطور شركات طيران كهربائية تحلق بسرعة 150 كيلومترا فوق المدن"
    fix1 = arabic_editorial_gate.repair_arabic_documentary_script(raw1)
    assert "طائراتٍ كهربائيةً" in fix1
    assert "تُحَلِّقُ" in fix1
    assert "150 كيلومتراً" in fix1

    raw2 = "تسر القطارات فائق السرعة إلى 603 كيلومترا في الساعة"
    fix2 = arabic_editorial_gate.repair_arabic_documentary_script(raw2)
    assert "تَصِلُ" in fix2
    assert "فائقةُ السرعة" in fix2
    assert "603 كيلومتراتٍ" in fix2

    raw3 = "تستخدم التقنيات الحديثة في تنظيم المرور"
    fix3 = arabic_editorial_gate.repair_arabic_documentary_script(raw3)
    assert "تُسْتَخْدَمُ" in fix3


def test_audio_driven_cutaways_guarantee_zero_freeze_frame_budget() -> None:
    short_plan = cinema_video_stack._plan_audio_driven_cutaways(3.1, "Bullet train on viaduct", "Dynamic: ")
    assert len(short_plan) == 1
    assert short_plan[0]["num_frames"] in (65, 73)
    assert (short_plan[0]["num_frames"] / 24.0) * 1.18 >= 3.1

    long_plan = cinema_video_stack._plan_audio_driven_cutaways(6.2, "Bullet train on viaduct", "Dynamic: ")
    assert len(long_plan) == 2
    assert long_plan[0]["prompt"] != long_plan[1]["prompt"]
    total_native_s = sum(s["num_frames"] for s in long_plan) / 24.0
    assert total_native_s * 1.18 >= 6.2


def test_luma_only_unsharp_and_black_frame_watchdog() -> None:
    good = np.full((64, 96, 3), 130, dtype=np.uint8)
    bad_black = np.zeros((64, 96, 3), dtype=np.uint8)
    repaired = video_dit_engine._sanitize_corrupt_frames([good, bad_black, good, good])
    assert float(np.mean(repaired[1])) > 100.0

    up = video_dit_engine._upscale_luma_unsharp(good, 192, 128)
    assert up.size == (192, 128)
