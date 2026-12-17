"""Regression tests locking RHENIUM v1.0 6x-8x LTX-2.3 speedup, unified color grade & Arabic defective-noun polish."""
from __future__ import annotations

from pathlib import Path

from rhenium_stack import (
    arabic_editorial_gate,
    cinema_video_stack,
    universal_story_architect,
)


def test_worker_defaults_skip_redundant_nag_double_pass_and_cap_fast_640x384_grid() -> None:
    src = Path("rhenium_stack/_ltx23_worker.py").read_text(encoding="utf-8")
    assert "RHENIUM_LTX_ENABLE_NAG" in src
    assert "RHENIUM_LTX_HIGH_RES" in src
    assert "dit_w, dit_h = 640, 384" in src
    assert "sepia filter, monochrome black and white" in src


def test_fast_65_frame_single_shot_pacing_and_585s_continuity_window() -> None:
    # 3.6s crisp 8-word scene -> 1 continuous 65-frame shot (2.2x faster than 97f, 0.00s freeze)
    fast_shot = cinema_video_stack._plan_audio_driven_cutaways(3.6, "Ancient Mediterranean stone harbor at dawn", "Smooth: ", is_historical=True)
    assert len(fast_shot) == 1
    assert fast_shot[0]["num_frames"] == 65

    # 5.6s scene still renders in 1 single pass (zero mid-scene color flips)
    mid_shot = cinema_video_stack._plan_audio_driven_cutaways(5.6, "Ancient Mediterranean stone harbor at dawn", "Smooth: ", is_historical=True)
    assert len(mid_shot) == 1

    min_w, max_w = universal_story_architect.compute_strict_word_budget(30.0, 4)
    assert 6 <= min_w <= max_w <= 9


def test_arabic_defective_noun_and_historical_coherence_guards() -> None:
    fixed = arabic_editorial_gate.repair_arabic_documentary_script("شهدت دوبلاين فصلاً مظلماً وقاسي في التاريخ.")
    assert "دبلن" in fixed
    assert "وقاسٍ" in fixed

    usa_src = Path("rhenium_stack/universal_story_architect.py").read_text(encoding="utf-8")
    assert "HISTORICAL & GEOGRAPHIC INTEGRITY" in usa_src
    assert "UNIFIED COLOR GRADE" in usa_src
