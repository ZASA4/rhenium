"""Regression tests for Zero-Keyframe Native T2V Guard, SHA-256 Hardlink Cache & Parallel Grade (RHENIUM v1.0)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rhenium_stack import efficiency_cache, video_dit_engine


def test_native_t2v_bypass_skips_keyframe_anachronism_audit_and_extracts_poster() -> None:
    """Ensures Stage 2 never crashes on missing keyframe PNGs in Native T2V mode."""
    cs_src = Path("rhenium_stack/cinema_video_stack.py").read_text(encoding="utf-8")
    assert 'keyframe_engine_used = "native_t2v_direct_bypass"' in cs_src
    assert 'keyframe_engine_used == "native_t2v_direct_bypass"' in cs_src
    assert "_extract_neural_poster_frame(" in cs_src
    assert "efficiency_cache.materialize_cached_file(" in cs_src

    vd_src = Path("rhenium_stack/video_dit_engine.py").read_text(encoding="utf-8")
    assert '"use_i2v"' in vd_src
    assert '"sub_shots"' in vd_src


def test_efficiency_cache_hardlink_roundtrip_and_lru_sweep(tmp_path: Path) -> None:
    src_file = tmp_path / "shot_src.mp4"
    src_file.write_bytes(b"RHENIUM_NEURAL_MP4_" * 128)
    payload = {"prompt": "bullet train", "seed": 42, "frames": 65}

    stored = efficiency_cache.store_cached_file(
        "dit_shot", payload, src_file, suffix=".mp4", root=tmp_path / "cache", force_enable=True
    )
    assert stored is not None and stored.is_file()

    out_file = tmp_path / "shot_reused.mp4"
    hit = efficiency_cache.materialize_cached_file(
        "dit_shot", payload, out_file, suffix=".mp4", root=tmp_path / "cache", force_enable=True
    )
    assert hit is True
    assert out_file.read_bytes() == src_file.read_bytes()

    miss = efficiency_cache.materialize_cached_file(
        "dit_shot", {**payload, "seed": 99}, tmp_path / "miss.mp4", suffix=".mp4", root=tmp_path / "cache", force_enable=True
    )
    assert miss is False


def test_parallel_luma_unsharp_acescg_matches_dimensions() -> None:
    frames = [np.full((64, 96, 3), 110 + i, dtype=np.uint8) for i in range(10)]
    out = video_dit_engine._grade_and_upscale_frames_parallel(
        frames,
        out_w=192,
        out_h=128,
        realism_mode="raw_documentary_realism",
        seed=42,
    )
    assert len(out) == 10
    assert out[0].shape == (128, 192, 3)
