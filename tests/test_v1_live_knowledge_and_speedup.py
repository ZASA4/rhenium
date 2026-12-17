"""Regression tests for RHENIUM v1.0 5-Source Live World Knowledge, Broadcast Units, Speedup & <3s Studio Remix."""
from __future__ import annotations

import datetime
import subprocess
from pathlib import Path

from rhenium_stack import (
    arabic_editorial_gate,
    cinema_video_stack,
    live_knowledge_grounding,
    neural_tts,
    studio_remix_engine,
    universal_story_architect,
)


def test_live_knowledge_temporal_clock_cross_lingual_bridge_and_rss_parser() -> None:
    t = live_knowledge_grounding.get_temporal_context(datetime.datetime(2026, 12, 17, tzinfo=datetime.UTC))
    assert t["iso_date"] == "2026-12-17"
    assert t["label_ar"] == "ديسمبر 2026"
    assert t["label_en"] == "December 2026"

    # Cross-lingual Arabic -> English scientific concept bridge for arXiv & global tech news
    en_q = live_knowledge_grounding._extract_english_search_terms("أحدث تطورات الذكاء الاصطناعي والرقائق وبطاريات الحالة الصلبة")
    assert "artificial" in en_q.lower()
    assert "semiconductor" in en_q.lower()
    assert "solid-state" in en_q.lower()

    sample_rss = """
    <rss><channel>
      <item>
        <title><![CDATA[Major solid-state battery milestone announced for 2026 EVs - Reuters]]></title>
        <pubDate>Thu, 10 Dec 2026 09:00:00 GMT</pubDate>
        <source url="https://reuters.com">Reuters</source>
      </item>
    </channel></rss>
    """
    parsed = live_knowledge_grounding._parse_google_news_rss(sample_rss)
    assert len(parsed) == 1
    assert "solid-state battery" in parsed[0]["title"]
    assert parsed[0]["source"] == "Reuters"

    blk = live_knowledge_grounding.format_live_grounding_prompt_block({
        "temporal": t,
        "news_recent": parsed,
        "encyclopedia": [{"title": "بطارية الحالة الصلبة", "summary": "بطارية تستخدم إلكتروليت صلب.", "source": "Wikipedia (AR)"}],
        "research": [{"title": "Next-Gen Solid Electrolytes", "published": "2026-12-04", "source": "arXiv"}],
        "tech_pulse": [{"title": "2nm GAA Wafer Yield Hits Record", "published": "2026-12-11", "source": "TechPulse"}],
    })
    assert "ديسمبر 2026" in blk
    assert "Reuters" in blk
    assert "Wikipedia (AR)" in blk
    assert "arXiv" in blk
    assert "2nm GAA" in blk


def test_single_pass_speedup_covers_up_to_535s_in_one_shot() -> None:
    p51 = cinema_video_stack._plan_audio_driven_cutaways(5.1, "Electric sedan on highway", "Dynamic: ")
    assert len(p51) == 1
    assert p51[0]["num_frames"] in (89, 97)

    min_w, max_w = universal_story_architect.compute_strict_word_budget(15.0, 3)
    assert 6 <= min_w <= max_w <= 11


def test_phonetic_technical_units_meter_numerals_and_worker_speedup() -> None:
    fixed = arabic_editorial_gate.repair_arabic_documentary_script(
        "تعمل البطاريات بمعمارية 800 فولت وبقدرة 350 كيلوواط ومعالج 2 نانومتر وارتفاع 52 متراً و 5 متر."
    )
    assert "فُولْتْ" in fixed
    assert "كِيلُووَاطْ" in fixed
    assert "نَانُومِتْرْ" in fixed
    assert "52 متراً" in fixed
    assert "5 أمتارٍ" in fixed

    worker_src = Path("rhenium_stack/_ltx23_worker.py").read_text(encoding="utf-8")
    assert "max_frames_cap = 97" in worker_src
    assert "red film gate frame" in worker_src
    assert "is_final_seg =" in worker_src
    assert "_thermal_cooldown_step()\n                    _adaptive_thermal_breathe(" not in worker_src


def test_studio_remix_engine_fast_audio_remix_and_surgical_splice(tmp_path: Path) -> None:
    ffmpeg = neural_tts.get_ffmpeg_bin()
    assert ffmpeg is not None
    clip1 = tmp_path / "c1.mp4"
    clip2 = tmp_path / "c2.mp4"
    clip2_new = tmp_path / "c2_new.mp4"
    wav = tmp_path / "voice.wav"

    for p, color in ((clip1, "blue"), (clip2, "green"), (clip2_new, "red")):
        subprocess.run(
            [
                ffmpeg, "-y", "-f", "lavfi", "-i", f"color=c={color}:s=320x180:d=1.0:r=24",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(p),
            ],
            check=True,
            capture_output=True,
        )
    subprocess.run(
        [
            ffmpeg, "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0",
            "-ar", "48000", "-ac", "2", str(wav),
        ],
        check=True,
        capture_output=True,
    )

    spliced_mp4 = tmp_path / "spliced.mp4"
    s_res = studio_remix_engine.splice_rerolled_shot([clip1, clip2], 1, clip2_new, spliced_mp4)
    assert s_res["video_reencoded"] is False
    assert s_res["replaced_shot_index"] == 1
    assert spliced_mp4.is_file() and spliced_mp4.stat().st_size > 1024

    remixed_mp4 = tmp_path / "remixed.mp4"
    r_res = studio_remix_engine.remix_video_audio_fast(
        spliced_mp4,
        "تعمل البطاريات بمعمارية 800 فولت.",
        remixed_mp4,
        audio_wav=wav,
    )
    assert r_res["video_reencoded"] is False
    assert "فُولْتْ" in r_res["repaired_narration_ar"]
    assert remixed_mp4.is_file() and remixed_mp4.stat().st_size > 1024
