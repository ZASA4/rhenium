"""Regression tests for Full 8-Harakat Arabic Broadcast Tashkeel (ضمة، فتحة، كسرة، سكون، شدة، تنوين) in RHENIUM v1.0."""
from __future__ import annotations

import json
from typing import Any, Self

from rhenium_stack import arabic_editorial_gate, neural_tts


def test_normalize_arabic_diacritics_fixes_shadda_order_and_stacked_vowels() -> None:
    malformed = "تُطَوَ\u0651رُ الشَ\u0651رِكاتُ كِيلُومِتْرًٍ"
    fixed = arabic_editorial_gate.normalize_arabic_diacritics(malformed)
    assert "\u0651\u064E" in fixed
    assert "ًٍ" not in fixed
    assert fixed.endswith("كِيلُومِتْرٍ")


def test_diacritic_tolerant_repairs_handle_vocalized_inputs() -> None:
    voc_bad = "تُطَوِّرُ شَرِكاتٌ كَهْرَبائِيَّةٌ سَيَّاراتٍ بِسُرْعَةِ ٣٠٠ كِيلُومِتْرًا"
    repaired = arabic_editorial_gate.repair_arabic_documentary_script(voc_bad)
    assert "شَرِكاتٌ كَهْرَبائِيَّةٌ" not in repaired
    assert "300 كيلومترٍ" in repaired


def test_verify_diacritic_only_edit_blocks_any_word_hallucination() -> None:
    orig = "تنطلق قطارات الماجليف بسرعة 603 كيلومترات في الساعة."
    valid_voc = "تَنْطَلِقُ قِطَارَاتُ المَاجْلِيفِ بِسُرْعَةِ 603 كِيلُومِتْرَاتٍ فِي السَّاعَةِ."
    hallucinated = "تَنْطَلِقُ القِطَارَاتُ الحَدِيثَةُ بِسُرْعَةِ 603 كِيلُومِتْرَاتٍ فِي السَّاعَةِ."

    assert arabic_editorial_gate.verify_diacritic_only_edit(orig, valid_voc) is True
    assert arabic_editorial_gate.measure_diacritics_density(valid_voc) >= 0.60
    assert arabic_editorial_gate.verify_diacritic_only_edit(orig, hallucinated) is False


def test_tts_preprocess_preserves_all_eight_arabic_harakat() -> None:
    full_harakat = "تَنْطَلِقُ قِطَارَاتٌ فَائِقَةُ السُّرْعَةِ بِكَلِمَةٍ مُحْكَمَةٍ وَعَمَلًا مُتْقَنًا بِقُوَّةٍ 300 كِيلُومِتْرًا."
    out = neural_tts.preprocess_arabic_for_tts(full_harakat)
    for mark in ("َ", "ُ", "ِ", "ْ", "ّ", "ً", "ٌ", "ٍ"):
        assert mark in out, f"Haraka {mark!r} was lost in neural_tts.preprocess_arabic_for_tts!"
    assert "ثلاثمئة كيلومترٍ" in out or "ثلاثمائة كيلومترٍ" in out


def test_diacritize_scenes_full_tashkeel_applies_valid_llm_vocalization_and_rejects_drift(monkeypatch) -> None:
    class FakeResp:
        status_code = 200

        def __init__(self, payload: dict[str, Any]):
            self._payload = payload

        def json(self) -> dict[str, Any]:
            return {"message": {"content": json.dumps(self._payload, ensure_ascii=False)}}

    class FakeClient:
        def __init__(self, **_kw: Any):
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def post(self, *_a: Any, **_kw: Any) -> FakeResp:
            return FakeResp({
                "vocalized_scenes": [
                    "تُعِيدُ السَّيَّارَاتُ الكَهْرَبَائِيَّةُ صِيَاغَةَ النَّقْلِ الحَدِيثِ.",
                    "كَلَامٌ مُخْتَلِفٌ تَمَاماً عَنِ الأَصْلِ.",
                ]
            })

    monkeypatch.setattr(arabic_editorial_gate.httpx, "Client", FakeClient)

    scenes = [
        {"narration_ar": "تعيد السيارات الكهربائية صياغة النقل الحديث."},
        {"narration_ar": "تصل قطارات الماجليف إلى سرعة فائقة."},
    ]
    arabic_editorial_gate.diacritize_scenes_full_tashkeel(
        scenes,
        base="http://127.0.0.1:11434",
        model="rhenium-chat:v1",
        force_llm=True,
    )
    assert scenes[0]["narration_ar"] == "تُعِيدُ السَّيَّارَاتُ الكَهْرَبَائِيَّةُ صِيَاغَةَ النَّقْلِ الحَدِيثِ."
    assert scenes[1]["narration_ar"] == "تصل قطارات الماجليف إلى سرعة فائقة."
