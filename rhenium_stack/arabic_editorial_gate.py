"""Arabic Documentary Editorial Gate: grammar repair, numeral agreement, phonetics & diacritics (RHENIUM v1.0)."""
from __future__ import annotations

import re
from typing import Any

# Common Arabic LLM agreement, phrasing & phonetic brand repairs across ALL documentary domains
_GRAMMAR_REPAIRS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(?:تطور|تُطَوِّرُ?)\s+شركات\s+طيران\s+كهربائية\b"),
        "تُطَوِّرُ الشركاتُ طائراتٍ كهربائيةً",
    ),
    (
        re.compile(r"\bتسر\s+(القطارات|القطار|السيارات|السيارة|المركبات|الطائرات|سرعة|إلى)\b"),
        r"تَصِلُ \1",
    ),
    (re.compile(r"\b(القطارات|السيارات|المركبات|الطائرات)\s+فائق\s+السرعة\b"), r"\1 فائقةُ السرعة"),
    (re.compile(r"\b(قطارات|سيارات|مركبات|طائرات)\s+فائق\s+السرعة\b"), r"\1 فائقةُ السرعة"),
    (re.compile(r"\bبمحركات\s+طيارة\b"), "بمراوحَ كهربائيةٍ عمودية"),
    (re.compile(r"\bمحركات\s+طيارة\b"), "مراوحَ كهربائيةٍ عمودية"),
    (re.compile(r"\bتستخدم\s+قطارات\s+فائقة"), "تَنْطَلِقُ قطاراتٌ فائقة"),
    (re.compile(r"الكفاءة\s+الطاقية"), "كفاءةِ استهلاكِ الطاقة"),
    (re.compile(r"\bفي\s+الأداء\s+و(?:الكفاءة|كفاءةِ)\b"), "في الأداءِ والاعتمادية"),
    (re.compile(r"\b(?:إربص|ارباص|إرباص|أرباص|ايربص|إيربص)\b"), "إيرباص"),
    (re.compile(r"\b(?:بوينج|بوينق)\b"), "بوينغ"),
    (re.compile(r"\b(?:سبايس\s+اكس|سبيس\s+اكس)\b"), "سبيس إكس"),
)

# Handles both tanween orders (اً / ًا) cleanly without leaving stray diacritics
_WORD_HUNDREDS_RE = re.compile(
    r"\b(مئة|مائة|مئتي|مئتين|ثلاثمئة|ثلاثمائة|أربعمئة|أربعمائة|خمسمئة|خمسمائة|ستمئة|ستمائة|سبعمئة|سبعمائة|ثمانمئة|ثمانمائة|تسعمئة|تسعمائة|ألف|آلاف)"
    r"\s+كيلومتر(?:[\u064B-\u0652]*ا[\u064B-\u0652]*|[\u064B-\u0652]+)?(?=\s|$|[.,،؛:!؟])"
)

_KM_NUM_RE = re.compile(
    r"\b(\d{1,5})\s*(?:كيلومتر(?:[\u064B-\u0652]*ا[\u064B-\u0652]*|[\u064B-\u0652]+)?|كم)(?=\s|$|[.,،؛:!؟])"
)

# Morphological diacritics supporting optional attached conjunctions (و / ف)
_DIACRITIC_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b([وف]?)تستخدم(?![\u064B-\u0652])\s+(التقنيات|تقنيات|الأنظمة|أنظمة|هذه|في|لـ|ل[\u0621-\u064A])"), r"\1تُسْتَخْدَمُ \2"),
    (re.compile(r"\b([وف]?)يستخدم(?![\u064B-\u0652])\s+(النظام|الوقود|الهيدروجين|في|لـ|ل[\u0621-\u064A])"), r"\1يُسْتَخْدَمُ \2"),
    (re.compile(r"\b([وف]?)تختبر(?![\u064B-\u0652])\s+(سيارات|السيارات|طائرات|الطائرات|قطارات|أنظمة|تقنيات)"), r"\1تُخْتَبَرُ \2"),
    (re.compile(r"\b([وف]?)يختبر(?![\u064B-\u0652])\s+(النظام|النموذج|المحرك|الدواء)"), r"\1يُخْتَبَرُ \2"),
    (re.compile(r"\b([وف]?)تطور(?![\u064B-\u0652])\s+(الشركات|الصين|الدول|شركات|المختبرات|المصانع|الجامعات)\b"), r"\1تُطَوِّرُ \2"),
    (re.compile(r"\b([وف]?)تصل(?![\u064B-\u0652])\s+(سرعتها|سرعته|سرعة|إلى|القطارات|السيارات)\b"), r"\1تَصِلُ \2"),
    (re.compile(r"\b([وف]?)تحلق(?![\u064B-\u0652])(?=\s|$|[.,،؛:!؟])"), r"\1تُحَلِّقُ"),
    (re.compile(r"\b([وف]?)تنطلق(?![\u064B-\u0652])(?=\s|$|[.,،؛:!؟])"), r"\1تَنْطَلِقُ"),
    (re.compile(r"\b([وف]?)تعد(?![\u064B-\u0652])\s+(من|هذه|أبرز|أكبر|أهم)\b"), r"\1تُعَدُّ \2"),
    (re.compile(r"\b([وف]?)يعد(?![\u064B-\u0652])\s+(من|هذا|أبرز|أكبر|أهم)\b"), r"\1يُعَدُّ \2"),
    (re.compile(r"\b([وف]?)تعتمد(?![\u064B-\u0652])\s+(على)\b"), r"\1تَعْتَمِدُ \2"),
)


def _fix_km_numeral_agreement(match: re.Match[str]) -> str:
    num_str = match.group(1)
    n = int(num_str)
    last_two = n % 100
    if 3 <= last_two <= 10:
        return f"{num_str} كيلومتراتٍ"
    if 11 <= last_two <= 99:
        return f"{num_str} كيلومتراً"
    return f"{num_str} كيلومترٍ"


def repair_arabic_documentary_script(text: str) -> str:
    """Applies deterministic Arabic grammar, numeral agreement, brand phonetics, and broadcast diacritic upgrades."""
    if not text or not isinstance(text, str):
        return text
    out = re.sub(r"\s+", " ", text).strip()
    for pat, rep in _GRAMMAR_REPAIRS:
        out = pat.sub(rep, out)
    out = _WORD_HUNDREDS_RE.sub(r"\1ِ كيلومترٍ", out)
    out = _KM_NUM_RE.sub(_fix_km_numeral_agreement, out)
    for pat, rep in _DIACRITIC_RULES:
        out = pat.sub(rep, out)
    return out


def enhance_scenes_arabic(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Polishes narration_ar across all compiled StoryGraph scenes in-place."""
    for sc in scenes:
        if isinstance(sc, dict) and isinstance(sc.get("narration_ar"), str):
            sc["narration_ar"] = repair_arabic_documentary_script(sc["narration_ar"])
    return scenes
