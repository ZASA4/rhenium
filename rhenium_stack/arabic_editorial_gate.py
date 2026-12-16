"""Arabic Documentary Editorial Gate: grammar repair, numeral agreement & broadcast diacritics (RHENIUM v1.0)."""
from __future__ import annotations

import re
from typing import Any

# Common Arabic LLM agreement & typo repairs observed in documentary narration
_GRAMMAR_REPAIRS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Dropped object in flying-car phrasing ("تطور شركات طيران كهربائية تحلق")
    (
        re.compile(r"\b(?:تطور|تُطَوِّرُ?)\s+شركات\s+طيران\s+كهربائية\b"),
        "تُطَوِّرُ الشركاتُ طائراتٍ كهربائيةً",
    ),
    # Typo "تسر" instead of "تصل" before transport nouns or "إلى"
    (
        re.compile(r"\bتسر\s+(القطارات|القطار|السيارات|السيارة|المركبات|الطائرات|سرعة|إلى)\b"),
        r"تَصِلُ \1",
    ),
    # Masculine "فائق" modifying feminine plural "القطارات / السيارات / المركبات / الطائرات"
    (re.compile(r"\b(القطارات|السيارات|المركبات|الطائرات)\s+فائق\s+السرعة\b"), r"\1 فائقةُ السرعة"),
    (re.compile(r"\b(قطارات|سيارات|مركبات|طائرات)\s+فائق\s+السرعة\b"), r"\1 فائقةُ السرعة"),
    # Doubled root filler ("كفاءة عالية ... والكفاءة الطاقية")
    (re.compile(r"الكفاءة\s+الطاقية"), "كفاءةِ استهلاكِ الطاقة"),
    (re.compile(r"\bفي\s+الأداء\s+و(?:الكفاءة|كفاءةِ)\b"), "في الأداءِ والاعتمادية"),
)

# Morphological diacritics preventing active/passive & verb/noun misreads in Arabic Neural TTS
_DIACRITIC_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![\u064B-\u0652])\bتستخدم\s+(التقنيات|تقنيات|الأنظمة|أنظمة|هذه|في|لـ|ل[\u0621-\u064A])"), r"تُسْتَخْدَمُ \1"),
    (re.compile(r"(?<![\u064B-\u0652])\bيستخدم\s+(النظام|الوقود|الهيدروجين|في|لـ|ل[\u0621-\u064A])"), r"يُسْتَخْدَمُ \1"),
    (re.compile(r"(?<![\u064B-\u0652])\bتطور\s+(الشركات|الصين|الدول|شركات|المختبرات|المصانع)\b"), r"تُطَوِّرُ \1"),
    (re.compile(r"(?<![\u064B-\u0652])\bتصل\s+(سرعتها|سرعته|سرعة|إلى|القطارات|السيارات)\b"), r"تَصِلُ \1"),
    (re.compile(r"(?<![\u064B-\u0652])\bتحلق\b"), "تُحَلِّقُ"),
    (re.compile(r"(?<![\u064B-\u0652])\bتنطلق\b"), "تَنْطَلِقُ"),
    (re.compile(r"(?<![\u064B-\u0652])\bتعد\s+(من|هذه|أبرز|أكبر|أهم)\b"), r"تُعَدُّ \1"),
    (re.compile(r"(?<![\u064B-\u0652])\bيعد\s+(من|هذا|أبرز|أكبر|أهم)\b"), r"يُعَدُّ \1"),
)

_KM_NUM_RE = re.compile(r"\b(\d{1,5})\s+كيلومتر(?:اً|ا)?\b")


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
    """Applies deterministic Arabic grammar, agreement, numeral, and broadcast diacritic upgrades."""
    if not text or not isinstance(text, str):
        return text
    out = re.sub(r"\s+", " ", text).strip()
    for pat, rep in _GRAMMAR_REPAIRS:
        out = pat.sub(rep, out)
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
