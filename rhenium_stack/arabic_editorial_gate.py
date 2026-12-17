"""Arabic Documentary Editorial Gate: semantics, grammar, numerals, phonetics & full broadcast tashkeel (RHENIUM v1.0)."""
from __future__ import annotations

import contextlib
import json
import os
import re
from typing import Any

import httpx

_EASTERN_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# All 8 core Arabic harakat: tanween (ً ٌ ٍ), fatha (َ), damma (ُ), kasra (ِ), shadda (ّ), sukun (ْ) + superscript alef (ٰ)
_HARAKAT_CLASS = r"[\u064B-\u0652\u0670]"
_HARAKAT_STRIP_RE = re.compile(r"[\u064B-\u065F\u0670]")
_AR_LETTER_RE = re.compile(r"[\u0621-\u063A\u0641-\u064A]")
_SHADDA_SWAP_RE = re.compile(r"([\u064B-\u0650\u0652])\u0651")
_DUP_VOWEL_RE = re.compile(r"([\u064B-\u0650\u0652])[\u064B-\u0650\u0652]+")
_DUP_SHADDA_RE = re.compile(r"\u0651{2,}")
_STRAY_HARAKAT_RE = re.compile(r"(^|[\s0-9.,،؛:!؟\-])[\u064B-\u0652]+")


def _opt_h(word: str) -> str:
    """Builds a diacritic-tolerant regex fragment for an Arabic word so partial harakat never bypass repairs."""
    return "".join(f"{re.escape(ch)}{_HARAKAT_CLASS}*" for ch in word)


def _unit_re(word: str) -> re.Pattern[str]:
    """Builds a clean word-boundary diacritic-tolerant regex without nested quote escaping."""
    return re.compile(rf"\b{_opt_h(word)}(?=\s|$|[.,،؛:!؟])")


def _phrase_re(*words: str, allow_conj: bool = False) -> re.Pattern[str]:
    """Builds a diacritic-tolerant multi-word Arabic phrase regex cleanly."""
    body = r"\s+".join(_opt_h(w) for w in words)
    prefix = r"\b([وف]?)" if allow_conj else r"\b"
    return re.compile(rf"{prefix}{body}(?=\s|$|[.,،؛:!؟])")


def strip_arabic_diacritics(text: str) -> str:
    """Removes all Arabic harakat marks for diacritic-invariant base-letter verification."""
    return _HARAKAT_STRIP_RE.sub("", text or "")


def normalize_arabic_diacritics(text: str) -> str:
    """Canonicalizes Arabic harakat order (shadda before vowel) and removes malformed stacked diacritics."""
    if not text or not isinstance(text, str):
        return text
    out = _SHADDA_SWAP_RE.sub(lambda m: "\u0651" + m.group(1), text)
    out = _DUP_SHADDA_RE.sub("\u0651", out)
    out = re.sub(r"[\u064B-\u0650\u0652]+([\u064B-\u0650\u0652])", r"\1", out)
    out = _DUP_VOWEL_RE.sub(r"\1", out)
    out = _STRAY_HARAKAT_RE.sub(r"\1", out)
    return out


def measure_diacritics_density(text: str) -> float:
    """Measures ratio of Arabic base letters carrying explicit harakat (0.0 to 1.0)."""
    if not text:
        return 0.0
    letters = len(_AR_LETTER_RE.findall(text))
    if letters == 0:
        return 0.0
    marked = len(re.findall(r"[\u0621-\u063A\u0641-\u064A][\u064B-\u0652\u0670]+", text))
    return round(min(1.0, marked / float(letters)), 3)


def verify_diacritic_only_edit(original: str, vocalized: str) -> bool:
    """Zero-hallucination guard: accepts vocalization ONLY if base letters/words are 100% preserved."""
    if not original or not vocalized:
        return False
    orig_base = re.sub(r"\s+", " ", strip_arabic_diacritics(original)).strip()
    voc_base = re.sub(r"\s+", " ", strip_arabic_diacritics(vocalized)).strip()
    return orig_base == voc_base and len(voc_base) > 0


# Semantic, agreement, phrasing & broadcast scientific/technical phonetic repairs (diacritic-tolerant)
_GRAMMAR_REPAIRS: tuple[tuple[re.Pattern[str], str], ...] = (
    (_phrase_re("تطور", "شركات", "كهربائية", "سيارات", allow_conj=True), r"\1تُطَوِّرُ شركاتُ التنقّلِ سياراتٍ كهربائيةً"),
    (_phrase_re("شركات", "كهربائية"), "شركاتُ التقنيةِ الحديثة"),
    (_phrase_re("تطور", "شركات", "طيران", "كهربائية", allow_conj=True), r"\1تُطَوِّرُ الشركاتُ طائراتٍ كهربائيةً"),
    (
        _phrase_re("تستخدم", "قطارات", "فائقة", "السرعة", "بسرعة", "تصل", "إلى", allow_conj=True),
        r"\1تَنْطَلِقُ قطاراتٌ فائقةُ السرعةِ تَصِلُ إلى",
    ),
    (_phrase_re("فائقة", "السرعة", "بسرعة", "تصل"), "فائقةُ السرعةِ تَصِلُ"),
    (
        re.compile(
            rf"\b([وف]?){_opt_h('تنتج')}\s+{_opt_h('شركات')}\s+{_opt_h('طاقة')}\s+"
            rf"{_opt_h('نظيفة')}(?:اً|ا)?\s+{_opt_h('بطاريات')}(?=\s|$|[.,،؛:!؟])"
        ),
        r"\1تُطَوِّرُ مختبراتُ الطاقةِ النظيفةِ بطارياتٍ متقدمةً",
    ),
    (re.compile(r"\bشركات\s+طاقة\s+نظيفة(?:ً|اً|ا)\b"), "شركاتُ الطاقةِ النظيفةِ"),
    (
        re.compile(r"\b([وف]?)تسر\s+(القطارات|القطار|السيارات|السيارة|المركبات|الطائرات|سرعة|إلى)\b"),
        r"\1تَصِلُ \2",
    ),
    (re.compile(r"\b(القطارات|السيارات|المركبات|الطائرات)\s+فائق\s+السرعة\b"), r"\1 فائقةُ السرعة"),
    (re.compile(r"\b(قطارات|سيارات|مركبات|طائرات)\s+فائق\s+السرعة\b"), r"\1 فائقةُ السرعة"),
    (re.compile(r"\bبمحركات\s+طيارة\b"), "بمراوحَ كهربائيةٍ عمودية"),
    (re.compile(r"\bمحركات\s+طيارة\b"), "مراوحَ كهربائيةٍ عمودية"),
    (re.compile(r"\b([وف]?)تستخدم\s+قطارات\s+فائقة"), r"\1تَنْطَلِقُ قطاراتٌ فائقة"),
    (re.compile(r"الكفاءة\s+الطاقية"), "كفاءةِ استهلاكِ الطاقة"),
    (re.compile(r"\bفي\s+الأداء\s+و(?:الكفاءة|كفاءةِ)\b"), "في الأداءِ والاعتمادية"),
    # Global brands & institutions
    (re.compile(r"\b(?:إربص|ارباص|إرباص|أرباص|ايربص|إيربص)\b"), "إيرباص"),
    (re.compile(r"\b(?:بوينج|بوينق)\b"), "بوينغ"),
    (re.compile(r"\b(?:سبايس\s+اكس|سبيس\s+اكس)\b"), "سبيس إكس"),
    # Broadcast scientific & engineering phonetic units (prevents TTS misreads like فولة / نانو)
    (_unit_re("فولت"), "فُولْتْ"),
    (_unit_re("كيلوواط"), "كِيلُووَاطْ"),
    (_unit_re("ميغاواط"), "مِيغَاوَاطْ"),
    (_unit_re("غيغاواط"), "غِيغَاوَاطْ"),
    (_unit_re("تيراواط"), "تِيرَاوَاطْ"),
    (_unit_re("نانومتر"), "نَانُومِتْرْ"),
    (_unit_re("ميكرومتر"), "مِيكْرُومِتْرْ"),
    (_unit_re("ميغاهرتز"), "مِيغَاهِرْتْزْ"),
    (_unit_re("غيغاهرتز"), "غِيغَاهِرْتْزْ"),
    (_unit_re("تيرافلوبس"), "تِيرَافْلُوبْسْ"),
    (_unit_re("كيلوغرام"), "كِيلُوغْرَامْ"),
    (re.compile(r"\bوقاسي(?=\s|$|[.,،؛:!؟])"), "وقاسٍ"),
    (re.compile(r"\bتاريخ(?:ٌ|ا|اً)?\s+قاسي(?=\s|$|[.,،؛:!؟])"), "تاريخٌ قاسٍ"),
    (re.compile(r"\b(?:دوبلاين|دوبلين)\b"), "دبلن"),
    (_unit_re("كيوبت"), "كْيُوبِتْ"),
)

_KM_WORD_OPT = _opt_h("كيلومتر")

_WORD_HUNDREDS_RE = re.compile(
    r"\b(مئة|مائة|مئتي|مئتين|ثلاثمئة|ثلاثمائة|أربعمئة|أربعمائة|خمسمئة|خمسمائة|ستمئة|ستمائة|سبعمئة|سبعمائة|ثمانمئة|ثمانمائة|تسعمئة|تسعمائة|ألف|آلاف)"
    rf"{_HARAKAT_CLASS}*\s+{_KM_WORD_OPT}(?:{_HARAKAT_CLASS}*ا{_HARAKAT_CLASS}*|{_HARAKAT_CLASS}+)?(?=\s|$|[.,،؛:!؟])"
)

_KM_NUM_RE = re.compile(
    rf"\b(\d{{1,5}})\s*(?:{_KM_WORD_OPT}(?:{_HARAKAT_CLASS}*ا{_HARAKAT_CLASS}*|{_HARAKAT_CLASS}+)?|كم)(?=\s|$|[.,،؛:!؟])"
)

_METER_NUM_RE = re.compile(
    rf"\b(\d{{1,5}})\s+{_opt_h('متر')}(?:{_HARAKAT_CLASS}*ا{_HARAKAT_CLASS}*|{_HARAKAT_CLASS}+)?(?=\s|$|[.,،؛:!؟])"
)

# Morphological diacritics across all documentary domains (supporting attached و/ف conjunctions)
_DIACRITIC_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b([وف]?)تستخدم(?![\u064B-\u0652])\s+"
            r"(التقنيات|تقنيات|الأنظمة|أنظمة|الطاقة|طاقة|الكهرباء|البطاريات|الأقمار|الخلايا|هذه|في|لـ|ل[\u0621-\u064A])"
        ),
        r"\1تُسْتَخْدَمُ \2",
    ),
    (
        re.compile(
            r"\b([وف]?)يستخدم(?![\u064B-\u0652])\s+"
            r"(النظام|الوقود|الهيدروجين|الذكاء|الليزر|المجال|في|لـ|ل[\u0621-\u064A])"
        ),
        r"\1يُسْتَخْدَمُ \2",
    ),
    (re.compile(r"\b([وف]?)تختبر(?![\u064B-\u0652])\s+(سيارات|السيارات|طائرات|الطائرات|قطارات|أنظمة|تقنيات)"), r"\1تُخْتَبَرُ \2"),
    (re.compile(r"\b([وف]?)يختبر(?![\u064B-\u0652])\s+(النظام|النموذج|المحرك|الدواء)"), r"\1يُخْتَبَرُ \2"),
    (re.compile(r"\b([وف]?)تطور(?![\u064B-\u0652])\s+(الشركات|الصين|الدول|شركات|المختبرات|المصانع|الجامعات)\b"), r"\1تُطَوِّرُ \2"),
    (re.compile(r"\b([وف]?)يطور(?![\u064B-\u0652])\s+(العلماء|المهندسون|الباحثون|الخبراء)\b"), r"\1يُطَوِّرُ \2"),
    (re.compile(r"\b([وف]?)تصل(?![\u064B-\u0652])\s+(سرعتها|سرعته|سرعة|إلى|القطارات|السيارات)\b"), r"\1تَصِلُ \2"),
    (re.compile(r"\b([وف]?)تحلق(?![\u064B-\u0652])(?=\s|$|[.,،؛:!؟])"), r"\1تُحَلِّقُ"),
    (re.compile(r"\b([وف]?)تنطلق(?![\u064B-\u0652])(?=\s|$|[.,،؛:!؟])"), r"\1تَنْطَلِقُ"),
    (re.compile(r"\b([وف]?)تعد(?![\u064B-\u0652])\s+(من|هذه|أبرز|أكبر|أهم)\b"), r"\1تُعَدُّ \2"),
    (re.compile(r"\b([وف]?)يعد(?![\u064B-\u0652])\s+(من|هذا|أبرز|أكبر|أهم)\b"), r"\1يُعَدُّ \2"),
    (re.compile(r"\b([وف]?)تعتمد(?![\u064B-\u0652])\s+(على)\b"), r"\1تَعْتَمِدُ \2"),
    (re.compile(r"\b([وف]?)يعتمد(?![\u064B-\u0652])\s+(على)\b"), r"\1يَعْتَمِدُ \2"),
    (re.compile(r"\b([وف]?)تشكل(?![\u064B-\u0652])\s+(هذه|ثورة|نقلة|ركيزة|محوراً|نقطة)\b"), r"\1تُشَكِّلُ \2"),
    (re.compile(r"\b([وف]?)يكشف(?![\u064B-\u0652])\s+(هذا|التلسكوب|العلم|التاريخ|البحث)\b"), r"\1يَكْشِفُ \2"),
    (re.compile(r"\b([وف]?)تكشف(?![\u064B-\u0652])\s+(الدراسات|البيانات|التجارب|الحفريات)\b"), r"\1تَكْشِفُ \2"),
    (re.compile(r"\b([وف]?)تتيح(?![\u064B-\u0652])\s+(هذه|تقنية|أنظمة|بطاريات|للركاب|للمدن)\b"), r"\1تُتِيحُ \2"),
    (re.compile(r"\b([وف]?)توفر(?![\u064B-\u0652])\s+(طاقة|وقوداً|وقتاً|حماية|قدرة)\b"), r"\1تُوَفِّرُ \2"),
    (re.compile(r"\b([وف]?)تتجاوز(?![\u064B-\u0652])\s+(سرعتها|مداها|حدود)\b"), r"\1تَتَجَاوَزُ \2"),
    (re.compile(r"\b([وف]?)بنيت(?![\u064B-\u0652])\s+(في|على|خلال|بأمر)\b"), r"\1بُنِيَتْ \2"),
    (re.compile(r"\b([وف]?)أسست(?![\u064B-\u0652])\s+(في|على|خلال)\b"), r"\1أُسِّسَتْ \2"),
)

_TASHKEEL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["vocalized_scenes"],
    "properties": {
        "vocalized_scenes": {
            "type": "array",
            "items": {"type": "string"},
        },
    },
}


def _fix_km_numeral_agreement(match: re.Match[str]) -> str:
    num_str = match.group(1)
    n = int(num_str)
    last_two = n % 100
    if 3 <= last_two <= 10:
        return f"{num_str} كيلومتراتٍ"
    if 11 <= last_two <= 99:
        return f"{num_str} كيلومتراً"
    return f"{num_str} كيلومترٍ"


def _fix_meter_numeral_agreement(match: re.Match[str]) -> str:
    num_str = match.group(1)
    n = int(num_str)
    last_two = n % 100
    if 3 <= last_two <= 10:
        return f"{num_str} أمتارٍ"
    if 11 <= last_two <= 99:
        return f"{num_str} متراً"
    return f"{num_str} مترٍ"


def repair_arabic_documentary_script(text: str) -> str:
    """Applies diacritic-tolerant semantic, grammar, numeral agreement, phonetics, and canonical harakat upgrades."""
    if not text or not isinstance(text, str):
        return text
    out = re.sub(r"\s+", " ", text.translate(_EASTERN_AR_DIGITS)).strip()
    out = normalize_arabic_diacritics(out)
    for pat, rep in _GRAMMAR_REPAIRS:
        out = pat.sub(rep, out)
    out = _WORD_HUNDREDS_RE.sub(r"\1ِ كيلومترٍ", out)
    out = _KM_NUM_RE.sub(_fix_km_numeral_agreement, out)
    out = _METER_NUM_RE.sub(_fix_meter_numeral_agreement, out)
    for pat, rep in _DIACRITIC_RULES:
        out = pat.sub(rep, out)
    return normalize_arabic_diacritics(out)


def enhance_scenes_arabic(scenes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Polishes narration_ar across all compiled StoryGraph scenes in-place."""
    for sc in scenes:
        if isinstance(sc, dict) and isinstance(sc.get("narration_ar"), str):
            sc["narration_ar"] = repair_arabic_documentary_script(sc["narration_ar"])
    return scenes


def diacritize_scenes_full_tashkeel(
    scenes: list[dict[str, Any]],
    *,
    base: str,
    model: str,
    min_density: float = 0.45,
    force_llm: bool = False,
) -> list[dict[str, Any]]:
    """Ensures every narration_ar has full broadcast harakat (ضمة، فتحة، كسرة، سكون، شدة، تنوين) with 100% base-letter fidelity."""
    if not scenes:
        return scenes
    if os.environ.get("PYTEST_CURRENT_TEST") and not force_llm:
        return scenes

    need_indices: list[int] = []
    originals: list[str] = []
    for idx, sc in enumerate(scenes):
        if not isinstance(sc, dict):
            continue
        nar = str(sc.get("narration_ar") or "").strip()
        if not nar:
            continue
        sc["narration_ar"] = normalize_arabic_diacritics(nar)
        if measure_diacritics_density(sc["narration_ar"]) < min_density:
            need_indices.append(idx)
            originals.append(sc["narration_ar"])

    if not need_indices:
        return scenes

    sys_prompt = (
        "أنت مُدقّق لغوي ونحوي محترف في الإذاعة العربية (الجزيرة الوثائقية / BBC عربي). "
        "مهمتك الوحيدة إضافة التشكيل العربي الكامل والدقيق (الفتحة َ، الضمة ُ، الكسرة ِ، السكون ْ، الشدة ّ، وتنوين الفتح والضم والكسر ً ٌ ٍ) "
        "لكل كلمة في الجمل المعطاة حسب موقعها الإعرابي وبنيتها الصرفية الصحيحة (المبني للمعلوم والمجهول، الفاعل والمفعول والمجرور والمضاف إليه). "
        "قاعدة صارمة: يُمنع منعاً باتاً تغيير أو حذف أو إضافة أي حرف أو كلمة أو رقم — أضف الحركات فقط فوق الحروف الأصلية كما هي بالضبط."
    )
    usr_prompt = json.dumps({"scenes_to_vocalize": originals}, ensure_ascii=False)

    with (
        contextlib.suppress(httpx.HTTPError, ValueError, KeyError, OSError, TimeoutError),
        httpx.Client(timeout=55.0, trust_env=False) as client,
    ):
        resp = client.post(
            f"{base.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "think": False,
                "keep_alive": "120s",
                "format": _TASHKEEL_JSON_SCHEMA,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": usr_prompt},
                ],
                "options": {"temperature": 0.05, "num_predict": 1800, "num_ctx": 4096},
            },
        )
        if resp.status_code == 200:
            raw = str((resp.json().get("message") or {}).get("content") or "")
            raw = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
            m = re.search(r"\{[\s\S]*\}", raw)
            parsed = json.loads(m.group(0) if m else raw)
            voc_list = parsed.get("vocalized_scenes") if isinstance(parsed, dict) else None
            if isinstance(voc_list, list) and len(voc_list) == len(need_indices):
                for sc_idx, orig_txt, cand_txt in zip(need_indices, originals, voc_list, strict=True):
                    if not isinstance(cand_txt, str):
                        continue
                    cand_clean = normalize_arabic_diacritics(re.sub(r"\s+", " ", cand_txt).strip())
                    if verify_diacritic_only_edit(orig_txt, cand_clean) and (
                        measure_diacritics_density(cand_clean) > measure_diacritics_density(orig_txt)
                    ):
                        scenes[sc_idx]["narration_ar"] = cand_clean
    return scenes
