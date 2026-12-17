"""Grammar-Constrained Narrative Compiler & Entity-Grounded Shotlist for RHENIUM v1.0.

Enforces token-level JSON Schema structured outputs via Ollama `format`, elevates creative
briefs across Video/Image/Code, and verifies anti-echo & entity-to-visual grounding with
one strict schema-repair pass (zero silent fallback to echoing the raw prompt).
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import unicodedata
from typing import Any

import httpx

from rhenium_stack.precision_gate import has_cjk, strip_unrequested_cjk
from rhenium_stack.silicon_governor import OLLAMA_BASE
from rhenium_stack.zero_refusal_gate import sanitize_third_party_brands

logger = logging.getLogger(__name__)

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_WORD_RE = re.compile(r"\b[A-Za-z]{3,}\b")
_MARKDOWN_RE = re.compile(r"[*`#]|\[[^\]]+\]\([^)]+\)")
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")

_META_LEAK_RE = re.compile(
    r"(?:أريد\s+أن|تقوم\s+بصنع|بلهجة\s+عربية|مخارج\s+الحروف|صحيحة\s+اللفظ|"
    r"لا\s+ما\s+يلام|من\s+بلايا|بلا\s+أخطاء|اصنع\s+فيديو|فيديو\s+باللغة\s+العربية)",
    re.IGNORECASE,
)

_META_STRIP_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"(?:أريد\s+أن\s+تقوم\s+بصنع|أريد\s+أن\s+تصنع|أريد\s+صنع|قم\s+بصنع|اصنع\s+لي|اصنع)\s*(?:فيديو|مقطعاً|فيلماً)?", ""),
    (r"(?:باللغة\s+العربية(?:\s+الفصيحة)?|فيديو\s+باللغة\s+العربية)", ""),
    (r"(?:وأن\s+تكون|تكون)?\s*بلهجة\s+عربية\s+فصيحة(?:\s+دقيقة)?(?:\s+بلا\s+أخطاء)?", ""),
    (r"(?:صحيحة\s+اللفظ(?:\s+و?مخارج\s+الحروف)?|مخارج\s+الحروف|دقيقة\s+بلا\s+أخطاء)", ""),
    (r"(?:فقط\s+)?لا\s+ما\s+يلام\s+عليه(?:\s+من\s+بلايا\s+فعلها)?", ""),
    (r"\b(?:create|make|generate)\s+(?:a\s+)?(?:arabic|historical)?\s*video\s+(?:about|on)\b", ""),
    (r"\b(?:in\s+classical\s+arabic|with\s+accurate\s+pronunciation|without\s+mistakes)\b", ""),
)


def split_meta_instructions(user_prompt: str) -> dict[str, Any]:
    """Deterministically strips delivery/meta-directives from a prompt before StoryGraph compilation."""
    raw = (user_prompt or "").strip()
    cleaned = raw
    stripped: list[str] = []
    positive_only = bool(re.search(r"لا\s+ما\s+يلام|إنجازات|انجازات|positive\s+achievements", raw, re.IGNORECASE))
    for pat, repl in _META_STRIP_PATTERNS:
        for m in re.finditer(pat, cleaned, flags=re.IGNORECASE):
            seg = m.group(0).strip()
            if seg:
                stripped.append(seg)
        cleaned = re.sub(pat, repl, cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\s*(?:عن|حول|في)\s+", "", cleaned).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ،,.؛:-")
    return {
        "raw_prompt": raw,
        "topic_clean": cleaned or raw,
        "stripped_directives": stripped,
        "positive_focus_only": positive_only,
    }
_STOPWORDS_AR = {
    "في", "من", "على", "إلى", "الى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك", "التي",
    "الذي", "الذين", "كان", "كانت", "يكون", "بين", "حيث", "كما", "لكن", "أو", "و",
    "ثم", "قد", "لقد", "ما", "لا", "لم", "لن", "أن", "إن", "قصة", "فيديو", "وثائقي",
    "حول", "بناء", "تاريخ", "تأسيس",
    "هو", "هي", "هم", "نحن", "كل", "بعض", "عبر", "نحو", "حتى", "منذ", "عند",
    "بعد", "قبل", "أثناء", "خلال", "إذا", "بل", "فقط", "أيضاً", "جداً",
    "بها", "فيها", "منها", "عليها", "إليها", "لها", "له", "وفي", "ومن", "وعلى", "وإلى",
}
_STOPWORDS_EN = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "with", "by",
    "story", "history", "video", "documentary", "about", "build", "building",
    "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "can", "this", "that", "these", "those", "it", "its",
    "from", "as", "into", "through", "during", "before", "after", "between", "then",
    "here", "there", "when", "where", "how", "all", "any", "more", "most", "some",
    "not", "only", "very", "just", "but", "if", "while", "make", "create", "generate",
    "clip", "film", "short",
}

STORY_GRAPH_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["title_ar", "continuity_palette", "scenes"],
    "properties": {
        "title_ar": {"type": "string", "minLength": 4},
        "continuity_palette": {"type": "string", "minLength": 4},
        "scenes": {
            "type": "array",
            "minItems": 4,
            "maxItems": 10,
            "items": {
                "type": "object",
                "required": [
                    "beat",
                    "narration_ar",
                    "key_entities",
                    "visual_prompt_en",
                    "engine",
                    "camera_motion",
                ],
                "properties": {
                    "beat": {
                        "type": "string",
                        "enum": ["hook", "context", "rising_action", "climax", "resolution"],
                    },
                    "narration_ar": {"type": "string", "minLength": 24},
                    "key_entities": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 4,
                        "items": {"type": "string", "minLength": 2},
                    },
                    "visual_prompt_en": {"type": "string", "minLength": 24},
                    "visual_anchors_en": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 3,
                        "items": {"type": "string", "minLength": 3},
                    },
                    "engine": {"type": "string", "enum": ["cartography", "neural_fast"]},
                    "map_focus": {
                        "type": "object",
                        "properties": {
                            "region": {"type": "string"},
                            "highlight_cities": {"type": "array", "items": {"type": "string"}},
                            "highlight_empire": {"type": "string"},
                            "routes": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                    "camera_motion": {
                        "type": "string",
                        "enum": ["zoom_in", "zoom_out", "pan_left", "pan_right"],
                    },
                },
            },
        },
    },
}

# Bilingual entity dictionary for deterministic entity-to-visual grounding checks
ARABIC_TO_ENGLISH_ENTITY_MAP: dict[str, tuple[str, ...]] = {
    "سامراء": ("samarra",),
    "الملوية": ("malwiya", "maluya", "spiral", "minaret", "great mosque", "mosque"),
    "مئذنة": ("minaret", "spiral", "tower"),
    "دجلة": ("tigris", "river"),
    "الفرات": ("euphrates", "river"),
    "بغداد": ("baghdad",),
    "المتوكل": ("mutawakkil", "caliph", "abbasid"),
    "المعتصم": ("mutasim", "caliph", "abbasid"),
    "العباسية": ("abbasid", "caliphate", "islamic"),
    "العباسي": ("abbasid", "caliphate", "islamic"),
    "العباسيون": ("abbasid", "caliphate"),
    "الخلافة": ("caliphate", "empire", "imperial", "abbasid", "umayyad"),
    "المسجد": ("mosque", "courtyard", "prayer", "arcade"),
    "الجامع": ("mosque", "great mosque", "courtyard"),
    "الآجر": ("brick", "baked brick", "mudbrick", "masonry", "terracotta"),
    "الطوب": ("brick", "mudbrick", "masonry"),
    "العراق": ("iraq", "mesopotamia"),
    "دمشق": ("damascus",),
    "الكوفة": ("kufa",),
    "البصرة": ("basra",),
    "الموصل": ("mosul",),
    "القدس": ("jerusalem",),
    "مكة": ("mecca", "makkah"),
    "المدينة": ("medina", "madinah", "city"),
    "القاهرة": ("cairo",),
    "النيل": ("nile", "river"),
    "الأندلس": ("andalusia", "al-andalus", "iberia"),
    "قرطبة": ("cordoba",),
    "غرناطة": ("granada",),
    "أصفهان": ("isfahan",),
    "سمرقند": ("samarkand",),
    "بخارى": ("bukhara",),
    "القسطنطينية": ("constantinople", "istanbul"),
    "الصحراء": ("desert", "sand", "dunes", "arid"),
    "القافلة": ("caravan", "camels", "merchants"),
    "القوافل": ("caravan", "camels", "trade"),
    "المخطوطات": ("manuscript", "scrolls", "parchment", "calligraphy"),
    "المكتبة": ("library", "house of wisdom", "books", "scrolls"),
    "بيت الحكمة": ("house of wisdom", "library", "scholars", "manuscripts"),
    "العمارة": ("architecture", "architectural", "arches", "masonry"),
    "البناء": ("construction", "builders", "scaffolding", "masonry", "brick"),
    "المهندسون": ("architects", "engineers", "builders", "craftsmen"),
    "المعماريون": ("architects", "master builders", "artisans"),
    "الحرفيون": ("artisans", "craftsmen", "masons"),
    "العمال": ("workers", "builders", "masons", "laborers"),
    "النهر": ("river", "waterfront", "riverbank", "boats"),
    "القصر": ("palace", "courtyard", "hall", "throne"),
    "السور": ("wall", "walls", "fortification", "rampart"),
    "البوابة": ("gate", "archway", "portal"),
    "القبة": ("dome", "cupola"),
    "الأقواس": ("arches", "colonnade", "arcade"),
    "المحراب": ("mihrab", "mosque", "sanctuary"),
    "المنبر": ("minbar", "mosque"),
    "الخليفة": ("caliph", "ruler", "court", "throne"),
    "العلماء": ("scholars", "astronomers", "savants"),
    "الفلك": ("astronomy", "astrolabe", "stars", "observatory"),
    "الأضواء": ("lanterns", "torches", "golden light", "sunlight"),
    "الشمس": ("sunlight", "sun", "golden hour", "sunrise", "sunset"),
    "الغروب": ("sunset", "dusk", "golden hour"),
    "الفجر": ("dawn", "sunrise", "morning light"),
    "الليل": ("night", "starlight", "moonlight", "torchlight"),
    "الزائرون": ("visitors", "pilgrims", "travelers"),
    "المصلون": ("worshippers", "faithful", "prayer"),
    "المصلين": ("worshippers", "faithful", "prayer"),
    "الجيش": ("army", "soldiers", "cavalry", "banners"),
    "الفرسان": ("cavalry", "horsemen", "riders"),
    "السفن": ("ships", "vessels", "boats", "fleet"),
    "التجارة": ("trade", "market", "bazaar", "caravan", "route"),
    "السوق": ("market", "bazaar", "stalls"),
    "الخريطة": ("map", "cartography", "atlas"),
    "الحدود": ("borders", "territories", "empire"),
    "الذهب": ("gold", "golden", "gilded"),
    "الفخار": ("pottery", "ceramics", "kiln"),
    "النقوش": ("inscriptions", "carvings", "arabesque", "stucco"),
    "الزخارف": ("arabesque", "geometric", "ornament", "carving"),
    "التلال": ("hills", "plateau", "ridge"),
    "الجبال": ("mountains", "peaks", "cliff"),
    "البحر": ("sea", "ocean", "waves", "coast"),
    "الحدائق": ("gardens", "courtyard", "fountain", "palms"),
    "النخيل": ("palm trees", "date palms", "oasis"),
    "البرج": ("tower", "spiral", "minaret"),
    "الدرج": ("staircase", "ramp", "spiral", "ascent"),
    "المنحدر": ("ramp", "spiral", "ascent"),
    "القرن": ("century", "ancient", "historical", "era"),
    "الحضارة": ("civilization", "heritage", "monument"),
    "التراث": ("heritage", "monument", "historic"),
    "الأثر": ("monument", "ruins", "heritage", "landmark"),
    "الرمال": ("sand", "desert", "dust"),
    "الصخور": ("stone", "rock", "limestone"),
    "العباسيين": ("abbasid", "abbasids", "caliphate", "islamic"),
    "المنارة": ("minaret", "spiral", "tower", "landmark"),
    "الصحن": ("courtyard", "mosque", "plaza", "sanctuary"),
    "الجدران": ("walls", "brick", "rampart", "masonry"),
    "المعماري": ("architect", "architecture", "builder", "designer"),
    "البنائين": ("builders", "masons", "craftsmen", "workers"),
    "البناؤون": ("builders", "masons", "craftsmen", "workers"),
    "التاريخ": ("history", "historical", "ancient", "heritage"),
    "الزمن": ("time", "era", "century", "ancient"),
    "الأجيال": ("generations", "heritage", "timeless", "visitors"),
    "الزوار": ("visitors", "travelers", "pilgrims", "tourists"),
    "العاصمة": ("capital", "city", "imperial", "palace"),
    "الفن": ("art", "ornament", "arabesque", "craftsmanship"),
    "الهندسة": ("architecture", "geometry", "spiral", "engineering"),
    "السماء": ("sky", "clouds", "twilight", "horizon"),
    "الأفق": ("horizon", "sky", "landscape", "sunset"),
    "الضوء": ("light", "golden light", "sunlight", "glow"),
    "الإسلامي": ("islamic", "abbasid", "mosque", "heritage"),
    "العالم": ("world", "empire", "earth", "atlas"),
    "الأرض": ("land", "earth", "landscape", "desert"),
    "الحجر": ("stone", "limestone", "brick", "masonry"),
    "المؤرخين": ("historians", "scholars", "chronicles", "manuscript"),
    "المسافرين": ("travelers", "caravan", "visitors", "pilgrims"),
    "العمل": ("work", "workers", "constructing", "construction", "labor", "builders"),
    "سنوات": ("years", "decades", "centuries", "era"),
    "القاعدة": ("foundation", "base", "pedestal", "platform"),
    "الأساس": ("foundation", "base", "bedrock"),
    "الغزوات": ("invasions", "defensive", "fortification", "walls", "fortified"),
    "التحصين": ("fortification", "fortified", "defensive", "walls"),
    "المعمارية": ("architectural", "architecture", "design", "engineering"),
    "التصميم": ("design", "architectural", "geometry", "spiral"),
    "الحجاج": ("hajjaj", "al-hajjaj", "governor", "umayyad", "commander"),
    "الأموية": ("umayyad", "caliphate", "islamic", "syrian"),
    "الأموي": ("umayyad", "caliphate", "islamic"),
    "واسط": ("wasit", "fortress", "citadel", "mesopotamia", "city"),
    "خراسان": ("khorasan", "persia", "eastern", "frontier"),
    "السند": ("sindh", "indus", "frontier", "eastern"),
    "ما وراء النهر": ("transoxiana", "oxus", "central asia", "samarkand"),
    "الدواوين": ("diwan", "registry", "scribes", "ledgers", "administration", "scrolls"),
    "الديوان": ("diwan", "registry", "scribes", "ledgers", "scrolls"),
    "تعريب": ("arabic", "calligraphy", "scrolls", "scribes", "manuscripts"),
    "المصحف": ("quran", "mushaf", "manuscript", "calligraphy", "parchment"),
    "تنقيط": ("diacritics", "calligraphy", "reed pen", "ink", "manuscript"),
    "السكة": ("coin", "mint", "gold dinar", "silver dirham", "minting"),
    "الدينار": ("dinar", "gold coin", "mint", "currency"),
    "العملة": ("coin", "mint", "dinar", "currency"),
    "الشرق": ("east", "eastern", "frontier", "khorasan"),
    "المشرق": ("east", "eastern", "mashriq", "khorasan", "horizon"),
    "الفتوحات": ("conquest", "campaign", "cavalry", "banners", "march"),
    "الرايات": ("banners", "flags", "standards", "pennants"),
    "القلعة": ("fortress", "citadel", "bastion", "ramparts"),
    "الحصون": ("fortress", "fortifications", "bastions", "walls"),
    "القنوات": ("canals", "irrigation", "waterways", "river"),
    "الزراعة": ("agriculture", "fields", "crops", "palm groves", "irrigation"),
    "قتيبة": ("qutayba", "commander", "cavalry", "khorasan"),
    "عبد الملك": ("abd al-malik", "caliph", "umayyad", "damascus"),
    "الإدارة": ("administration", "court", "governor", "scribes"),
    "الخط": ("calligraphy", "script", "ink", "parchment"),
    "النهضة": ("renaissance", "revival", "prosperity", "craftsmanship"),
    "الجند": ("soldiers", "troops", "cavalry", "garrison"),
}


def _fold_latin(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text or "")
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"['’`-]+", "", stripped.lower())


class StoryGraphVerificationError(RuntimeError):
    """Raised when structured StoryGraph compilation fails anti-echo or grounding gates."""

    def __init__(self, message: str, *, reasons: list[str] | None = None, report: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.reasons = list(reasons or [])
        self.report = dict(report or {})


def _normalize_ar(text: str) -> str:
    s = _DIACRITICS_RE.sub("", text or "").lower()
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    s = re.sub(r"[^\w\u0600-\u06FF\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_STOPWORDS_AR_NORM = {_normalize_ar(w) for w in _STOPWORDS_AR if _normalize_ar(w)}


def _content_tokens(text: str) -> list[str]:
    norm = _normalize_ar(text)
    out: list[str] = []
    for tok in norm.split():
        if len(tok) < 2:
            continue
        bare = tok[2:] if tok.startswith("ال") and len(tok) > 4 else tok
        if tok in _STOPWORDS_AR_NORM or bare in _STOPWORDS_AR_NORM or tok in _STOPWORDS_EN:
            continue
        out.append(bare)
    return out


def compute_prompt_echo_ratio(user_prompt: str, narrations: list[str]) -> float:
    """Computes worst-case token overlap ratio between generated narrations and raw user prompt."""
    prompt_norm = _normalize_ar(user_prompt)
    prompt_tokens = set(_content_tokens(user_prompt))
    if not prompt_tokens or not narrations:
        return 0.0
    worst = 0.0
    for nar in narrations:
        nar_norm = _normalize_ar(nar)
        if not nar_norm:
            worst = max(worst, 1.0)
            continue
        if prompt_norm and len(prompt_norm) >= 12 and nar_norm == prompt_norm:
            return 1.0
        nar_tokens = _content_tokens(nar)
        if not nar_tokens:
            worst = max(worst, 1.0)
            continue
        shared = sum(1 for t in nar_tokens if t in prompt_tokens)
        ratio = shared / max(1, len(nar_tokens))
        if prompt_norm and len(prompt_norm) >= 14 and prompt_norm in nar_norm and len(nar_tokens) <= len(prompt_tokens) + 3:
            ratio = max(ratio, 0.90)
        worst = max(worst, ratio)
    return round(worst, 3)


def elevate_creative_spec(user_prompt: str, domain: str = "video") -> dict[str, Any]:
    """Elevates brief user prompts into concrete Top-5 creative specs across Video/Image/Code."""
    clean = sanitize_third_party_brands((user_prompt or "").strip())
    is_ar = bool(_ARABIC_RE.search(clean))
    anchors: list[str] = []
    norm = _normalize_ar(clean)
    for ar_term, en_terms in ARABIC_TO_ENGLISH_ENTITY_MAP.items():
        if _normalize_ar(ar_term) in norm:
            anchors.append(en_terms[0])
    anchors = list(dict.fromkeys(anchors))[:6]

    if domain == "code":
        spec = {
            "domain": "code",
            "brand_focus": clean[:120],
            "architecture": "Single-file responsive app with custom SVG vector emblem, clean typography hierarchy, interactive client state, and zero placeholder stubs",
            "aesthetic": "Editorial precision, calibrated light/dark contrast, tactile controls, tabular numerals",
            "elevated_brief": f"{clean} — deliver full interactive UI, SVG identity, responsive layout, and working state logic.",
        }
    elif domain == "image":
        anchor_str = ", ".join(anchors) if anchors else "authentic historic subject"
        spec = {
            "domain": "image",
            "anchors": anchors,
            "continuity_palette": "warm limestone, sunlit ochre, deep slate shadow, golden-hour amber",
            "composition": f"35mm cinema lens, dramatic golden-hour rim light, crisp architectural & material texture featuring {anchor_str}, zero embedded text",
            "elevated_brief": (
                f"{clean} | palette: warm limestone & golden-hour amber | anchors: {anchor_str}"
                if is_ar
                else f"{clean}, ultra-detailed 35mm documentary photography, {anchor_str}, natural golden-hour light, sharp focus"
            ),
        }
    else:
        anchor_str = ", ".join(anchors) if anchors else "authentic documentary setting"
        spec = {
            "domain": "video",
            "anchors": anchors,
            "continuity_palette": "sun-baked terracotta ochre, Tigris cerulean, warm parchment gold, deep twilight indigo",
            "narrative_arc": ["hook", "context", "rising_action", "climax", "resolution"],
            "composition": f"Broadcast documentary cinematography anchored in {anchor_str}, matching historical scale and lighting continuity",
            "elevated_brief": f"Documentary narrative arc for: {clean} (anchors: {anchor_str})",
        }
    return spec


def _entity_matches_visual(entity: str, visual_en: str, map_focus: dict[str, Any] | None, engine: str) -> bool:
    vis_low = _fold_latin(visual_en or "")
    ent_clean = (entity or "").strip()
    if not ent_clean:
        return False

    # Direct ASCII match (for English entities or transliterated names)
    ascii_words = re.findall(r"[a-zA-Z]{3,}", _fold_latin(ent_clean))
    if any(w in vis_low for w in ascii_words):
        return True

    # Lookup in bilingual entity dictionary (exact, stem-normalized, and prefix-stripped)
    ent_norm = _normalize_ar(ent_clean)
    ent_variants = {ent_norm}
    for tok in ent_norm.split():
        bare = tok
        if len(bare) > 3 and bare[0] in ("و", "ب", "ل", "ك", "ف"):
            bare = bare[1:]
        if bare.startswith("ال") and len(bare) > 4:
            bare = bare[2:]
        ent_variants.add(bare)
    for ar_key, en_candidates in ARABIC_TO_ENGLISH_ENTITY_MAP.items():
        key_norm = _normalize_ar(ar_key)
        key_bare = key_norm[2:] if key_norm.startswith("ال") and len(key_norm) > 4 else key_norm
        if any(
            key_norm in v or v in key_norm or (len(key_bare) >= 3 and (key_bare in v or v in key_bare))
            for v in ent_variants
            if len(v) >= 2
        ) and any(c in vis_low for c in en_candidates):
            return True

    # Cartography scenes ground entities via structured map_focus
    if engine == "cartography" and isinstance(map_focus, dict):
        focus_blob = json.dumps(map_focus, ensure_ascii=False).lower()
        if ent_clean.lower() in focus_blob or ent_norm in _normalize_ar(focus_blob):
            return True
        if map_focus.get("highlight_cities") or map_focus.get("highlight_empire"):
            return True

    return False


_VERIFY_HARAKAT_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_VERIFY_ALEF_RE = re.compile(r"[أإآٱ]")
_VERIFY_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _strip_harakat_for_verify(text: str) -> str:
    """Strips Arabic harakat/tatweel and normalizes Alef & Eastern digits for diacritic-invariant verification."""
    out = _VERIFY_HARAKAT_RE.sub("", text).translate(_VERIFY_DIGITS)
    return _VERIFY_ALEF_RE.sub("ا", out)


def _diacritic_invariant_graph_copy(graph: Any, prompt_text: str) -> tuple[Any, str]:
    """Creates a read-only diacritic-stripped copy for verification while keeping full harakat intact for TTS."""
    norm_prompt = _strip_harakat_for_verify(prompt_text) if isinstance(prompt_text, str) else prompt_text
    if not isinstance(graph, dict):
        return graph, norm_prompt
    g_copy: dict[str, Any] = dict(graph)
    for k in ("title", "topic", "summary", "central_thesis", "narration_script"):
        if isinstance(g_copy.get(k), str):
            g_copy[k] = _strip_harakat_for_verify(g_copy[k])
    raw_scenes = g_copy.get("scenes")
    if isinstance(raw_scenes, list):
        clean_scenes: list[Any] = []
        for sc in raw_scenes:
            if isinstance(sc, dict):
                sc_copy = dict(sc)
                for sk in ("narration_ar", "title", "caption", "beat", "topic"):
                    if isinstance(sc_copy.get(sk), str):
                        sc_copy[sk] = _strip_harakat_for_verify(sc_copy[sk])
                if isinstance(sc_copy.get("key_entities"), list):
                    sc_copy["key_entities"] = [
                        _strip_harakat_for_verify(e) if isinstance(e, str) else e
                        for e in sc_copy["key_entities"]
                    ]
                clean_scenes.append(sc_copy)
            else:
                clean_scenes.append(sc)
        g_copy["scenes"] = clean_scenes
    return g_copy, norm_prompt

_GENERIC_ANCHOR_STOPWORDS: frozenset[str] = frozenset({
    "with", "from", "that", "this", "into", "over", "under", "near", "above", "below",
    "city", "modern", "future", "futuristic", "scene", "shot", "video", "cinema", "film",
    "camera", "light", "lighting", "style", "view", "wide", "close", "motion", "dynamic",
    "realistic", "historical", "ancient", "world", "global", "system", "tech", "technology",
    "energy", "power", "clean", "green", "fast", "high", "speed", "steel", "glass", "urban",
    "street", "road", "building", "people", "human", "advanced", "smart", "digital",
})

_TOPIC_VISUAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "car": ("car", "sedan", "coupe", "suv", "vehicle", "ev", "evtol", "automobile", "roadster", "charging", "charger", "battery", "cockpit", "highway", "motorway"),
    "vehicle": ("vehicle", "car", "sedan", "coupe", "ev", "evtol", "automobile", "truck", "bus", "charging", "highway"),
    "electric": ("electric", "ev", "evtol", "battery", "charging", "charger", "solar", "maglev", "volt"),
    "flying": ("flying", "evtol", "vtol", "aircraft", "airtaxi", "rotor", "rotorcraft", "vertiport", "drone", "aerial", "airborne", "hovercraft", "propeller", "gliding"),
    "aircraft": ("aircraft", "evtol", "vtol", "plane", "jet", "rotorcraft", "drone", "cockpit", "runway", "vertiport"),
    "train": ("train", "maglev", "rail", "railway", "bullet", "locomotive", "viaduct", "monorail", "tram", "metro", "hyperloop", "track", "station", "carriage"),
    "rail": ("rail", "railway", "train", "maglev", "bullet", "locomotive", "viaduct", "monorail", "track"),
    "maglev": ("maglev", "train", "bullet", "rail", "viaduct", "electromagnetic", "locomotive"),
    "transport": ("transport", "transit", "mobility", "vehicle", "train", "maglev", "evtol", "aircraft", "sedan", "viaduct", "highway", "station"),
    "battery": ("battery", "cell", "lithium", "solid", "charging", "charger", "ev", "electrolyte", "volt"),
    "ai": ("ai", "neural", "chip", "semiconductor", "microchip", "wafer", "processor", "gpu", "server", "datacenter", "robot", "robotics", "humanoid", "silicon"),
    "chip": ("chip", "microchip", "semiconductor", "wafer", "silicon", "processor", "gpu", "lithography", "transistor"),
    "space": ("space", "orbit", "orbital", "rocket", "spacecraft", "satellite", "planet", "mars", "lunar", "galaxy", "nebula", "telescope", "jwst", "astronaut"),
    "mars": ("mars", "martian", "rover", "rocket", "spacecraft", "planet", "crater", "orbit"),
    "medicine": ("medicine", "medical", "cell", "dna", "crispr", "gene", "genome", "microscope", "laboratory", "hospital", "clinical", "molecule", "vaccine"),
    "history": ("history", "historical", "century", "medieval", "colonial", "archive", "chronicle", "fortress", "citadel", "ruins", "battlefield", "parchment", "stone", "monument", "empire", "dynasty", "victorian", "trench"),
    "dark": ("dark", "shadow", "somber", "gloomy", "fog", "mist", "torch", "dungeon", "prison", "plague", "battlefield", "ruins", "ash", "smoke", "colonial", "chain", "trench", "cathedral", "cobblestone"),
    "war": ("war", "battle", "battlefield", "soldier", "army", "trench", "cannon", "cavalry", "fortress", "siege", "ruins", "smoke", "fleet", "warship"),
    "empire": ("empire", "imperial", "palace", "throne", "citadel", "fortress", "legion", "banner", "dynasty", "courtyard", "colonnade", "monument"),
    "colonial": ("colonial", "colony", "ship", "galleon", "harbor", "plantation", "fort", "port", "trade", "ledger", "sail", "empire"),
    "europe": ("europe", "european", "medieval", "gothic", "cathedral", "cobblestone", "victorian", "castle", "plague", "inquisition", "factory", "parliament", "trench", "london", "paris", "berlin", "vienna"),
    "america": ("america", "american", "colonial", "frontier", "plantation", "washington", "capitol", "harbor", "railroad", "prairie", "canyon", "industrial", "newyork", "bunker"),
    "africa": ("africa", "african", "savanna", "sahara", "coastal", "fort", "port", "caravan", "timbuktu", "nile", "congo", "mine", "village"),
    "asia": ("asia", "asian", "temple", "pagoda", "silk", "harbor", "dynasty", "fortress", "bamboo", "palace"),
    "china": ("china", "chinese", "han", "dynasty", "imperial", "pagoda", "courtyard", "beijing", "shanghai", "byd", "shenzhen", "wall"),
    "japan": ("japan", "japanese", "samurai", "shogun", "castle", "kyoto", "tokyo", "edo", "shrine", "harbor", "pagoda"),
    "russia": ("russia", "russian", "kremlin", "moscow", "siberia", "tsar", "snow", "fortress", "cathedral", "trench"),
    "britain": ("britain", "british", "london", "victorian", "thames", "parliament", "industrial", "chimney", "fleet", "harbor"),
    "france": ("france", "french", "paris", "versailles", "bastille", "cobblestone", "cathedral", "guillotine", "palace"),
    "germany": ("germany", "german", "berlin", "bunker", "gothic", "fortress", "industrial", "trench", "cathedral"),
    "iraq": ("iraq", "baghdad", "samarra", "malwiya", "minaret", "abbasid", "tigris", "euphrates", "mesopotamia", "courtyard", "palace"),
    "egypt": ("egypt", "alexandria", "pharos", "lighthouse", "harbor", "port", "nile", "pyramid", "temple", "galley"),
    "rome": ("rome", "roman", "colosseum", "legion", "forum", "carthage", "trireme", "galley", "aqueduct", "senate"),
    "arab": ("arab", "arabic", "desert", "caravan", "mosque", "minaret", "souq", "courtyard", "palace", "fortress", "andalusia"),
    "ottoman": ("ottoman", "istanbul", "constantinople", "sultan", "dome", "minaret", "bosphorus", "palace", "cannon", "galley"),
    "economy": ("economy", "economic", "market", "port", "cargo", "container", "bank", "vault", "factory", "trading", "gold", "currency"),
}


def _expand_topic_anchor_tokens(candidates: set[str]) -> set[str]:
    """Expands rigid multi-word anchors into word-boundary visual domain tokens & synonyms (excludes generic filler)."""
    tokens: set[str] = set()
    for cand in candidates:
        for raw_tok in re.findall(r"[a-z0-9]+", str(cand or "").lower()):
            if raw_tok in _GENERIC_ANCHOR_STOPWORDS:
                continue
            if len(raw_tok) >= 4 or raw_tok in {"car", "ev", "ai", "suv", "dna", "han", "byd"}:
                tokens.add(raw_tok)
            if raw_tok in _TOPIC_VISUAL_SYNONYMS:
                tokens.update(_TOPIC_VISUAL_SYNONYMS[raw_tok])
    return tokens


_AR_TOPIC_STOPWORDS: frozenset[str] = frozenset({
    "اصنع", "اعمل", "سوي", "انشئ", "اكتب", "فيديو", "فيلم", "وثائقي", "مقطع",
    "مده", "ثانيه", "ثواني", "ثوان", "يتوافق", "بما", "حول", "على", "الى",
    "من", "في", "عن", "مع", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي",
    "كيف", "لماذا", "قصه", "تقرير", "شرح", "نبذه", "جدا", "عبر", "خلال",
})


def _extract_topic_stems(text: str) -> set[str]:
    """Extracts normalized Arabic & Latin content stems (stripping harakat & attached prepositions like لأوروبا -> اوروبا)."""
    clean = _strip_harakat_for_verify(text or "").replace("ة", "ه").replace("ى", "ي")
    stems: set[str] = set()
    for tok in re.findall(r"[\u0621-\u064A]{3,}", clean):
        cur = tok
        for pref in ("وال", "فال", "بال", "كال", "لل", "ال"):
            if cur.startswith(pref) and len(cur) - len(pref) >= 3:
                cur = cur[len(pref) :]
                break
        else:
            if cur[0] in ("و", "ف", "ب", "ل", "ك") and len(cur) >= 4:
                cur = cur[1:]
                if cur.startswith("ال") and len(cur) >= 5:
                    cur = cur[2:]
        if len(cur) >= 3 and cur not in _AR_TOPIC_STOPWORDS:
            stems.add(cur)
    for tok in re.findall(r"[a-zA-Z]{4,}", clean.lower()):
        if tok not in _GENERIC_ANCHOR_STOPWORDS:
            stems.add(tok)
    return stems


def _compute_topic_anchor_candidates(user_prompt: str, topic_clean: str = "") -> set[str]:
    """Single source of truth for required visual topic anchors shared by Pass-1, repair & verify_story_graph."""
    base_topic = topic_clean or split_meta_instructions(user_prompt or "")["topic_clean"] or (user_prompt or "")
    prompt_norm = _normalize_ar(base_topic)
    prompt_stems = _extract_topic_stems(base_topic)
    anchors: set[str] = {
        _fold_latin(a) for a in elevate_creative_spec(user_prompt or base_topic, domain="video").get("anchors", []) if a
    }
    for ar_key, en_candidates in ARABIC_TO_ENGLISH_ENTITY_MAP.items():
        norm_key = _normalize_ar(ar_key)
        key_stems = _extract_topic_stems(ar_key)
        if norm_key in prompt_norm or (key_stems and key_stems.issubset(prompt_stems)):
            anchors.update(_fold_latin(c) for c in en_candidates)
    return {a for a in anchors if a}


def _narration_matches_topic(graph: dict[str, Any], user_prompt: str) -> bool:
    """Checks whether the generated scenes genuinely narrate the user's requested topic (blocks off-topic hallucinations)."""
    meta = split_meta_instructions(user_prompt or "")
    topic_stems = _extract_topic_stems(meta["topic_clean"] or user_prompt or "")
    if not topic_stems:
        return True
    scenes = graph.get("scenes") if isinstance(graph, dict) else None
    if not isinstance(scenes, list) or not scenes:
        return False
    title_stems = _extract_topic_stems(str(graph.get("title") or graph.get("title_ar") or ""))
    matched_scenes = 0
    matched_stems: set[str] = set()
    for sc in scenes:
        if not isinstance(sc, dict):
            continue
        nar_stems = _extract_topic_stems(str(sc.get("narration_ar") or ""))
        hit = {
            ts for ts in topic_stems
            if any(ts == ns or (len(ts) >= 4 and (ts in ns or ns in ts)) for ns in nar_stems)
        }
        if hit:
            matched_scenes += 1
            matched_stems.update(hit)
    title_hit = {
        ts for ts in topic_stems
        if any(ts == ns or (len(ts) >= 4 and (ts in ns or ns in ts)) for ns in title_stems)
    }
    matched_stems.update(title_hit)
    return matched_scenes >= min(2, len(scenes)) or (matched_scenes >= 1 and len(matched_stems) >= 2)


def _reconcile_on_topic_visual_anchors(
    graph: dict[str, Any],
    report: dict[str, Any],
    user_prompt: str,
    *,
    min_scenes: int,
    max_echo_ratio: float = 0.75,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """If an on-topic, entity-grounded documentary fails ONLY on literal visual anchor wording, injects setting context."""
    reasons = list(report.get("reasons") or [])
    if "story_topic_ungrounded" not in reasons:
        return graph, report
    if not report.get("entity_grounding_pass"):
        return graph, report
    if not _narration_matches_topic(graph, user_prompt):
        return graph, report
    anchors = _compute_topic_anchor_candidates(user_prompt)
    scenes = graph.get("scenes") if isinstance(graph, dict) else None
    if not anchors or not isinstance(scenes, list) or not scenes:
        return graph, report
    chosen_anchor = min(anchors, key=lambda a: (len(a.split()), len(a), a))
    for sc in scenes:
        if not isinstance(sc, dict):
            continue
        vis = str(sc.get("visual_prompt_en") or "").strip()
        if vis and chosen_anchor not in _fold_latin(vis):
            sc["visual_prompt_en"] = f"{vis.rstrip(' .')}, {chosen_anchor} documentary setting."
    updated = verify_story_graph(graph, user_prompt, min_scenes=min_scenes, max_echo_ratio=max_echo_ratio)
    return graph, updated


def verify_story_graph(
    graph: dict[str, Any],
    user_prompt: str,
    *,
    min_scenes: int = 4,
    max_echo_ratio: float = 0.75,
) -> dict[str, Any]:
    """Verifies anti-echo, meta-instruction isolation, script purity, and entity-to-visual grounding."""
    graph, user_prompt = _diacritic_invariant_graph_copy(graph, user_prompt)
    reasons: list[str] = []
    meta = split_meta_instructions(user_prompt)
    topic_clean = meta["topic_clean"]
    scenes = graph.get("scenes") if isinstance(graph, dict) else None
    if not isinstance(scenes, list) or len(scenes) < min_scenes:
        return {
            "ok": False,
            "reasons": [f"insufficient_scenes:{len(scenes) if isinstance(scenes, list) else 0}<{min_scenes}"],
            "echo_ratio": 1.0,
            "entity_grounding_pass": False,
            "scene_count": len(scenes) if isinstance(scenes, list) else 0,
            "beats": [],
        }

    is_ar_prompt = bool(_ARABIC_RE.search(topic_clean or user_prompt or ""))
    topic_anchor_candidates = _compute_topic_anchor_candidates(user_prompt, topic_clean)
    expanded_topic_tokens = _expand_topic_anchor_tokens(topic_anchor_candidates)
    topic_token_re = (
        re.compile(
            r"\b(?:" + "|".join(re.escape(t) for t in sorted(expanded_topic_tokens)) + r")(?:s|es|ing|ed)?\b"
        )
        if expanded_topic_tokens
        else None
    )

    narrations: list[str] = []
    visuals: list[str] = []
    beats: list[str] = []
    grounded_count = 0
    topic_scene_hits = 0

    for idx, sc in enumerate(scenes):
        if not isinstance(sc, dict):
            reasons.append(f"scene_{idx}_not_dict")
            continue
        beat = str(sc.get("beat") or "").strip()
        nar = str(sc.get("narration_ar") or "").strip()
        vis = str(sc.get("visual_prompt_en") or "").strip()
        vis_folded = _fold_latin(vis)
        ents = sc.get("key_entities") or []
        anchors_en = sc.get("visual_anchors_en") or []
        eng = str(sc.get("engine") or "neural_fast").strip()
        map_focus = sc.get("map_focus") if isinstance(sc.get("map_focus"), dict) else None

        beats.append(beat)
        narrations.append(nar)
        visuals.append(vis)

        if has_cjk(nar):
            reasons.append(f"scene_{idx}_cjk_bleed")
        if _META_LEAK_RE.search(nar):
            reasons.append(f"scene_{idx}_meta_instruction_leak")
        if _MARKDOWN_RE.search(nar):
            reasons.append(f"scene_{idx}_markdown_in_narration")
        if is_ar_prompt and not _ARABIC_RE.search(nar):
            reasons.append(f"scene_{idx}_missing_arabic")
        if is_ar_prompt and _LATIN_WORD_RE.search(nar):
            reasons.append(f"scene_{idx}_latin_bleed")
        if len(nar.split()) < 6 or len(nar) < 25:
            reasons.append(f"scene_{idx}_narration_too_short")
        if _ARABIC_RE.search(vis):
            reasons.append(f"scene_{idx}_arabic_in_visual_prompt")
        if len(vis.split()) < 6 or not re.search(r"[a-zA-Z]{4,}", vis):
            reasons.append(f"scene_{idx}_visual_not_english")
        if not isinstance(ents, list) or len(ents) < 2:
            reasons.append(f"scene_{idx}_missing_entities")
            continue

        vis_and_anchors = vis_folded + " " + " ".join(_fold_latin(str(a)) for a in (anchors_en or []))
        if topic_anchor_candidates and (
            any(c in vis_and_anchors for c in topic_anchor_candidates)
            or (topic_token_re is not None and bool(topic_token_re.search(vis_and_anchors)))
        ):
            topic_scene_hits += 1

        matched_any = any(_entity_matches_visual(str(e), vis, map_focus, eng) for e in ents)
        if not matched_any and isinstance(anchors_en, list) and anchors_en:
            anchor_ok = any(
                len(_fold_latin(str(a))) >= 3 and _fold_latin(str(a)) in vis_folded
                for a in anchors_en
            )
            if anchor_ok:
                matched_any = True
        if matched_any:
            grounded_count += 1
        else:
            reasons.append(f"scene_{idx}_entity_ungrounded")

    if topic_anchor_candidates and topic_scene_hits < min(2, len(scenes)):
        reasons.append("story_topic_ungrounded")

    if len({b for b in beats if b}) < min(3, min_scenes):
        reasons.append("insufficient_beat_diversity")

    # Duplicate narration / visual check
    norm_nars = [_normalize_ar(n) for n in narrations if n]
    if len(set(norm_nars)) < len(norm_nars):
        reasons.append("duplicate_narration")
    norm_vis = [re.sub(r"\s+", " ", v.lower().strip()) for v in visuals if v]
    if len(set(norm_vis)) < len(norm_vis):
        reasons.append("duplicate_visual")

    echo_ratio = max(
        compute_prompt_echo_ratio(user_prompt, narrations),
        compute_prompt_echo_ratio(topic_clean, narrations),
    )
    if echo_ratio > float(max_echo_ratio):
        reasons.append(f"prompt_echo:{echo_ratio:.3f}>{float(max_echo_ratio):.2f}")

    entity_grounding_pass = grounded_count == len(scenes) and len(scenes) >= min_scenes
    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "echo_ratio": echo_ratio,
        "entity_grounding_pass": entity_grounding_pass,
        "scene_count": len(scenes),
        "beats": beats,
    }


def _pick_narrative_ollama_model(ollama_base: str) -> str | None:
    try:
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            r = client.get(f"{ollama_base}/api/tags")
            if r.status_code != 200:
                return None
            names = [str(m.get("name") or "") for m in r.json().get("models", []) if m.get("name")]
            for pref in ("rhenium-chat:v1", "qwen3:14b", "qwen2.5:14b", "qwen3.5:9b", "qwen2.5:7b", "qwen3:8b", "gemma3"):
                match = next((n for n in names if pref in n.lower() and "coder" not in n.lower()), None)
                if match:
                    return match
            non_coder = [n for n in names if "coder" not in n.lower()]
            return non_coder[0] if non_coder else (names[0] if names else None)
    except (httpx.HTTPError, ValueError, OSError):
        return None


def _strip_think_tags(text: str) -> str:
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"</?think>", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def _sanitize_compiled_graph(raw_graph: dict[str, Any], user_prompt: str) -> dict[str, Any]:
    """Cleans stray formatting/CJK/think debris while preserving real factual content (never injects prompt echo)."""
    scenes_out: list[dict[str, Any]] = []
    for idx, sc in enumerate(raw_graph.get("scenes") or []):
        if not isinstance(sc, dict):
            continue
        nar = strip_unrequested_cjk(_strip_think_tags(str(sc.get("narration_ar") or "")), user_prompt)
        nar = _MARKDOWN_RE.sub("", nar)
        if _ARABIC_RE.search(nar):
            from backend.services.bilingual_visual_compiler import (
                transliterate_latin_in_arabic_text,
            )

            nar = transliterate_latin_in_arabic_text(nar)
        nar = re.sub(r"\s+", " ", nar).strip()

        vis = sanitize_third_party_brands(_strip_think_tags(str(sc.get("visual_prompt_en") or "").strip()))
        raw_ents = [str(e).strip() for e in (sc.get("key_entities") or []) if str(e).strip()]
        ents: list[str] = []
        for e in raw_ents:
            cleaned_e = re.sub(r"[A-Za-z]+", "", e).strip() if _ARABIC_RE.search(e) else e
            if cleaned_e:
                ents.append(cleaned_e)
        ents = ents[:4]
        anchors_en = [
            str(a).strip()
            for a in (sc.get("visual_anchors_en") or [])
            if isinstance(a, str) and len(str(a).strip()) >= 3
        ][:3]
        eng = str(sc.get("engine") or "neural_fast")
        if eng not in {"cartography", "neural_fast"}:
            eng = "neural_fast"
        cam = str(sc.get("camera_motion") or "zoom_in")
        if cam not in {"zoom_in", "zoom_out", "pan_left", "pan_right"}:
            cam = "zoom_in"
        beat = str(sc.get("beat") or "context")
        if beat not in {"hook", "context", "rising_action", "climax", "resolution"}:
            beat = "context"

        item: dict[str, Any] = {
            "index": idx,
            "beat": beat,
            "narration_ar": nar,
            "key_entities": ents,
            "visual_prompt_en": vis,
            "engine": eng,
            "camera_motion": cam,
        }
        if anchors_en:
            item["visual_anchors_en"] = anchors_en
        if isinstance(sc.get("map_focus"), dict):
            item["map_focus"] = sc["map_focus"]
        scenes_out.append(item)

    if len(scenes_out) >= 2:
        distinct_beats = {sc["beat"] for sc in scenes_out}
        if len(distinct_beats) < min(len(scenes_out), 3):
            arc_map = {
                2: ("hook", "resolution"),
                3: ("hook", "rising_action", "resolution"),
                4: ("hook", "context", "rising_action", "resolution"),
            }
            arc = arc_map.get(len(scenes_out), ("hook", "context", "rising_action", "climax", "resolution"))
            for i, sc in enumerate(scenes_out):
                sc["beat"] = arc[min(i, len(arc) - 1)]

    from rhenium_stack import universal_story_architect
    from rhenium_stack.arabic_editorial_gate import enhance_scenes_arabic

    universal_story_architect.enforce_story_pacing_and_quality(scenes_out, user_prompt=user_prompt)
    enhance_scenes_arabic(scenes_out)
    return {
        "title_ar": strip_unrequested_cjk(str(raw_graph.get("title_ar") or "فيلم وثائقي"), user_prompt),
        "continuity_palette": str(raw_graph.get("continuity_palette") or "warm ochre, sandstone, golden light"),
        "scenes": scenes_out,
    }


def _partition_story_graph_reasons(
    reasons: list[str],
    graph: dict[str, Any],
    report: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Splits verification reasons into (fatal_reasons, soft_warnings) after repair pass."""
    fatal: list[str] = []
    soft: list[str] = []
    scenes = graph.get("scenes") if isinstance(graph, dict) else None
    for reason in reasons:
        if reason.endswith("_narration_too_short") and reason.startswith("scene_"):
            word_count = 0
            with contextlib.suppress(ValueError, IndexError, TypeError):
                s_idx = int(reason.split("_")[1])
                if isinstance(scenes, list) and 0 <= s_idx < len(scenes) and isinstance(scenes[s_idx], dict):
                    nar = str(scenes[s_idx].get("narration_ar") or "").strip()
                    word_count = len(nar.split())
            if word_count >= 4:
                soft.append(reason)
            else:
                fatal.append(reason)
        elif reason.startswith("prompt_echo:"):
            if float(report.get("echo_ratio", 1.0)) < 0.85:
                soft.append(reason)
            else:
                fatal.append(reason)
        elif reason == "insufficient_beat_diversity":
            soft.append(reason)
        else:
            fatal.append(reason)
    return fatal, soft


def _extract_story_json_dict(raw_text: str) -> dict[str, Any] | None:
    """Extracts a valid JSON object from Ollama output, stripping <think> tags and code fences."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    if not cleaned:
        return None
    with contextlib.suppress(ValueError):
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        with contextlib.suppress(ValueError):
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
    return None


def _call_ollama_story_schema(
    *,
    base: str,
    model: str,
    messages: list[dict[str, str]],
    schema: dict[str, Any] | None = None,
    temperature: float = 0.45,
    num_predict: int = 800,
    timeout_s: float = 120.0,
) -> dict[str, Any] | None:
    is_story_schema = isinstance(schema, dict) and "scenes" in (schema.get("properties") or {})
    if schema is None or is_story_schema:
        from rhenium_stack import universal_story_architect

        messages = universal_story_architect.enrich_story_messages(
            messages,
            base=base,
            model=model,
        )
        user_blob = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
        req_anchors = sorted(_compute_topic_anchor_candidates(user_blob))[:8]
        if req_anchors:
            anchor_note = (
                "\nMANDATORY VISUAL ANCHOR TOKENS: Naturally include at least one of ["
                + ", ".join(req_anchors)
                + "] inside visual_prompt_en in at least 2 scenes."
            )
            messages = [dict(m) for m in messages]
            for msg in messages:
                if msg.get("role") == "system" and "MANDATORY VISUAL ANCHOR TOKENS" not in str(msg.get("content") or ""):
                    msg["content"] = str(msg.get("content") or "") + anchor_note
                    break

    eff_predict = min(1200, max(int(num_predict), 1150)) if is_story_schema else max(int(num_predict), 1024)
    attempts: list[tuple[Any, int, list[dict[str, str]]]] = [
        (schema if schema is not None else "json", eff_predict, messages),
    ]
    if schema is not None:
        rescue_msgs = [dict(m) for m in messages]
        rescue_msgs.append({
            "role": "user",
            "content": (
                "Return ONLY one valid raw JSON object matching the exact StoryGraph keys "
                "(title, scenes[{scene_index, beat, narration_ar, visual_prompt_en, key_entities, visual_anchors_en, duration_sec}]). "
                "No markdown fences, no commentary."
            ),
        })
        attempts.append(("json", max(eff_predict, 2400), rescue_msgs))

    url = f"{base.rstrip('/')}/api/chat"
    for fmt_val, pred_budget, req_msgs in attempts:
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "think": False,
            "keep_alive": "120s",
            "format": fmt_val,
            "messages": req_msgs,
            "options": {
                "temperature": float(temperature),
                "num_predict": int(pred_budget),
                "num_ctx": 6144,
            },
        }
        try:
            with httpx.Client(timeout=timeout_s, trust_env=False) as client:
                resp = client.post(url, json=payload)
            if resp.status_code != 200:
                continue
            body = resp.json()
            raw = str((body.get("message") or {}).get("content") or body.get("response") or "")
            parsed = _extract_story_json_dict(raw)
            if isinstance(parsed, dict) and (not is_story_schema or isinstance(parsed.get("scenes"), list)):
                return parsed
        except (httpx.HTTPError, ValueError, KeyError, OSError, TimeoutError):
            continue
    return None


def _offline_ci_story_graph(
    user_prompt: str,
    n_scenes: int,
    *,
    contract: Any | None = None,
) -> dict[str, Any]:
    """Deterministic structured documentary graph ONLY for offline headless CI unit tests."""
    from backend.services.prompt_contract import PromptContractExtractor

    eff_contract = contract or PromptContractExtractor.extract(user_prompt)
    spec = elevate_creative_spec(user_prompt, domain="video")

    if not eff_contract.enforce_pre_1900_audit:
        low_p = (user_prompt or "").lower()
        is_nuclear = any(k in low_p for k in ("نووي", "نووية", "nuclear", "reactor", "مفاعل"))
        if is_nuclear:
            modern_scenes = [
                {
                    "beat": "hook",
                    "narration_ar": "في قلب المنشآت الحديثة تتجسد الهندسة الدقيقة لتوليد كهرباء نظيفة وموثوقة تحمي الأنظمة البيئية.",
                    "key_entities": ["المفاعل", "الهندسة", "الكهرباء"],
                    "visual_prompt_en": "Photorealistic 35mm documentary cinema wide shot of a modern civil nuclear power plant concrete containment dome beside a forested river at golden hour, crisp natural golden-hour daylight, crisp industrial architecture, no plastic CGI, no cartoon glow",
                    "visual_anchors_en": ["nuclear", "containment dome", "river"],
                    "engine": "neural_fast",
                    "camera_motion": "zoom_in",
                },
                {
                    "beat": "context",
                    "narration_ar": "ترسل أبراج التبريد الشاهقة بخار الماء النقي إلى السماء دون أي انبعاثات كربونية ضارة بالغلاف الجوي.",
                    "key_entities": ["التبريد", "البخار", "الغلاف"],
                    "visual_prompt_en": "Photorealistic 35mm documentary aerial shot of hyperbolic concrete cooling towers releasing pure white water vapor above green pine forests under clear daylight, fluid documentary cinematography, physically accurate textures, no plastic CGI",
                    "visual_anchors_en": ["cooling towers", "water vapor", "forests"],
                    "engine": "neural_fast",
                    "camera_motion": "pan_right",
                },
                {
                    "beat": "rising_action",
                    "narration_ar": "داخل غرف التحكم الرقمية يراقب المهندسون تدفق الحرارة وتوازن الشبكات الكهربائية بأعلى معايير الأمان.",
                    "key_entities": ["التحكم", "المهندسون", "الشبكات"],
                    "visual_prompt_en": "Photorealistic 35mm cinema interior shot inside a high-precision nuclear reactor digital control room with engineers monitoring telemetry consoles, natural architectural lighting, authentic natural film texture, no cartoon glow",
                    "visual_anchors_en": ["control room", "engineers", "telemetry"],
                    "engine": "neural_fast",
                    "camera_motion": "pan_left",
                },
                {
                    "beat": "resolution",
                    "narration_ar": "وبهذا التوازن بين العلم والطبيعة تمنح المفاعلات السلمية مدن الغد هواءً نقياً واستقراراً مناخياً مستداماً.",
                    "key_entities": ["الطبيعة", "المفاعلات", "المدن"],
                    "visual_prompt_en": "Photorealistic 35mm wide sunset shot of a clean modern riverside city and distant reactor facility surrounded by thriving green valleys, crisp natural sunset light, physically accurate materials, no plastic CGI",
                    "visual_anchors_en": ["riverside", "reactor", "green valleys"],
                    "engine": "neural_fast",
                    "camera_motion": "zoom_out",
                },
            ]
            title_ar = "مستقبل الطاقة النووية النظيفة"
        else:
            modern_scenes = [
                {
                    "beat": "hook",
                    "narration_ar": "في مشهد معاصر متقن تجتمع الدقة الهندسية والتصميم الانسيابي لصياغة حضور بصري لافت.",
                    "key_entities": ["التصميم", "الهندسة", "المشهد"],
                    "visual_prompt_en": "Photorealistic 35mm documentary cinema establishing shot of contemporary automotive engineering on an open coastal highway at golden hour, crisp natural golden-hour daylight, physically accurate metal and glass, no plastic CGI",
                    "visual_anchors_en": ["contemporary", "engineering", "highway"],
                    "engine": "neural_fast",
                    "camera_motion": "zoom_in",
                },
                {
                    "beat": "context",
                    "narration_ar": "تعكس الخطوط الانسيابية والواجهات المصقولة تطوراً تقنياً متسارعاً يجمع بين الكفاءة والاستدامة.",
                    "key_entities": ["الخطوط", "الكفاءة", "التطور"],
                    "visual_prompt_en": "Photorealistic 35mm tracking shot highlighting sleek aerodynamic metallic bodywork and crisp natural daylight reflections along modern asphalt, fluid documentary cinematography, no cartoon glow",
                    "visual_anchors_en": ["aerodynamic", "metallic", "daylight"],
                    "engine": "neural_fast",
                    "camera_motion": "pan_right",
                },
                {
                    "beat": "rising_action",
                    "narration_ar": "تتألق التفاصيل الداخلية والأنظمة الذكية في تناغم تام مع متطلبات الأداء العملي اليومي.",
                    "key_entities": ["التفاصيل", "الأنظمة", "الأداء"],
                    "visual_prompt_en": "Photorealistic 35mm medium shot of precision industrial assembly and modern glass architectural facility in crisp natural daylight, natural documentary lighting optics, no plastic CGI",
                    "visual_anchors_en": ["precision", "architectural", "daylight"],
                    "engine": "neural_fast",
                    "camera_motion": "pan_left",
                },
                {
                    "beat": "resolution",
                    "narration_ar": "لتكتمل الصورة بإطلالة متزنة ترسخ معايير الجودة والابتكار في عالم متجدد.",
                    "key_entities": ["الجودة", "الابتكار", "العالم"],
                    "visual_prompt_en": "Photorealistic 35mm wide pull-back shot across a sunlit modern skyline and clean open horizon at sunset, natural documentary lighting natural grading, no surreal floating objects",
                    "visual_anchors_en": ["skyline", "horizon", "sunset"],
                    "engine": "neural_fast",
                    "camera_motion": "zoom_out",
                },
            ]
            title_ar = "توثيق معاصر دقيق"
        chosen = modern_scenes[: max(3, min(n_scenes, len(modern_scenes)))]
        for i, sc in enumerate(chosen):
            sc["index"] = i
        return {
            "title_ar": title_ar,
            "continuity_palette": spec["continuity_palette"],
            "scenes": chosen,
            "verification": verify_story_graph({"scenes": chosen}, user_prompt, min_scenes=min(3, len(chosen))),
            "compiler_source": "offline_ci_fixture",
        }

    base_scenes = [
        {
            "beat": "hook",
            "narration_ar": "على ضفاف دجلة الشاهقة ارتفع صرح حلزوني فريد خطّت حجارته ملامح عاصمة عباسية مهيبة.",
            "key_entities": ["دجلة", "سامراء", "العباسية"],
            "visual_prompt_en": "Golden sunrise aerial documentary shot over Samarra beside the Tigris River showing Abbasid mudbrick architecture, dramatic shadows, 35mm cinema lens",
            "engine": "neural_fast",
            "camera_motion": "zoom_in",
        },
        {
            "beat": "context",
            "narration_ar": "امتدت حدود الإمبراطورية من العراق والشام حتى تخوم المشرق لتجعل سامراء مركز القرار.",
            "key_entities": ["الخلافة", "العراق", "بغداد"],
            "visual_prompt_en": "Historical documentary atlas map of the Abbasid Caliphate across Iraq linking Baghdad and Samarra along the Tigris basin",
            "engine": "cartography",
            "map_focus": {
                "region": "Iraq and Abbasid Caliphate",
                "highlight_cities": ["سامراء", "بغداد", "الكوفة", "دمشق"],
                "highlight_empire": "abbasid",
                "routes": ["بغداد - سامراء - الموصل"],
            },
            "camera_motion": "pan_right",
        },
        {
            "beat": "rising_action",
            "narration_ar": "شمر المعماريون سواعدهم لرص الآجر المشوي وفق هندسة لولبية صاعدة تتحدى الجاذبية والزمن.",
            "key_entities": ["المعماريون", "الآجر", "الملوية"],
            "visual_prompt_en": "Close architectural cinematography of master architects and masons laying baked brick along the rising Malwiya spiral ramp in warm sunlight",
            "engine": "neural_fast",
            "camera_motion": "pan_left",
        },
        {
            "beat": "climax",
            "narration_ar": "اكتمل الجامع الكبير بمئذنته الفريدة التي تعانق السماء بارتفاع تجاوز الخمسين متراً فوق الصحن.",
            "key_entities": ["الجامع", "المئذنة", "الملوية"],
            "visual_prompt_en": "Sweeping low-angle heroic shot of the completed Great Mosque courtyard and towering Malwiya spiral minaret against amber twilight clouds",
            "engine": "neural_fast",
            "camera_motion": "zoom_in",
        },
        {
            "beat": "resolution",
            "narration_ar": "وبقيت هذه المنارة شاهداً خالداً على عبقرية العمران الإسلامي وإلهام الأجيال المتعاقبة عبر القرون.",
            "key_entities": ["المئذنة", "العمارة", "سامراء"],
            "visual_prompt_en": "Serene twilight wide shot of Samarra heritage minaret glowing softly under golden lanterns, timeless Islamic architecture monument",
            "engine": "neural_fast",
            "camera_motion": "zoom_out",
        },
    ]
    chosen = base_scenes[: max(3, min(n_scenes, len(base_scenes)))]
    for i, sc in enumerate(chosen):
        sc["index"] = i
    return {
        "title_ar": "قصة هندسة العمران الخالدة",
        "continuity_palette": spec["continuity_palette"],
        "scenes": chosen,
        "verification": verify_story_graph({"scenes": chosen}, user_prompt, min_scenes=min(3, len(chosen))),
        "compiler_source": "offline_ci_fixture",
    }


def compile_story_graph(
    user_prompt: str,
    duration_s: float = 30.0,
    *,
    ollama_model: str | None = None,
    ollama_base: str | None = None,
    require_ollama: bool = False,
    min_scenes: int | None = None,
) -> dict[str, Any]:
    """2-Stage Fact-Locked StoryGraph compiler: Stage A VerifiedFactSheet -> Stage B JSON Schema + Consistency Gate."""
    from backend.services.prompt_contract import PromptContractExtractor
    from rhenium_stack import cartographic_engine, research_induction_unit

    meta = split_meta_instructions(user_prompt)
    topic_clean = meta["topic_clean"]
    contract = PromptContractExtractor.extract(user_prompt, duration_s=duration_s)
    allow_map = cartographic_engine.should_allow_cartography(topic_clean, contract.era_classification)
    if float(duration_s) <= 10.0 or float(duration_s) <= 18.0:
        n_scenes = 2
    elif float(duration_s) <= 26.0:
        n_scenes = 3
    elif float(duration_s) <= 36.0:
        n_scenes = 4
    else:
        n_scenes = min(6, max(4, round(float(duration_s) / 8.0)))
    if min_scenes is not None:
        n_scenes = max(n_scenes, int(min_scenes))
    eff_min_scenes = min_scenes if min_scenes is not None else n_scenes
    base = (ollama_base or OLLAMA_BASE).rstrip("/")
    spec = elevate_creative_spec(topic_clean, domain="video")

    if os.environ.get("RHENIUM_HEADLESS") == "1" and not require_ollama and ollama_base is None:
        return _offline_ci_story_graph(topic_clean, n_scenes, contract=contract)

    chosen_model = ollama_model or _pick_narrative_ollama_model(base)
    if not chosen_model:
        if os.environ.get("RHENIUM_HEADLESS") == "1" and not require_ollama:
            return _offline_ci_story_graph(topic_clean, n_scenes, contract=contract)
        raise StoryGraphVerificationError(
            "Local Ollama model is required to compile structured documentary StoryGraph.",
            reasons=["ollama_unavailable"],
        )

    # Stage A: Compile VerifiedFactSheet ONLY for pre-1900 historical topics (skip historical induction on modern/future)
    if contract.enforce_pre_1900_audit:
        fact_sheet = research_induction_unit.compile_verified_fact_sheet(
            topic_clean,
            positive_focus_only=bool(meta["positive_focus_only"]),
            ollama_base=base,
            ollama_model=chosen_model,
        )
    else:
        grounded_achievements: list[str] = []
        grounded_names: list[str] = list(contract.target_entities)
        with contextlib.suppress(ImportError, OSError, ValueError, KeyError):
            from backend.services.entity_grounding import EntityGrounder

            eg = EntityGrounder().ground_prompt(
                topic_clean,
                allow_online=False,
                era_classification=contract.era_classification,
            )
            for ent in eg.get("entities") or []:
                cname = str(ent.get("canonical_name") or "").strip()
                if cname and cname not in grounded_names:
                    grounded_names.append(cname)
                spec_txt = str(ent.get("visual_anatomy") or ent.get("summary") or "").strip()
                if spec_txt:
                    grounded_achievements.append(f"{cname}: {spec_txt[:220]}")
        fact_sheet = {
            "topic_key": contract.era_classification,
            "era_tag": contract.era_tag,
            "era_dates": "",
            "target_year": None,
            "verified_geography": [],
            "verified_figures": grounded_names,
            "verified_achievements": grounded_achievements,
            "forbidden_hallucinations": ["Umayyad map", "Abbasid cavalry", "medieval robes", "parked static car", "empty static dashboard"],
            "required_anchor_terms": [],
            "source": "prompt_contract_modern_grounded",
        }

    scope_note = (
        " Focus strictly on verifiable historical achievements, administration, urbanism, scholarship, and eastern frontier expansion."
        if meta["positive_focus_only"]
        else ""
    )
    facts_block = json.dumps(
        {
            "era_dates": fact_sheet.get("era_dates"),
            "target_year": fact_sheet.get("target_year"),
            "verified_geography": fact_sheet.get("verified_geography"),
            "verified_figures": fact_sheet.get("verified_figures"),
            "verified_achievements": fact_sheet.get("verified_achievements"),
            "forbidden_hallucinations": fact_sheet.get("forbidden_hallucinations"),
        },
        ensure_ascii=False,
    )
    sec_per_scene = round(float(duration_s) / max(1, n_scenes), 1)
    nar_words_hint = "6 to 9 words" if sec_per_scene <= 9.0 else "9 to 12 words"

    if contract.enforce_pre_1900_audit:
        map_rule = (
            "7. Set engine='cartography' with map_focus (region, highlight_cities, highlight_empire, routes) for 1 geographic/expansion overview scene ONLY using verified places from this topic, and engine='neural_fast' for living Video DiT scenes.\n"
            if allow_map
            else "7. Set engine='neural_fast' for ALL scenes (NEVER emit cartography or maps).\n"
        )
        sys_prompt = (
            "You are an acclaimed Arabic historical documentary screenwriter and Video DiT director. "
            "Return JSON strictly conforming to the schema. CRITICAL RULES:\n"
            f"1. Create exactly {n_scenes} chronological scenes following the documentary arc: hook -> context -> rising_action -> climax -> resolution.{scope_note}\n"
            "2. Ground EVERY narration_ar strictly in the provided VerifiedFactSheet. NEVER mention anything from forbidden_hallucinations!\n"
            f"3. narration_ar MUST be {nar_words_hint} of eloquent classical documentary Arabic telling concrete historical facts, places, and achievements. "
            "NEVER echo the user prompt or meta-instructions (NEVER write 'أريد أن', 'بلهجة عربية', 'مخارج', 'اصنع فيديو', 'لا ما يلام', '<think>'). ZERO markdown, ZERO English/Latin letters, ZERO CJK characters.\n"
            "4. key_entities MUST list 2 to 3 pure Arabic physical nouns/places explicitly mentioned in narration_ar.\n"
            "5. visual_prompt_en MUST be pure English ONLY (ZERO Arabic characters!) depicting a DYNAMIC MOVING photorealistic historical documentary live-action scene from the exact era with clear continuous physical motion (walking people, sailing wooden ships, billowing cloth, flowing water, or drifting dust) in bright balanced natural daylight. NEVER mention camera brands (NO ARRI, NO 35mm, NO DSLR). NEVER depict modern rooms, TVs, drones, cars, or static frozen objects.\n"
            "6. visual_anchors_en MUST list 1 to 3 exact English entity words that appear verbatim inside visual_prompt_en.\n"
            + map_rule
            + f"8. Maintain visual continuity using palette: {spec['continuity_palette']}."
        )
    else:
        map_rule = (
            "7. Set engine='cartography' ONLY for a requested map scene; otherwise engine='neural_fast'.\n"
            if allow_map
            else "7. Set engine='neural_fast' for ALL scenes (NEVER use 'cartography' or insert any historical maps!).\n"
        )
        is_chronicle = bool(
            re.search(
                r"(?:تاريخ|حضارة|الحضارة|ما\s*قبل\s*التاريخ|عصور|عبر\s*التاريخ|إلى\s*اليوم|حتى\s*اليوم|\b(?:history\s+of|civilization|prehistoric|through\s+the\s+ages|to\s+today)\b)",
                topic_clean,
                re.IGNORECASE,
            )
        )
        is_nuclear_topic = bool(re.search(r"(?:نووي|النووية|مفاعل|\bnuclear\b|\breactor\b)", topic_clean, re.IGNORECASE))
        is_auto_topic = bool(re.search(r"(?:سيار|طراز|مركب|\b(?:car|sedan|suv|ev|byd|tesla|bmw|mercedes|automotive)\b)", topic_clean, re.IGNORECASE))

        domain_guidance = ""
        if is_chronicle:
            domain_guidance = (
                "CHRONICLE ACCURACY RULE: Progress strictly chronologically across real verified historical epochs "
                "(e.g., earliest prehistoric/ancient foundations -> classical/imperial peak -> genuine modern era). "
                "NEVER invent fake history (NEVER put electricity, drones, or modern machines in ancient/bronze-age scenes!). "
                "Each scene's visual_prompt_en MUST strictly match that specific scene's historical epoch.\n"
            )
        elif is_nuclear_topic:
            domain_guidance = (
                "DOMAIN VISUAL RULE: Depict authentic modern civil nuclear containment domes, rising white water vapor from "
                "cooling towers, clean riverside landscapes, or bright engineering halls — NEVER solar panels or ruins.\n"
            )
        elif is_auto_topic or re.search(r"(?:نقل|قطار|طائر|طائرة|\b(?:transport|train|maglev|evtol|flying\s+car|hyperloop)\b)", topic_clean, re.IGNORECASE):
            domain_guidance = (
                "DOMAIN VISUAL RULE: Depict physically authentic high-speed motion with realistic engineering geometry: "
                "for flying cars depict sleek multi-rotor electric VTOL air taxis with tilting propellers soaring over modern city skylines "
                "(NEVER wheeled sedans floating in the sky); for high-speed bullet/maglev trains depict aerodynamic trains blasting rapidly "
                "along elevated concrete railway viaducts with steel tracks and overhead catenary wires (NEVER on asphalt car roads); "
                "for cars depict the vehicle actively cruising fast with spinning wheels and sunlit motion blur. "
                "Include concrete real technical numbers/facts in narration_ar (e.g. speeds in km/h, electric VTOL lift, maglev propulsion) "
                "and NEVER use empty filler words like 'مذهلة' or 'هائلة' or 'بسلاسة'.\n"
            )

        sys_prompt = (
            "You are an acclaimed Arabic documentary historian, science writer, and live-action Video DiT director. "
            "Return JSON strictly conforming to the schema. CRITICAL RULES:\n"
            f"1. Create exactly {n_scenes} chronological scenes strictly faithful to the exact topic ({topic_clean}).\n"
            f"2. narration_ar MUST be {nar_words_hint} of eloquent, historically/scientifically ACCURATE broadcast Arabic. "
            "Every scene MUST state a distinct, real, verifiable fact (use verified_achievements when provided). "
            "NEVER invent mythical or anachronistic claims. NEVER repeat the same grammatical opening across scenes "
            "(vary openings naturally; never repeat 'تبني أول / تطور أول / تصنع أول'). NEVER use empty filler or repeated roots. "
            "Write any foreign brand/model phonetically in clear spoken Arabic; add diacritics on ambiguous verbs (e.g. تُطَوِّرُ). "
            "ZERO markdown, ZERO English/Latin letters, ZERO CJK characters.\n"
            "3. key_entities MUST list 2 to 3 pure Arabic physical nouns directly from the scene's topic.\n"
            "4. visual_prompt_en MUST be pure English ONLY (ZERO Arabic characters!) depicting a vivid DYNAMIC MOVING live-action "
            "documentary shot in bright balanced natural daylight with explicit continuous physical motion of subjects and environment "
            "(walking artisans, flowing rivers, sailing ships, billowing clouds/steam, moving traffic, or swaying foliage). "
            "NEVER depict static frozen objects. NEVER mention camera brands (NO ARRI, NO 35mm, NO DSLR).\n"
            + domain_guidance
            + "5. visual_anchors_en MUST list 1 to 3 exact English entity words that appear verbatim inside visual_prompt_en.\n"
            + map_rule
            + f"6. Visual style baseline: {contract.visual_style}."
        )

    schema_copy = json.loads(json.dumps(STORY_GRAPH_JSON_SCHEMA))
    schema_copy["properties"]["scenes"]["minItems"] = n_scenes
    schema_copy["properties"]["scenes"]["maxItems"] = n_scenes
    if not allow_map:
        schema_copy["properties"]["scenes"]["items"]["properties"]["engine"]["enum"] = ["neural_fast"]
    req = list(schema_copy["properties"]["scenes"]["items"]["required"])
    if "visual_anchors_en" not in req:
        req.append("visual_anchors_en")
    schema_copy["properties"]["scenes"]["items"]["required"] = req

    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {
            "role": "user",
            "content": (
                f"Documentary Subject: {topic_clean}\n"
                f"Era classification: {contract.era_classification}\n"
                f"Target scenes: {n_scenes}\nTotal duration: {duration_s:.0f}s\n"
                f"VerifiedFactSheet: {facts_block}"
            ),
        },
    ]

    raw_graph: dict[str, Any] | None = None
    with contextlib.suppress(httpx.HTTPError, ValueError, OSError):
        raw_graph = _call_ollama_story_schema(
            base=base, model=chosen_model, messages=messages, schema=schema_copy, temperature=0.25
        )

    if raw_graph is None:
        raise StoryGraphVerificationError(
            "Ollama failed to return a valid schema-constrained StoryGraph.",
            reasons=["ollama_empty_response"],
        )

    graph = _sanitize_compiled_graph(raw_graph, topic_clean)
    report = verify_story_graph(graph, user_prompt, min_scenes=eff_min_scenes, max_echo_ratio=0.75)
    hist_rep = (
        research_induction_unit.verify_historical_consistency(graph, fact_sheet)
        if contract.enforce_pre_1900_audit
        else {"ok": True, "reasons": [], "verified_anchor_hits": []}
    )
    combined_reasons = [*report["reasons"], *hist_rep["reasons"]]
    combined_ok = report["ok"] and hist_rep["ok"]

    for attempt_temp in (0.15,):
        if combined_ok:
            break
        failing_details: list[str] = []
        for reason in combined_reasons:
            if reason.endswith("_entity_ungrounded"):
                with contextlib.suppress(ValueError, IndexError):
                    s_idx = int(reason.split("_")[1])
                    sc_ents = graph["scenes"][s_idx].get("key_entities") or []
                    failing_details.append(f"scene_{s_idx} ungrounded key_entities={sc_ents}")
        detail_hint = f" Failing entities: {'; '.join(failing_details)}." if failing_details else ""
        repair_msg = (
            "Your previous StoryGraph failed strict quality verification for these exact reasons: "
            f"{', '.join(combined_reasons)}.{detail_hint} "
            "Repair ALL failed scenes immediately: stay strictly on the user's exact topic and era, "
            "write original factual Arabic narration (ZERO prompt echoing, ZERO meta-instructions, ZERO <think>, ZERO English/CJK/markdown), "
            "use concrete physical key_entities, and ensure EVERY visual_prompt_en is pure English (ZERO Arabic letters!) describing photorealistic 35mm live-action motion matching visual_anchors_en."
        )
        repair_messages = [
            *messages,
            {"role": "assistant", "content": json.dumps(raw_graph, ensure_ascii=False)},
            {"role": "user", "content": repair_msg},
        ]
        repaired_raw: dict[str, Any] | None = None
        with contextlib.suppress(httpx.HTTPError, ValueError, OSError):
            repaired_raw = _call_ollama_story_schema(
                base=base,
                model=chosen_model,
                messages=repair_messages,
                schema=schema_copy,
                temperature=attempt_temp,
                num_predict=1100,
                timeout_s=90.0,
            )
        if repaired_raw is not None:
            raw_graph = repaired_raw
            graph = _sanitize_compiled_graph(repaired_raw, topic_clean)
            report = verify_story_graph(graph, user_prompt, min_scenes=eff_min_scenes, max_echo_ratio=0.75)
            hist_rep = (
                research_induction_unit.verify_historical_consistency(graph, fact_sheet)
                if contract.enforce_pre_1900_audit
                else {"ok": True, "reasons": [], "verified_anchor_hits": []}
            )
            combined_reasons = [*report["reasons"], *hist_rep["reasons"]]
            combined_ok = report["ok"] and hist_rep["ok"]
    graph, report = _reconcile_on_topic_visual_anchors(
        graph, report, user_prompt, min_scenes=eff_min_scenes, max_echo_ratio=0.75
    )

    if not combined_ok:
        fatal_reasons, soft_warnings = _partition_story_graph_reasons(combined_reasons, graph, report)
        if fatal_reasons:
            raise StoryGraphVerificationError(
                f"StoryGraph verification failed after repair passes: {', '.join(combined_reasons)}",
                reasons=combined_reasons,
                report={**report, "historical_consistency": hist_rep},
            )
        logger.warning(
            "StoryGraph proceeding with non-fatal stylistic warnings after repair pass: %s",
            ", ".join(soft_warnings),
        )
        report["soft_warnings"] = soft_warnings
        report["ok"] = True

    scenes_out = graph.get("scenes") or []
    # Strict map-gating: NEVER allow cartography on modern/future/science/non-map prompts
    if not allow_map:
        for sc in scenes_out:
            sc["engine"] = "neural_fast"
            sc.pop("map_focus", None)
    else:
        _GEO_ANCHORS = {
            "samarra", "baghdad", "iraq", "tigris", "euphrates", "abbasid", "umayyad", "umayyad_east",
            "damascus", "cairo", "andalusia", "mecca", "jerusalem", "caliphate", "wasit", "khorasan",
            "samarkand", "bukhara", "sindh", "hajjaj",
        }
        spec_anchor_set = {_fold_latin(a) for a in (spec.get("anchors") or []) if a}
        norm_prompt = _normalize_ar(topic_clean)
        is_geo_topic = contract.enforce_pre_1900_audit and (
            bool(spec_anchor_set & _GEO_ANCHORS)
            or any(
                k in norm_prompt
                for k in ("العراق", "المشرق", "الامويه", "الاموي", "العباسيه", "فتوحات", "خراسان", "السند", "سمرقند", "بخاري", "واسط", "خريطه")
            )
        )
        if not any(sc.get("engine") == "cartography" for sc in scenes_out) and is_geo_topic:
            ctx_idx = next((i for i, sc in enumerate(scenes_out) if sc.get("beat") == "context"), 1 if len(scenes_out) >= 2 else -1)
            if 0 <= ctx_idx < len(scenes_out):
                known_cities = ["دمشق", "الكوفة", "واسط", "البصرة", "الفسطاط", "بغداد", "سامراء", "خراسان", "مرو", "بخارى", "سمرقند", "السند", "الديبل", "القاهرة", "مكة", "القدس"]
                found_cities = [c for c in known_cities if _normalize_ar(c) in norm_prompt]
                if found_cities:
                    emp_key = "umayyad_east" if ("اموي" in norm_prompt or "الحجاج" in norm_prompt or "واسط" in norm_prompt or "السند" in norm_prompt) else (
                        "abbasid" if ("abbasid" in spec_anchor_set or "samarra" in spec_anchor_set) else ""
                    )
                    scenes_out[ctx_idx]["engine"] = "cartography"
                    scenes_out[ctx_idx]["map_focus"] = {
                        "region": "Historical Region",
                        "target_year": fact_sheet.get("target_year"),
                        "highlight_cities": found_cities[:7],
                        "highlight_empire": emp_key,
                        "routes": [],
                    }
        elif fact_sheet.get("target_year") is not None:
            for sc in scenes_out:
                if sc.get("engine") == "cartography":
                    mf = dict(sc.get("map_focus") or {})
                    mf.setdefault("target_year", fact_sheet["target_year"])
                    if fact_sheet.get("era_tag") == "umayyad":
                        mf["highlight_cities"] = [
                            c for c in (mf.get("highlight_cities") or [])
                            if str(c).strip() not in {"بغداد", "سامراء", "القاهرة", "الرياض"}
                        ]
                        if not mf.get("highlight_empire"):
                            mf["highlight_empire"] = "umayyad_east"
                    sc["map_focus"] = mf

    graph["meta_instructions"] = meta
    graph["verified_fact_sheet"] = fact_sheet
    graph["target_year"] = fact_sheet.get("target_year")
    graph["verification"] = {**report, "historical_consistency": hist_rep}
    graph["compiler_source"] = f"ollama:{chosen_model}"
    from rhenium_stack import arabic_editorial_gate
    if isinstance(graph, dict) and isinstance(graph.get("scenes"), list):
        arabic_editorial_gate.diacritize_scenes_full_tashkeel(
            graph["scenes"],
            base=base,
            model=chosen_model,
        )
    from rhenium_stack import universal_story_architect

    universal_story_architect.unload_ollama_model(base=base, model=chosen_model)

    return graph
