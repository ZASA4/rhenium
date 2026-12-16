"""Bilingual (Arabic / English / Code-Switched) Visual Prompt Compiler & Phonetic Arabic Transliterator.

Ensures:
1. Pure Arabic, English, and mixed Arabic+English user prompts compile into vivid,
   era-faithful, 100% English visual descriptions for Z-Image-Turbo, FLUX, and LTX-2.3.
2. Zero physical camera hardware brand names (e.g., ARRI Alexa, Canon, Sony, DSLR) ever
   enter diffusion prompts (eliminating literal camera-on-tripod hallucinations).
3. Pre-1900 historical scenes receive concrete period visual anchors (architecture, vessels,
   materials, attire) so modern buildings never bleed into historic locations like Alexandria.
4. Latin brand/technical names inside Arabic narration are cleanly transliterated into fluent
   spoken Arabic instead of being deleted mid-sentence.
"""
from __future__ import annotations

import os
import re

_ARABIC_RE = re.compile("[\u0600-\u06FF]")
_LATIN_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_+\-.]*\b")
_CAMERA_BRAND_RE = re.compile(
    r"\b(?:ARRI\s+Alexa|ARRI|RED\s+V-?Raptor|Sony\s+Venice|Canon\s+EOS|Nikon\s+Z\d?|DSLR|cinema\s+camera\s+rig)\b",
    re.IGNORECASE,
)

# Exact spoken-Arabic phonetic dictionary for automotive, tech, historical & scientific terms
_BRAND_PHONETIC_MAP: dict[str, str] = {
    "byd": "بي واي دي",
    "han": "هَانْ",
    "tang": "تانغ",
    "seal": "سيل",
    "atto": "أتو",
    "song": "سونغ",
    "qin": "تشين",
    "yangwang": "يانغ وانغ",
    "denza": "دينزا",
    "tesla": "تيسلا",
    "cybercab": "سايبركاب",
    "cybertruck": "سايبرتراك",
    "model": "موديل",
    "xiaomi": "شاومي",
    "su7": "إس يو سفن",
    "ultra": "ألترا",
    "pro": "برو",
    "max": "ماكس",
    "chevrolet": "شيفروليه",
    "tahoe": "تاهو",
    "z71": "زد واحد وسبعين",
    "ford": "فورد",
    "explorer": "إكسبلورر",
    "ram": "رام",
    "jetour": "جيتور",
    "toyota": "تويوتا",
    "mercedes": "مرسيدس",
    "bmw": "بي إم دبليو",
    "audi": "أودي",
    "porsche": "بورشه",
    "lucid": "لوسيد",
    "rivian": "ريفيان",
    "dubai": "دبي",
    "abu": "أبو",
    "dhabi": "ظبي",
    "ai": "الذكاء الاصطناعي",
    "ev": "الكهربائية",
    "evs": "السيارات الكهربائية",
    "phev": "الهجينة القابلة للشحن",
    "awd": "الدفع الرباعي",
    "suv": "الدفع الرباعي",
    "smr": "المفاعل المعياري الصغير",
    "smrs": "المفاعلات المعيارية الصغيرة",
    "kw": "كيلوواط",
    "kwh": "كيلوواط ساعي",
    "mw": "ميغاواط",
    "gw": "غيغاواط",
    "km": "كيلومتر",
    "kmh": "كيلومتر في الساعة",
    "mph": "ميل في الساعة",
    "hp": "حصان",
    "lfp": "فوسفات الحديد والليثيوم",
    "lidar": "ليدار",
    "radar": "رادار",
    "gps": "نظام الملاحة",
    "usb": "يو إس بي",
    "gpu": "المعالج الرسومي",
    "cpu": "المعالج",
    "apple": "آبل",
    "nvidia": "إنفيديا",
    "google": "غوغل",
    "rhenium": "رينيوم",
}

_LETTER_NAME_AR: dict[str, str] = {
    "a": "إيه", "b": "بي", "c": "سي", "d": "دي", "e": "إي", "f": "إف",
    "g": "جي", "h": "إتش", "i": "آي", "j": "جيه", "k": "كيه", "l": "إِلْ",
    "m": "إم", "n": "إن", "o": "أو", "p": "بي", "q": "كيو", "r": "آر",
    "s": "إس", "t": "تي", "u": "يو", "v": "في", "w": "دبليو", "x": "إكس",
    "y": "واي", "z": "زد",
}

_PHONETIC_DIGRAPHS: tuple[tuple[str, str], ...] = (
    ("tion", "شن"), ("sh", "ش"), ("ch", "تش"), ("th", "ث"),
    ("ph", "ف"), ("gh", "غ"), ("kh", "خ"), ("qu", "كو"),
    ("oo", "و"), ("ee", "ي"), ("ou", "او"), ("ai", "اي"), ("ck", "ك"),
)

_PHONETIC_CHAR: dict[str, str] = {
    "a": "ا", "b": "ب", "c": "ك", "d": "د", "e": "ي", "f": "ف",
    "g": "غ", "h": "ه", "i": "ي", "j": "ج", "k": "ك", "l": "ل",
    "m": "م", "n": "ن", "o": "و", "p": "ب", "q": "ق", "r": "ر",
    "s": "س", "t": "ت", "u": "و", "v": "ف", "w": "و", "x": "كس",
    "y": "ي", "z": "ز",
}


def transliterate_latin_token_ar(token: str) -> str:
    """Converts a Latin brand, acronym, or model code into crisp spoken Arabic (zero Latin output)."""
    raw = (token or "").strip()
    if not raw:
        return ""
    low = raw.lower().rstrip(".,;:")
    if low in _BRAND_PHONETIC_MAP:
        return _BRAND_PHONETIC_MAP[low]
    # Single letter model trim like "L", "S", "X", "Y"
    if len(low) == 1 and low in _LETTER_NAME_AR:
        return _LETTER_NAME_AR[low]
    # Short all-caps acronym (2-4 letters) like "GT", "EV", "LD"
    if raw.isupper() and raw.isalpha() and 2 <= len(raw) <= 4:
        return " ".join(_LETTER_NAME_AR.get(ch, "") for ch in low).strip()
    # Alphanumeric model codes like "G700", "U9", "V8", "M3"
    m_code = re.fullmatch(r"([A-Za-z]{1,3})[-_]?(\d+[A-Za-z]?)", raw)
    if m_code:
        prefix = " ".join(_LETTER_NAME_AR.get(ch, "") for ch in m_code.group(1).lower()).strip()
        suffix = m_code.group(2)
        if suffix and suffix[-1].isalpha():
            suffix = suffix[:-1] + " " + _LETTER_NAME_AR.get(suffix[-1].lower(), "")
        return f"{prefix} {suffix}".strip()
    # General phonetic approximation
    s = re.sub(r"[^a-z0-9]", "", low)
    for src, dst in _PHONETIC_DIGRAPHS:
        s = s.replace(src, dst)
    out = "".join(_PHONETIC_CHAR.get(ch, ch) for ch in s)
    return out.strip()


def transliterate_latin_in_arabic_text(text: str) -> str:
    """Replaces Latin words inside Arabic narration with spoken Arabic and repairs dangling articles."""
    if not text or not _ARABIC_RE.search(text):
        return text

    def _sub(match: re.Match[str]) -> str:
        return transliterate_latin_token_ar(match.group(0))

    out = _LATIN_TOKEN_RE.sub(_sub, text)
    # Repair broken articles like "سيارة الـ 2026" or "الـ بي واي دي"
    out = re.sub(r"\bالـ\s+(?=\d)", "طراز ", out)
    out = re.sub(r"\bالـ\s+", "", out)
    out = re.sub(r"هَانْ\s+إِلْ", "هَانْ، إِلْ", out)
    out = re.sub(r"(?:هان|هَانْ)\s+إل\b", "هَانْ، إِلْ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def strip_camera_brand_triggers(text: str) -> str:
    """Removes physical camera equipment names that cause diffusion models to render cameras."""
    if not text:
        return ""
    cleaned = _CAMERA_BRAND_RE.sub("natural", text)
    cleaned = re.sub(r"\b35mm\s+(?:documentary\s+)?cinema\b", "photorealistic documentary cinematography", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b35mm\b", "cinematic", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bnatural\s+natural\b", "natural", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.")
    return cleaned


# Rich deterministic bilingual phrase-to-English visual map (ordered longest-first)
_BILINGUAL_SCENE_PHRASES: tuple[tuple[str, str], ...] = (
    ("ميناء الإسكندرية في العصور الوسطى", "wide panoramic historical view of the medieval port of Alexandria in the Middle Ages"),
    ("ميناء الاسكندرية في العصور الوسطى", "wide panoramic historical view of the medieval port of Alexandria in the Middle Ages"),
    ("ميناء الإسكندرية القديم", "wide panoramic historical view of the ancient harbor of Alexandria"),
    ("ميناء الاسكندرية القديم", "wide panoramic historical view of the ancient harbor of Alexandria"),
    ("حائط الصين في عصر هان", "ancient Han Dynasty Great Wall of China rammed-earth frontier fortifications and stone beacon watchtowers winding across rugged mountain ridges"),
    ("سور الصين في عصر هان", "ancient Han Dynasty Great Wall of China rammed-earth frontier fortifications and stone beacon watchtowers winding across rugged mountain ridges"),
    ("سور الصين العظيم", "ancient Great Wall of China stone ramparts and watchtowers winding across mountain ridges"),
    ("قصر الحكم القديم في دمشق", "historic 7th-century Umayyad palace courtyard in Damascus with carved limestone arches and stone masonry"),
    ("العصور الوسطى", "in the Middle Ages, authentic medieval historical period"),
    ("القرون الوسطى", "in the Middle Ages, authentic medieval historical period"),
    ("العصر الوسيط", "in the Middle Ages, authentic medieval historical period"),
    ("العصور القديمة", "in antiquity, authentic ancient historical period"),
    ("عصر هان", "ancient Han Dynasty era in China"),
    ("العصر العباسي", "9th-century Abbasid Caliphate golden age"),
    ("العصر الأموي", "7th-century Umayyad Caliphate era"),
    ("العصر المملوكي", "medieval Mamluk Sultanate era"),
    ("العصر الفاطمي", "medieval Fatimid era"),
    ("العصر الأيوبي", "medieval Ayyubid era"),
    ("العصر العثماني", "classical Ottoman Empire era"),
    ("الطاقة النووية الحديثة", "modern clean civil nuclear power plant concrete containment domes and cooling towers"),
    ("طرق دبي", "sunlit modern Dubai desert highway"),
    ("تطور سيارات", "modern automotive engineering showcase of"),
    ("سيارات", "modern cars"),
    ("سيارة", "modern car"),
    ("ميناء", "historic coastal harbor and stone port"),
    ("الإسكندرية", "Alexandria Mediterranean coast"),
    ("الاسكندرية", "Alexandria Mediterranean coast"),
    ("منارة الإسكندرية", "historic stone Pharos Lighthouse of Alexandria"),
    ("سامراء", "ancient Abbasid Samarra with the spiral Malwiya brick minaret"),
    ("الملوية", "the spiral Malwiya minaret of Samarra"),
    ("بغداد", "historic Baghdad beside the Tigris river"),
    ("دمشق", "historic Damascus"),
    ("القاهرة", "historic Cairo"),
    ("قرطبة", "medieval Cordoba in Andalusia"),
    ("غرناطة", "medieval Granada and Alhambra"),
    ("القدس", "historic stone walled Jerusalem"),
    ("القسطنطينية", "medieval Constantinople waterfront"),
    ("سفن خشبية", "wooden sailing ships with billowing lateen sails"),
    ("سفن", "wooden sailing ships"),
    ("قلعة", "weathered limestone coastal fortress citadel"),
    ("قصر", "grand historic stone palace courtyard"),
    ("مسجد", "historic carved limestone mosque"),
    ("جامع", "grand historic stone mosque"),
    ("سوق", "bustling traditional historic bazaar market"),
    ("صحراء", "sweeping golden sand dunes"),
    ("البحر", "deep blue Mediterranean sea with gentle waves"),
    ("النهر", "shimmering historic river"),
    ("المدينة", "historic walled city"),
    ("دبي", "Dubai"),
    ("الحديثة", "modern contemporary"),
    ("القديمة", "ancient historic"),
    ("القديم", "ancient historic"),
    ("المستقبل", "futuristic"),
    ("في", "in"),
    ("على", "along"),
    ("مع", "with"),
    ("عن", "about"),
)

# Concrete positive-anchor historical grounders (critical for CFG=1 distilled models like Z-Image-Turbo)
_HISTORICAL_VISUAL_EXPANDERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?:alexandria|الإسكندرية|الاسكندرية).*(?:port|harbor|harbour|ميناء|middle\s+ages|medieval|العصور\s*الوسطى|العصر\s*الوسيط|ancient)|(?:port|harbor|harbour|ميناء).*(?:alexandria|الإسكندرية|الاسكندرية)", re.IGNORECASE),
        (
            "Expansive authentic 13th-century medieval Mediterranean port of Alexandria, "
            "dozens of weathered wooden lateen-sail dhows and medieval merchant galleys moored along "
            "heavy carved ochre limestone quays and stone piers, the monumental tiered stone Pharos lighthouse "
            "and fortified Mamluk coastal stone citadel guarding the harbor entrance, low historic stone waterfront "
            "warehouses and domed stone buildings along the shore, robed medieval dockworkers unloading wooden cargo "
            "crates and clay amphorae, lively shimmering blue-green Mediterranean waves, crisp golden-hour coastal sunlight, "
            "weathered sandstone and aged timber only, zero whitewashed modern buildings, zero modern motorboats or yachts, zero glass windows, zero apartment blocks, authentic historical documentary photography"
        ),
    ),
    (
        re.compile(r"(?:han\s+dynasty|عصر\s*هان|سلالة\s*هان).*(?:wall|حائط|سور)|(?:great\s+wall|حائط\s*الصين|سور\s*الصين).*(?:han|هان)", re.IGNORECASE),
        (
            "Sweeping panoramic historical view of the ancient Han Dynasty Great Wall of China, "
            "weathered rammed-earth frontier ramparts and sturdy square stone-and-clay beacon watchtowers "
            "snaking along dramatic arid northern mountain ridges, ancient Han frontier guards in lacquered lamellar "
            "armor with silk pennants on the parapet, crisp natural golden afternoon sunlight, vast untouched mountain "
            "horizon, zero modern structures, authentic historical documentary photography"
        ),
    ),
    (
        re.compile(r"(?:middle\s+ages|medieval|العصور\s*الوسطى|العصر\s*الوسيط).*(?:port|harbor|harbour|ميناء|sea|coast)", re.IGNORECASE),
        (
            "Authentic medieval maritime harbor packed with wooden sailing ships, lateen and square canvas sails, "
            "weathered limestone stone quays, fortified medieval harbor tower and low historic stone waterfront buildings, "
            "merchants in woven wool tunics loading wooden barrels and crates onto piers, natural coastal sunlight "
            "reflecting on gentle sea waves, zero modern architecture, authentic historical documentary photography"
        ),
    ),
)


def _ollama_compile_visual_en(
    prompt: str,
    *,
    era_classification: str,
    timeout_s: float = 10.0,
) -> str | None:
    """Fast optional local Ollama visual compiler for Arabic/mixed prompts (unloads immediately)."""
    if os.environ.get("RHENIUM_HEADLESS") == "1" or os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    try:
        import httpx  # type: ignore
    except ImportError:
        return None

    base = os.environ.get("RHENIUM_OLLAMA_BASE", "http://127.0.0.1:11434").rstrip("/")
    try:
        with httpx.Client(timeout=2.0, trust_env=False) as client:
            tags = client.get(f"{base}/api/tags")
            if tags.status_code != 200:
                return None
            models = [m.get("name") for m in (tags.json().get("models") or []) if m.get("name")]
            if not models:
                return None
            non_coder = [m for m in models if "coder" not in m.lower() and "embed" not in m.lower()]
            model = non_coder[0] if non_coder else models[0]
    except (httpx.HTTPError, TimeoutError, ValueError, OSError, KeyError):
        return None

    era_rule = (
        "STRICT PRE-1900 HISTORICAL RULE: Describe ONLY authentic period architecture, wooden vessels/carriages, "
        "stone/brick masonry, and traditional period clothing. NEVER include modern apartments, skyscrapers, modern roads, cars, or power lines."
        if era_classification == "pre_1900_historical"
        else "Keep the exact modern subject, brand/model identity, and authentic real-world environment."
    )
    sys_msg = (
        "You translate and expand Arabic, English, or mixed Arabic+English image prompts into ONE single vivid "
        "photorealistic English scene description (45-85 words) for an image diffusion model. "
        "Rules: Output ONLY pure English prose (zero Arabic, zero quotes, zero markdown, zero explanations). "
        "NEVER mention camera brands or gear (NO ARRI, Canon, Sony, Nikon, DSLR, lens, tripod). "
        f"{era_rule}"
    )
    try:
        with httpx.Client(timeout=timeout_s, trust_env=False) as client:
            resp = client.post(
                f"{base}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "think": False,
                    "keep_alive": "0s",
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": prompt.strip()},
                    ],
                    "options": {"temperature": 0.25, "num_predict": 160, "num_ctx": 2048},
                },
            )
            if resp.status_code != 200:
                return None
            content = str((resp.json().get("message") or {}).get("content") or "").strip()
            content = re.sub(r"<think>[\s\S]*?</think>", "", content, flags=re.IGNORECASE).strip()
            content = content.strip("\"`' ")
            if not content or _ARABIC_RE.search(content) or len(content) < 20:
                return None
            return strip_camera_brand_triggers(content)[:460]
    except (httpx.HTTPError, TimeoutError, ValueError, OSError, KeyError):
        return None


def compile_visual_prompt(
    prompt: str,
    *,
    era_classification: str = "timeless",
    allow_ollama: bool = True,
) -> str:
    """Compiles Arabic, English, or Mixed prompts into clean, era-faithful English visual prompts."""
    raw = re.sub(r"\s+", " ", (prompt or "")).strip()
    if not raw:
        return ""

    # 1. Check high-precision historical visual expanders (prevents modern city bleed on famous sites)
    for pat, expanded in _HISTORICAL_VISUAL_EXPANDERS:
        if pat.search(raw):
            return expanded

    has_arabic = bool(_ARABIC_RE.search(raw))

    # 2. Pure English non-historical prompt: preserve user wording verbatim, strip camera-brand triggers only
    if not has_arabic:
        cleaned = strip_camera_brand_triggers(raw)
        if era_classification == "pre_1900_historical" and len(cleaned.split()) <= 14:
            if re.search(r"\b(?:port|harbor|harbour|sea|coast|river|bay)\b", cleaned, re.IGNORECASE):
                return (
                    f"Authentic historical scene of {cleaned}, wooden sailing ships and carved stone quays, "
                    "historic low stone masonry buildings, period-attired townspeople, natural coastal golden-hour sunlight, "
                    "zero modern buildings, photorealistic historical documentary photography"
                )
            return (
                f"Authentic historical scene of {cleaned}, weathered ancient stone and brick architecture, "
                "traditional period clothing, natural golden-hour sunlight, untouched historic skyline, "
                "zero modern structures, photorealistic historical documentary photography"
            )
        return cleaned

    # 3. Arabic or Mixed Arabic+English prompt: try fast Ollama compiler first, then deterministic bilingual engine
    if allow_ollama:
        llm_out = _ollama_compile_visual_en(raw, era_classification=era_classification)
        if llm_out:
            return llm_out

    # Deterministic bilingual fallback (preserves all English tokens like "BYD Han L 2026" verbatim)
    out = raw
    for ar_phrase, en_phrase in _BILINGUAL_SCENE_PHRASES:
        if ar_phrase in out:
            out = out.replace(ar_phrase, f" {en_phrase} ")
    # Strip any remaining untranslated Arabic script so diffusion models never see garbage tokens
    out = _ARABIC_RE.sub(" ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,.-:")
    out = strip_camera_brand_triggers(out)
    if not out:
        out = "photorealistic documentary scene in natural golden-hour sunlight"
    if era_classification == "pre_1900_historical":
        out = (
            f"Authentic historical scene: {out}, weathered ancient stone masonry, traditional period attire, "
            "untouched historic horizon, zero modern buildings, photorealistic documentary photography"
        )
    return out[:460]
