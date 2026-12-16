"""System 1: Universal Prompt Fidelity & Cross-Shot Continuity Engine.

Single source of truth for deterministic prompt contract extraction (Arabic, English,
and bilingual) and cross-shot continuity Bible generation across Image & Video pipelines.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

EraClassification = Literal[
    "pre_1900_historical",
    "modern_contemporary",
    "future_scifi",
    "timeless",
]
PromptLanguage = Literal["ar", "en", "bilingual"]

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")

# Years with explicit era markers or standalone 4-digit years
_HIJRI_YEAR_RE = re.compile(r"(?<!\d)(\d{1,4})\s*(?:هـ|ه\b|AH\b)", re.IGNORECASE)
_AD_AR_YEAR_RE = re.compile(r"(?<!\d)(\d{2,4})\s*م(?=\s|[.,،؛:!?]|$)")
_AD_EN_YEAR_RE = re.compile(r"(?<!\d)(\d{3,4})\s*(?:AD|CE|BC|BCE)\b", re.IGNORECASE)
_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(1\d{3}|20\d{2}|21\d{2})\b")

_MODERN_SIGNAL_RE = re.compile(
    r"\b(?:byd|han\s*l|tang\s*l|yangwang|xiaomi|su7|tesla|cybercab|model\s*[ys3x]|"
    r"chevrolet|tahoe|z71|toyota|porsche|bmw|mercedes|ferrari|lamborghini|"
    r"car|cars|sedan|suv|fastback|coupe|ev|electric\s+vehicle|automotive|highway|"
    r"motorway|asphalt|skyline|skyscraper|dubai|burj\s*khalifa|abu\s*dhabi|riyadh|"
    r"company|corporation|startup|factory|gigafactory|robotics|drone|smartphone|"
    r"iphone|macbook|nvidia|gpu|ai|modern|contemporary|2024|2025|2026|2027|"
    r"this\s+year|airport|metro|train|neon|led\s+headlight|drl)\b|"
    r"(?:سيارة|سيارات|شركة|كهربائية|كهربائي|دبي|الرياض|أبوظبي|أبو\s*ظبي|حديث|حديثة|معاصر|معاصرة|"
    r"تطور\s+شركة|هذا\s+العام|العام\s+الحالي|مصنع|طريق\s+سريع|ناطحات|تكنولوجيا|تقنية|هاتف|روبوت|"
    r"بي\s*واي\s*دي|تسلا|شاومي|شفروليه)",
    re.IGNORECASE,
)

_FUTURE_SCIFI_RE = re.compile(
    r"\b(?:sci-?fi|science\s+fiction|cyberpunk|spaceship|starship|spacecraft|orbital|"
    r"mars\s+colony|future|futuristic|hologram|quantum\s+city|dystopian|mecha|exoplanet|"
    r"202[89]|20[3-9]\d|21\d\d)\b|"
    r"(?:خيال\s*علمي|في\s+المستقبل|المستقبل|مستقبلي|مستقبلية|سفينة\s*فضاء|مركبة\s*فضائية|سايبربانك|مستعمرة\s*المريخ|هولوغرام)",
    re.IGNORECASE,
)

_ANIMATION_3D_RE = re.compile(
    r"\b(?:3d\s*render|cgi|cartoon|anime|pixar|unreal\s*engine|animation|animated)\b|"
    r"(?:ثلاثي\s*الأبعاد|كرتون|أنمي|انمي|رسوم\s*متحركة)",
    re.IGNORECASE,
)

_PHOTOREAL_CINEMA_STYLE = (
    "photorealistic documentary cinematography, crisp natural daylight and atmospheric depth, "
    "physically accurate architecture and materials, no plastic CGI, no cartoon glow, no surreal floating objects"
)

_PRE_1900_ERA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "han_dynasty",
        re.compile(
            r"\b(?:han\s+dynasty|qin\s+dynasty|ming\s+dynasty|great\s+wall\s+of\s+china)\b|"
            r"(?:عصر\s*هان|سلالة\s*هان|حائط\s*الصين|سور\s*الصين)",
            re.IGNORECASE,
        ),
    ),
    (
        "umayyad",
        re.compile(
            r"\b(?:umayyad|al-?hajjaj|hajjaj|wasit|damascus\s+caliphate|jarir|al-?walid|abd\s+al-?malik)\b|"
            r"(?:الأموي|الأموية|الاموي|الاموية|الحجاج|واسط|جرير|عبد\s*الملك\s*بن\s*مروان|الوليد\s*بن\s*عبد\s*الملك|قصر\s*الحكم\s*القديم)",
            re.IGNORECASE,
        ),
    ),
    (
        "abbasid",
        re.compile(
            r"\b(?:abbasid|samarra|malwiya|al-?mutawakkil|al-?mamun|harun\s+al-?rashid|house\s+of\s+wisdom)\b|"
            r"(?:العباسي|العباسية|سامراء|الملوية|المأمون|المتوكل|المعتصم|هارون\s*الرشيد|بيت\s*الحكمة)",
            re.IGNORECASE,
        ),
    ),
    (
        "ottoman",
        re.compile(
            r"\b(?:ottoman|suleiman|constantinople|janissary|topkap[iı])\b|"
            r"(?:العثماني|العثمانية|سليمان\s*القانوني|القسطنطينية|الإنكشارية)",
            re.IGNORECASE,
        ),
    ),
    (
        "andalusian",
        re.compile(
            r"\b(?:andalus|al-?andalus|cordoba|granada|alhambra|moorish)\b|"
            r"(?:الأندلس|الأندلسية|قرطبة|غرناطة|قصر\s*الحمراء)",
            re.IGNORECASE,
        ),
    ),
    (
        "mamluk",
        re.compile(
            r"\b(?:mamluk|baybars|qalawun|saladin|ayyubid)\b|"
            r"(?:المملوكي|المملوكية|المماليك|بيبرس|صلاح\s*الدين|الأيوبي)",
            re.IGNORECASE,
        ),
    ),
    (
        "mesopotamian",
        re.compile(
            r"\b(?:mesopotamia|babylon|sumer|assyria|ziggurat|uruk|nineveh)\b|"
            r"(?:بابل|سومر|آشور|زقورة|بلاد\s*الرافدين)",
            re.IGNORECASE,
        ),
    ),
    (
        "historical_default",
        re.compile(
            r"\b(?:middle\s+ages|medieval|dark\s+ages|antiquity|ancient|classical\s+era|byzantine|roman\s+era|fatimid|ayyubid|pharaonic|pharos|crusader|renaissance|silk\s+road|"
            r"caliphate|caravan|horseman|horsemen|chariot|parchment|scroll|"
            r"sword|cavalry|7th\s+century|8th\s+century|9th\s+century|10th\s+century|"
            r"11th\s+century|12th\s+century|13th\s+century|14th\s+century|15th\s+century|16th\s+century|18th\s+century|dynasty|empire|ancient\s+iraq)\b|"
            r"(?:العصور\s*الوسطى|القرون\s*الوسطى|العصر\s*الوسيط|العصور\s*القديمة|العصر\s*القديم|فاطمي|الفاطمي|الأيوبي|الايوبي|البيزنطي|الروماني|الفرعوني|"
            r"تاريخي|تاريخية|قديماً|القديم|القديمة|الخليفة|الخلافة|سلالة|إمبراطورية|امبراطورية|"
            r"عصر\s+(?:ال)?[\u0621-\u064A]+|الفرسان|القوافل|المخطوطات|القرن\s*(?:الأول|الثاني|الثالث|السابع|التاسع|الثالث\s*عشر))",
            re.IGNORECASE,
        ),
    ),
)

_DEFAULT_PRE_1900_NEGATIVES = (
    "modern car",
    "truck",
    "automobile",
    "flat screen television",
    "LED lights",
    "glass skyscraper",
    "neon sign",
    "jeans",
    "sneakers",
    "power lines",
    "asphalt road",
    "wristwatch",
)

_DEFAULT_MODERN_NEGATIVES = (
    "blurry",
    "low quality",
    "distorted geometry",
    "melted surfaces",
    "extra wheels",
    "watermark",
    "embedded text",
    "medieval robes",
    "mudbrick ruins",
    "horse-drawn chariot",
    "plastic CGI",
    "cartoon glow",
    "surreal floating objects",
    "3D toy render",
)

_DEFAULT_SCIFI_NEGATIVES = (
    "blurry",
    "low quality",
    "distorted anatomy",
    "watermark",
    "embedded text",
    "plastic CGI",
    "cartoon glow",
    "surreal floating objects",
    "3D toy render",
)

_DEFAULT_TIMELESS_NEGATIVES = (
    "blurry",
    "low quality",
    "watermark",
    "embedded text",
    "distorted geometry",
    "plastic CGI",
    "cartoon glow",
    "surreal floating objects",
    "3D toy render",
)


@dataclass(frozen=True)
class PromptContract:
    era_classification: EraClassification
    era_tag: str
    explicit_years: tuple[int, ...]
    target_entities: tuple[str, ...]
    required_narrative_beats: tuple[str, ...]
    visual_style: str
    lighting_palette: str
    negative_constraints: tuple[str, ...]
    language: PromptLanguage
    target_duration_s: float
    enforce_pre_1900_audit: bool
    cleaned_topic: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_language(text: str) -> PromptLanguage:
    has_ar = bool(_ARABIC_CHAR_RE.search(text))
    has_en = bool(_LATIN_WORD_RE.search(text))
    if has_ar and has_en:
        return "bilingual"
    if has_ar:
        return "ar"
    return "en"


def _extract_years(text: str) -> tuple[tuple[int, ...], bool]:
    years: list[int] = []
    has_pre_1900_year = False
    for m in _HIJRI_YEAR_RE.finditer(text):
        y = int(m.group(1))
        if y not in years:
            years.append(y)
        has_pre_1900_year = True
    for m in _AD_AR_YEAR_RE.finditer(text):
        y = int(m.group(1))
        if y not in years:
            years.append(y)
        if y < 1900:
            has_pre_1900_year = True
    for m in _AD_EN_YEAR_RE.finditer(text):
        y = int(m.group(1))
        if y not in years:
            years.append(y)
        if y < 1900 or "BC" in m.group(0).upper():
            has_pre_1900_year = True
    for m in _FOUR_DIGIT_YEAR_RE.finditer(text):
        y = int(m.group(1))
        if y not in years:
            years.append(y)
        if y < 1900:
            has_pre_1900_year = True
    return tuple(years), has_pre_1900_year


def _extract_target_entities(text: str) -> tuple[str, ...]:
    entities: list[str] = []
    patterns = (
        r"\bBYD\s+(?:Han\s+L|Tang\s+L|Seal|Atto\s*3|Dolphin|Shark)(?:\s+20\d\d)?\b",
        r"\bYangwang\s+U[789]\b",
        r"\bXiaomi\s+SU7(?:\s+Ultra)?\b",
        r"\bTesla\s+(?:Cybercab|Model\s+[YS3X](?:\s+Juniper)?|Cybertruck)\b",
        r"\b(?:20\d\d\s+)?Chevrolet\s+Tahoe(?:\s+Z71)?\b",
        r"\b(?:BYD|Dubai|Burj\s+Khalifa|Samarra|Malwiya|Wasit|Damascus|Baghdad|Kufa|Basra|Iraq)\b",
        r"(?:الحجاج(?:\s+بن\s+يوسف)?|واسط|الكوفة|البصرة|سامراء|الملوية|دمشق|بغداد|جرير|المتوكل|المأمون|العراق|السند|خراسان|دبي|برج\s+خليفة|بي\s+واي\s+دي)",
    )
    for pat in patterns:
        for m in re.finditer(pat, text, re.IGNORECASE):
            val = re.sub(r"\s+", " ", m.group(0)).strip()
            if val and val.lower() not in {e.lower() for e in entities}:
                entities.append(val)
    if not entities:
        # Fall back to meaningful non-stopword clauses
        words = [w.strip(".,،؛:!?\"'") for w in text.split() if len(w.strip(".,،؛:!?\"'")) >= 3]
        for w in words[:5]:
            if w.lower() not in {e.lower() for e in entities}:
                entities.append(w)
    return tuple(entities[:8])


def _extract_narrative_beats(text: str, duration_s: float) -> tuple[str, ...]:
    clauses = [c.strip() for c in re.split(r"[.،؛\n]+", text) if len(c.strip()) >= 4]
    if len(clauses) >= 3:
        return tuple(clauses[:6])
    if duration_s <= 6.0:
        return ("opening_establish", "hero_action")
    if duration_s <= 16.0:
        return ("hook", "development", "climax", "resolution")
    return ("hook", "context", "rising_action", "climax", "resolution")


class PromptContractExtractor:
    """Deterministic parser turning any AR/EN/bilingual prompt into an immutable PromptContract."""

    @classmethod
    def extract(cls, prompt: str, *, duration_s: float = 28.0) -> PromptContract:
        raw = (prompt or "").strip()
        cleaned = re.sub(r"\s+", " ", raw).strip()
        lang = _detect_language(cleaned)
        years, has_pre_1900_year = _extract_years(cleaned)

        modern_hits = list(_MODERN_SIGNAL_RE.finditer(cleaned))
        future_hits = list(_FUTURE_SCIFI_RE.finditer(cleaned))
        matched_hist_tag: str | None = None
        for tag, pat in _PRE_1900_ERA_PATTERNS:
            if pat.search(cleaned):
                matched_hist_tag = tag
                break

        modern_years = [y for y in years if 1900 <= y <= 2027]
        future_years = [y for y in years if y >= 2028]
        wants_3d = bool(_ANIMATION_3D_RE.search(cleaned))

        # Strict Era & Intent Sovereignty:
        # Modern vehicles/tech/companies/cities (e.g. BYD Han L 2026 near Dubai desert roads)
        # MUST NOT be hijacked into pre-1900 historical mode even when words like "desert" appear.
        if modern_hits or (modern_years and not matched_hist_tag and not has_pre_1900_year):
            era_class: EraClassification = "modern_contemporary"
            era_tag = "modern_contemporary"
            visual_style = (
                "stylized 3D contemporary commercial cinematography"
                if wants_3d
                else f"crisp 2026 commercial automotive & contemporary documentary cinematography, {_PHOTOREAL_CINEMA_STYLE}"
            )
            lighting_palette = "clean natural golden-hour daylight with crisp specular reflections and balanced ACEScg contrast"
            negatives = _DEFAULT_MODERN_NEGATIVES
            enforce_pre_1900 = False
        elif future_hits or future_years:
            era_class = "future_scifi"
            era_tag = "future_scifi"
            visual_style = (
                "high-concept 3D sci-fi animation"
                if wants_3d
                else f"high-concept near-future scientific documentary, {_PHOTOREAL_CINEMA_STYLE}"
            )
            lighting_palette = "clean natural daylight and precision industrial engineering lighting with realistic atmospheric depth"
            negatives = _DEFAULT_SCIFI_NEGATIVES
            enforce_pre_1900 = False
        elif matched_hist_tag or has_pre_1900_year:
            era_class = "pre_1900_historical"
            era_tag = matched_hist_tag or "historical_default"
            visual_style = (
                f"stylized {era_tag} 3D historical render"
                if wants_3d
                else f"authentic {era_tag} historical period documentary photography, weathered limestone and timber craftsmanship, {_PHOTOREAL_CINEMA_STYLE}"
            )
            lighting_palette = (
                "crisp Mediterranean coastal golden-hour sunlight, gentle sea breeze haze, shimmering water reflections"
                if re.search(r"\b(?:port|harbor|harbour|sea|coast|alexandria|mediterranean)\b|(?:ميناء|بحر|ساحل|الإسكندرية|الاسكندرية)", cleaned, re.IGNORECASE)
                else "warm amber sunlight, authentic atmospheric haze, practical oil-lamp shadows"
            )
            negatives = _DEFAULT_PRE_1900_NEGATIVES
            enforce_pre_1900 = True
        else:
            era_class = "timeless"
            era_tag = "timeless"
            visual_style = "stylized 3D visual render" if wants_3d else _PHOTOREAL_CINEMA_STYLE
            lighting_palette = "balanced natural golden-hour daylight and soft ambient contrast"
            negatives = _DEFAULT_TIMELESS_NEGATIVES
            enforce_pre_1900 = False

        return PromptContract(
            era_classification=era_class,
            era_tag=era_tag,
            explicit_years=years,
            target_entities=_extract_target_entities(cleaned),
            required_narrative_beats=_extract_narrative_beats(cleaned, float(duration_s)),
            visual_style=visual_style,
            lighting_palette=lighting_palette,
            negative_constraints=negatives,
            language=lang,
            target_duration_s=round(max(1.0, float(duration_s)), 2),
            enforce_pre_1900_audit=enforce_pre_1900,
            cleaned_topic=cleaned,
        )


@dataclass(frozen=True)
class ContinuityAnchor:
    subject_descriptor: str
    color_grade_lut: str
    time_of_day_lighting: str
    seed_lineage: tuple[int, ...]
    camera_language: str
    era_classification: EraClassification
    grounded_entity_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CrossShotContinuityGraph:
    """Maintains consistent subject geometry, LUT, lighting, and seed lineage across multi-shot videos."""

    def __init__(self, contract: PromptContract, anchor: ContinuityAnchor, shot_plans: list[dict[str, Any]]) -> None:
        self.contract = contract
        self.anchor = anchor
        self.shot_plans = shot_plans

    @classmethod
    def build(
        cls,
        contract: PromptContract,
        *,
        shot_count: int,
        base_seed: int = 42,
        grounded_entities: list[dict[str, Any]] | None = None,
        base_camera: str = "zoom_in",
    ) -> CrossShotContinuityGraph:
        n_shots = max(1, int(shot_count))
        ent_list = list(grounded_entities or [])
        cat_prio = {
            "automotive_ev": 0,
            "automotive_supercar": 0,
            "automotive_suv": 0,
            "hardware": 1,
            "industrial_tech": 1,
            "learned_entity": 1,
            "landmark_historical": 2,
            "landmark_modern": 3,
            "historical_era_kit": 4,
        }
        ent_list.sort(key=lambda e: cat_prio.get(str(e.get("category") or ""), 5))
        ent_ids = tuple(str(e.get("id") or "") for e in ent_list if e.get("id"))
        geo_snippets = [
            f"{e.get('canonical_name', '')} ({str(e.get('visual_geometry') or '')[:120]})".strip()
            for e in ent_list[:3]
            if e.get("visual_geometry")
        ]
        if geo_snippets:
            subject_desc = "; ".join(geo_snippets)[:420]
        elif contract.target_entities:
            subject_desc = ", ".join(contract.target_entities[:4])
        else:
            subject_desc = contract.cleaned_topic[:140]

        lut_map = {
            "modern_contemporary": "ACEScg_2026_CleanCommercial_Rec709",
            "pre_1900_historical": "ACEScg_HistoricalAmber_WarmFilm_Rec709",
            "future_scifi": "ACEScg_CrispSciFi_NeutralTeal_Rec709",
            "timeless": "ACEScg_NaturalDocumentary_Rec709",
        }
        cam_map = {
            "modern_contemporary": "smooth stabilized tracking gimbal and low-angle rolling automotive shots",
            "pre_1900_historical": "steady cinema tripod and measured lateral dolly tracking",
            "future_scifi": "precision orbital parallax and clean anamorphic push-in",
            "timeless": "steady documentary camera with natural breathing motion",
        }

        seed_lineage = tuple(((int(base_seed) + i * 101) & 0x7FFFFFFF) for i in range(n_shots))
        anchor = ContinuityAnchor(
            subject_descriptor=subject_desc,
            color_grade_lut=lut_map[contract.era_classification],
            time_of_day_lighting=contract.lighting_palette,
            seed_lineage=seed_lineage,
            camera_language=cam_map[contract.era_classification],
            era_classification=contract.era_classification,
            grounded_entity_ids=ent_ids,
        )

        shot_plans: list[dict[str, Any]] = []
        for idx in range(n_shots):
            shot_plans.append({
                "shot_index": idx,
                "seed": seed_lineage[idx],
                "camera": base_camera,
                "color_grade_lut": anchor.color_grade_lut,
                "lighting": anchor.time_of_day_lighting,
                "subject_anchor": anchor.subject_descriptor,
            })
        return cls(contract=contract, anchor=anchor, shot_plans=shot_plans)

    def compose_shot_prompt(self, shot_prompt: str, shot_index: int) -> str:
        """Composes a shot prompt locked to the shared ContinuityAnchor without clobbering user intent."""
        base = (shot_prompt or "").strip()
        anchor_bits: list[str] = []
        if self.anchor.subject_descriptor and self.anchor.subject_descriptor[:28].lower() not in base.lower():
            anchor_bits.append(self.anchor.subject_descriptor)
        anchor_bits.append(self.anchor.time_of_day_lighting)
        anchor_bits.append(self.contract.visual_style)
        combined = f"{base}, " + ", ".join(b for b in anchor_bits if b) if base else ", ".join(anchor_bits)
        return re.sub(r"\s+", " ", combined).strip()[:520]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract.to_dict(),
            "continuity_anchor": self.anchor.to_dict(),
            "shot_plans": self.shot_plans,
        }
