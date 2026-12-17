"""Universal Documentary Story Architect: thesis, sourcing, Arabic rhetoric, factuality & pacing across ALL domains (RHENIUM v1.0)."""
from __future__ import annotations

import contextlib
import json
import os
import re
from typing import Any

import httpx

_EASTERN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

UNIVERSAL_DOMAINS: tuple[tuple[str, str, str], ...] = (
    (
        "historical_civilization",
        r"(?:تاريخ|حضار|عصر|إمبراطور|خلاف|سلطان|فرعون|ميناء|أندلس|عباس|رومان|إغريق|قديم|قرن|معركة|آثار|سور\s+الصين|ملوية|سامراء|history|ancient|medieval|empire|dynasty|civilization)",
        "Anchor every scene in verified historical eras, primary chronicles or archaeological evidence (e.g., Al-Tabari, Ibn Battuta, UNESCO records), authentic period architecture, attire, and tools—ZERO modern anachronisms.",
    ),
    (
        "space_astronomy",
        r"(?:فضاء|كوكب|مجر|نجم|مريخ|قمر|تلسكوب|صاروخ|ثقب\s+أسود|ناسا|space|mars|galaxy|black\s+hole|nasa|jwst|rocket|orbit|astronomy)",
        "Anchor claims in verified space agencies and missions (NASA, ESA, JWST, JAXA) with real mission designations, wavelengths, years, and accurate orbital lighting.",
    ),
    (
        "medicine_biology",
        r"(?:طب|علاج|جين|خلايا|دماغ|قلب|سرطان|لقاح|مناعة|أحياء|dna|crispr|medicine|brain|biology|cell|surgery|vaccine|health)",
        "Anchor facts in peer-reviewed biomedical science and recognized institutions (WHO, Nature, Lancet, NIH, CRISPR-Cas9 studies) with exact biological mechanisms—never exaggerate unverified miracle cures.",
    ),
    (
        "hard_science_physics",
        r"(?:فيزياء|كم|نووي|اندماج|طاقة|بطاري|ليزر|ذرة|جاذبية|كيمياء|quantum|fusion|nuclear|physics|battery|energy|chemistry|semiconductor|chip)",
        "Explain the real physical mechanism citing verified labs and standards (CERN, ITER, MIT, IEEE, solid-state/LFP electrochemistry) with concrete real-world principles instead of empty sci-fi buzzwords.",
    ),
    (
        "engineering_transport_ai",
        r"(?:نقل|قطار|سيار|طائر|كهربائي|ذكاء\s+اصطناعي|روبوت|حاسوب|هندسة|جسر|برج|transport|train|maglev|evtol|flying\s+car|electric\s+vehicle|ai|robot|byd|tesla|airbus)",
        "Name real engineering mechanisms and verified benchmarks (e.g., JR Central L0 Maglev 603 km/h in 2015, high-voltage 800V fast-charging & LFP/solid-state batteries, electromagnetic levitation, CityAirbus/Joby eVTOL). NEVER invent false speeds or misattribute traits (never call companies 'شركات كهربائية').",
    ),
    (
        "economy_geopolitics",
        r"(?:اقتصاد|سوق|تجارة|بنك|نفط|عملة|ذهب|شركة|صناعة|دول|تضخم|سلاسل\s+الإمداد|economy|finance|trade|market|oil|gdp|supply\s+chain|geopolitics)",
        "Ground the narrative in real economic dynamics, trade corridors, and authoritative institutions (IMF, World Bank, WTO, central banks) showing concrete cause-and-effect.",
    ),
    (
        "nature_earth_climate",
        r"(?:طبيعة|محيط|بحر|غابة|بركان|زلزال|مناخ|حيوان|صحراء|نهر|جبل|nature|ocean|volcano|climate|wildlife|forest|desert|earth)",
        "Ground scenes in real ecosystems, geological forces, and Earth-science sources (NOAA, USGS, field biology) with authentic natural cinematography.",
    ),
    (
        "architecture_urbanism",
        r"(?:عمارة|معمار|مدينة\s+ذكية|ناطح|تصميم\s+حضري|هندسة\s+مدنية|architecture|urbanism|skyscraper|smart\s+city|bridge)",
        "Highlight structural engineering principles, materials science, load distribution, and landmark architectural traditions with verified cultural and technical context.",
    ),
    (
        "culture_biography_ideas",
        r"(?:فلسفة|أدب|فن|سيرة|عالم|مخترع|موسيقى|لغة|تعليم|رياضة|ثقافة|philosophy|biography|inventor|scientist|culture|language|education|art)",
        "Build a compelling intellectual and human arc grounded in verified historical works, inventions, and cultural legacy—avoid hollow praise adjectives.",
    ),
)

DOSSIER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["central_thesis_ar", "domain", "verified_anchors", "narrative_beats", "visual_bible_en"],
    "properties": {
        "central_thesis_ar": {"type": "string"},
        "domain": {"type": "string"},
        "verified_anchors": {
            "type": "array",
            "items": {"type": "string"},
        },
        "narrative_beats": {
            "type": "array",
            "items": {"type": "string"},
        },
        "visual_bible_en": {"type": "string"},
    },
}


def classify_universal_domain(topic: str) -> tuple[str, str]:
    """Classifies ANY topic into its documentary domain with tailored factual and sourcing rigor."""
    clean = str(topic or "").strip()
    for domain_id, pattern, guidance in UNIVERSAL_DOMAINS:
        if re.search(pattern, clean, flags=re.IGNORECASE):
            return domain_id, guidance
    return (
        "general_documentary",
        "Anchor every scene in verified real-world entities, mechanisms, dates, and authoritative sources—never invent statistics or write hollow generic slogans.",
    )


def compute_strict_word_budget(duration_s: float, n_scenes: int) -> tuple[int, int]:
    """Calculates tight per-scene Arabic word bounds so +10% narration fits 1 continuous 81-frame shot (0.00s freeze)."""
    sec_per_scene = max(3.2, float(duration_s) / max(1, int(n_scenes)))
    # At +10% broadcast pace (~2.65 words/sec), 9-12 words lands cleanly in 3.4-4.4s -> single continuous LTX-2.3 shot!
    max_words = max(8, min(13, round(min(sec_per_scene, 4.6) * 2.45)))
    min_words = max(6, max_words - 3)
    return min_words, max_words


def _extract_topic_and_duration(messages: list[dict[str, str]]) -> tuple[str, float, int]:
    user_blob = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
    norm_blob = user_blob.translate(_EASTERN_DIGITS)
    topic = user_blob.strip()
    m_topic = re.search(r"(?:Topic|الموضوع|USER REQUEST)\s*:\s*([^\n]+)", user_blob, flags=re.IGNORECASE)
    if m_topic:
        topic = m_topic.group(1).strip()

    dur = 15.0
    m_dur = re.search(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec\b|seconds\b|ثانية|ثواني|ثوانٍ|ثوان)", norm_blob, flags=re.IGNORECASE)
    if m_dur:
        with contextlib.suppress(ValueError):
            dur = max(6.0, min(60.0, float(m_dur.group(1))))

    n_scenes = 2 if dur <= 10.0 else (3 if dur <= 18.0 else 4)
    m_sc = re.search(r"(\d+)\s*(?:scenes|مشاهد|لقطات)", norm_blob, flags=re.IGNORECASE)
    if m_sc:
        with contextlib.suppress(ValueError):
            n_scenes = max(1, min(6, int(m_sc.group(1))))
    return topic[:300], dur, n_scenes


def build_fact_source_dossier(
    *,
    topic: str,
    duration_s: float,
    n_scenes: int,
    base: str,
    model: str,
    force_llm: bool = False,
) -> dict[str, Any]:
    """Builds a pre-script Documentary Dossier (Central Thesis + Verified Sources + Visual Bible) for ANY topic."""
    domain_id, domain_guidance = classify_universal_domain(topic)
    fallback = {
        "central_thesis_ar": f"سرد وثائقي محوري رصين يكشف التحول العلمي والتاريخي والآلية الحقيقية لموضوع: {topic}",
        "domain": domain_id,
        "verified_anchors": [domain_guidance],
        "narrative_beats": [
            "Scene 1 (Hook & Thesis): Open with a striking verified phenomenon or breakthrough naming a real system/era.",
            "Scene 2 (Mechanism & Source): Reveal HOW it works scientifically or historically citing a verified institution, landmark, or benchmark.",
            "Scene 3 (Impact & Horizon): Deliver the concrete real-world transformation linking directly back to Scene 1's thesis.",
        ][: max(2, n_scenes)],
        "visual_bible_en": (
            "Cohesive live-action cinema documentary photography, consistent natural lighting and realistic color palette, "
            "authentic real-world hardware and textures, varied shot scales (wide establishing -> dynamic tracking -> crisp detail), zero CGI gloss."
        ),
    }
    if os.environ.get("PYTEST_CURRENT_TEST") and not force_llm:
        return fallback

    sys_prompt = (
        "You are an elite Al Jazeera Documentary / BBC / National Geographic executive producer, Arabic rhetorician, and chief fact-checker. "
        "Before scripting, build a compact, strictly factual Documentary Dossier in JSON. "
        "NON-NEGOTIABLE EDITORIAL STANDARDS:\n"
        "1. UNIFIED THESIS (المحورية): All scenes must form ONE tight cause-and-effect documentary argument—NEVER disconnected trivia.\n"
        "2. VERIFIED SOURCING & FACT DENSITY (المصدرية والمعلوماتية): Name real institutions, real engineering/scientific principles, real benchmarks, or real historical records. NEVER invent specs or speeds.\n"
        "3. CULTURAL & RHETORICAL DEPTH (البلاغة والجزالة): Plan eloquent, authoritative Modern Standard Arabic—ZERO clumsy literal translations or school-essay clichés.\n"
        "4. VISUAL CONTINUITY BIBLE: Define one coherent lighting, lens, and realistic texture palette plus distinct non-colliding camera angles per scene.\n"
        f"Domain expertise ({domain_id}): {domain_guidance}"
    )
    usr_prompt = (
        f"Topic: {topic}\n"
        f"Target duration: {duration_s:.1f}s across {n_scenes} cohesive scenes.\n"
        "Return JSON with central_thesis_ar, domain, verified_anchors (3-5 concrete verified facts/mechanisms/sources), "
        f"narrative_beats ({n_scenes} causally connected documentary beats), and visual_bible_en."
    )
    with (
        contextlib.suppress(httpx.HTTPError, ValueError, KeyError, OSError, TimeoutError),
        httpx.Client(timeout=35.0, trust_env=False) as client,
    ):
        resp = client.post(
            f"{base.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "think": False,
                "keep_alive": "0s",
                "format": DOSSIER_JSON_SCHEMA,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": usr_prompt},
                ],
                "options": {"temperature": 0.25, "num_predict": 460, "num_ctx": 3072},
            },
        )
        if resp.status_code == 200:
            raw = str((resp.json().get("message") or {}).get("content") or "")
            raw = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
            m = re.search(r"\{[\s\S]*\}", raw)
            parsed = json.loads(m.group(0) if m else raw)
            if isinstance(parsed, dict) and parsed.get("central_thesis_ar"):
                parsed.setdefault("domain", domain_id)
                return parsed
    return fallback


def build_universal_director_directives(
    *,
    topic: str,
    duration_s: float,
    n_scenes: int,
    dossier: dict[str, Any],
) -> str:
    """Formats elite Arabic rhetorical, factual, sourcing, pacing, and visual-grammar directives for ANY topic."""
    min_w, max_w = compute_strict_word_budget(duration_s, n_scenes)
    anchors_txt = "\n".join(f"  - {a}" for a in list(dossier.get("verified_anchors") or [])[:5])
    beats_txt = "\n".join(f"  - {b}" for b in list(dossier.get("narrative_beats") or [])[:n_scenes])
    return (
        "\n\n=== RHENIUM v1.0 UNIVERSAL DOCUMENTARY EXCELLENCE DIRECTIVE (MANDATORY) ===\n"
        f"DOMAIN: {dossier.get('domain', 'general_documentary')}\n"
        f"CENTRAL THESIS (المحورية الواحدة): {dossier.get('central_thesis_ar', '')}\n"
        f"VERIFIED FACTS, MECHANISMS & SOURCES (المعلوماتية والمصدرية):\n{anchors_txt}\n"
        f"CAUSAL STORY ARC (القوس الدرامي المترابط):\n{beats_txt}\n"
        f"VISUAL CONTINUITY BIBLE: {dossier.get('visual_bible_en', '')}\n"
        "STRICT BROADCAST STANDARDS:\n"
        f"1. TIGHT WORD BUDGET: Write EXACTLY {min_w} to {max_w} eloquent Arabic words per scene in narration_ar (NEVER exceed {max_w} words) so every scene completes cleanly inside one fluid continuous camera shot with ZERO freeze frames.\n"
        "2. HIGH-REGISTER ARABIC RHETORIC (الجزالة والبلاغة): Write like an award-winning Al Jazeera Documentary / BBC Arabic narrator. Use vivid, precise verbs and causal connectors (تُعيد صياغةَ، بِفَضلِ، في المقابل، ووفقَ اختباراتِ، لتختصرَ). STRICTLY BAN clumsy phrases ('شركات كهربائية', 'فائقة السرعة بسرعة', 'تنتج شركات طاقة نظيفة بطاريات', 'بشكل مذهل/هائل').\n"
        "3. VERIFIED MECHANISM & SOURCE IN EVERY SCENE: Replace vague slogans with real engineering/scientific/historical mechanisms, named systems, or real institutions (e.g., الرفعُ الكهرومغناطيسي، بطاريات الحالة الصلبة، قطار الماجليف الياباني 603 كيلومتراتٍ). Use Western digits or exact Arabic numeral grammar (300 كيلومترٍ, 603 كيلومتراتٍ).\n"
        "4. FULL ARABIC BROADCAST TASHKEEL (التشكيل الإعرابي والصرفي الكامل — إلزامي): Vocalize narration_ar with accurate Arabic harakat (الضمة ُ، الفتحة َ، الكسرة ِ، السكون ْ، الشدة ّ، والتنوين ً ٌ ٍ) on EVERY Arabic word according to exact Arabic I'rab (subject/object/genitive/active-passive verbs) so Neural TTS pronounces every syllable like an elite Arabic broadcast anchor—NEVER put harakat inside visual_prompt_en.\n"
        "5. VISUAL GRAMMAR & CONTINUITY: Assign each scene ONE distinct concrete visual subject and shot scale (Scene 1: wide establishing motion; Scene 2: dynamic lateral tracking; Scene 3: interior/mechanism/infrastructure detail; Scene 4: sweeping elevated resolution) under the shared VISUAL CONTINUITY BIBLE.\n"
    )


def enrich_story_messages(
    messages: list[dict[str, str]],
    *,
    base: str,
    model: str,
    force_llm: bool = False,
) -> list[dict[str, str]]:
    """Injects Universal Documentary FactSpine & Arabic Rhetoric directives into StoryGraph compilation messages."""
    if not messages:
        return messages
    topic, duration_s, n_scenes = _extract_topic_and_duration(messages)
    dossier = build_fact_source_dossier(
        topic=topic,
        duration_s=duration_s,
        n_scenes=n_scenes,
        base=base,
        model=model,
        force_llm=force_llm,
    )
    directives = build_universal_director_directives(
        topic=topic,
        duration_s=duration_s,
        n_scenes=n_scenes,
        dossier=dossier,
    )
    enriched = [dict(m) for m in messages]
    for m in enriched:
        if m.get("role") == "system":
            if "RHENIUM v1.0 UNIVERSAL DOCUMENTARY EXCELLENCE DIRECTIVE" not in str(m.get("content") or ""):
                m["content"] = str(m.get("content") or "") + directives
            return enriched
    enriched.insert(0, {"role": "system", "content": directives.strip()})
    return enriched


def enforce_story_pacing_and_quality(
    scenes: list[dict[str, Any]],
    *,
    user_prompt: str = "",
) -> list[dict[str, Any]]:
    """Enforces concise documentary sentence pacing (<=13 words) so every scene stays fluid with zero bloat."""
    _ = user_prompt
    for sc in scenes:
        if not isinstance(sc, dict):
            continue
        nar = str(sc.get("narration_ar") or "").strip()
        if not nar:
            continue
        words = nar.split()
        if len(words) > 13:
            trimmed = " ".join(words[:13]).rstrip("،,؛:")
            if not trimmed.endswith((".", "!", "؟")):
                trimmed += "."
            sc["narration_ar"] = trimmed
    return scenes
