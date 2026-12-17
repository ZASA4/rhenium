"""Universal Documentary Story Architect: live world knowledge, thesis, sourcing, Arabic rhetoric & fast pacing (RHENIUM v1.0)."""
from __future__ import annotations

import contextlib
import json
import os
import re
from typing import Any

import httpx

from rhenium_stack import live_knowledge_grounding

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
        "Anchor claims in verified space agencies and missions (NASA, ESA, JWST, JAXA, SpaceX) with real mission designations, years, and accurate orbital lighting.",
    ),
    (
        "medicine_biology",
        r"(?:طب|علاج|جين|خلايا|دماغ|قلب|سرطان|لقاح|مناعة|أحياء|dna|crispr|medicine|brain|biology|cell|surgery|vaccine|health)",
        "Anchor facts in peer-reviewed biomedical science and recognized institutions (WHO, Nature, Lancet, NIH, CRISPR-Cas9 studies) with exact biological mechanisms—never exaggerate unverified miracle cures.",
    ),
    (
        "hard_science_physics",
        r"(?:فيزياء|كم|نووي|اندماج|طاقة|بطاري|ليزر|ذرة|جاذبية|كيمياء|quantum|fusion|nuclear|physics|battery|energy|chemistry|semiconductor|chip)",
        "Explain the real physical mechanism citing verified labs and standards (CERN, ITER, MIT, IEEE, 800V fast-charging architecture, solid-state/LFP electrochemistry) without confusing voltage (V) with speed or efficiency.",
    ),
    (
        "engineering_transport_ai",
        r"(?:نقل|قطار|سيار|طائر|كهربائي|ذكاء\s+اصطناعي|روبوت|حاسوب|هندسة|جسر|برج|transport|train|maglev|evtol|flying\s+car|electric\s+vehicle|ai|robot|byd|tesla|airbus)",
        "Name real engineering mechanisms and verified benchmarks (e.g., JR Central L0 Maglev 603 km/h, 800-volt high-voltage fast-charging architecture charging in minutes, electromagnetic levitation, CityAirbus/Joby/Archer eVTOL). NEVER conflate volts with charging seconds, and depict clean concrete vehicles/stations—NEVER abstract boxes or bare dune-buggy frames.",
    ),
    (
        "economy_geopolitics",
        r"(?:اقتصاد|سوق|تجارة|بنك|نفط|عملة|ذهب|شركة|صناعة|دول|تضخم|سلاسل\s+الإمداد|جيوسياس|العالم|دولة|economy|finance|trade|market|oil|gdp|supply\s+chain|geopolitics|countries)",
        "Ground the narrative in real countries, trade corridors, recent developments up to the current month, and authoritative institutions (IMF, World Bank, WTO, central banks) showing concrete cause-and-effect.",
    ),
    (
        "nature_earth_climate",
        r"(?:طبيعة|محيط|بحر|غابة|بركان|زلزال|مناخ|حيوان|صحراء|نهر|جبل|nature|ocean|volcano|climate|wildlife|forest|desert|earth)",
        "Ground scenes in real geographic regions, ecosystems, geological forces, and Earth-science sources (NOAA, USGS, field biology) with authentic natural cinematography.",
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
        "verified_anchors": {"type": "array", "items": {"type": "string"}},
        "narrative_beats": {"type": "array", "items": {"type": "string"}},
        "visual_bible_en": {"type": "string"},
    },
}


def unload_ollama_model(*, base: str, model: str) -> None:
    """Explicitly releases the warm Stage-1 Ollama model right before Metal DiT starts (0 GB leftover VRAM)."""
    if os.environ.get("PYTEST_CURRENT_TEST") or not base or not model:
        return
    with (
        contextlib.suppress(httpx.HTTPError, ValueError, OSError, TimeoutError),
        httpx.Client(timeout=6.0, trust_env=False) as client,
    ):
        client.post(
            f"{base.rstrip('/')}/api/generate",
            json={"model": model, "prompt": "", "keep_alive": 0, "stream": False},
        )


def classify_universal_domain(topic: str) -> tuple[str, str]:
    """Classifies ANY topic into its documentary domain with tailored factual and sourcing rigor."""
    clean = str(topic or "").strip()
    for domain_id, pattern, guidance in UNIVERSAL_DOMAINS:
        if re.search(pattern, clean, flags=re.IGNORECASE):
            return domain_id, guidance
    return (
        "general_documentary",
        "Anchor every scene in verified real-world entities, countries, mechanisms, dates up to the current month, and authoritative sources—never invent statistics or hollow slogans.",
    )


def compute_strict_word_budget(duration_s: float, n_scenes: int) -> tuple[int, int]:
    """Ultra-crisp broadcast word budget (7-9 Arabic words) so every scene lands in 3.2-3.9s -> 1 fast 65f continuous pass."""
    sec_per_scene = max(3.0, float(duration_s) / max(1, int(n_scenes)))
    max_words = max(8, min(9, round(min(sec_per_scene, 4.0) * 2.25)))
    min_words = max(6, max_words - 2)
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
    live_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds a live-grounded Documentary Dossier (Temporal Clock + Live News/Wiki/arXiv + Thesis + Visual Bible)."""
    domain_id, domain_guidance = classify_universal_domain(topic)
    pack = live_pack if live_pack is not None else live_knowledge_grounding.fetch_live_knowledge_pack(topic)
    live_block = live_knowledge_grounding.format_live_grounding_prompt_block(pack)

    fallback = {
        "central_thesis_ar": f"سرد وثائقي محوري رصين يكشف التحول العلمي والتاريخي والآلية الحقيقية لموضوع: {topic}",
        "domain": domain_id,
        "verified_anchors": [domain_guidance],
        "narrative_beats": [
            "Scene 1 (Hook & Thesis): Open with a complete subject-verb Arabic sentence naming a real verified system, country, or turning point.",
            "Scene 2 (Mechanism & Source): Reveal HOW it works scientifically or historically citing a verified institution, landmark, or up-to-date benchmark.",
            "Scene 3 (Impact & Horizon): Deliver the concrete real-world transformation linking directly back to Scene 1's thesis.",
        ][: max(2, n_scenes)],
        "visual_bible_en": (
            "Cohesive live-action cinema documentary photography, consistent natural lighting and realistic color palette, "
            "concrete physical subjects (never abstract boxes or bare frames), varied shot scales, zero CGI gloss, zero red film borders."
        ),
        "live_grounding_block": live_block,
    }
    if os.environ.get("PYTEST_CURRENT_TEST") and not force_llm:
        return fallback

    sys_prompt = (
        "You are an elite Al Jazeera Documentary / BBC / National Geographic executive producer, Arabic rhetorician, and real-time fact-checker. "
        "Before scripting, synthesize a compact, strictly factual Documentary Dossier in JSON grounded in the LIVE KNOWLEDGE BRIEF below.\n"
        f"{live_block}\n"
        "NON-NEGOTIABLE EDITORIAL STANDARDS:\n"
        "1. UNIFIED THESIS (المحورية): All scenes form ONE tight cause-and-effect documentary story—NEVER disconnected trivia.\n"
        "2. UP-TO-DATE SOURCING & FACTUALITY (المصدرية والحداثة): Prioritize real verified institutions, countries, dates, and latest-month developments from the live brief. NEVER invent specs, speeds, or confuse units (e.g., volts vs charging time).\n"
        "3. CONCRETE VISUAL DESIGN: Every scene must translate abstract concepts (like batteries, AI, economy) into unmistakable real-world cinema scenes (sleek EV fast-charging hub, server hall, modern port, historic landmark)—NEVER awkward floating boxes or bare frames.\n"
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
        httpx.Client(timeout=30.0, trust_env=False) as client,
    ):
        resp = client.post(
            f"{base.rstrip('/')}/api/chat",
            json={
                "model": model,
                "stream": False,
                "think": False,
                "keep_alive": "120s",
                "format": DOSSIER_JSON_SCHEMA,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": usr_prompt},
                ],
                "options": {"temperature": 0.25, "num_predict": 420, "num_ctx": 4096},
            },
        )
        if resp.status_code == 200:
            raw = str((resp.json().get("message") or {}).get("content") or "")
            raw = re.sub(r"<think>[\s\S]*?</think>", "", raw).strip()
            m = re.search(r"\{[\s\S]*\}", raw)
            parsed = json.loads(m.group(0) if m else raw)
            if isinstance(parsed, dict) and parsed.get("central_thesis_ar"):
                parsed.setdefault("domain", domain_id)
                parsed["live_grounding_block"] = live_block
                return parsed
    return fallback


def build_universal_director_directives(
    *,
    topic: str,
    duration_s: float,
    n_scenes: int,
    dossier: dict[str, Any],
) -> str:
    """Formats live-grounded, eloquent, fast-paced broadcast directives for ANY topic."""
    min_w, max_w = compute_strict_word_budget(duration_s, n_scenes)
    anchors_txt = "\n".join(f"  - {a}" for a in list(dossier.get("verified_anchors") or [])[:5])
    beats_txt = "\n".join(f"  - {b}" for b in list(dossier.get("narrative_beats") or [])[:n_scenes])
    live_blk = str(dossier.get("live_grounding_block") or "").strip()
    return (
        "\n\n=== RHENIUM v1.0 UNIVERSAL LIVE-GROUNDED DOCUMENTARY DIRECTIVE (MANDATORY) ===\n"
        f"{live_blk}\n"
        f"DOMAIN: {dossier.get('domain', 'general_documentary')}\n"
        f"CENTRAL THESIS (المحورية الواحدة): {dossier.get('central_thesis_ar', '')}\n"
        f"VERIFIED FACTS, MECHANISMS & SOURCES (المعلوماتية والمصدرية):\n{anchors_txt}\n"
        f"CAUSAL STORY ARC (القوس الدرامي المترابط):\n{beats_txt}\n"
        f"VISUAL CONTINUITY BIBLE: {dossier.get('visual_bible_en', '')}\n"
        "STRICT BROADCAST STANDARDS:\n"
        f"1. TIGHT SINGLE-SHOT WORD BUDGET: Write EXACTLY {min_w} to {max_w} eloquent Arabic words per scene in narration_ar (NEVER exceed {max_w} words!) so every scene renders in ONE continuous camera shot with 2x faster GPU speed and ZERO identity jumps.\n"
        "2. EXPLICIT SUBJECT & HIGH-REGISTER ARABIC RHETORIC: EVERY scene MUST start with an explicit, grammatical Arabic subject or clear verb+subject (NEVER begin with an orphan verb like 'تعيد صياغة...' without stating WHO!). Use authoritative broadcast Arabic (تُعيدُ تقنياتُ...، تَنْطَلِقُ، يَكْشِفُ، بِفَضلِ) and accurate engineering units (بِمِعمارِيَّةِ 800 فُولْتْ لشحنٍ سريعٍ في دقائقَ — NEVER say 'efficiency to 800V in seconds').\n"
        "2b. TOPICAL ANCHORING: Always explicitly retain core topic nouns from the user request inside narration_ar (fully vocalized) so thematic grounding stays 100% locked.\n"
        "3. ARABIC CLARITY & PASS-2 FULL TASHKEEL HANDOFF: Write concise, eloquent Modern Standard Arabic in narration_ar (mark key disambiguating harakat only; the dedicated post-compilation broadcast gate will apply full 8-harakat vocalization with 100% letter fidelity without bloating JSON tokens). NEVER put Arabic inside visual_prompt_en.\n"
        "3b. HISTORICAL & GEOGRAPHIC INTEGRITY: Maintain ONE cohesive historical or geographic thread using undisputed primary centers (e.g., Rome, Athens, Baghdad, Timbuktu, Atlantic ports)—NEVER invent anachronisms or jump randomly between unrelated cities.\n"
        "4. CONCRETE VISUAL GRAMMAR & UNIFIED COLOR GRADE: Lock EVERY scene to ONE consistent natural 35mm cinema color palette and daylight tone (explicitly forbid sepia filter, black-and-white monochrome, green cast, or heavy yellow wash between shots).  Depict unmistakable, cohesive physical subjects (sleek EV on highway, clean modern fast-charging bay, bullet train on viaduct, multi-rotor eVTOL over skyline, authentic historic architecture)—NEVER abstract gadgets, text billboards, or vintage film borders.\n"
    )


def enrich_story_messages(
    messages: list[dict[str, str]],
    *,
    base: str,
    model: str,
    force_llm: bool = False,
) -> list[dict[str, str]]:
    """Injects Live World Knowledge + Universal Documentary FactSpine & Arabic Rhetoric directives into StoryGraph calls."""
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
            if "RHENIUM v1.0 UNIVERSAL LIVE-GROUNDED DOCUMENTARY DIRECTIVE" not in str(m.get("content") or ""):
                m["content"] = str(m.get("content") or "") + directives
            return enriched
    enriched.insert(0, {"role": "system", "content": directives.strip()})
    return enriched


def enforce_story_pacing_and_quality(
    scenes: list[dict[str, Any]],
    *,
    user_prompt: str = "",
) -> list[dict[str, Any]]:
    """Enforces tight documentary pacing (<=11 words) so scenes render in 1 single continuous DiT pass (2x faster)."""
    _ = user_prompt
    for sc in scenes:
        if not isinstance(sc, dict):
            continue
        nar = str(sc.get("narration_ar") or "").strip()
        if not nar:
            continue
        words = nar.split()
        if len(words) > 10:
            trimmed = " ".join(words[:9]).rstrip("،,؛:")
            if not trimmed.endswith((".", "!", "؟")):
                trimmed += "."
            sc["narration_ar"] = trimmed
    return scenes
