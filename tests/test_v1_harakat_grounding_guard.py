"""Regression tests for open-domain diacritic-invariant grounding and 100% offline-first sovereignty (RHENIUM v1.0)."""
from __future__ import annotations

from pathlib import Path

from rhenium_stack import live_knowledge_grounding, narrative_compiler


def test_full_8_harakat_story_graph_passes_topic_grounding_and_keeps_harakat() -> None:
    prompt = "اصنع فيلماً وثائقياً قصيراً حول مستقبل التنقل الحضري: سيارة كهربائية حديثة وقطار مغناطيسي فائق السرعة في المدن الذكية"
    nar_0 = "تَبْدَأُ رِحْلَةُ التَّحَوُّلِ بِبَطَّارِيَّاتٍ صُلْبَةٍ تُعَزِّزُ مَدَى السَّيَّارَاتِ الْحَدِيثَةِ."
    nar_1 = "يَنْطَلِقُ نِظَامُ الْمَاجْلِيفِ بِسُرْعَةِ سِتِّمِئَةِ كِيلُومِتْرٍ فَوْقَ مَسَارَاتٍ كَهْرُومِغْنَاطِيسِيَّةٍ."
    nar_2 = "تَرْتَفِعُ الْمَرْكَبَاتُ الْعَمُودِيَّةُ فَوْقَ الْأَبْرَاجِ لِتَخْتَصِرَ الزِّحَامَ الْيَوْمِيَّ."

    graph = {
        "title": "مُسْتَقْبَلُ التَّنَقُّلِ الْحَضَرِيِّ",
        "scenes": [
            {
                "scene_index": 0,
                "beat": "hook",
                "narration_ar": nar_0,
                "visual_prompt_en": "Sleek electric sedan accelerating past a sunlit modern fast-charging hub in live-action cinema.",
                "key_entities": ["electric sedan", "charging hub"],
                "visual_anchors_en": ["sedan", "charging"],
                "duration_sec": 5.0,
            },
            {
                "scene_index": 1,
                "beat": "mechanism",
                "narration_ar": nar_1,
                "visual_prompt_en": "Aerodynamic maglev locomotive gliding across an elevated concrete viaduct at golden hour.",
                "key_entities": ["maglev locomotive", "concrete viaduct"],
                "visual_anchors_en": ["maglev", "viaduct"],
                "duration_sec": 5.0,
            },
            {
                "scene_index": 2,
                "beat": "horizon",
                "narration_ar": nar_2,
                "visual_prompt_en": "Multi-rotor eVTOL rotorcraft ascending smoothly from an urban vertiport in crisp daylight.",
                "key_entities": ["eVTOL rotorcraft", "urban vertiport"],
                "visual_anchors_en": ["evtol", "vertiport"],
                "duration_sec": 5.0,
            },
        ],
    }

    report = narrative_compiler.verify_story_graph(graph, prompt, min_scenes=3, max_echo_ratio=0.75)
    assert report["ok"] is True, f"Expected vocalized grounded graph to pass, got: {report['reasons']}"
    assert graph["scenes"][0]["narration_ar"] == nar_0
    assert graph["scenes"][1]["narration_ar"] == nar_1
    assert graph["scenes"][2]["narration_ar"] == nar_2


def test_genuinely_off_topic_vocalized_graph_still_fails_grounding() -> None:
    preferred_keys = ["سيارة", "قطار", "الصين", "الاسكندرية", "بغداد", "مصر", "الفضاء", "طائرة"]
    entity_map = narrative_compiler.ARABIC_TO_ENGLISH_ENTITY_MAP
    chosen_key = next((k for k in preferred_keys if entity_map.get(k)), next(iter(entity_map)))
    prompt = f"اصنع فيديو وثائقي عن {chosen_key} وتطورها عبر العصور الحديثة"

    off_topic = {
        "title": "حَيَاةُ الْبَطَارِيقِ",
        "scenes": [
            {
                "scene_index": 0,
                "beat": "hook",
                "narration_ar": "تَعِيشُ الْبَطَارِيقُ فِي الْقُطْبِ الْجَنُوبِيِّ الْمُتَجَمِّدِ طَوَالَ الْعَامِ.",
                "visual_prompt_en": "Emperor penguins walking slowly across snowy Antarctic ice shelves at dawn.",
                "key_entities": ["penguins", "Antarctic ice"],
                "visual_anchors_en": ["penguins", "ice"],
                "duration_sec": 5.0,
            },
            {
                "scene_index": 1,
                "beat": "behavior",
                "narration_ar": "تَسْبَحُ الطُّيُورُ الْبَحْرِيَّةُ تَحْتَ الْمِيَاهِ الْبَارِدَةِ لِاصْطِيَادِ الْأَسْمَاكِ.",
                "visual_prompt_en": "Seabirds diving underwater beneath frozen ocean slabs hunting silver fish.",
                "key_entities": ["seabirds", "silver fish"],
                "visual_anchors_en": ["seabirds", "fish"],
                "duration_sec": 5.0,
            },
            {
                "scene_index": 2,
                "beat": "survival",
                "narration_ar": "تَحْمِي الْأُمَّهَاتُ الْفِرَاخَ الصَّغِيرَةَ مِنَ الرِّيَاحِ الثَّلْجِيَّةِ الْقَارِسَةِ.",
                "visual_prompt_en": "Penguin colony huddled closely together during an intense polar blizzard.",
                "key_entities": ["penguin colony", "polar blizzard"],
                "visual_anchors_en": ["colony", "blizzard"],
                "duration_sec": 5.0,
            },
        ],
    }

    report = narrative_compiler.verify_story_graph(off_topic, prompt, min_scenes=3, max_echo_ratio=0.75)
    assert "story_topic_ungrounded" in list(report.get("reasons") or [])


def test_open_domain_reconciliation_and_offline_first_sovereignty(tmp_path: Path, monkeypatch) -> None:
    # 1) Offline-first sovereignty: default mode makes ZERO network calls and reads local vault files offline
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "astronomy_notes.md").write_text("Observatories track celestial orbits with precision.", encoding="utf-8")
    monkeypatch.setenv("RHENIUM_LOCAL_KNOWLEDGE_DIR", str(vault))
    monkeypatch.delenv("RHENIUM_ONLINE_GROUNDING", raising=False)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)

    pack = live_knowledge_grounding.fetch_live_knowledge_pack("astronomy observatories")
    assert pack["offline_mode"] is True
    assert pack["live_fetched"] is False
    assert len(pack["local_notes"]) == 1

    # 2) Open-domain documentary reconciles cleanly without hardcoded topic traps
    prompt = "اصنع فيديو عن تاريخ علم الفلك ورصد النجوم والمراصد القديمة والحديثة عبر العصور"
    graph = {
        "title": "تاريخ علم الفلك",
        "scenes": [
            {
                "scene_index": 0,
                "beat": "hook",
                "narration_ar": "يَمْتَدُّ تَارِيخُ رَصْدِ النُّجُومِ إِلَى آلافِ السِّنِينَ فِي بِلَادِ الرَّافِدَيْنِ.",
                "visual_prompt_en": "Ancient stone courtyard under a crisp starry night sky with brass astrolabe.",
                "key_entities": ["stone courtyard", "brass astrolabe"],
                "visual_anchors_en": ["courtyard", "astrolabe"],
                "duration_sec": 5.0,
            },
            {
                "scene_index": 1,
                "beat": "mechanism",
                "narration_ar": "شَيَّدَ الْعُلَمَاءُ الْمَرَاصِدَ لِقِيَاسِ مَدَارَاتِ الْكَوَاكِبِ بِدِقَّةٍ هَنْدَسِيَّةٍ.",
                "visual_prompt_en": "Dome-shaped mountain observatory opening its steel shutter toward the Milky Way.",
                "key_entities": ["mountain observatory", "Milky Way"],
                "visual_anchors_en": ["observatory", "steel"],
                "duration_sec": 5.0,
            },
            {
                "scene_index": 2,
                "beat": "resolution",
                "narration_ar": "تَكْشِفُ التِّلِسْكُوبَاتُ الْحَدِيثَةُ أَعْمَاقَ الْمَجَرَّاتِ الْبَعِيدَةِ فِي الْفَضَاءِ الْوَاسِعِ.",
                "visual_prompt_en": "Golden hexagonal mirror assembly floating smoothly in deep orbital twilight.",
                "key_entities": ["hexagonal mirror", "orbital twilight"],
                "visual_anchors_en": ["mirror", "orbital"],
                "duration_sec": 5.0,
            },
        ],
    }
    rep0 = narrative_compiler.verify_story_graph(graph, prompt, min_scenes=3, max_echo_ratio=0.75)
    fixed, rep1 = narrative_compiler._reconcile_on_topic_visual_anchors(
        graph, rep0, prompt, min_scenes=3, max_echo_ratio=0.75
    )
    assert rep1["ok"] is True, f"Open-domain graph should pass cleanly, got: {rep1['reasons']}"
    assert len(fixed["scenes"]) == 3
