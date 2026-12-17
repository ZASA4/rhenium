"""Regression tests for diacritic-invariant & domain-synonym StoryGraph topic grounding in RHENIUM v1.0."""
from __future__ import annotations

from rhenium_stack import narrative_compiler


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
    assert report["ok"] is True, f"Expected full 8-harakat grounded graph to pass, got: {report['reasons']}"
    assert "story_topic_ungrounded" not in report["reasons"]
    assert graph["scenes"][0]["narration_ar"] == nar_0
    assert graph["scenes"][1]["narration_ar"] == nar_1
    assert graph["scenes"][2]["narration_ar"] == nar_2


def test_genuinely_off_topic_vocalized_graph_still_fails_grounding() -> None:
    prompt = "اصنع فيديو وثائقي عن بغداد وتطورها عبر العصور الحديثة"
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
