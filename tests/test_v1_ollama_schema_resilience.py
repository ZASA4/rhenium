"""Regression tests guaranteeing Ollama StoryGraph compilation NEVER fails from JSON truncation or GBNF stalls (RHENIUM v1.0)."""
from __future__ import annotations

import json
from typing import Any, Self

from rhenium_stack import live_knowledge_grounding, narrative_compiler


def test_ollama_story_schema_rescues_truncated_gbnf_with_json_fallback(monkeypatch) -> None:
    calls: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, content: str, status_code: int = 200):
            self._content = content
            self.status_code = status_code

        def json(self) -> dict[str, Any]:
            return {"message": {"content": self._content}}

    class FakeClient:
        def __init__(self, **_kw: Any):
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def post(self, _url: str, *, json: dict[str, Any]) -> FakeResp:
            calls.append(json)
            if len(calls) == 1:
                # Simulate truncated GBNF JSON output on attempt 1
                return FakeResp('{"title": "التاريخ", "scenes": [{"scene_index": 0, "narration_ar": "مقطوع')
            # Attempt 2 with format="json" returns valid fenced JSON with <think>
            valid = {
                "title": "التاريخ",
                "scenes": [
                    {
                        "scene_index": 0,
                        "beat": "hook",
                        "narration_ar": "تكشف الوثائق التاريخية تحولات كبرى عبر العصور.",
                        "visual_prompt_en": "Ancient stone citadel under dramatic dawn clouds.",
                        "key_entities": ["stone citadel", "dawn clouds"],
                        "visual_anchors_en": ["citadel"],
                        "duration_sec": 5.0,
                    }
                ],
            }
            return FakeResp(f"<think>internal</think>\n```json\n{json_dumps(valid)}\n```")

    json_dumps = lambda obj: json.dumps(obj, ensure_ascii=False)
    monkeypatch.setattr(narrative_compiler.httpx, "Client", FakeClient)

    schema = {"type": "object", "properties": {"title": {"type": "string"}, "scenes": {"type": "array"}}}
    res = narrative_compiler._call_ollama_story_schema(
        base="http://127.0.0.1:11434",
        model="rhenium-chat:v1",
        messages=[{"role": "user", "content": "التاريخ المظلم لمدة 15 ثانية"}],
        schema=schema,
        num_predict=800,
    )
    assert isinstance(res, dict)
    assert len(res["scenes"]) == 1
    assert len(calls) == 2
    assert 1100 <= calls[0]["options"]["num_predict"] <= 1200
    assert calls[0]["options"]["num_ctx"] >= 6144
    assert calls[1]["format"] == "json"
    assert calls[1]["options"]["num_predict"] >= 2400


def test_live_grounding_prompt_block_stays_compact() -> None:
    huge_pack = {
        "temporal": {"iso_date": "2026-12-17", "year": 2026, "label_ar": "ديسمبر 2026", "label_en": "December 2026"},
        "news_recent": [{"title": "X" * 300, "source": "Reuters", "pub_date": "2026-12-15"} for _ in range(6)],
        "encyclopedia": [{"title": "Topic", "summary": "Y" * 500, "source": "Wikipedia (AR)"} for _ in range(4)],
        "research": [{"title": "Z" * 300, "published": "2026-12-10"} for _ in range(3)],
        "tech_pulse": [{"title": "W" * 300, "published": "2026-12-11"} for _ in range(3)],
    }
    blk = live_knowledge_grounding.format_live_grounding_prompt_block(huge_pack)
    assert len(blk) <= 1200
    assert "ديسمبر 2026" in blk
