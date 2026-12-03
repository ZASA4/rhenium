"""Checkpoint P1 Verification Tests: Smart Auto-Router, Arabic Anti-Echo Guard, Auto-Title & 2026 Model Hub."""
from __future__ import annotations

import os

os.environ.setdefault("RHENIUM_HEADLESS", "1")

from backend.app import chat, models


def test_smart_auto_router_never_routes_arabic_chat_to_deepseek_coder():
    live = [
        {"id": "ollama:deepseek-coder-v2:16b", "name": "DeepSeek Coder v2 · 16B", "status": "live"},
        {"id": "ollama:qwen2.5:7b-instruct-q4_K_M", "name": "Qwen2.5 · 7B", "status": "live"},
        {"id": "ollama:qwen2.5-coder:7b", "name": "Qwen2.5 Coder · 7B", "status": "live"},
    ]
    chosen_id, label, _ = chat.select_smart_model("هلا كيف حالك اليوم؟ حدثني عن تاريخ الأندلس", "rhenium:auto", live)
    assert chosen_id == "ollama:qwen2.5:7b-instruct-q4_K_M"
    assert "DeepSeek Coder" not in label

    # Coding prompt routes cleanly to coding specialist
    code_id, _, _ = chat.select_smart_model("Write a Python unit test using pytest for def parse_tree() in ast.py", "rhenium:auto", live)
    assert code_id in {"ollama:qwen2.5-coder:7b", "ollama:deepseek-coder-v2:16b"}

    # Vertical stack route mounts domain packs and delegates cleanly
    vstack_id, vstack_label, vmeta = chat.select_smart_model("برهن مبرهنة فيثاغورس رياضياً", "rhenium:vertical-stack", live)
    assert vstack_id == "ollama:qwen2.5:7b-instruct-q4_K_M"
    assert "RHENIUM-1 Stack" in vstack_label
    assert vmeta is not None and len(vmeta["selected_packs"]) >= 1


def test_anti_echo_fluency_guard_and_effort_defaults():
    for lvl in ("medium", "high"):
        opts = chat.EFFORT_OPTIONS[lvl]
        assert opts["repeat_penalty"] == 1.15
        assert opts["temperature"] == 0.65
        assert opts["top_p"] == 0.9
        assert opts["num_ctx"] == 8192

    sys_ar = chat._build_system_prompt(
        prompt="مرحباً، كيف يعمل الحاسوب الكمي؟",
        effort="high",
        cited_research=False,
        edited_thinking_prefix=None,
        steering_constraints=[],
        draft_response_prefix=None,
        skills=[],
        memory=[],
    )
    assert "ANTI-ECHO" in sys_ar
    assert "العربية" in sys_ar
    assert "<think>" in sys_ar

    echoed = "هلا والله\nأهلاً بك! كيف يمكنني مساعدتك اليوم؟"
    stripped = chat._strip_accidental_echo("هلا والله", echoed)
    assert stripped == "أهلاً بك! كيف يمكنني مساعدتك اليوم؟"


def test_smart_arabic_and_english_auto_title_never_stuck_on_hala():
    t1 = chat.heuristic_title([{"role": "user", "content": "هلا"}, {"role": "assistant", "content": "أهلاً بك!"}])
    assert t1 != "هلا"

    t2 = chat.heuristic_title([
        {"role": "user", "content": "هلا"},
        {"role": "assistant", "content": "أهلاً بك!"},
        {"role": "user", "content": "اشرح لي التشفير ما بعد الكمي ML-KEM"},
    ])
    assert "التشفير" in t2 and t2 != "هلا"


def test_2026_top20_model_hub_catalog_completeness():
    res = models.list_all_models()
    hub = res["hub_catalog"]
    hub_ids = {h["hub_id"] for h in hub}
    expected = {
        "bonsai-2-27b",
        "mellum-2.1-thinking",
        "devstral-small-2",
        "qwen3-8b",
        "qwen3-14b",
        "qwen3-coder-30b-a3b",
        "qwen3.8-27b",
        "deepseek-r1-8b",
        "deepseek-r1-14b",
        "lfm2.5-24b-a2b",
        "gpt-oss-20b",
        "gemma3-12b",
        "qwen2.5-vl-7b",
    }
    assert expected.issubset(hub_ids)
    for item in hub:
        assert item["ram_gb"] <= 15.0
        assert item["arabic_badge"]
        assert item["fit_label"]
