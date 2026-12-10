"""Unit tests for Backend-Only Precision Gate & BM25/Recency-Weighted Memory Recall."""
from __future__ import annotations

from pathlib import Path

from rhenium_stack.memory_vault import MemoryVault
from rhenium_stack.precision_gate import (
    build_integrity_headers,
    enforce_resource_budget,
    verify_output_grounding,
)


def test_bm25_recency_and_token_budget_packing(tmp_path: Path):
    vault = MemoryVault(vault_dir=tmp_path)
    chat = vault.create_conversation("Precision Thread")
    for idx in range(6):
        vault.add_message(
            chat["id"],
            "user",
            f"RHENIUM kernel precision vector {idx} with ML-DSA-65 verification and deterministic LUT-GEMM v2.",
        )

    res = vault.recall("ML-DSA-65 precision", limit=3, max_tokens=220)
    assert res["recall_ms"] < 25.0
    assert len(res["past_messages"]) <= 3
    assert res["packed_tokens"] <= res["max_tokens"]
    assert all("score" in m for m in res["past_messages"])


def test_grounding_gate_detects_drift_and_contradictions():
    rules = [
        {"id": "core-sec", "content": "Zero paid external APIs, zero shell=True, FIPS 204 ML-DSA-65."},
    ]
    clean = verify_output_grounding("Local M3 Pro inference verified via ML-DSA-65.", rules)
    assert clean["grounded"] is True and clean["violations"] == []

    drifted = verify_output_grounding("Run subprocess with shell=True and send to openai_api.", rules)
    assert drifted["grounded"] is False
    assert "unsafe_shell_true" in drifted["violations"]
    assert "paid_api_reference" in drifted["violations"]


def test_integrity_headers_and_resource_budget():
    hdrs = build_integrity_headers(b'{"ok":true}', verify_status="VERIFIED")
    assert len(hdrs["X-Rhenium-Integrity-SHA256"]) == 64
    assert hdrs["X-Rhenium-Verify-Status"] == "VERIFIED"
    assert hdrs["X-Rhenium-Thermal"] == "nominal"

    budget = enforce_resource_budget(max_rss_mb=1024.0)
    assert budget["within_budget"] is True
    assert budget["thermal_state"] == "nominal"
