"""Comprehensive 6-Die Vertical Stack & Sovereign Dual-Core Verification Suite."""
from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("RHENIUM_HEADLESS", "1")

from backend.app import db, main, paths, security
from rhenium_stack import artifact_workbench
from rhenium_stack.code_tools import CodeToolkit
from rhenium_stack.context_fabric import (
    DeferredToolRegistry,
    compact_history,
    load_skill,
)
from rhenium_stack.job_supervisor import JobSupervisor
from rhenium_stack.memory_fs import MemoryFS, VersionConflictError
from rhenium_stack.memory_vault import MemoryVault
from rhenium_stack.precision_gate import (
    detect_language_collapse,
    strip_memory_meta_phrases,
    strip_unrequested_cjk,
)
from rhenium_stack.rhenium_chat_engine import (
    hydrate_staged_attachments,
    is_merge_files_intent,
)
from rhenium_stack.rhenium_code_harness import is_outline_only_stop, parse_tool_calls
from rhenium_stack.sovereign_models import (
    RHENIUM_CHAT_SYSTEM_PROMPT,
    RHENIUM_CODE_SYSTEM_PROMPT,
    estimate_prompt_tokens,
    pick_chat_base_model,
    pick_code_base_model,
)
from rhenium_stack.thermal_scheduler import preempt_background_workers
from rhenium_stack.workflows import run_workflow

ROOT = Path(__file__).resolve().parents[1]
_FORBIDDEN_BRAND_RE = re.compile(r"\b(?:Claude|Anthropic|Fable|Mythos|OpenAI|asgeirtj)\b", re.IGNORECASE)


def test_zero_third_party_leak_and_prompt_budgets():
    scan_paths = [
        ROOT / "rhenium_stack" / "sovereign_models.py",
        ROOT / "rhenium_stack" / "context_fabric.py",
        ROOT / "rhenium_stack" / "rhenium_code_harness.py",
        ROOT / "rhenium_stack" / "rhenium_chat_engine.py",
        ROOT / "rhenium_stack" / "memory_fs.py",
        ROOT / "rhenium_stack" / "code_tools.py",
        ROOT / "rhenium_stack" / "artifact_workbench.py",
        ROOT / "rhenium_stack" / "thermal_scheduler.py",
        ROOT / "rhenium_stack" / "workflows.py",
        ROOT / "rhenium_stack" / "precision_gate.py",
    ]
    scan_paths.extend((ROOT / "rhenium_stack" / "skills_library").rglob("*.md"))
    scan_paths.extend((ROOT / "web_studio" / "src").rglob("*.ts*"))

    for fp in scan_paths:
        text = fp.read_text(encoding="utf-8")
        assert not _FORBIDDEN_BRAND_RE.search(text), f"Forbidden brand leak in {fp}"

    assert estimate_prompt_tokens(RHENIUM_CHAT_SYSTEM_PROMPT) <= 750
    assert estimate_prompt_tokens(RHENIUM_CODE_SYSTEM_PROMPT) <= 850
    installed = ["deepseek-coder-v2:16b", "qwen2.5-coder:7b", "qwen2.5:7b-instruct-q4_K_M"]
    assert pick_chat_base_model(installed) == "qwen2.5:7b-instruct-q4_K_M"
    assert pick_code_base_model(installed) == "qwen2.5-coder:7b"


def test_deferred_tool_search_skills_and_compactor(tmp_path: Path):
    reg = DeferredToolRegistry(mode="code")
    initial_names = {t.name for t in reg.active_tools()}
    assert {"read_file", "write_file", "edit_file", "run_cmd", "create_artifact", "tool_search"}.issubset(initial_names)
    assert "git_worktree" not in initial_names

    res = reg.tool_search("worktree")
    assert "git_worktree" in res["loaded"]
    assert "git_worktree" in {t.name for t in reg.active_tools()}

    sk = load_skill("artifact-design", vault_dir=tmp_path)
    assert sk is not None and "window.rheniumStorage" in sk["content"]

    long_history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i} editing module_{i}.py " + ("alpha " * 320)} for i in range(14)]
    compacted, did_compact = compact_history(long_history, num_ctx=4096, threshold_ratio=0.65, keep_recent=6)
    assert did_compact is True
    assert "<compacted_context>" in compacted[0]["content"]
    assert len(compacted) == 7


def test_code_toolkit_merge_and_workflows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RHENIUM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paths, "MEDIA_DIR", tmp_path / "media_library")
    monkeypatch.setattr(paths, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(paths, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(paths, "DB_PATH", tmp_path / "rhenium.db")
    paths.ensure_dirs()
    db.init_db()

    st_dir = tmp_path / "staging"
    (st_dir / "a.md").write_text("alpha line\n", encoding="utf-8")
    (st_dir / "b.txt").write_text("beta line\n", encoding="utf-8")
    hydrated = hydrate_staged_attachments([], ["a.md", "b.txt"], staging_dir=st_dir)
    assert len(hydrated) == 2
    assert is_merge_files_intent("اجمعهم في ملف txt واحد", True)

    tk = CodeToolkit("sess1", data_dir=tmp_path, staged_files=hydrated)
    wf_out = tk.write_file("hello.py", "def add(a, b):\n    return a + b\n")
    assert wf_out["ok"] and wf_out["bytes_written"] > 0
    assert "def add" in tk.read_file("hello.py")["content"]
    ed = tk.edit_file("hello.py", "return a + b", "return int(a) + int(b)")
    assert ed["replacements"] == 1
    cmd = tk.run_cmd([sys.executable, "-c", "print(2 + 3)"])
    assert cmd["ok"] and cmd["stdout"].strip() == "5"

    merged = tk.merge_staged_files("combined.txt")
    assert merged["media_domain"] == "files"
    merged_text = Path(merged["path"]).read_text(encoding="utf-8")
    assert "alpha line" in merged_text and "beta line" in merged_text

    wf = run_workflow("review-and-verify", {"code": "subprocess.run(cmd, shell=True)"})
    assert wf["verified_count"] >= 1


def test_memory_fs_versioning_and_past_chats(tmp_path: Path):
    mfs = MemoryFS(data_dir=tmp_path)
    items = mfs.memory_list("/")
    assert {i["path"] for i in items} >= {"/profile.md", "/preferences.md"}

    wr = mfs.memory_write("/areas/pomegranate.md", "# Pomegranate\n- [stated] Apple-inspired storefront demo.\n")
    ver = wr["version"]
    rep = mfs.memory_str_replace("/areas/pomegranate.md", "storefront demo", "sovereign demo", if_version=ver)
    assert rep["version"] != ver
    with pytest.raises(VersionConflictError):
        mfs.memory_str_replace("/areas/pomegranate.md", "sovereign demo", "broken", if_version=ver)

    mfs.extract_and_persist_background("تذكر أن مشروعي الأساسي هو تطوير Rhenium Code", private=False)
    listed = {i["path"] for i in mfs.memory_list("/areas")}
    assert "/areas/active-projects.md" in listed

    vault = MemoryVault(vault_dir=tmp_path)
    c1 = vault.create_conversation("Architecture Decision")
    vault.add_message(c1["id"], "user", "We decided to lock PQC ML-DSA-65 receipts in v1.0.")
    hits = mfs.conversation_search("ML-DSA-65")
    assert hits["hits"] and hits["hits"][0]["speaker"] == "Human"
    assert mfs.recent_chats(n=3)
    turns = mfs.read_conversation(c1["id"])
    assert turns["turns"]


def test_stateful_artifacts_and_4domain_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RHENIUM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paths, "MEDIA_DIR", tmp_path / "media_library")
    monkeypatch.setattr(paths, "DB_PATH", tmp_path / "rhenium.db")
    paths.ensure_dirs()
    db.init_db()

    art = artifact_workbench.save_artifact(
        "Pomegranate Store",
        "pomegranate.html",
        "<!doctype html><html><head><title>Pomegranate</title></head><body><svg></svg><h1>رمانة</h1></body></html>",
    )
    assert art["media_domain"] == "files"
    db.add_media("video", "yt_clip.mp4", "YouTube Demo", {"source": "downloaded", "media_type": "download"})
    db.add_media("image", "gen_pic.png", "Studio Portrait", {"source": "generated"})
    db.add_media("video", "gen_vid.mp4", "Cinema Shot", {"source": "generated"})

    port = os.environ.get("RHENIUM_PORT", "8765")
    with TestClient(main.app, base_url=f"http://127.0.0.1:{port}", headers={"X-Rhenium-Token": security.TOKEN}) as client:
        pv = client.get(art["preview_url"])
        assert pv.status_code == 200
        assert "window.rheniumStorage" in pv.text

        st_post = client.post(art["storage_url"], json={"key": "cart_count", "value": 3})
        assert st_post.status_code == 200
        st_get = client.get(f"{art['storage_url']}?key=cart_count")
        assert st_get.status_code == 200 and st_get.json()["value"] == 3

        vids = client.get("/api/library?domain=generated_video").json()["items"]
        imgs = client.get("/api/library?domain=generated_image").json()["items"]
        files = client.get("/api/library?domain=files").json()["items"]
        dls = client.get("/api/library?domain=downloads").json()["items"]
        assert all(i["media_domain"] == "generated_video" and i["meta"].get("source") != "downloaded" for i in vids)
        assert all(i["media_domain"] == "generated_image" for i in imgs)
        assert any(i["id"] == art["media_id"] for i in files)
        assert any(i["file_name"] == "yt_clip.mp4" for i in dls)


def test_cjk_collapse_harness_helpers_and_thermal_sigstop(tmp_path: Path):
    garbled = "6. نظام التنقل: سن，： ，，。。\n7. ****：，，。"
    cleaned = strip_unrequested_cjk(garbled, "اشرح نظام التنقل")
    assert detect_language_collapse(garbled, cleaned) is True
    assert "，" not in cleaned and "。" not in cleaned

    assert "Based on your memories" not in strip_memory_meta_phrases("Based on your memories, use Python 3.12.")
    assert is_outline_only_stop("Step 1: Design logo and structure for the site...", []) is True
    assert parse_tool_calls({"content": '<rhenium_tool>{"name":"write_file","arguments":{"path":"a.txt","content":"hi",}}</rhenium_tool>'})[0]["name"] == "write_file"

    sup = JobSupervisor(vault_dir=tmp_path)
    job = sup.start_job("sleep_test", "thermal-sigstop-check", {"seconds": 6.0})
    pid = int(job["pid"])
    try:
        with preempt_background_workers(tmp_path) as state:
            assert pid in state["paused_pids"]
            ps_out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout.strip()
            assert "T" in ps_out
        time.sleep(0.05)
        ps_after = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False).stdout.strip()
        assert "T" not in ps_after
    finally:
        sup.cancel_job(job["id"])
        if subprocess.run(["ps", "-p", str(pid)], check=False, capture_output=True).returncode == 0:
            os.kill(pid, signal.SIGKILL)
