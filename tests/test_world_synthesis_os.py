"""End-to-End Verification Suite for RHENIUM v1.0 Neuro-Symbolic World Synthesis OS."""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import db, main
from rhenium_stack import (
    aces_grading,
    constraint_solver,
    director_visual_ir,
    micro_surgery,
    neuro_symbolic_dispatcher,
    research_induction_unit,
    shot_timeline_compiler,
    synthesis_core,
    temporal_physics_critic,
    video_dit_engine,
)
from rhenium_stack.blackboard_os import BlackboardOS
from rhenium_stack.memory_vault import MemoryVault
from rhenium_stack.precision_gate import (
    clean_stream_delta,
    is_wrong_language,
    normalize_bilingual_spacing,
    resolve_target_language,
    strip_internal_directive_wrappers,
    strip_memory_meta_phrases,
)
from rhenium_stack.world_bible_compiler import WorldBibleCompiler
from rhenium_stack.world_contracts import MapSpec, SceneGraphIR, SceneObject3D

ROOT = Path(__file__).resolve().parent.parent


def _test_token() -> str:
    return main.security.TOKEN


def test_world_bible_750k_lossless_state_and_inheritance(tmp_path: Path) -> None:
    compiler = WorldBibleCompiler(vault_dir=tmp_path)
    filler = " ".join(["ancient mesopotamian brick courtyard archive history"] * 1200)
    chunks: list[str] = [
        "ERA: Abbasid Caliphate 850 CE\n"
        "Character: Ahmad_Weaver | turban_thread = cobalt_blue_silk\n"
        "DETAIL: Ahmad_Weaver wears a cobalt_blue_silk thread woven into his left turban fold.\n"
        "Chapter 1\nSTATE: great_wall.integrity: none -> intact\n"
        + filler
    ]
    for _ in range(112):
        chunks.append(filler)
    chunks.append(
        "\nChapter 5\nSTATE: great_wall.integrity: intact -> cracked\n"
        "Chapter 8\nSTATE: great_wall.integrity: cracked -> collapsed\n"
        "RULE: Every courtyard arch must use four-centered pointed brick masonry.\n"
        "FORBIDDEN: neon_sign\n"
        + filler
    )

    wb = compiler.compile_stream(chunks, title="750K Abbasid Chronicle")
    assert wb.total_tokens >= 750_000
    assert wb.ingest_elapsed_s < 15.0
    assert wb.peak_rss_mb < 350.0

    start_hits = compiler.query_verbatim(wb.bible_id, "cobalt_blue_silk")
    end_hits = compiler.query_verbatim(wb.bible_id, "four-centered pointed brick")
    assert start_hits and "cobalt_blue_silk" in start_hits[0]["fact_text"]
    assert end_hits and "pointed brick" in end_hits[0]["fact_text"]

    weaver = wb.entities.get("character:ahmad_weaver")
    assert weaver is not None
    assert "concrete roof" in weaver.forbidden_attributes
    assert "neon_sign" in weaver.forbidden_attributes

    st_ch5 = compiler.resolve_world_state(wb.bible_id, 5.0)
    st_ch8 = compiler.resolve_world_state(wb.bible_id, 8.0)
    assert st_ch5["great_wall"]["attributes"]["integrity"] == "cracked"
    assert st_ch8["great_wall"]["attributes"]["integrity"] == "collapsed"


def test_6class_constraint_solver_and_blackboard_negotiation(tmp_path: Path) -> None:
    bb = BlackboardOS(vault_dir=tmp_path)
    bad_scene = SceneGraphIR(
        scene_id="sc_clash",
        era_tag="abbasid",
        time_t=8.0,
        narration="مئذنة الملوية في سامراء وخريطة بغداد",
        visual_prompt_en="Abbasid mosque with concrete roof and skyscraper and intact wall",
        objects=[
            SceneObject3D(object_id="carpet_1", entity_ref="mosque_carpet", primitive="CarpetPlane", position_m=(0.0, 0.0, 0.05), size_m=(4.0, 4.0, 0.1), material_tag="woven_carpet", era_tag="abbasid"),
            SceneObject3D(object_id="fire_1", entity_ref="open_brazier", primitive="FireBrazier", position_m=(0.2, 0.1, 0.4), size_m=(0.8, 0.8, 0.8), material_tag="brass_fire", era_tag="abbasid", is_hazard=True),
            SceneObject3D(object_id="float_1", entity_ref="floating_pillar", primitive="Minaret", position_m=(5.0, 5.0, 5.0), size_m=(1.0, 1.0, 2.0), material_tag="concrete", era_tag="abbasid", grounded=True),
        ],
        map_spec=MapSpec(title_ar="خريطة بغداد", region_key="iraq", bounds=(40.0, 29.0, 49.0, 37.5)),
    )
    initial_audit = constraint_solver.audit_scene(bad_scene)
    assert not initial_audit.passed
    assert len(initial_audit.contradictions) >= 4

    resolved_state = bb.run_session(bad_scene.narration, scene_ir_override=bad_scene, max_rounds=3)
    assert resolved_state.audit_report is not None
    assert resolved_state.audit_report.passed
    assert resolved_state.audit_report.contradictions == []
    assert len(resolved_state.negotiation_log) >= 2


def test_3d_proxy_relit_symbolic_micro_surgery_acescg_and_long_conditioning(tmp_path: Path) -> None:
    pack = research_induction_unit.induce_grounding_pack("مئذنة الملوية سامراء العباسية وثائقي واقعي")
    assert pack.era_tag == "abbasid"
    assert "minaret_height_m" in pack.proportions

    scene_ir = director_visual_ir.compile_scene_ir(
        "raw documentary 35mm photograph of Samarra Malwiya spiral minaret",
        research_pack=pack,
        signage_text="سامراء · Samarra 850 CE",
    )
    assert scene_ir.optics.realism_mode == "raw_documentary_realism"

    # Long prompt > 120 tokens
    long_prompt = " ".join([f"token_{i}" for i in range(130)])
    cond = synthesis_core.compile_long_conditioning(long_prompt, scene_ir=scene_ir)
    assert cond["exceeds_76_tokens"] is True
    assert len(cond["clip_chunks"]) >= 2

    core = synthesis_core.SynthesisCore()
    out_png = tmp_path / "hero_synth.png"
    res = core.synthesize_frame(scene_ir, out_png, work_dir=tmp_path / "work", width=384, height=216)
    assert out_png.is_file()
    assert res["proxy_3d"]["depth_std"] > 10.0
    assert res["proxy_3d"]["normal_channels"] == 3
    assert Path(res["proxy_3d"]["normal_png"]).is_file()
    assert res["symbolic_relit"] and res["symbolic_relit"][0]["composited"] is True
    assert res["micro_surgery"]["applied_count"] >= 1
    assert res["acescg"]["color_space"] == "ACEScg_AP1"
    assert res["acescg"]["dtype_linear"] == "float32"

    # Direct verification of Micro-Surgery & ACEScg helpers
    im = Image.open(out_png)
    graded, greport = aces_grading.apply_acescg_grade(im, realism_mode="cinematic_drama")
    assert graded.size == im.size and greport["rrt_odt"] == "hill_aces_ap1"
    surg, srep = micro_surgery.run_instance_micro_surgery(im)
    assert surg.size == im.size and srep["applied_count"] >= 1
    plate = neuro_symbolic_dispatcher.render_bilingual_signage("بغداد · Baghdad")
    assert plate.size == (512, 160)


def test_4layer_video_motion_and_optical_flow_critic_repair(tmp_path: Path) -> None:
    tl = shot_timeline_compiler.compile_shot_timeline(
        "الجامع الكبير في سامراء", duration_sec=8.0, fps=12, work_dir=tmp_path / "tl", synthesize_tts=False
    )
    assert len(tl.shots) >= 2
    shot = tl.shots[0]
    proxy = director_visual_ir.render_3d_proxy(shot.scene_ir, tmp_path / "p", width=256, height=144)
    k0 = tmp_path / "k0.png"
    k1 = tmp_path / "k1.png"
    core = synthesis_core.SynthesisCore()
    core.synthesize_frame(shot.scene_ir, k0, work_dir=tmp_path / "k0w", width=256, height=144)
    core.synthesize_frame(shot.scene_ir, k1, work_dir=tmp_path / "k1w", width=256, height=144)

    out_mp4 = tmp_path / "shot0.mp4"
    # Without Video DiT weights, render_shot_motion MUST fail explicitly (ZERO static-shaker fallback!)
    with pytest.raises(video_dit_engine.VideoDiTUnavailableError):
        video_dit_engine.render_shot_motion(shot, k0, k1, Path(proxy["depth_png"]), out_mp4, fps=12, models_root=tmp_path)

    # Synthetic shaken/panned static image MUST be rejected as FAKE_STATIC_SHAKER
    rng = np.random.default_rng(7)
    base_bg = Image.fromarray(rng.integers(30, 210, (144, 256, 3), dtype=np.uint8), mode="RGB")
    shaker_frames = [
        np.asarray(
            base_bg.crop((i * 2, i, 256 - 20 + i * 2, 144 - 10 + i)).resize((256, 144), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        for i in range(8)
    ]
    shaker_audit = temporal_physics_critic.audit_frame_sequence(shaker_frames, require_non_rigid_motion=True)
    assert shaker_audit["passed"] is False
    assert shaker_audit["rejection_code"] == "FAKE_STATIC_SHAKER"
    assert shaker_audit["residual_non_rigid_flow"] < 0.22

    # Non-rigid moving subjects (riders + fluttering banner on textured background) PASSES
    def _moving_dit_runner(_shot: Any, kf0: Path, _kf1: Path, _fps: int) -> list[np.ndarray]:
        with Image.open(kf0) as im:
            bg = im.convert("RGB").resize((256, 144))
        seq: list[np.ndarray] = []
        for fi in range(10):
            t = fi / 9.0
            fr = bg.copy()
            dr = ImageDraw.Draw(fr)
            cx = int(32 + t * 165)
            dr.ellipse([cx - 18, 86, cx + 18, 124], fill=(220, 170, 75))
            bx = int(190 - t * 110)
            dr.rectangle([bx, 28, bx + 38, 62], fill=(185, 48, 38))
            seq.append(np.asarray(fr, dtype=np.uint8))
        return seq

    mres = video_dit_engine.render_shot_motion(
        shot, k0, k1, Path(proxy["depth_png"]), out_mp4, fps=12, models_root=tmp_path, dit_runner=_moving_dit_runner
    )
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    assert mres["critic"]["final"]["residual_non_rigid_flow"] >= 0.22
    assert mres["critic"]["final"]["spatial_motion_entropy"] >= 0.35

    # Inject synthetic bright flicker frame and verify targeted Optical-Flow Critic repair
    frames = [np.full((64, 64, 3), 80 + i * 2, dtype=np.uint8) for i in range(6)]
    frames[3] = np.full((64, 64, 3), 245, dtype=np.uint8)
    critic = temporal_physics_critic.audit_and_repair_shot(frames)
    assert critic["initial"]["passed"] is False
    assert critic["repair"]["repaired_count"] >= 1
    assert critic["final"]["passed"] is True


def test_persistent_media_thread_and_clean_library_ux(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("RHENIUM_DATA_DIR", str(tmp_path))
    for attr, val in (
        ("DATA_DIR", tmp_path),
        ("MEDIA_DIR", tmp_path / "media_library"),
        ("UPLOAD_DIR", tmp_path / "uploads"),
        ("STAGING_DIR", tmp_path / "staging"),
        ("MODELS_DIR", tmp_path / "models"),
        ("EXPORT_DIR", tmp_path / "exports"),
        ("LOG_DIR", tmp_path / "logs"),
        ("DB_PATH", tmp_path / "rhenium.db"),
    ):
        monkeypatch.setattr(main.paths, attr, val)
    main.paths.ensure_dirs()
    db.init_db()

    # Dirty legacy migration test
    (main.paths.MEDIA_DIR / "sample.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    dirty_item = db.add_media("image", "sample.png", "[SYSTEM / SCENE DIRECTIVE]: sunset mosque", {"source": "generated"})
    fixed = db.sanitize_dirty_media_prompts()
    assert fixed >= 1
    cleaned_item = db.media_item(dirty_item["id"])
    assert cleaned_item is not None
    assert "[SYSTEM" not in cleaned_item["prompt"]
    assert cleaned_item["user_prompt"] == "sunset mosque"

    # Persistent media conversation & v1 -> v2 evolution via FastAPI
    port = os.environ.get("RHENIUM_PORT", "8765")
    with TestClient(main.app, base_url=f"http://127.0.0.1:{port}") as client:
        hdrs = {"X-Rhenium-Token": _test_token()}
        r1 = client.post("/api/image/generate", headers=hdrs, json={"prompt": "Abbasid courtyard at noon", "model_id": "sdxl-turbo-local", "auto_bootstrap": True})
        assert r1.status_code == 200
        job = r1.json()
        cid = job["conversation_id"]
        assert cid and job["scene_ir_version"] == 1

        vault = MemoryVault(vault_dir=tmp_path)
        st1 = vault.get_media_thread_state(cid)
        assert st1 is not None and st1["revision"] == 1

        r2 = client.post(f"/api/media/threads/{cid}/evolve", headers=hdrs, json={"prompt": "عدّل الإضاءة للغروب وقرّب الكاميرا"})
        assert r2.status_code == 200
        ev = r2.json()
        assert ev["revision"] == 2 and ev["audit_passed"] is True
        assert db.get_conversation(cid) is not None

    # UI checks: outer grid hides model badge/prompt, Lightbox shows them
    lib_src = (ROOT / "web_studio/src/components/LibraryView.tsx").read_text(encoding="utf-8")
    assert "Save to Folder" in lib_src and "Continue & Evolve in Chat" in lib_src
    assert "Opened Lightbox Modal ONLY" in lib_src


def test_bilingual_spacing_language_lock_native_swift_and_zero_brands() -> None:
    # Leading BPE delta whitespace MUST be preserved verbatim
    assert strip_memory_meta_phrases(" التاريخ") == " التاريخ"
    assert clean_stream_delta(" المعالم") == " المعالم"
    spaced = normalize_bilingual_spacing("1. البتراء:مدينة تاريخية.2. تدمر:أثر عريق.")
    assert "\n2. " in spaced and ": مدينة" in spaced

    assert resolve_target_language("Top 10 historical sites ideas for AI realistic photos, concise English list.") == "en"
    assert resolve_target_language("اذكر 5 معالم تاريخية عربية مع سطر شرح لكل معلم") == "ar"
    assert is_wrong_language("هذه قائمة بالمعالم العربية التاريخية الرائعة", "en") is True
    assert is_wrong_language("Here is a concise English list of historical sites.", "en") is False
    assert strip_internal_directive_wrappers("[SYSTEM / SCENE DIRECTIVE]: raw mosque") == "raw mosque"

    swift_src = (ROOT / "desktop/RheniumApp.swift").read_text(encoding="utf-8")
    assert "NSSavePanel" in swift_src and "save_file" in swift_src and "resolveManagedSourceURL" in swift_src

    # Zero third-party branding tokens across source directories (decoded dynamically)
    forbidden = [
        base64.b64decode(b).decode("ascii")
        for b in (b"Y2xhdWRl", b"YW50aHJvcGlj", b"ZmFibGU=", b"bXl0aG9z", b"b3BlbmFp", b"YXNnZWlydGo=")
    ]
    for folder in ("rhenium_stack", "backend/app", "desktop", "web_studio/src"):
        for fp in (ROOT / folder).rglob("*"):
            if fp.is_file() and fp.suffix in {".py", ".ts", ".tsx", ".swift"}:
                txt = fp.read_text(encoding="utf-8", errors="ignore").lower()
                for tok in forbidden:
                    if tok in txt:
                        # Only allowed inside the base64-free zero_refusal_gate / precision check if absent; assert ZERO literal tokens
                        raise AssertionError(f"Forbidden third-party brand token found in {fp}")
