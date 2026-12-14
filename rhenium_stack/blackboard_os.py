"""Shared Blackboard OS with Bounded Multi-Round Negotiation & Scene Evolution (RHENIUM v1.0)."""
from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

from rhenium_stack import constraint_solver, director_visual_ir, research_induction_unit
from rhenium_stack.world_bible_compiler import WorldBibleCompiler
from rhenium_stack.world_contracts import (
    AuditReport,
    BlackboardState,
    CorrectionOrder,
    MapSpec,
    SceneGraphIR,
    WorldBible,
)


def _apply_order(scene_ir: SceneGraphIR, order: CorrectionOrder) -> SceneGraphIR:
    """Applies a deterministic CorrectionOrder from ConstraintSolver onto SceneGraphIR."""
    patch = order.patch
    sc = scene_ir.model_copy(deep=True)
    if order.action == "remove_anachronism":
        bad_ids = set(patch.get("remove_object_ids") or [])
        if bad_ids:
            sc.objects = [o for o in sc.objects if o.object_id not in bad_ids]
        for term in patch.get("forbidden_terms") or []:
            sc.visual_prompt_en = re.sub(rf"\b{re.escape(str(term))}\b", "", sc.visual_prompt_en, flags=re.IGNORECASE)
        sc.visual_prompt_en = re.sub(r"\s{2,}", " ", sc.visual_prompt_en).strip(" ,")
    elif order.action == "sync_temporal_state":
        stale = str(patch.get("stale") or "")
        expected = ", ".join(f"{k}={v}" for k, v in (patch.get("expected_attrs") or {}).items())
        if stale:
            sc.visual_prompt_en = re.sub(rf"\b{re.escape(stale)}\b", expected or "historically accurate state", sc.visual_prompt_en, flags=re.IGNORECASE)
    elif order.action == "align_map_bounds" and sc.map_spec:
        sc.map_spec.bounds = tuple(patch["bounds"])  # type: ignore[assignment]
        if patch.get("cities"):
            sc.map_spec.cities = list(patch["cities"])
    elif order.action == "resolve_3d_physics":
        oid = str(patch.get("object_id") or "")
        new_pos = tuple(float(v) for v in (patch.get("new_position_m") or (0.0, 0.0, 0.0)))
        for obj in sc.objects:
            if obj.object_id == oid:
                obj.position_m = new_pos  # type: ignore[assignment]
    elif order.action == "ground_entities":
        missing = [str(x) for x in (patch.get("missing_entities") or []) if x]
        if missing:
            sc.visual_prompt_en = f"{sc.visual_prompt_en}, {', '.join(missing)}"
    elif order.action == "align_continuity":
        if patch.get("era_tag"):
            sc.era_tag = str(patch["era_tag"])
        if patch.get("sun_azimuth_deg") is not None:
            sc.optics.sun_azimuth_deg = float(patch["sun_azimuth_deg"])
    return sc


class BlackboardOS:
    """Versioned Blackboard coordinating WorldBible, Research, Director, Solver & Dispatcher."""

    def __init__(self, vault_dir: Path | None = None) -> None:
        self.compiler = WorldBibleCompiler(vault_dir=vault_dir)

    def run_session(
        self,
        prompt: str,
        *,
        bible_id: str | None = None,
        world_bible: WorldBible | None = None,
        time_t: float = 0.0,
        scene_ir_override: SceneGraphIR | None = None,
        signage_text: str | None = None,
        map_spec: MapSpec | None = None,
        camera_style: str = "zoom_in",
        seed: int = 42,
        max_rounds: int = 3,
    ) -> BlackboardState:
        """Executes up to `max_rounds` of Blackboard negotiation until `AuditReport.passed == True`."""
        research_pack = research_induction_unit.induce_grounding_pack(prompt, world_bible=world_bible)
        if scene_ir_override is not None:
            scene_ir = scene_ir_override.model_copy(deep=True)
        else:
            scene_ir = director_visual_ir.compile_scene_ir(
                prompt,
                research_pack=research_pack,
                world_bible=world_bible,
                time_t=time_t,
                camera_style=camera_style,
                seed=seed,
                signage_text=signage_text,
                map_spec=map_spec,
            )

        world_state = None
        if bible_id:
            world_state = self.compiler.resolve_world_state(bible_id, scene_ir.time_t)
        elif world_bible and world_bible.bible_id:
            world_state = self.compiler.resolve_world_state(world_bible.bible_id, scene_ir.time_t)

        log: list[dict[str, Any]] = []
        report: AuditReport | None = None
        round_idx = 0
        for round_idx in range(1, max(1, max_rounds) + 1):
            report = constraint_solver.audit_scene(scene_ir, world_bible=world_bible, world_state=world_state)
            log.append({"round": round_idx, "passed": report.passed, "contradictions": list(report.contradictions)})
            if report.passed:
                break
            for order in report.orders:
                scene_ir = _apply_order(scene_ir, order)
        if report and not report.passed:
            report = constraint_solver.audit_scene(scene_ir, world_bible=world_bible, world_state=world_state)
            log.append({"round": round_idx + 1, "passed": report.passed, "contradictions": list(report.contradictions)})

        return BlackboardState(
            session_id=f"bb_{uuid.uuid4().hex[:10]}",
            round_num=len(log),
            world_bible=world_bible,
            research_pack=research_pack,
            scene_ir=scene_ir,
            audit_report=report,
            negotiation_log=log,
        )

    def evolve_scene(
        self,
        prev_scene_ir: SceneGraphIR,
        followup_prompt: str,
        *,
        world_bible: WorldBible | None = None,
        preferences: dict[str, Any] | None = None,
    ) -> tuple[SceneGraphIR, AuditReport]:
        """Evolves an existing SceneGraphIR (`v(N) -> v(N+1)`) from a conversational follow-up."""
        sc = prev_scene_ir.model_copy(deep=True)
        sc.version = int(prev_scene_ir.version) + 1
        sc.narration = f"{prev_scene_ir.narration} | {followup_prompt.strip()}".strip(" |")
        low = followup_prompt.lower()
        deltas: list[str] = []

        if any(k in low for k in ("إضاءة", "اضاءة", "غروب", "sunset", "golden", "lighting", "فجر", "dawn")):
            sc.optics.sun_elevation_deg = 12.0 if any(k in low for k in ("غروب", "sunset", "فجر", "dawn")) else 22.0
            sc.optics.realism_mode = "cinematic_drama"
            deltas.append("warm golden-hour directional sunlight with long crisp shadows")
        if any(k in low for k in ("قرّب", "قرب", "zoom", "closer", "close-up", "closeup")):
            cx, cy, cz = sc.camera.position_m
            sc.camera.position_m = (round(cx, 2), round(cy * 0.68, 2), round(cz * 0.9, 2))
            sc.camera.focal_mm = min(85.0, sc.camera.focal_mm + 15.0)
            deltas.append(f"closer {int(sc.camera.focal_mm)}mm lens framing")
        if any(k in low for k in ("جنود", "soldiers", "عساكر", "guards", "حركة", "motion")):
            deltas.append("authentic era-accurate soldiers advancing in disciplined formation")
        if any(k in low for k in ("واقعي", "documentary", "وثائقي", "natural")):
            sc.optics.realism_mode = "raw_documentary_realism"
            deltas.append("raw unretouched 35mm documentary realism")
        if not deltas:
            deltas.append(followup_prompt.strip()[:180])
        if preferences and preferences.get("style"):
            deltas.append(str(preferences["style"]))

        sc.visual_prompt_en = f"{sc.visual_prompt_en}, {', '.join(deltas)}"
        state = self.run_session(sc.narration, world_bible=world_bible, scene_ir_override=sc)
        assert state.scene_ir is not None and state.audit_report is not None
        return state.scene_ir, state.audit_report
