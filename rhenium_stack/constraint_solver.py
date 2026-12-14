"""6-Class Deterministic Symbolic Constraint Solver for RHENIUM v1.0 World Synthesis OS."""
from __future__ import annotations

import math
import re
from typing import Any

from rhenium_stack.cartographic_engine import HISTORICAL_CITIES
from rhenium_stack.narrative_compiler import ARABIC_TO_ENGLISH_ENTITY_MAP, _normalize_ar
from rhenium_stack.world_bible_compiler import ERA_INHERITANCE_RULES
from rhenium_stack.world_contracts import (
    AuditReport,
    CorrectionOrder,
    SceneGraphIR,
    SceneObject3D,
    ShotTimeline,
    WorldBible,
)

CHECKED_RULE_CLASSES = [
    "1_era_domain_inheritance",
    "2_chronological_state_ledger",
    "3_geographic_title_coherence",
    "4_spatial_3d_physics",
    "5_entity_visual_grounding",
    "6_cross_shot_continuity",
]


def _aabb(obj: SceneObject3D) -> tuple[float, float, float, float, float, float]:
    hx, hy, hz = obj.size_m[0] * 0.5, obj.size_m[1] * 0.5, obj.size_m[2] * 0.5
    x, y, z = obj.position_m
    return (x - hx, x + hx, y - hy, y + hy, z - hz, z + hz)


def _boxes_intersect(a: tuple[float, ...], b: tuple[float, ...], eps: float = 0.05) -> bool:
    return a[0] + eps < b[1] and a[1] - eps > b[0] and a[2] + eps < b[3] and a[3] - eps > b[2] and a[4] + eps < b[5] and a[5] - eps > b[4]


def _check_era_inheritance(scene_ir: SceneGraphIR, world_bible: WorldBible | None) -> tuple[list[str], list[CorrectionOrder]]:
    forbidden: list[str] = list(ERA_INHERITANCE_RULES.get(scene_ir.era_tag, {}).get("forbidden", []))
    if world_bible:
        for ent in world_bible.entities.values():
            if ent.era_parent in (scene_ir.era_tag, None) or ent.kind == "Era":
                for f in ent.forbidden_attributes:
                    if f.lower() not in forbidden:
                        forbidden.append(f.lower())
    haystack = f"{scene_ir.visual_prompt_en} {' '.join(o.material_tag + ' ' + o.entity_ref for o in scene_ir.objects)}".lower()
    hits = [t for t in forbidden if t and re.search(rf"\b{re.escape(t)}\b", haystack)]
    bad_ids = [o.object_id for o in scene_ir.objects if any(t in f"{o.material_tag} {o.entity_ref}".lower() for t in forbidden)]
    if not hits and not bad_ids:
        return [], []
    return [f"Era/Domain anachronism ({scene_ir.era_tag}): {hits or bad_ids}"], [
        CorrectionOrder(
            order_id="ord_era_1", rule_class="1_era_domain_inheritance", target_unit="director",
            entity_or_object=",".join(bad_ids) or scene_ir.era_tag,
            description=f"Remove anachronistic attributes {hits}.", action="remove_anachronism",
            patch={"forbidden_terms": hits, "remove_object_ids": bad_ids},
        )
    ]


def _check_temporal_state(scene_ir: SceneGraphIR, world_bible: WorldBible | None, world_state: dict[str, dict[str, Any]] | None) -> tuple[list[str], list[CorrectionOrder]]:
    if not world_state and world_bible and world_bible.state_ledger:
        world_state = {}
        for mut in sorted(world_bible.state_ledger, key=lambda m: m.t):
            if mut.t <= scene_ir.time_t:
                st = world_state.setdefault(mut.entity_id, {"attributes": {}, "stale_values": []})
                if mut.old_val and mut.old_val.lower() not in st["stale_values"]:
                    st["stale_values"].append(mut.old_val.lower())
                if mut.new_val.lower() in st["stale_values"]:
                    st["stale_values"].remove(mut.new_val.lower())
                st["attributes"][mut.attribute] = mut.new_val
    if not world_state:
        return [], []
    c_list, o_list = [], []
    prompt_low = scene_ir.visual_prompt_en.lower()
    for ent_id, st in world_state.items():
        attrs = st.get("attributes") or {}
        for stale in st.get("stale_values") or []:
            if stale and re.search(rf"\b{re.escape(stale)}\b", prompt_low):
                exp = ", ".join(f"{k}={v}" for k, v in attrs.items())
                c_list.append(f"Chronological mismatch for '{ent_id}' at t={scene_ir.time_t}: stale '{stale}' vs '{exp}'.")
                o_list.append(CorrectionOrder(order_id=f"ord_time_{ent_id}", rule_class="2_chronological_state_ledger", target_unit="director", entity_or_object=ent_id, description=f"Sync stale '{stale}' -> '{exp}'.", action="sync_temporal_state", patch={"entity_id": ent_id, "stale": stale, "expected_attrs": attrs}))
    return c_list, o_list


def _check_geographic_coherence(scene_ir: SceneGraphIR) -> tuple[list[str], list[CorrectionOrder]]:
    ms = scene_ir.map_spec
    if not ms:
        return [], []
    title_blob = f"{ms.title_ar} {ms.title_en}".lower()
    named = [c for c in HISTORICAL_CITIES if c["ar"] in title_blob or c["en"].lower() in title_blob]
    lon0, lat0, lon1, lat1 = ms.bounds
    if len(named) == 1 and not any(k in title_blob for k in ("empire", "خلافة", "العالم", "عراق", "الشام", "أندلس", "iraq", "world")):
        city = named[0]
        lon_span, lat_span = abs(lon1 - lon0), abs(lat1 - lat0)
        if not (lon0 <= city["lon"] <= lon1 and lat0 <= city["lat"] <= lat1) or lon_span > 6.0 or lat_span > 5.0:
            tight = (round(city["lon"] - 1.8, 3), round(city["lat"] - 1.4, 3), round(city["lon"] + 1.8, 3), round(city["lat"] + 1.4, 3))
            return [f"Geographic mismatch: title '{ms.title_ar}' vs bounds {ms.bounds}"], [
                CorrectionOrder(order_id="ord_geo_1", rule_class="3_geographic_title_coherence", target_unit="dispatcher", entity_or_object=city["en"], description=f"Align map bounds strictly to {city['en']}.", action="align_map_bounds", patch={"bounds": tight, "cities": [city]})
            ]
    return [], []


def _check_3d_physics(scene_ir: SceneGraphIR) -> tuple[list[str], list[CorrectionOrder]]:
    c_list, o_list = [], []
    objs = scene_ir.objects
    for obj in objs:
        z_min = obj.position_m[2] - obj.size_m[2] * 0.5
        if obj.grounded and obj.primitive != "TerrainPlane" and z_min > 0.25:
            c_list.append(f"Ungrounded floating object '{obj.object_id}' (z_min={z_min:.2f}m).")
            o_list.append(CorrectionOrder(order_id=f"ord_float_{obj.object_id}", rule_class="4_spatial_3d_physics", target_unit="director", entity_or_object=obj.object_id, description="Seat onto z=0.", action="resolve_3d_physics", patch={"object_id": obj.object_id, "new_position_m": (obj.position_m[0], obj.position_m[1], round(obj.size_m[2] * 0.5, 3))}))
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            a, b = objs[i], objs[j]
            if "TerrainPlane" in (a.primitive, b.primitive):
                continue
            is_haz_pair = ((a.primitive == "FireBrazier" or a.is_hazard) and (b.primitive == "CarpetPlane" or "carpet" in b.material_tag.lower())) or ((b.primitive == "FireBrazier" or b.is_hazard) and (a.primitive == "CarpetPlane" or "carpet" in a.material_tag.lower()))
            if is_haz_pair:
                rad = 0.5 * (max(a.size_m[0], a.size_m[1]) + max(b.size_m[0], b.size_m[1])) + 0.6
                if _boxes_intersect(_aabb(a), _aabb(b)) or math.hypot(a.position_m[0] - b.position_m[0], a.position_m[1] - b.position_m[1]) < rad:
                    haz = a if (a.primitive == "FireBrazier" or a.is_hazard) else b
                    c_list.append(f"Hazardous fire/carpet proximity '{haz.object_id}'.")
                    o_list.append(CorrectionOrder(order_id=f"ord_hazard_{haz.object_id}", rule_class="4_spatial_3d_physics", target_unit="director", entity_or_object=haz.object_id, description="Move hazard away from carpet.", action="resolve_3d_physics", patch={"object_id": haz.object_id, "new_position_m": (round(haz.position_m[0] + rad + 1.5, 2), round(haz.position_m[1] + 2.0, 2), round(haz.size_m[2] * 0.5, 3))}))
                continue
            if "CarpetPlane" not in (a.primitive, b.primitive) and _boxes_intersect(_aabb(a), _aabb(b)):
                c_list.append(f"3D AABB intersection '{a.object_id}' & '{b.object_id}'.")
                o_list.append(CorrectionOrder(order_id=f"ord_overlap_{b.object_id}", rule_class="4_spatial_3d_physics", target_unit="director", entity_or_object=b.object_id, description="Separate colliding objects.", action="resolve_3d_physics", patch={"object_id": b.object_id, "new_position_m": (round(a.position_m[0] + a.size_m[0] * 0.6 + b.size_m[0] * 0.6 + 0.5, 2), b.position_m[1], b.position_m[2])}))
    return c_list, o_list


def _check_entity_grounding(scene_ir: SceneGraphIR) -> tuple[list[str], list[CorrectionOrder]]:
    nar_norm = _normalize_ar(scene_ir.narration or "")
    vis_low = f"{scene_ir.visual_prompt_en} {' '.join(o.entity_ref for o in scene_ir.objects)}".lower()
    missing = [cands[0] for ar_k, cands in ARABIC_TO_ENGLISH_ENTITY_MAP.items() if _normalize_ar(ar_k) in nar_norm and not any(c in vis_low for c in cands)][:4]
    if not missing:
        return [], []
    return [f"Entity grounding missing: {missing}"], [CorrectionOrder(order_id="ord_ground_1", rule_class="5_entity_visual_grounding", target_unit="research", entity_or_object=",".join(missing), description="Inject grounded entity terms.", action="ground_entities", patch={"missing_entities": missing})]


def _check_continuity(scene_ir: SceneGraphIR, prev_scene_ir: SceneGraphIR | None) -> tuple[list[str], list[CorrectionOrder]]:
    if prev_scene_ir is None:
        return [], []
    az_diff = abs(scene_ir.optics.sun_azimuth_deg - prev_scene_ir.optics.sun_azimuth_deg)
    if scene_ir.era_tag != prev_scene_ir.era_tag or (abs(scene_ir.time_t - prev_scene_ir.time_t) <= 0.5 and az_diff > 40.0):
        return [f"Continuity drift: {prev_scene_ir.era_tag}->{scene_ir.era_tag}, sun_az={az_diff:.1f}"], [
            CorrectionOrder(order_id="ord_cont_1", rule_class="6_cross_shot_continuity", target_unit="director", entity_or_object=scene_ir.scene_id, description="Lock era & sun azimuth.", action="align_continuity", patch={"era_tag": prev_scene_ir.era_tag, "sun_azimuth_deg": prev_scene_ir.optics.sun_azimuth_deg})
        ]
    return [], []


def audit_scene(scene_ir: SceneGraphIR, *, world_bible: WorldBible | None = None, world_state: dict[str, dict[str, Any]] | None = None, prev_scene_ir: SceneGraphIR | None = None) -> AuditReport:
    """Runs all 6 deterministic symbolic constraint checks on a SceneGraphIR."""
    contradictions, orders = [], []
    for c, o in (_check_era_inheritance(scene_ir, world_bible), _check_temporal_state(scene_ir, world_bible, world_state), _check_geographic_coherence(scene_ir), _check_3d_physics(scene_ir), _check_entity_grounding(scene_ir), _check_continuity(scene_ir, prev_scene_ir)):
        contradictions.extend(c)
        orders.extend(o)
    return AuditReport(passed=len(contradictions) == 0, contradictions=contradictions, orders=orders, checked_rules=list(CHECKED_RULE_CLASSES))


def audit_timeline(timeline: ShotTimeline, *, world_bible: WorldBible | None = None) -> AuditReport:
    """Audits every shot and cross-shot boundary in a ShotTimeline."""
    all_c, all_o, prev = [], [], None
    for shot in timeline.shots:
        rep = audit_scene(shot.scene_ir, world_bible=world_bible, prev_scene_ir=prev)
        all_c.extend(f"[{shot.shot_id}] {x}" for x in rep.contradictions)
        all_o.extend(rep.orders)
        prev = shot.scene_ir
    return AuditReport(passed=len(all_c) == 0, contradictions=all_c, orders=all_o, checked_rules=list(CHECKED_RULE_CLASSES))
