"""Historical-Engineering Research & Induction Unit for RHENIUM v1.0 World Synthesis OS."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from typing import Any

import httpx

from rhenium_stack.silicon_governor import OLLAMA_BASE
from rhenium_stack.world_contracts import VisualGroundingPack, WorldBible

CURATED_SPECS: dict[str, dict[str, Any]] = {
    "abbasid_samarra_malwiya": {
        "era_tag": "abbasid",
        "proportions": {"minaret_height_m": 52.0, "base_width_m": 33.0, "ramp_turns": 5, "ramp_pitch_deg": 9.5, "dome_to_minaret_ratio": 0.36, "balcony_count": 0},
        "pbr_materials": {"baked_brick": {"albedo_hex": "#C8A477", "roughness": 0.86, "weathering": "sun-baked Mesopotamian terracotta"}},
        "calligraphy_spec": {"script": "kufic", "relief": "carved_brick_and_stucco"},
        "ornament_spec": {"symmetry": 8, "pattern": "samarra_beveled_stucco"},
        "primitives": ["SpiralTower", "ArchStructure", "TerrainPlane"],
    },
    "abbasid_baghdad": {
        "era_tag": "abbasid",
        "proportions": {"dome_to_minaret_ratio": 0.42, "balcony_count": 2, "arch_profile": "four_centered_pointed", "courtyard_ratio": 1.6},
        "pbr_materials": {"baked_brick": {"albedo_hex": "#C49A6C", "roughness": 0.82, "weathering": "warm river-clay patina"}},
        "calligraphy_spec": {"script": "kufic", "relief": "glazed_ceramic_band"},
        "ornament_spec": {"symmetry": 8, "pattern": "girih_star_8fold"},
        "primitives": ["ArchStructure", "Dome", "Minaret", "TerrainPlane"],
    },
    "umayyad_damascus": {
        "era_tag": "umayyad",
        "proportions": {"dome_to_minaret_ratio": 0.48, "balcony_count": 1, "arch_profile": "semicircular_horseshoe"},
        "pbr_materials": {"limestone": {"albedo_hex": "#DFD1B4", "roughness": 0.72, "weathering": "golden Syria ashlar"}},
        "calligraphy_spec": {"script": "kufic", "relief": "gold_glass_mosaic"},
        "ornament_spec": {"symmetry": 8, "pattern": "umayyad_botanical_mosaic"},
        "primitives": ["ArchStructure", "Dome", "Minaret", "TerrainPlane"],
    },
    "ottoman_classical": {
        "era_tag": "ottoman",
        "proportions": {"dome_to_minaret_ratio": 0.45, "balcony_count": 3, "arch_profile": "pointed_ogive"},
        "pbr_materials": {"ashlar_stone": {"albedo_hex": "#D8D2C5", "roughness": 0.68, "lead_dome": "#5C6670"}},
        "calligraphy_spec": {"script": "thuluth", "relief": "gilded_marble_cartouche"},
        "ornament_spec": {"symmetry": 12, "pattern": "iznik_tile_12fold"},
        "primitives": ["Dome", "Minaret", "ArchStructure", "TerrainPlane"],
    },
    "andalusian_cordoba": {
        "era_tag": "andalusian",
        "proportions": {"dome_to_minaret_ratio": 0.40, "balcony_count": 1, "arch_profile": "alternating_voussoir_horseshoe"},
        "pbr_materials": {"red_ochre_stone": {"albedo_hex": "#B86048", "roughness": 0.74, "cream_stone": "#EAE0CE"}},
        "calligraphy_spec": {"script": "kufic", "relief": "carved_gypsum_stucco"},
        "ornament_spec": {"symmetry": 8, "pattern": "cordoban_interlacing_arch"},
        "primitives": ["ArchStructure", "Minaret", "TerrainPlane"],
    },
    "modern_aerospace_factory": {
        "era_tag": "modern_aerospace_2026",
        "proportions": {"bay_height_m": 18.0, "gantry_span_m": 28.0, "fuselage_length_m": 22.0},
        "pbr_materials": {"carbon_composite": {"albedo_hex": "#2A2F36", "roughness": 0.28, "epoxy_floor": "#C8CED4"}},
        "calligraphy_spec": {"script": "sans_industrial", "relief": "stencil_bay_marker"},
        "ornament_spec": {"symmetry": 4, "pattern": "hex_acoustic_baffle"},
        "primitives": ["VehicleBox", "ArchStructure", "TerrainPlane"],
    },
    "natural_landscape": {
        "era_tag": "general",
        "proportions": {"horizon_ratio": 0.38, "elevation_relief_m": 45.0},
        "pbr_materials": {"sandstone": {"albedo_hex": "#C8A67A", "roughness": 0.90}},
        "calligraphy_spec": {"script": "none", "relief": "none"},
        "ornament_spec": {"symmetry": 0, "pattern": "natural"},
        "primitives": ["TerrainPlane"],
    },
}


def compute_identity_vector(entity_name: str, dims: int = 16) -> list[float]:
    """Produces a deterministic unit-normalized 16-D identity anchor vector for cross-shot locking."""
    digest = hashlib.sha256(entity_name.strip().lower().encode("utf-8")).digest()
    raw = [(digest[i] / 127.5) - 1.0 for i in range(dims)]
    norm = max(1e-6, sum(x * x for x in raw) ** 0.5)
    return [round(x / norm, 4) for x in raw]


def _match_curated_key(subject: str, era_hint: str) -> str:
    blob = f"{subject} {era_hint}".lower()
    if any(k in blob for k in ("malwiya", "samarra", "الملوية", "سامراء")):
        return "abbasid_samarra_malwiya"
    if any(k in blob for k in ("baghdad", "abbasid", "بغداد", "العباس")):
        return "abbasid_baghdad"
    if any(k in blob for k in ("damascus", "umayyad", "دمشق", "الأموي", "الاموي")):
        return "umayyad_damascus"
    if any(k in blob for k in ("ottoman", "istanbul", "sinan", "العثمان", "إسطنبول", "القسطنطينية")):
        return "ottoman_classical"
    if any(k in blob for k in ("cordoba", "granada", "andalus", "قرطبة", "غرناطة", "الأندلس")):
        return "andalusian_cordoba"
    if any(k in blob for k in ("aerospace", "factory", "aircraft", "jet", "spacecraft", "hangar", "مصنع", "طائرة")):
        return "modern_aerospace_factory"
    return "natural_landscape"


def _induce_via_ollama(subject: str, era_hint: str) -> dict[str, Any] | None:
    if os.environ.get("RHENIUM_HEADLESS") == "1":
        return None
    with contextlib.suppress(httpx.HTTPError, ValueError, OSError), httpx.Client(timeout=6.0, trust_env=False) as client:
        tags = client.get(f"{OLLAMA_BASE}/api/tags")
        if tags.status_code != 200:
            return None
        names = [str(m.get("name") or "") for m in tags.json().get("models", []) if "coder" not in str(m.get("name") or "").lower()]
        if not names:
            return None
        resp = client.post(
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": names[0],
                "stream": False,
                "think": False,
                "keep_alive": 0,
                "format": "json",
                "messages": [
                    {"role": "system", "content": 'Return JSON {"era_tag": str, "primary_material": str, "albedo_hex": str, "arch_profile": str}.'},
                    {"role": "user", "content": f"subject={subject}; era={era_hint}"},
                ],
                "options": {"temperature": 0.1, "num_predict": 80, "num_ctx": 1024},
            },
        )
        if resp.status_code == 200:
            m = re.search(r"\{[\s\S]*\}", str(resp.json().get("message", {}).get("content", "")))
            if m:
                return dict(json.loads(m.group(0)))
    return None


def induce_grounding_pack(
    subject: str,
    *,
    era_hint: str = "",
    world_bible: WorldBible | None = None,
    allow_llm: bool = False,
) -> VisualGroundingPack:
    """Produces a computable geometric/PBR/identity VisualGroundingPack for a scene subject."""
    key = _match_curated_key(subject, era_hint)
    base = CURATED_SPECS[key]
    era_tag = era_hint or str(base["era_tag"])
    if world_bible and world_bible.era_nodes:
        era_tag = world_bible.era_nodes[0]

    pbr = dict(base["pbr_materials"])
    props = dict(base["proportions"])
    src = "curated_kb"
    if key == "natural_landscape" and allow_llm:
        induced = _induce_via_ollama(subject, era_tag)
        if induced:
            src = "curated_kb+ollama_json"
            mat = str(induced.get("primary_material") or "natural_stone")
            pbr[mat] = {"albedo_hex": str(induced.get("albedo_hex") or "#C8B89A"), "roughness": 0.78}
            if induced.get("arch_profile"):
                props["arch_profile"] = str(induced["arch_profile"])

    anchors: dict[str, Any] = {
        "primary_subject_vec": compute_identity_vector(subject),
        "primitives": list(base.get("primitives") or ["TerrainPlane"]),
    }
    if world_bible:
        for eid, ent in list(world_bible.entities.items())[:8]:
            anchors[eid] = {"vec": compute_identity_vector(ent.name), "attrs": ent.attributes}

    return VisualGroundingPack(
        subject=subject,
        era_tag=era_tag,
        proportions=props,
        pbr_materials=pbr,
        calligraphy_spec=dict(base["calligraphy_spec"]),
        ornament_spec=dict(base["ornament_spec"]),
        identity_anchors=anchors,
        source=src,
    )
