"""Canonical Pydantic v2 Interface Contracts for RHENIUM v1.0 Neuro-Symbolic World Synthesis OS."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ProvenanceRef(BaseModel):
    chunk_id: int = 0
    page_est: int = 1
    token_offset: int = 0
    verbatim_fact: str = ""


class EntityNode(BaseModel):
    entity_id: str
    kind: Literal[
        "Character",
        "Architecture",
        "Era",
        "Prop",
        "Geography",
        "Machine",
        "Animal",
        "Atmosphere",
        "StyleRule",
    ]
    name: str
    aliases: list[str] = Field(default_factory=list)
    era_parent: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    required_attributes: list[str] = Field(default_factory=list)
    forbidden_attributes: list[str] = Field(default_factory=list)
    provenance: ProvenanceRef = Field(default_factory=ProvenanceRef)


class StateMutation(BaseModel):
    entity_id: str
    t: float = 0.0
    chapter_label: str = ""
    attribute: str
    old_val: str = ""
    new_val: str
    source_offset: int = 0


class WorldBible(BaseModel):
    bible_id: str
    title: str
    total_tokens: int = 0
    chunk_count: int = 0
    era_nodes: list[str] = Field(default_factory=list)
    entities: dict[str, EntityNode] = Field(default_factory=dict)
    state_ledger: list[StateMutation] = Field(default_factory=list)
    ingest_elapsed_s: float = 0.0
    peak_rss_mb: float = 0.0


class VisualGroundingPack(BaseModel):
    subject: str
    era_tag: str = "general"
    proportions: dict[str, Any] = Field(default_factory=dict)
    pbr_materials: dict[str, dict[str, Any]] = Field(default_factory=dict)
    calligraphy_spec: dict[str, Any] = Field(default_factory=dict)
    ornament_spec: dict[str, Any] = Field(default_factory=dict)
    identity_anchors: dict[str, Any] = Field(default_factory=dict)
    source: str = "curated_kb"


class SceneObject3D(BaseModel):
    object_id: str
    entity_ref: str
    primitive: Literal[
        "ArchStructure",
        "SpiralTower",
        "Minaret",
        "Dome",
        "TerrainPlane",
        "ActorCapsule",
        "VehicleBox",
        "SignageQuad",
        "FireBrazier",
        "CarpetPlane",
    ]
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size_m: tuple[float, float, float] = (2.0, 2.0, 2.0)
    rotation_deg: float = 0.0
    material_tag: str = "stone"
    era_tag: str = "general"
    state_at_t: dict[str, str] = Field(default_factory=dict)
    grounded: bool = True
    is_hazard: bool = False
    signage_text: str | None = None


class CameraPose(BaseModel):
    t: float
    position_m: tuple[float, float, float]
    look_at_m: tuple[float, float, float]


class CameraRig(BaseModel):
    focal_mm: float = 35.0
    sensor_width_mm: float = 36.0
    f_stop: float = 4.0
    position_m: tuple[float, float, float] = (0.0, -18.0, 4.5)
    look_at_m: tuple[float, float, float] = (0.0, 0.0, 3.0)
    fov_deg: float = 54.4
    dof_coc_mm: float = 0.025
    trajectory_poses: list[CameraPose] = Field(default_factory=list)


class OpticsConfig(BaseModel):
    sun_azimuth_deg: float = 135.0
    sun_elevation_deg: float = 28.0
    sun_vector: tuple[float, float, float] = (0.62, -0.62, 0.47)
    rayleigh_scatter: float = 0.25
    mie_haze: float = 0.18
    realism_mode: Literal["raw_documentary_realism", "cinematic_drama"] = "raw_documentary_realism"
    realism_rationale: str = ""


class MapSpec(BaseModel):
    title_ar: str
    title_en: str = ""
    region_key: str = "islamic_world"
    bounds: tuple[float, float, float, float] = (35.0, 28.0, 51.0, 38.5)
    cities: list[dict[str, Any]] = Field(default_factory=list)


class SceneGraphIR(BaseModel):
    scene_id: str
    version: int = 1
    bible_id: str | None = None
    time_t: float = 0.0
    era_tag: str = "general"
    language: Literal["ar", "en"] = "en"
    narration: str = ""
    visual_prompt_en: str = ""
    camera: CameraRig = Field(default_factory=CameraRig)
    optics: OpticsConfig = Field(default_factory=OpticsConfig)
    objects: list[SceneObject3D] = Field(default_factory=list)
    map_spec: MapSpec | None = None
    signage_items: list[dict[str, Any]] = Field(default_factory=list)
    proxy_paths: dict[str, str] = Field(default_factory=dict)
    identity_vectors: dict[str, list[float]] = Field(default_factory=dict)
    seed: int = 42


class CorrectionOrder(BaseModel):
    order_id: str
    rule_class: str
    severity: Literal["hard", "warn"] = "hard"
    target_unit: Literal["entity_graph", "research", "director", "dispatcher"]
    entity_or_object: str = ""
    description: str
    action: str
    patch: dict[str, Any] = Field(default_factory=dict)


class AuditReport(BaseModel):
    passed: bool
    contradictions: list[str] = Field(default_factory=list)
    orders: list[CorrectionOrder] = Field(default_factory=list)
    checked_rules: list[str] = Field(default_factory=list)


class MotionSpec(BaseModel):
    actor_motion: dict[str, Any] = Field(default_factory=dict)
    machine_motion: dict[str, Any] = Field(default_factory=dict)
    nature_motion: dict[str, Any] = Field(default_factory=dict)


class ShotSpec(BaseModel):
    shot_id: str
    index: int
    start_sec: float
    end_sec: float
    time_t: float = 0.0
    scene_ir: SceneGraphIR
    first_frame_prompt_en: str = ""
    last_frame_prompt_en: str = ""
    motion: MotionSpec = Field(default_factory=MotionSpec)
    narration: str = ""
    engine: str = "neural_fast"


class ShotTimeline(BaseModel):
    timeline_id: str
    bible_id: str | None = None
    duration_sec: float
    fps: int = 24
    aspect: str = "16:9"
    shots: list[ShotSpec] = Field(default_factory=list)
    audio_tracks: list[dict[str, Any]] = Field(default_factory=list)
    engine_config: dict[str, Any] = Field(default_factory=dict)


class BlackboardState(BaseModel):
    session_id: str
    round_num: int = 0
    world_bible: WorldBible | None = None
    research_pack: VisualGroundingPack | None = None
    scene_ir: SceneGraphIR | None = None
    shot_timeline: ShotTimeline | None = None
    audit_report: AuditReport | None = None
    negotiation_log: list[dict[str, Any]] = Field(default_factory=list)
