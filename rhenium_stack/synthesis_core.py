"""4-Stage Synthesis Core: Long Conditioning, Viewfinder/Hero Backbones, Dynamic LoRA Bank & Grades."""
from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from rhenium_stack import (
    aces_grading,
    director_visual_ir,
    micro_surgery,
    neuro_symbolic_dispatcher,
)
from rhenium_stack.silicon_governor import default_vault_dir
from rhenium_stack.world_contracts import SceneGraphIR, WorldBible


class DynamicLoRABank:
    """Manages era/style-tagged .safetensors LoRA adapters loaded dynamically per job."""

    def __init__(self, loras_dir: Path | None = None) -> None:
        self.loras_dir = (loras_dir or (default_vault_dir() / "models" / "loras")).resolve()
        self.registry_path = self.loras_dir / "registry.json"

    def load_registry(self) -> dict[str, dict[str, Any]]:
        if not self.registry_path.is_file():
            return {}
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        return {}

    def resolve_loras(self, tags: list[str]) -> list[dict[str, Any]]:
        reg = self.load_registry()
        matched: list[dict[str, Any]] = []
        low_tags = {t.lower() for t in tags if t}
        for key, spec in reg.items():
            spec_tags = {str(t).lower() for t in (spec.get("tags") or [key])}
            path = Path(str(spec.get("path") or ""))
            if not path.is_absolute():
                path = self.loras_dir / path
            if (low_tags & spec_tags) and path.is_file():
                matched.append({"name": key, "path": str(path), "scale": float(spec.get("scale", 0.75))})
        return matched


def compile_long_conditioning(
    prompt: str,
    *,
    scene_ir: SceneGraphIR | None = None,
    world_bible: WorldBible | None = None,
    chunk_tokens: int = 75,
    max_chunks: int = 6,
) -> dict[str, Any]:
    """Destroys the 76-token CLIP ceiling via T5-XXL full text + weighted 75-token CLIP chunks."""
    parts = [prompt.strip()]
    if scene_ir:
        if scene_ir.visual_prompt_en and scene_ir.visual_prompt_en not in prompt:
            parts.append(scene_ir.visual_prompt_en)
        parts.append(
            f"camera {int(scene_ir.camera.focal_mm)}mm f/{scene_ir.camera.f_stop}, "
            f"sun elevation {scene_ir.optics.sun_elevation_deg}deg, mode {scene_ir.optics.realism_mode}"
        )
    if world_bible and world_bible.entities:
        ent_facts = [
            f"{e.name} ({', '.join(f'{k}={v}' for k, v in e.attributes.items())})"
            for e in list(world_bible.entities.values())[:6]
            if e.attributes
        ]
        if ent_facts:
            parts.append("world facts: " + "; ".join(ent_facts))

    words = " , ".join(p for p in parts if p).split()
    t5_prompt = " ".join(words[:512])
    chunks: list[dict[str, Any]] = []
    for idx in range(0, len(words), chunk_tokens):
        if len(chunks) >= max_chunks:
            break
        seg_words = words[idx : idx + chunk_tokens]
        weight = round(max(0.70, 1.0 - 0.05 * len(chunks)), 2)
        chunks.append({"index": len(chunks), "text": " ".join(seg_words), "token_est": len(seg_words), "weight": weight})
    return {
        "total_words": len(words),
        "t5_prompt": t5_prompt,
        "clip_chunks": chunks,
        "exceeds_76_tokens": len(words) > 76,
    }


def _synthesize_proxy_conditioned_preview(proxy_dir: Path, width: int, height: int, scene_ir: SceneGraphIR) -> Image.Image:
    """Deterministic PBR-shaded preview from 3D Proxy Depth & Normals when invoked in headless/test mode."""
    with Image.open(proxy_dir / "proxy_normal.png") as nim, Image.open(proxy_dir / "proxy_depth.png") as dim:
        n_arr = (np.asarray(nim.convert("RGB").resize((width, height)), dtype=np.float32) / 127.5) - 1.0
        d_arr = np.asarray(dim.convert("L").resize((width, height)), dtype=np.float32) / 255.0
    l_vec = np.array(scene_ir.optics.sun_vector, dtype=np.float32)
    l_vec /= max(1e-6, float(np.linalg.norm(l_vec)))
    ndotl = np.clip(np.sum(n_arr * l_vec[None, None, :], axis=2), 0.18, 1.0)
    albedo = np.array([196.0, 162.0, 122.0], dtype=np.float32)
    sky = np.array([128.0, 166.0, 206.0], dtype=np.float32)
    fg = albedo[None, None, :] * ndotl[:, :, None]
    mix = np.where(d_arr[:, :, None] > 0.08, fg, sky[None, None, :] * 0.85 + fg * 0.15)
    return Image.fromarray(np.clip(mix, 0, 255).astype(np.uint8), mode="RGB")


class SynthesisCore:
    """Unified 4-stage Neuro-Symbolic image synthesis orchestrator."""

    def __init__(self, loras_dir: Path | None = None) -> None:
        self.lora_bank = DynamicLoRABank(loras_dir=loras_dir)

    def synthesize_frame(
        self,
        scene_ir: SceneGraphIR,
        out_path: Path,
        *,
        work_dir: Path,
        stage: Literal["viewfinder", "hero"] = "hero",
        width: int = 768,
        height: int = 432,
        world_bible: WorldBible | None = None,
        neural_backend_fn: Callable[..., Path] | None = None,
        local_refiner: Callable[[Image.Image, str], Image.Image] | None = None,
    ) -> dict[str, Any]:
        work_dir.mkdir(parents=True, exist_ok=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        cond = compile_long_conditioning(scene_ir.visual_prompt_en, scene_ir=scene_ir, world_bible=world_bible)
        proxy = director_visual_ir.render_3d_proxy(scene_ir, work_dir, width=width, height=height)
        loras = self.lora_bank.resolve_loras([scene_ir.era_tag, scene_ir.optics.realism_mode])

        if neural_backend_fn is not None:
            neural_backend_fn(
                prompt=cond["t5_prompt"],
                clip_chunks=cond["clip_chunks"],
                width=width,
                height=height,
                seed=scene_ir.seed,
                out_path=out_path,
                lora_adapters=loras,
            )
            base_img = Image.open(out_path).convert("RGB")
        else:
            base_img = _synthesize_proxy_conditioned_preview(work_dir, width, height, scene_ir)

        sym_reports: list[dict[str, Any]] = []
        for s_item in scene_ir.signage_items:
            oid = str(s_item.get("object_id") or "")
            txt = str(s_item.get("text") or "").strip()
            quad = proxy["signage_quads_2d"].get(oid)
            if txt and quad:
                plate = neuro_symbolic_dispatcher.render_bilingual_signage(txt)
                base_img, srep = neuro_symbolic_dispatcher.composite_symbolic_layer(
                    base_img, plate, quad, Path(proxy["normal_png"]), scene_ir.optics.sun_vector
                )
                sym_reports.append(srep)

        surg_img, surg_rep = micro_surgery.run_instance_micro_surgery(
            base_img, instance_bboxes=proxy["instance_bboxes"], local_refiner=local_refiner
        )
        final_img, aces_rep = aces_grading.apply_acescg_grade(
            surg_img, realism_mode=scene_ir.optics.realism_mode, seed=scene_ir.seed
        )
        final_img.save(out_path, format="PNG")
        return {
            "ok": True,
            "stage": stage,
            "out_path": str(out_path),
            "conditioning": cond,
            "proxy_3d": proxy,
            "loras_applied": loras,
            "symbolic_relit": sym_reports,
            "micro_surgery": surg_rep,
            "acescg": aces_rep,
        }
