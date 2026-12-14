"""Zero-Shot CLIP Pixel Anachronism Auditor for RHENIUM v1.0 World Synthesis OS.

Audits actual generated keyframe pixels against WorldBible era rules BEFORE any
shot enters the Video DiT pipeline, rejecting modern intrusions (cars, TVs,
modern living rooms, LED ceilings, skyscrapers) via Shared Blackboard rejections.
"""
from __future__ import annotations

import contextlib
import gc
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from rhenium_stack import atomic_model_store
from rhenium_stack.world_contracts import WorldBible

DEFAULT_ANACHRONISM_THRESHOLD = 0.28

_BASE_HISTORICAL_FORBIDDEN: list[str] = [
    "a modern car or truck on a street",
    "a flat screen television TV",
    "a modern luxury living room with sofa and LED ceiling lights",
    "modern glass skyscrapers and neon signs",
    "modern people wearing jeans and sneakers",
    "electrical power lines and modern street lamps",
]

ERA_VISUAL_AUDIT_PROFILES: dict[str, dict[str, list[str]]] = {
    "umayyad": {
        "forbidden": list(_BASE_HISTORICAL_FORBIDDEN),
        "authentic": [
            "ancient 7th century Middle Eastern mudbrick and dressed limestone architecture",
            "historical Arab horsemen in woven wool and linen cloaks on a desert road",
            "ancient Islamic fortress courtyard, horseshoe arches, and terracotta walls",
            "historical scribes writing Arabic calligraphy on parchment scrolls by oil lamp",
            "traditional ancient desert caravan and oasis market in warm sunlight",
            "ancient irrigation canals and palm groves beside a historic river city",
        ],
    },
    "abbasid": {
        "forbidden": list(_BASE_HISTORICAL_FORBIDDEN),
        "authentic": [
            "ancient 9th century Abbasid baked brick mosque courtyard and spiral minaret",
            "historical Islamic scholars and scribes with parchment scrolls in a stone library",
            "ancient Mesopotamian mudbrick arches along the Tigris river at golden hour",
            "historical Arab artisans and builders in woven linen robes",
            "ancient desert caravan and fortress gates in warm sandstone light",
            "traditional oil lanterns illuminating carved stucco arabesque walls",
        ],
    },
    "ottoman": {
        "forbidden": list(_BASE_HISTORICAL_FORBIDDEN),
        "authentic": [
            "classical Ottoman cut stone mosque domes and slender minarets",
            "historical Turkish courtyards, arched colonnades, and ceramic tilework",
            "historical soldiers and riders in traditional woven robes and turbans",
            "ancient stone harbor and wooden sailing galleys at golden hour",
            "traditional historic bazaar with brass lanterns and stone arches",
            "historical parchment maps and calligraphy in a sunlit court",
        ],
    },
    "andalusian": {
        "forbidden": list(_BASE_HISTORICAL_FORBIDDEN),
        "authentic": [
            "historical Andalusian courtyard with striped horseshoe arches and fountain",
            "carved stucco walls, cedarwood ceilings, and terracotta roof tiles",
            "historical riders and scholars in medieval woven robes",
            "ancient stone bridge and fortified citadel on a sunlit hillside",
            "traditional garden courtyard with orange trees and carved stonework",
            "historical Arabic manuscripts and astrolabes by warm candlelight",
        ],
    },
    "mamluk": {
        "forbidden": list(_BASE_HISTORICAL_FORBIDDEN),
        "authentic": [
            "historical Mamluk ablaq striped stone masonry and carved dome",
            "ancient Cairo stone alleyways with brass oil lanterns",
            "historical horsemen and banner bearers in medieval armor and cloaks",
            "ancient stone madrasa courtyard and pointed arches",
            "traditional historic marketplace with woven textiles and spice sacks",
            "ancient desert citadel walls under warm sunlight",
        ],
    },
    "mesopotamian": {
        "forbidden": list(_BASE_HISTORICAL_FORBIDDEN),
        "authentic": [
            "ancient Mesopotamian glazed mudbrick ziggurat and monumental gate",
            "ancient riverine mudbrick city along the Tigris and Euphrates",
            "historical figures in ancient woven tunics beside reed torches",
            "cuneiform clay tablets and carved limestone bas-reliefs",
            "ancient sandstone courtyard and palm trees in desert sunlight",
            "traditional wooden riverboats on calm golden water",
        ],
    },
    "modern_aerospace_2026": {
        "forbidden": [
            "ancient mudbrick ruins and horse-drawn chariots",
            "medieval knights with swords and parchment scrolls",
        ],
        "authentic": [
            "modern aerospace cleanroom hangar with carbon composite fuselage",
            "precision robotics, avionics testing bay, and bright industrial lighting",
        ],
    },
    "modern_industrial": {
        "forbidden": [
            "ancient mudbrick ruins and horse-drawn chariots",
            "medieval castle and oil torches",
        ],
        "authentic": [
            "modern industrial manufacturing hall with structural steel gantry",
            "precision machinery and calibrated factory lighting",
        ],
    },
    "historical_default": {
        "forbidden": list(_BASE_HISTORICAL_FORBIDDEN),
        "authentic": [
            "ancient historical Middle Eastern mudbrick and limestone architecture",
            "historical riders and travelers in traditional woven cloaks",
            "ancient fortified city gates, arches, and dusty earth roads",
            "historical scholars with parchment scrolls and brass oil lamps",
            "ancient desert landscape, oasis palms, and timeless stone monuments",
            "traditional historical marketplace with wooden stalls and clay pottery",
        ],
    },
}

_CLIP_LOCK = threading.Lock()
_CLIP_CACHE: dict[str, Any] = {"dir": None, "model": None, "processor": None, "device": None}


def unload_clip_auditor() -> None:
    """Releases cached CLIP model weights and Metal buffers before Video DiT execution."""
    with _CLIP_LOCK:
        _CLIP_CACHE["dir"] = None
        _CLIP_CACHE["model"] = None
        _CLIP_CACHE["processor"] = None
        _CLIP_CACHE["device"] = None
    gc.collect()
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import torch  # type: ignore

        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache") and torch.backends.mps.is_available():
            torch.mps.empty_cache()


def _get_clip_components(models_root: Path | None = None) -> tuple[Any, Any, str]:
    clip_dir = atomic_model_store.model_final_dir("clip-vit-b32", models_root=models_root)
    if not atomic_model_store.is_model_ready("clip-vit-b32", models_root=models_root):
        raise RuntimeError(
            "CLIP pixel anachronism auditor weights (clip-vit-b32) are not installed."
        )
    with _CLIP_LOCK:
        if (
            _CLIP_CACHE["model"] is not None
            and _CLIP_CACHE["processor"] is not None
            and _CLIP_CACHE["dir"] == str(clip_dir)
        ):
            return _CLIP_CACHE["model"], _CLIP_CACHE["processor"], str(_CLIP_CACHE["device"])

        import torch  # type: ignore
        from transformers import CLIPModel, CLIPProcessor  # type: ignore

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        processor = CLIPProcessor.from_pretrained(str(clip_dir), local_files_only=True)
        model = CLIPModel.from_pretrained(str(clip_dir), local_files_only=True).to(device)
        model.eval()
        _CLIP_CACHE["dir"] = str(clip_dir)
        _CLIP_CACHE["model"] = model
        _CLIP_CACHE["processor"] = processor
        _CLIP_CACHE["device"] = device
        return model, processor, device


def _resolve_concepts(era_tag: str, world_bible: WorldBible | None = None) -> tuple[list[str], list[str]]:
    key = (era_tag or "historical_default").strip().lower()
    profile = ERA_VISUAL_AUDIT_PROFILES.get(key) or ERA_VISUAL_AUDIT_PROFILES["historical_default"]
    forbidden = list(profile["forbidden"])
    authentic = list(profile["authentic"])
    if world_bible:
        for ent in world_bible.entities.values():
            for attr in ent.forbidden_attributes:
                clean = str(attr or "").strip()
                if clean and len(clean) >= 3 and clean.lower() not in " ".join(forbidden).lower():
                    forbidden.append(f"modern {clean}")
                    if len(forbidden) >= 10:
                        break
            if len(forbidden) >= 10:
                break
    return forbidden, authentic


def _score_with_clip(
    image: Image.Image,
    forbidden: list[str],
    authentic: list[str],
    models_root: Path | None = None,
) -> dict[str, Any]:
    import torch  # type: ignore

    model, processor, device = _get_clip_components(models_root=models_root)
    prompts = [*forbidden, *authentic]
    inputs = processor(text=prompts, images=image.convert("RGB"), return_tensors="pt", padding=True)
    moved = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        outputs = model(**moved)
        logits = outputs.logits_per_image[0]
        probs = logits.softmax(dim=-1).detach().cpu().tolist()
        raw_logits = logits.detach().cpu().tolist()

    n_forb = len(forbidden)
    forb_probs = [float(p) for p in probs[:n_forb]]
    auth_probs = [float(p) for p in probs[n_forb:]]
    forb_idx = int(max(range(len(forb_probs)), key=lambda i: forb_probs[i])) if forb_probs else 0
    auth_idx = int(max(range(len(auth_probs)), key=lambda i: auth_probs[i])) if auth_probs else 0

    return {
        "anachronism_prob": round(float(sum(forb_probs)), 4),
        "max_forbidden_prob": round(float(max(forb_probs, default=0.0)), 4),
        "authentic_prob": round(float(sum(auth_probs)), 4),
        "top_forbidden_concept": forbidden[forb_idx] if forbidden else "",
        "top_authentic_concept": authentic[auth_idx] if authentic else "",
        "forbidden_scores": {forbidden[i]: round(forb_probs[i], 4) for i in range(n_forb)},
        "max_forbidden_logit": round(float(max(raw_logits[:n_forb], default=0.0)), 3),
        "max_authentic_logit": round(float(max(raw_logits[n_forb:], default=0.0)), 3),
        "scorer": f"clip-vit-b32:{device}",
    }


def audit_keyframe_pixels(
    image_path: Path,
    *,
    era_tag: str = "umayyad",
    world_bible: WorldBible | None = None,
    threshold: float = DEFAULT_ANACHRONISM_THRESHOLD,
    models_root: Path | None = None,
    scorer: Callable[[Path, list[str], list[str]], dict[str, Any]] | None = None,
    allow_headless_stub: bool = False,
) -> dict[str, Any]:
    """Zero-shot audits a keyframe's actual pixels for modern era anachronisms."""
    t0 = time.perf_counter()
    if not image_path.is_file():
        raise FileNotFoundError(f"Keyframe image not found: {image_path}")

    forbidden, authentic = _resolve_concepts(era_tag, world_bible=world_bible)
    if scorer is not None:
        scores = dict(scorer(image_path, forbidden, authentic))
    elif atomic_model_store.is_model_ready("clip-vit-b32", models_root=models_root):
        with Image.open(image_path) as im:
            scores = _score_with_clip(im, forbidden, authentic, models_root=models_root)
    elif allow_headless_stub or os.environ.get("RHENIUM_HEADLESS") == "1":
        scores = {
            "anachronism_prob": 0.05,
            "max_forbidden_prob": 0.02,
            "authentic_prob": 0.95,
            "top_forbidden_concept": "",
            "top_authentic_concept": authentic[0] if authentic else "",
            "forbidden_scores": {},
            "scorer": "headless_ci_stub",
        }
    else:
        raise RuntimeError(
            "CLIP pixel anachronism auditor weights (clip-vit-b32) are not installed."
        )

    anachronism_prob = float(scores.get("anachronism_prob", 0.0))
    passed = anachronism_prob <= float(threshold)
    return {
        **scores,
        "image_path": str(image_path),
        "era_tag": era_tag,
        "threshold": float(threshold),
        "passed": passed,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_anachronism_rejection(
    shot_id: str,
    audit_result: dict[str, Any],
    era_tag: str,
) -> dict[str, Any]:
    """Constructs a Blackboard VisualAnachronismRejection record & tightened prompt guidance."""
    top_bad = str(audit_result.get("top_forbidden_concept") or "modern intrusion")
    era_desc = {
        "umayyad": "7th century Umayyad historical era",
        "abbasid": "9th century Abbasid historical era",
        "ottoman": "16th century classical Ottoman historical era",
        "andalusian": "medieval Andalusian historical era",
        "mamluk": "medieval Mamluk historical era",
        "mesopotamian": "ancient Mesopotamian era",
    }.get((era_tag or "").lower(), "ancient historical era")

    tightened_suffix = (
        f"strictly authentic {era_desc} exterior or historical chamber, "
        "hand-built sun-baked mudbrick and dressed limestone masonry, "
        "woven wool and linen garments, brass oil lamps, dusty earth roads, "
        "zero modern technology, zero vehicles, zero screens, zero modern furniture"
    )
    negative_prompt = (
        "car, truck, automobile, television, flat screen TV, monitor, sofa, couch, "
        "LED ceiling lights, modern living room, skyscraper, neon, jeans, sneakers, "
        "power lines, asphalt, plastic, modern architecture, wristwatch"
    )
    return {
        "event": "VisualAnachronismRejection",
        "shot_id": shot_id,
        "era_tag": era_tag,
        "anachronism_prob": float(audit_result.get("anachronism_prob", 1.0)),
        "threshold": float(audit_result.get("threshold", DEFAULT_ANACHRONISM_THRESHOLD)),
        "detected_concept": top_bad,
        "tightened_prompt_suffix": tightened_suffix,
        "negative_prompt": negative_prompt,
    }
