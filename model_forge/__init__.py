"""RHENIUM v1.0 Sovereign Local Model Forge & 3D Vertical Stacked Evolutionary Architecture."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

IDENTITY = "RHENIUM v1.0"
PROFILES_PATH = Path(__file__).resolve().parent / "rhen_family_profiles.json"


def load_family_profiles() -> dict[str, Any]:
    return json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
