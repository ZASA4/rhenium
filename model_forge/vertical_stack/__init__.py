"""3D Vertical Stacked Evolutionary Packs (.rhen-pack / .rhen-cart), TSV Router & Provable Unlearning."""
from .pack_format import (
    CANONICAL_PACK_SPECS,
    PACK_MAGIC,
    TARGET_PRODUCTION_PACK_BYTES,
    StackedDeltaPack,
    load_delta_pack,
    save_delta_pack,
    synthesize_canonical_pack,
)
from .stack_engine import VerticalModelStack
from .stack_router import DynamicStackRouter, StackRoutePlan

__all__ = [
    "CANONICAL_PACK_SPECS",
    "PACK_MAGIC",
    "TARGET_PRODUCTION_PACK_BYTES",
    "DynamicStackRouter",
    "StackRoutePlan",
    "StackedDeltaPack",
    "VerticalModelStack",
    "load_delta_pack",
    "save_delta_pack",
    "synthesize_canonical_pack",
]
