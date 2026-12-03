"""Standalone Single-Device Edge Slicer (`RHENIUM v1.0 Edge-Pro` & `RHENIUM v1.0 Pocket`)."""
from .slicer import (
    EDGE_TARGETS,
    EdgeBundleSummary,
    slice_standalone_edge_bundle,
)

__all__ = [
    "EDGE_TARGETS",
    "EdgeBundleSummary",
    "slice_standalone_edge_bundle",
]
