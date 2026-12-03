"""Verified Evolutionary Accumulation Loop (Apple MLX Local LoRA + rhen-verify + diff_gate)."""
from .train_delta_pack import (
    EvolutionCandidateResult,
    probe_mlx_backend,
    train_and_gate_delta_pack,
)

__all__ = [
    "EvolutionCandidateResult",
    "probe_mlx_backend",
    "train_and_gate_delta_pack",
]
