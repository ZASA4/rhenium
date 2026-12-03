"""TSV-Style Dynamic Stack Router (`RHENIUM-1` Vertical Stack).

Inspects prompt/domain intent + white-box epistemic uncertainty score to activate ONLY the
minimal vertical stack of `.rhen-pack` dies required per task, enforcing 18GB M3 Pro memory limits.
Uses compiled C++20 `librhen_stack` C-ABI hook when available, with exact pure-Python parity.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

M3_PRO_WORKING_SET_CEILING_GB = 13.32
M3_PRO_SAFE_CEILING_BYTES = int(12.8 * (1024 ** 3))

_BIT_TO_DOMAIN = {
    0: "core_reasoning",
    1: "systems_code",
    2: "arabic_bilingual",
    3: "formal_math",
}


@dataclass
class StackRoutePlan:
    active_pack_ids: list[str]
    active_domains: list[str]
    bitmask: int
    stream_p2_p3_refinement: bool
    estimated_resident_bytes: int
    fits_m3_pro_18gb: bool
    router_backend: str


def _load_c_abi_router(workspace_root: Path | None = None) -> ctypes.CDLL | None:
    root = workspace_root or Path(__file__).resolve().parents[2]
    for name in ("librhen_stack.dylib", "librhen_stack.so"):
        cand = root / "build" / name
        if cand.is_file():
            try:
                lib = ctypes.CDLL(str(cand))
                lib.rhen_stack_route_mask.argtypes = [ctypes.c_char_p, ctypes.c_float, ctypes.POINTER(ctypes.c_uint32)]
                lib.rhen_stack_route_mask.restype = ctypes.c_uint32
                return lib
            except OSError:
                return None
    return None


def _python_route_mask(prompt: str, uncertainty: float) -> tuple[int, bool]:
    low = prompt.lower()
    mask = 1 << 0  # Pack-01: Core Reasoning baseline die
    if any(k in low for k in ("code", "c++", "python", "swift", "metal", "def ", "fn ", "kernel", "bug")):
        mask |= 1 << 1
    if any("\u0600" <= ch <= "\u06ff" for ch in prompt) or "arabic" in low or "bilingual" in low:
        mask |= 1 << 2
    if any(k in low for k in ("prove", "proof", "theorem", "unsat", "integral", "matrix", "equation")) or uncertainty >= 0.62:
        mask |= 1 << 3
    return mask, (uncertainty >= 0.45)


class DynamicStackRouter:
    def __init__(self, workspace_root: Path | None = None) -> None:
        self._lib = _load_c_abi_router(workspace_root)

    @property
    def backend_name(self) -> str:
        return "c_abi_librhen_stack" if self._lib is not None else "python_tsv_router"

    def route(
        self,
        prompt: str,
        *,
        whitebox_uncertainty: float = 0.20,
        available_packs: Sequence[tuple[str, str, int]] | None = None,
        base_resident_bytes: int = int(0.95 * (1024 ** 3)),
        memory_ceiling_bytes: int = M3_PRO_SAFE_CEILING_BYTES,
    ) -> StackRoutePlan:
        """Select the minimal set of `.rhen-pack` dies for `prompt` under `memory_ceiling_bytes`.

        `available_packs`: optional sequence of `(pack_id, domain_sector, pack_footprint_bytes)`.
        """
        u = max(0.0, min(1.0, float(whitebox_uncertainty)))
        if self._lib is not None:
            ref_flag = ctypes.c_uint32(0)
            mask = int(self._lib.rhen_stack_route_mask(prompt.encode("utf-8"), ctypes.c_float(u), ctypes.byref(ref_flag)))
            stream_ref = bool(ref_flag.value)
        else:
            mask, stream_ref = _python_route_mask(prompt, u)

        wanted_domains = [dom for bit, dom in _BIT_TO_DOMAIN.items() if (mask >> bit) & 1]

        selected_ids: list[str] = []
        resident = int(base_resident_bytes)
        if available_packs is not None:
            for pack_id, domain_sector, footprint in available_packs:
                cost = max(int(footprint), 25 * 1024 * 1024)
                if domain_sector in wanted_domains and (resident + cost) <= memory_ceiling_bytes:
                    selected_ids.append(pack_id)
                    resident += cost
        else:
            default_map = {
                "core_reasoning": "pack-01-core-reasoning",
                "systems_code": "pack-02-systems-code",
                "arabic_bilingual": "pack-03-arabic-bilingual",
                "formal_math": "pack-04-formal-math",
            }
            for dom in wanted_domains:
                cost = 25 * 1024 * 1024
                if (resident + cost) <= memory_ceiling_bytes:
                    selected_ids.append(default_map[dom])
                    resident += cost

        return StackRoutePlan(
            active_pack_ids=selected_ids,
            active_domains=wanted_domains,
            bitmask=mask,
            stream_p2_p3_refinement=stream_ref,
            estimated_resident_bytes=resident,
            fits_m3_pro_18gb=resident <= memory_ceiling_bytes,
            router_backend=self.backend_name,
        )
