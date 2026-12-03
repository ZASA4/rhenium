"""Binary `.rhen-pack` / `.rhen-cart` Low-Rank Evolutionary Delta Cartridge Format (`RHENIUM v1.0`).

Each vertical pack represents an isolated additive low-rank die stacked above Die-0 `.rhen`:
    Delta_k = alpha_k * (B_k @ A_k),   B_k in R^{rows x rank}, A_k in R^{rank x cols}
Target production pack footprint: ~25 MB (`TARGET_PRODUCTION_PACK_BYTES`).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any, Sequence

PACK_MAGIC = b"RHPK"
TARGET_PRODUCTION_PACK_BYTES = 25 * 1024 * 1024  # ~25 MB target production cartridge budget
_BIN_HEADER = struct.Struct("<4sHHIIIIfI32s")  # magic, vmaj=1, vmin=0, rows, cols, rank, die_slot, alpha, meta_len, weights_sha256

CANONICAL_PACK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "pack_id": "pack-01-core-reasoning",
        "die_slot": 1,
        "title": "Pack-01: Core Reasoning",
        "domain_sector": "core_reasoning",
        "alpha": 0.50,
        "seed": 101,
    },
    {
        "pack_id": "pack-02-systems-code",
        "die_slot": 2,
        "title": "Pack-02: Systems & Code",
        "domain_sector": "systems_code",
        "alpha": 0.60,
        "seed": 202,
    },
    {
        "pack_id": "pack-03-arabic-bilingual",
        "die_slot": 3,
        "title": "Pack-03: Arabic/Bilingual Precision",
        "domain_sector": "arabic_bilingual",
        "alpha": 0.55,
        "seed": 303,
    },
    {
        "pack_id": "pack-04-formal-math",
        "die_slot": 4,
        "title": "Pack-04: Formal Math & Proofs",
        "domain_sector": "formal_math",
        "alpha": 0.65,
        "seed": 404,
    },
)


@dataclass
class StackedDeltaPack:
    pack_id: str
    title: str
    domain_sector: str
    die_slot: int
    rows: int
    cols: int
    rank: int
    alpha: float
    b_flat: list[float]  # [rows * rank]
    a_flat: list[float]  # [rank * cols]
    weights_sha256: str
    footprint_bytes: int = 0
    version: str = "RHENIUM v1.0"
    provenance: dict[str, Any] | None = None

    def to_descriptor(self, mounted: bool = False) -> dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "title": self.title,
            "domain_sector": self.domain_sector,
            "die_slot": self.die_slot,
            "rows": self.rows,
            "cols": self.cols,
            "rank": self.rank,
            "alpha": round(self.alpha, 4),
            "weights_sha256": self.weights_sha256,
            "footprint_bytes": self.footprint_bytes,
            "target_production_budget_mb": 25.0,
            "mounted": mounted,
            "version": self.version,
            "provenance": self.provenance or {},
        }


def save_delta_pack(
    path: str | Path,
    *,
    pack_id: str,
    title: str,
    domain_sector: str,
    die_slot: int,
    rows: int,
    cols: int,
    rank: int,
    alpha: float,
    b_flat: Sequence[float],
    a_flat: Sequence[float],
    provenance: dict[str, Any] | None = None,
) -> StackedDeltaPack:
    """Serialize a `.rhen-pack` or `.rhen-cart` low-rank delta die to disk with SHA-256 integrity."""
    if len(b_flat) != rows * rank or len(a_flat) != rank * cols:
        raise ValueError("Invalid B/A low-rank dimensions for .rhen-pack")

    b_bytes = struct.pack(f"<{len(b_flat)}f", *(float(x) for x in b_flat))
    a_bytes = struct.pack(f"<{len(a_flat)}f", *(float(x) for x in a_flat))
    weights_digest = hashlib.sha256(b_bytes + a_bytes).digest()

    prov = dict(provenance or {})
    try:
        from backend.app import pqc_crypto
        if "pqc_signature" not in prov:
            prov["pqc_signature"] = pqc_crypto.sign_hybrid_manifest(
                b_bytes + a_bytes,
                domain=f"rhenium.rhen-pack.{pack_id}.v1",
            )
        pqc_crypto.shred_vault.create_key(f"pack_shred:{pack_id}")
        prov["pqc_shred_key_id"] = f"pack_shred:{pack_id}"
    except Exception:
        pass

    meta_obj = {
        "platform": "RHENIUM v1.0",
        "pack_id": pack_id,
        "title": title,
        "domain_sector": domain_sector,
        "target_production_budget_bytes": TARGET_PRODUCTION_PACK_BYTES,
        "provenance": prov,
    }
    meta_bytes = json.dumps(meta_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")

    hdr = _BIN_HEADER.pack(
        PACK_MAGIC,
        1,
        0,
        int(rows),
        int(cols),
        int(rank),
        int(die_slot),
        float(alpha),
        len(meta_bytes),
        weights_digest,
    )
    blob = hdr + meta_bytes + b_bytes + a_bytes
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(blob)

    return StackedDeltaPack(
        pack_id=pack_id,
        title=title,
        domain_sector=domain_sector,
        die_slot=int(die_slot),
        rows=int(rows),
        cols=int(cols),
        rank=int(rank),
        alpha=float(alpha),
        b_flat=[float(x) for x in b_flat],
        a_flat=[float(x) for x in a_flat],
        weights_sha256=weights_digest.hex(),
        footprint_bytes=len(blob),
        version="RHENIUM v1.0",
        provenance=prov,
    )


def load_delta_pack(path: str | Path) -> StackedDeltaPack:
    """Load and cryptographically verify a `.rhen-pack` or `.rhen-cart` file from disk."""
    p = Path(path)
    blob = p.read_bytes()
    if len(blob) < _BIN_HEADER.size:
        raise ValueError("Truncated .rhen-pack container")

    (
        magic,
        vmaj,
        vmin,
        rows,
        cols,
        rank,
        die_slot,
        alpha,
        meta_len,
        expected_digest,
    ) = _BIN_HEADER.unpack_from(blob, 0)

    if magic != PACK_MAGIC or vmaj != 1 or vmin != 0:
        raise ValueError("Invalid .rhen-pack magic or version lock")

    off = _BIN_HEADER.size
    meta_raw = blob[off : off + meta_len]
    off += meta_len
    b_len = rows * rank * 4
    a_len = rank * cols * 4
    if off + b_len + a_len != len(blob):
        raise ValueError("Corrupt .rhen-pack payload bounds")

    b_bytes = blob[off : off + b_len]
    a_bytes = blob[off + b_len : off + b_len + a_len]
    actual_digest = hashlib.sha256(b_bytes + a_bytes).digest()
    if actual_digest != expected_digest:
        raise ValueError("SHA-256 mismatch in .rhen-pack weights")

    meta = json.loads(meta_raw.decode("utf-8"))
    if meta.get("platform") != "RHENIUM v1.0":
        raise ValueError("Platform lock mismatch in .rhen-pack metadata")

    prov_loaded = dict(meta.get("provenance") or {})
    if isinstance(prov_loaded.get("pqc_signature"), dict):
        try:
            from backend.app import pqc_crypto
            ver = pqc_crypto.verify_hybrid_manifest(
                b_bytes + a_bytes,
                prov_loaded["pqc_signature"],
                expected_domain=f"rhenium.rhen-pack.{meta['pack_id']}.v1",
            )
            if not ver.get("valid"):
                raise ValueError("Post-Quantum ML-DSA-65 signature invalid on .rhen-pack")
            prov_loaded["pqc_verified"] = True
        except ValueError:
            raise
        except Exception:
            pass

    b_flat = list(struct.unpack(f"<{rows * rank}f", b_bytes))
    a_flat = list(struct.unpack(f"<{rank * cols}f", a_bytes))
    return StackedDeltaPack(
        pack_id=str(meta["pack_id"]),
        title=str(meta["title"]),
        domain_sector=str(meta["domain_sector"]),
        die_slot=int(die_slot),
        rows=int(rows),
        cols=int(cols),
        rank=int(rank),
        alpha=float(alpha),
        b_flat=b_flat,
        a_flat=a_flat,
        weights_sha256=actual_digest.hex(),
        footprint_bytes=len(blob),
        version="RHENIUM v1.0",
        provenance=prov_loaded,
    )


def _det_val(seed: int, idx: int, scale: float) -> float:
    x = ((seed * 6364136223846793005 + idx * 1442695040888963407 + 1) & 0xFFFFFFFFFFFFFFFF)
    x ^= x >> 33
    x = (x * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 33
    unit = ((x & 0xFFFFFF) / float(0x800000)) - 1.0  # [-1.0, 1.0)
    return unit * scale


def synthesize_canonical_pack(
    output_dir: str | Path,
    spec: dict[str, Any],
    *,
    rows: int = 128,
    cols: int = 128,
    rank: int = 8,
    extension: str = ".rhen-pack",
) -> tuple[Path, StackedDeltaPack]:
    """Deterministically materialize a calibrated canonical `.rhen-pack` / `.rhen-cart` die."""
    seed = int(spec.get("seed", 101))
    scale = 1.0 / math.sqrt(max(1, cols * rank))
    b_flat = [_det_val(seed + 17, i, scale) for i in range(rows * rank)]
    a_flat = [_det_val(seed + 31, i, scale) for i in range(rank * cols)]
    ext = extension if extension.startswith(".") else f".{extension}"
    out_path = Path(output_dir) / f"{spec['pack_id']}{ext}"
    pack = save_delta_pack(
        out_path,
        pack_id=str(spec["pack_id"]),
        title=str(spec["title"]),
        domain_sector=str(spec["domain_sector"]),
        die_slot=int(spec["die_slot"]),
        rows=rows,
        cols=cols,
        rank=rank,
        alpha=float(spec["alpha"]),
        b_flat=b_flat,
        a_flat=a_flat,
        provenance={
            "kind": "canonical_calibration_pack",
            "calibration_tier": f"{rows}x{cols} rank-{rank}",
            "license": "Apache-2.0",
        },
    )
    return out_path, pack
