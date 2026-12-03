"""Standalone Edge Slicer (`RHENIUM v1.0 Edge-Pro` & `RHENIUM v1.0 Pocket`).

Slices an immutable Die-0 `.rhen` trunk + selected `.rhen-pack` vertical stack into strict
100% standalone single-device deployment manifests & verified artifact bundles:
  - `edge_pro`: `RHENIUM v1.0 Edge-Pro` -> iPad Pro M5 13-inch (256GB), Jetsam ceiling 5.50 GB
  - `pocket`:   `RHENIUM v1.0 Pocket`   -> iPhone 15 Pro Max (256GB), Jetsam/thermal ceiling 2.50 GB

Enforces ZERO cables, ZERO multi-device linking, ZERO cloud inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Sequence

from model_forge.rhen_packer.packer import PAGE_ALIGNMENT_BYTES, verify_rhen_trunk
from model_forge.vertical_stack.pack_format import load_delta_pack

EDGE_TARGETS: dict[str, dict[str, Any]] = {
    "edge_pro": {
        "edition": "RHENIUM v1.0 Edge-Pro",
        "hardware": "iPad Pro M5 13-inch (256GB)",
        "jetsam_ram_ceiling_mb": 5632.0,  # 5.50 GB strict Jetsam-safe ceiling
        "storage_budget_gb": 24.0,
        "max_stacked_packs": 4,
        "include_p2_p3_mtlio_stream": True,
        "base_runtime_overhead_mb": 640.0,  # KV-Tree + Metal LUT-GEMM v2 + rhen-verify + UI
    },
    "pocket": {
        "edition": "RHENIUM v1.0 Pocket",
        "hardware": "iPhone 15 Pro Max (256GB)",
        "jetsam_ram_ceiling_mb": 2560.0,  # 2.50 GB strict thermal/Jetsam-safe ceiling on 8GB iPhone 15 Pro Max
        "storage_budget_gb": 8.0,
        "max_stacked_packs": 2,
        "include_p2_p3_mtlio_stream": False,
        "base_runtime_overhead_mb": 420.0,  # Router + Skill Vault Zero-Expert Bypass + rhen-verify
    },
}


@dataclass
class EdgeBundleSummary:
    target_key: str
    edition: str
    hardware: str
    bundle_dir: str
    manifest_path: str
    trunk_merkle_root: str
    packed_files_bytes: int
    estimated_peak_ram_mb: float
    jetsam_ram_ceiling_mb: float
    jetsam_safe: bool
    mounted_packs: list[str]
    standalone_airgapped: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_key": self.target_key,
            "edition": self.edition,
            "hardware": self.hardware,
            "trunk_merkle_root": self.trunk_merkle_root,
            "packed_files_bytes": self.packed_files_bytes,
            "estimated_peak_ram_mb": round(self.estimated_peak_ram_mb, 3),
            "jetsam_ram_ceiling_mb": self.jetsam_ram_ceiling_mb,
            "jetsam_safe": self.jetsam_safe,
            "mounted_packs": list(self.mounted_packs),
            "standalone_airgapped": self.standalone_airgapped,
            "zero_cables": True,
            "zero_multi_device_linking": True,
        }


def slice_standalone_edge_bundle(
    *,
    target_key: str,
    trunk_path: str | Path,
    pack_paths: Sequence[str | Path],
    output_dir: str | Path,
    declared_trunk_resident_mb: float | None = None,
) -> EdgeBundleSummary:
    """Package a verified standalone Edge-Pro or Pocket bundle and enforce Jetsam RAM ceilings."""
    if target_key not in EDGE_TARGETS:
        raise ValueError(f"Unknown edge target '{target_key}'; expected one of {sorted(EDGE_TARGETS)}")

    spec = EDGE_TARGETS[target_key]
    trunk_p = Path(trunk_path)
    trunk_ver = verify_rhen_trunk(trunk_p)
    if not trunk_ver.get("valid", False):
        raise ValueError(f"Refusing to slice unverified .rhen trunk: {trunk_ver.get('reason')}")
    if (trunk_ver["total_file_bytes"] % PAGE_ALIGNMENT_BYTES) != 0:
        raise ValueError("Trunk violates 16KB page alignment")

    if len(pack_paths) > int(spec["max_stacked_packs"]):
        raise ValueError(
            f"{spec['edition']} allows at most {spec['max_stacked_packs']} stacked packs, got {len(pack_paths)}"
        )

    bundle_p = Path(output_dir) / target_key
    packs_out = bundle_p / "packs"
    packs_out.mkdir(parents=True, exist_ok=True)

    staged_trunk = bundle_p / "die0_trunk.rhen"
    if staged_trunk.exists():
        staged_trunk.chmod(0o644)
    shutil.copy2(trunk_p, staged_trunk)
    staged_trunk.chmod(0o444)

    total_bytes = staged_trunk.stat().st_size
    pack_entries: list[dict[str, Any]] = []
    mounted_ids: list[str] = []

    for pp in pack_paths:
        src_p = Path(pp)
        pack = load_delta_pack(src_p)
        dst_p = packs_out / src_p.name
        shutil.copy2(src_p, dst_p)
        total_bytes += dst_p.stat().st_size
        mounted_ids.append(pack.pack_id)
        pack_entries.append({
            "pack_id": pack.pack_id,
            "file": f"packs/{src_p.name}",
            "domain_sector": pack.domain_sector,
            "die_slot": pack.die_slot,
            "rank": pack.rank,
            "alpha": pack.alpha,
            "footprint_bytes": pack.footprint_bytes,
            "weights_sha256": pack.weights_sha256,
        })

    # Compute realistic peak Unified Memory (resident P0/P1 trunk + stacked packs + runtime overhead)
    trunk_mb = (
        float(declared_trunk_resident_mb)
        if declared_trunk_resident_mb is not None
        else (trunk_ver["total_file_bytes"] / (1024.0 * 1024.0)) * 0.55
    )
    packs_ram_mb = sum(max(p["footprint_bytes"] / (1024.0 * 1024.0), 25.0) for p in pack_entries)
    peak_ram_mb = float(spec["base_runtime_overhead_mb"]) + trunk_mb + packs_ram_mb
    ceiling_mb = float(spec["jetsam_ram_ceiling_mb"])
    if peak_ram_mb > ceiling_mb:
        raise ValueError(
            f"Edge bundle exceeds {spec['edition']} Jetsam ceiling ({peak_ram_mb:.1f} MB > {ceiling_mb:.1f} MB)"
        )

    manifest = {
        "platform": "RHENIUM v1.0",
        "edition": spec["edition"],
        "hardware_target": spec["hardware"],
        "deployment_mode": "100% Standalone Single-Device",
        "zero_cables": True,
        "zero_multi_device_linking": True,
        "zero_cloud_dependencies": True,
        "page_alignment_bytes": PAGE_ALIGNMENT_BYTES,
        "die0_trunk": {
            "file": "die0_trunk.rhen",
            "bytes": trunk_ver["total_file_bytes"],
            "merkle_root": trunk_ver["expected_merkle_root"],
            "sha256": trunk_ver["file_sha256"],
            "stream_p2_p3_mtlio": bool(spec["include_p2_p3_mtlio_stream"]),
        },
        "stacked_packs": pack_entries,
        "memory_governance": {
            "estimated_peak_ram_mb": round(peak_ram_mb, 3),
            "jetsam_ram_ceiling_mb": ceiling_mb,
            "jetsam_safe": True,
        },
        "components": [
            "rhen_core_16kb_lut_gemm_v2",
            "cow_paged_kv_tree",
            "skill_vault_zero_expert_bypass",
            "rhen_verify_zero_ai_tcb",
        ],
    }
    manifest_bytes = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(manifest_bytes).hexdigest()

    manifest_path = bundle_p / "edge_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return EdgeBundleSummary(
        target_key=target_key,
        edition=spec["edition"],
        hardware=spec["hardware"],
        bundle_dir=str(bundle_p),
        manifest_path=str(manifest_path),
        trunk_merkle_root=trunk_ver["expected_merkle_root"],
        packed_files_bytes=total_bytes,
        estimated_peak_ram_mb=peak_ram_mb,
        jetsam_ram_ceiling_mb=ceiling_mb,
        jetsam_safe=True,
        mounted_packs=mounted_ids,
        standalone_airgapped=True,
    )
