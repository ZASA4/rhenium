"""End-to-end verification of Checkpoint G3: `RHENIUM-1` 3D Vertical Stacked Evolutionary Architecture.

Proves:
  1. `.safetensors` -> 16KB-aligned `.rhen` Die-0 trunk packing + standalone `build/rhen-verify` Merkle & proof check.
  2. Multi-pack vertical stacking (`Pack-01 + Pack-02` + `.rhen-cart` compatibility) & TSV dynamic stack routing.
  3. `rhen-verify` + `diff_gate` gated evolutionary accumulation via local Apple MLX (or deterministic CPU):
       - Accepts verified non-regressive LoRA trace and crystallizes `.rhen-pack`.
       - Rejects tampered proof bundle (`rhen-verify` non-zero exit).
       - Rejects regressive candidate (`diff_gate` anchor regression guard).
  4. 100% Provable Mathematical Unlearning (`0x00` zeroing + unlink + `memcmp == 0` base & stack parity, `0.0` drift).
  5. Standalone `edge_slicer` validation for `iPad Pro M5 13-inch` (`Edge-Pro`) and `iPhone 15 Pro Max` (`Pocket`),
     including strict Jetsam ceiling enforcement.
  6. Authenticated `/api/stack/*` FastAPI endpoints (401 unauth, 200 auth, zero internal path leakage).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from model_forge import load_family_profiles
from model_forge.edge_slicer import slice_standalone_edge_bundle
from model_forge.evolution_loop import train_and_gate_delta_pack
from model_forge.rhen_packer import (
    PAGE_ALIGNMENT_BYTES,
    build_and_verify_proof_bundle,
    pack_safetensors_to_rhen,
    save_safetensors_f32,
    verify_rhen_trunk,
)
from model_forge.vertical_stack import (
    CANONICAL_PACK_SPECS,
    VerticalModelStack,
    synthesize_canonical_pack,
)


def _make_sample_safetensors(path: Path, rows: int = 64, cols: int = 64) -> list[float]:
    flat: list[float] = []
    scale = 1.0 / math.sqrt(cols)
    for i in range(rows * cols):
        v = math.sin(i * 0.137) * scale
        if (i % 101) == 0:
            v *= 3.5  # Top-1% outlier structure
        flat.append(v)
    save_safetensors_f32(
        path,
        {"model.layers.0.mlp.down_proj.weight": (flat, (rows, cols))},
        metadata={"format": "pt", "license": "Apache-2.0", "family": "RHENIUM-1"},
    )
    return flat


def test_family_profiles_locked_to_v1_and_5_tiers() -> None:
    prof = load_family_profiles()
    assert prof["platform"] == "RHENIUM v1.0"
    tiers = prof["tiers"]
    assert set(tiers.keys()) == {"Core", "Reason", "Code", "Edge", "Router"}
    for tier in tiers.values():
        assert tier["version"] == "RHENIUM v1.0"
        assert tier["vocab_size"] == 152000


def test_end_to_end_rhen_packing_stacking_evolution_unlearning_and_edge_slicer(tmp_path: Path) -> None:
    rows, cols, rank = 64, 64, 8
    st_path = tmp_path / "weights.safetensors"
    _make_sample_safetensors(st_path, rows=rows, cols=cols)

    # 1. Pack .safetensors -> 16KB-aligned Die-0 .rhen trunk and verify via standalone build/rhen-verify
    trunk_path = tmp_path / "die0_trunk.rhen"
    summary = pack_safetensors_to_rhen(st_path, trunk_path, seal_readonly=True)
    assert summary.total_file_bytes >= PAGE_ALIGNMENT_BYTES
    assert (summary.total_file_bytes % PAGE_ALIGNMENT_BYTES) == 0

    ver = verify_rhen_trunk(trunk_path)
    assert ver["valid"] is True
    assert ver["expected_merkle_root"] == summary.merkle_root_hex

    proof_path = tmp_path / "die0.rhen-proof"
    proof_check = build_and_verify_proof_bundle(trunk_path, proof_path)
    assert proof_check["overall_valid"] is True
    assert proof_check["exit_code"] == 0

    # Snapshot pristine trunk bytes before any vertical packs exist
    pristine_trunk_bytes = trunk_path.read_bytes()

    # 2. Multi-pack vertical stacking (Pack-01 .rhen-pack + Pack-02 .rhen-cart) & TSV dynamic router
    packs_dir = tmp_path / "packs"
    p1_file, p1 = synthesize_canonical_pack(packs_dir, CANONICAL_PACK_SPECS[0], rows=rows, cols=cols, rank=rank, extension=".rhen-pack")
    p2_file, p2 = synthesize_canonical_pack(packs_dir, CANONICAL_PACK_SPECS[1], rows=rows, cols=cols, rank=rank, extension=".rhen-cart")
    p3_file, _p3 = synthesize_canonical_pack(packs_dir, CANONICAL_PACK_SPECS[2], rows=rows, cols=cols, rank=rank, extension=".rhen-pack")
    assert p1_file.is_file() and p2_file.is_file() and p3_file.is_file()

    stack = VerticalModelStack(trunk_path, packs_dir)
    w_base_only = stack.compose_effective_weights(pack_ids=[])

    assert stack.mount_pack(p1.pack_id) is True
    w_with_p1 = stack.compose_effective_weights()
    assert any(abs(a - b) > 1e-6 for a, b in zip(w_with_p1, w_base_only))

    assert stack.mount_pack(p2.pack_id) is True
    w_with_p1_p2 = stack.compose_effective_weights()
    assert any(abs(a - b) > 1e-6 for a, b in zip(w_with_p1_p2, w_with_p1))

    # Verify additive exactness: W(P1+P2) - W(P1) == W(P2) - W(base) within FP32 precision
    w_only_p2 = stack.compose_effective_weights(pack_ids=[p2.pack_id])
    for base_v, p1_v, p2_v, both_v in zip(w_base_only, w_with_p1, w_only_p2, w_with_p1_p2):
        assert abs((both_v - p1_v) - (p2_v - base_v)) < 1e-5

    # TSV Router checks: Arabic + Code prompt activates core + code + arabic, high uncertainty triggers P2/P3 stream
    route_ar_code = stack.route_for_prompt("اكتب كود Python لتحليل المصفوفات", whitebox_uncertainty=0.52)
    assert "pack-01-core-reasoning" in route_ar_code.active_pack_ids
    assert "pack-02-systems-code" in route_ar_code.active_pack_ids
    assert "pack-03-arabic-bilingual" in route_ar_code.active_pack_ids
    assert route_ar_code.stream_p2_p3_refinement is True
    assert route_ar_code.fits_m3_pro_18gb is True

    # 3. Hard-Gated Evolutionary Accumulation Loop (Apple MLX GPU or deterministic CPU)
    x_train: list[list[float]] = []
    y_train: list[list[float]] = []
    for s in range(4):
        xv = [0.0] * cols
        xv[s] = 1.0
        by = stack.forward_gemv(xv, pack_ids=[])
        yv = [val + 0.30 for val in by]
        x_train.append(xv)
        y_train.append(yv)

    anchor_x: list[list[float]] = []
    anchor_y: list[list[float]] = []
    for a in range(8, 12):
        av = [0.0] * cols
        av[a] = 1.0
        anchor_x.append(av)
        anchor_y.append(stack.forward_gemv(av, pack_ids=[]))

    # 3a) Verified candidate MUST pass both `rhen-verify` and `diff_gate` and crystallize
    evo_pack_path = packs_dir / "v1.0-pack-5.rhen-pack"
    evo_ok = train_and_gate_delta_pack(
        trunk_path=trunk_path,
        output_pack_path=evo_pack_path,
        pack_id="v1.0-pack-5",
        title="Pack-05: Verified Evolution",
        domain_sector="systems_code",
        die_slot=5,
        x_inputs=x_train,
        y_targets=y_train,
        anchor_inputs=anchor_x,
        anchor_targets=anchor_y,
        rank=rank,
        alpha=0.5,
        steps=45,
        lr=0.45,
        max_anchor_regression=5e-3,
    )
    assert evo_ok.accepted is True
    assert evo_ok.rhen_verify_passed is True and evo_ok.rhen_verify_exit_code == 0
    assert evo_ok.diff_gate_passed is True
    assert evo_ok.target_loss_after < evo_ok.target_loss_before
    assert evo_pack_path.is_file()

    # 3b) Tampered proof candidate MUST be rejected by `rhen-verify` BEFORE writing disk
    tampered_pack_path = packs_dir / "v1.0-pack-tampered.rhen-pack"
    evo_bad_proof = train_and_gate_delta_pack(
        trunk_path=trunk_path,
        output_pack_path=tampered_pack_path,
        pack_id="v1.0-pack-tampered",
        title="Tampered Candidate",
        domain_sector="systems_code",
        die_slot=6,
        x_inputs=x_train,
        y_targets=y_train,
        proof_tamper_override={
            "egraph_steps": [{"rule": "mul_zero_r", "before": "(+ (* x 1) 0)", "after": "x"}]
        },
    )
    assert evo_bad_proof.accepted is False
    assert evo_bad_proof.rhen_verify_passed is False
    assert evo_bad_proof.rhen_verify_exit_code != 0
    assert not tampered_pack_path.exists()

    # 3c) Catastrophically regressive candidate MUST be rejected by `diff_gate`
    regressive_pack_path = packs_dir / "v1.0-pack-regressive.rhen-pack"
    bad_b = [2.5] * (rows * rank)
    bad_a = [2.5] * (rank * cols)
    evo_regressive = train_and_gate_delta_pack(
        trunk_path=trunk_path,
        output_pack_path=regressive_pack_path,
        pack_id="v1.0-pack-regressive",
        title="Regressive Candidate",
        domain_sector="systems_code",
        die_slot=7,
        x_inputs=x_train,
        y_targets=y_train,
        anchor_inputs=anchor_x,
        anchor_targets=anchor_y,
        injected_b_flat=bad_b,
        injected_a_flat=bad_a,
        max_anchor_regression=1e-3,
    )
    assert evo_regressive.accepted is False
    assert evo_regressive.diff_gate_passed is False
    assert not regressive_pack_path.exists()

    # 4. 100% Provable Mathematical Unlearning (`memcmp == 0`, `0.0` drift, `VERIFIED_DELETED`)
    stack.register_pack_file(evo_pack_path, mount=True)
    weights_before_evo = list(w_with_p1_p2)  # stack state when only Pack-01 + Pack-02 were mounted
    unlearn_evo = stack.unlearn_pack(
        "v1.0-pack-5",
        baseline_trunk_bytes=pristine_trunk_bytes,
        baseline_weights_without_pack=weights_before_evo,
    )
    assert unlearn_evo["status"] == "VERIFIED_DELETED"
    assert unlearn_evo["zero_wipe_verified"] is True
    assert unlearn_evo["file_unlinked"] is True
    assert unlearn_evo["trunk_memcmp_zero"] is True
    assert unlearn_evo["weights_memcmp_zero"] is True
    assert unlearn_evo["max_abs_drift"] == 0.0
    assert unlearn_evo["rhen_verify_exit_code"] == 0
    assert not evo_pack_path.exists()

    # Unlearn Pack-02 as well -> stack returns bit-identically to Pack-01 only; unlearn Pack-01 -> exact Die-0 base!
    unlearn_p2 = stack.unlearn_pack(
        p2.pack_id,
        baseline_trunk_bytes=pristine_trunk_bytes,
        baseline_weights_without_pack=w_with_p1,
    )
    assert unlearn_p2["status"] == "VERIFIED_DELETED" and unlearn_p2["max_abs_drift"] == 0.0

    unlearn_p1 = stack.unlearn_pack(
        p1.pack_id,
        baseline_trunk_bytes=pristine_trunk_bytes,
        baseline_weights_without_pack=w_base_only,
    )
    assert unlearn_p1["status"] == "VERIFIED_DELETED"
    assert unlearn_p1["trunk_memcmp_zero"] is True
    assert unlearn_p1["weights_memcmp_zero"] is True
    assert unlearn_p1["max_abs_drift"] == 0.0
    assert trunk_path.read_bytes() == pristine_trunk_bytes  # 100% bit-identical (`memcmp == 0`)

    # 5. Standalone Edge Slicer (`Edge-Pro` iPad Pro M5 13-inch & `Pocket` iPhone 15 Pro Max)
    edge_out = tmp_path / "edge_bundles"
    edge_pro = slice_standalone_edge_bundle(
        target_key="edge_pro",
        trunk_path=trunk_path,
        pack_paths=[p3_file],
        output_dir=edge_out,
        declared_trunk_resident_mb=2600.0,
    )
    assert edge_pro.edition == "RHENIUM v1.0 Edge-Pro"
    assert edge_pro.jetsam_safe is True
    assert edge_pro.estimated_peak_ram_mb <= 5632.0
    manifest_pro = json.loads(Path(edge_pro.manifest_path).read_text(encoding="utf-8"))
    assert manifest_pro["zero_cables"] is True and manifest_pro["zero_multi_device_linking"] is True

    pocket = slice_standalone_edge_bundle(
        target_key="pocket",
        trunk_path=trunk_path,
        pack_paths=[p3_file],
        output_dir=edge_out,
        declared_trunk_resident_mb=460.0,
    )
    assert pocket.edition == "RHENIUM v1.0 Pocket"
    assert pocket.jetsam_safe is True
    assert pocket.estimated_peak_ram_mb <= 2560.0

    # Oversize memory footprint MUST be rejected by Jetsam guard
    with pytest.raises(ValueError, match="Jetsam ceiling"):
        slice_standalone_edge_bundle(
            target_key="pocket",
            trunk_path=trunk_path,
            pack_paths=[p3_file],
            output_dir=edge_out,
            declared_trunk_resident_mb=2400.0,
        )


def test_backend_stack_endpoints_authenticated_and_zero_path_leaks(client, anon) -> None:
    # Unauthenticated requests must be rejected 401
    assert anon.get("/api/stack/status").status_code == 401
    assert anon.post("/api/stack/unlearn", json={"pack_id": "pack-04-formal-math"}).status_code == 401

    st_resp = client.get("/api/stack/status")
    assert st_resp.status_code == 200
    body_text = st_resp.text
    assert "/Users/" not in body_text and "rhen_core/" not in body_text
    st = st_resp.json()
    assert st["platform"] == "RHENIUM v1.0"
    assert st["die0_trunk"]["merkle_valid"] is True
    assert st["verifier_gate"]["overall_valid"] is True

    packs_resp = client.get("/api/stack/packs")
    assert packs_resp.status_code == 200
    assert len(packs_resp.json()["packs"]) >= 4

    mount_resp = client.post("/api/stack/mount", json={"pack_id": "pack-04-formal-math", "mounted": True})
    assert mount_resp.status_code == 200 and mount_resp.json()["mounted"] is True

    evo_resp = client.post("/api/stack/evolve/dry-run", json={"domain_sector": "systems_code"})
    assert evo_resp.status_code == 200
    evo_json = evo_resp.json()
    assert evo_json["accepted"] is True
    assert evo_json["rhen_verify_passed"] is True
    assert evo_json["diff_gate_passed"] is True

    unlearn_resp = client.post("/api/stack/unlearn", json={"pack_id": evo_json["pack_id"]})
    assert unlearn_resp.status_code == 200
    ul = unlearn_resp.json()
    assert ul["status"] == "VERIFIED_DELETED"
    assert ul["trunk_memcmp_zero"] is True
    assert ul["max_abs_drift"] == 0.0
