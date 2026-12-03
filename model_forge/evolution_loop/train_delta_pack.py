"""Apple MLX Local LoRA / QLoRA Trainer & Hard-Gated Evolutionary Accumulator (`RHENIUM v1.0`).

Every candidate evolutionary delta pack MUST pass BOTH gates before crystallizing into `.rhen-pack`:
  1. `build/rhen-verify` (< 1,500 LOC Zero-AI TCB): cryptographic Merkle + formal proof trace gate.
  2. `diff_gate`: differential non-regression check verifying strict target loss reduction AND
     non-regression on held-out anchor examples (preventing catastrophic forgetting).

Runtime honesty:
  - Uses live Apple Silicon `mlx` (`mx.array` + `mx.value_and_grad` on Metal GPU) when installed in
    the active interpreter OR via local system Python (`/opt/homebrew/bin/python3`) on macOS.
  - Falls back cleanly to deterministic pure-Python low-rank gradient optimization when `mlx` is absent
    (e.g., Linux CI), always reporting the exact backend executed.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

from model_forge.rhen_packer.packer import (
    build_and_verify_proof_bundle,
    dequantize_rhen_expert,
    read_rhen_expert,
)
from model_forge.vertical_stack.pack_format import StackedDeltaPack, save_delta_pack

_MLX_SUBPROCESS_SCRIPT = r"""
import json, math, sys
import mlx.core as mx

payload = json.loads(sys.stdin.read())
rows = int(payload["rows"])
cols = int(payload["cols"])
rank = int(payload["rank"])
alpha = float(payload["alpha"])
steps = int(payload["steps"])
lr = float(payload["lr"])

W_base = mx.array(payload["w_base"], dtype=mx.float32).reshape((rows, cols))
X = mx.array(payload["x_inputs"], dtype=mx.float32)   # [N, cols]
Y = mx.array(payload["y_targets"], dtype=mx.float32)  # [N, rows]

mx.random.seed(int(payload.get("seed", 42)))
A = mx.random.normal((rank, cols), dtype=mx.float32) * (1.0 / math.sqrt(max(1, cols)))
B = mx.zeros((rows, rank), dtype=mx.float32)

def loss_fn(b_mat, a_mat):
    w_eff = W_base + alpha * mx.matmul(b_mat, a_mat)
    preds = mx.matmul(X, mx.transpose(w_eff))
    diff = preds - Y
    return mx.mean(diff * diff)

initial_loss = float(loss_fn(B, A).item())
loss_and_grad = mx.value_and_grad(loss_fn, argnums=(0, 1))

for _ in range(steps):
    loss_val, (gb, ga) = loss_and_grad(B, A)
    B = B - lr * gb
    A = A - lr * ga
    mx.eval(B, A)

final_loss = float(loss_fn(B, A).item())
out = {
    "mlx_version": getattr(mx, "__version__", "installed"),
    "device": str(mx.default_device()),
    "initial_loss": initial_loss,
    "final_loss": final_loss,
    "b_flat": B.reshape((-1,)).tolist(),
    "a_flat": A.reshape((-1,)).tolist(),
}
sys.stdout.write(json.dumps(out))
"""


@dataclass
class EvolutionCandidateResult:
    accepted: bool
    rejection_reason: str
    runtime_backend: str
    mlx_device: str
    rhen_verify_passed: bool
    rhen_verify_exit_code: int
    diff_gate_passed: bool
    target_loss_before: float
    target_loss_after: float
    anchor_loss_before: float
    anchor_loss_after: float
    training_time_ms: float
    pack_path: str | None = None
    pack: StackedDeltaPack | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "rejection_reason": self.rejection_reason,
            "runtime_backend": self.runtime_backend,
            "mlx_device": self.mlx_device,
            "rhen_verify_passed": self.rhen_verify_passed,
            "rhen_verify_exit_code": self.rhen_verify_exit_code,
            "diff_gate_passed": self.diff_gate_passed,
            "target_loss_before": round(self.target_loss_before, 6),
            "target_loss_after": round(self.target_loss_after, 6),
            "anchor_loss_before": round(self.anchor_loss_before, 6),
            "anchor_loss_after": round(self.anchor_loss_after, 6),
            "training_time_ms": round(self.training_time_ms, 3),
            "pack_id": self.pack.pack_id if self.pack else None,
            "weights_sha256": self.pack.weights_sha256 if self.pack else None,
        }


def _find_mlx_python() -> str | None:
    if importlib.util.find_spec("mlx") is not None:
        return sys.executable
    candidates: list[str] = []
    for p in ("/opt/homebrew/bin/python3", "/usr/local/bin/python3", shutil.which("python3") or ""):
        if p and p not in candidates and Path(p).is_file():
            candidates.append(p)
    for py in candidates:
        try:
            proc = subprocess.run(
                [py, "-c", "import mlx.core as mx; print(getattr(mx, '__version__', 'ok'), mx.default_device())"],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return py
        except Exception:
            continue
    return None


def probe_mlx_backend() -> dict[str, Any]:
    """Honestly probe Apple Silicon MLX availability in-process or via local macOS Python."""
    py = _find_mlx_python()
    if py is None:
        return {
            "mlx_available": False,
            "mlx_lm_available": importlib.util.find_spec("mlx_lm") is not None,
            "backend": "deterministic_cpu_lora",
            "device": "cpu",
            "mlx_version": None,
        }
    try:
        proc = subprocess.run(
            [
                py,
                "-c",
                "import importlib.util, json, mlx.core as mx; "
                "print(json.dumps({'ver': getattr(mx, '__version__', 'installed'), "
                "'dev': str(mx.default_device()), "
                "'mlx_lm': importlib.util.find_spec('mlx_lm') is not None}))",
            ],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=True,
        )
        info = json.loads(proc.stdout.strip())
        return {
            "mlx_available": True,
            "mlx_lm_available": bool(info.get("mlx_lm", False)),
            "backend": f"apple_mlx_metal_gpu (MLX {info['ver']})",
            "device": str(info["dev"]),
            "mlx_version": str(info["ver"]),
        }
    except Exception:
        return {
            "mlx_available": False,
            "mlx_lm_available": False,
            "backend": "deterministic_cpu_lora",
            "device": "cpu",
            "mlx_version": None,
        }


def _mse_dataset(
    w_base: Sequence[float],
    rows: int,
    cols: int,
    b_flat: Sequence[float] | None,
    a_flat: Sequence[float] | None,
    rank: int,
    alpha: float,
    x_inputs: Sequence[Sequence[float]],
    y_targets: Sequence[Sequence[float]],
) -> float:
    if not x_inputs:
        return 0.0
    total_sq = 0.0
    total_elems = len(x_inputs) * rows
    for x, y_true in zip(x_inputs, y_targets):
        latent = [0.0] * rank
        if b_flat is not None and a_flat is not None:
            for k in range(rank):
                a_off = k * cols
                s = 0.0
                for c in range(cols):
                    s += a_flat[a_off + c] * x[c]
                latent[k] = s
        for r in range(rows):
            w_off = r * cols
            pred = 0.0
            for c in range(cols):
                pred += w_base[w_off + c] * x[c]
            if b_flat is not None and a_flat is not None:
                b_off = r * rank
                d = 0.0
                for k in range(rank):
                    d += b_flat[b_off + k] * latent[k]
                pred += alpha * d
            err = pred - y_true[r]
            total_sq += err * err
    return total_sq / max(1, total_elems)


def _train_lora_pure_python(
    w_base: Sequence[float],
    rows: int,
    cols: int,
    rank: int,
    alpha: float,
    x_inputs: Sequence[Sequence[float]],
    y_targets: Sequence[Sequence[float]],
    steps: int,
    lr: float,
    seed: int,
) -> tuple[list[float], list[float]]:
    scale = 1.0 / math.sqrt(max(1, cols))
    a_flat: list[float] = []
    for i in range(rank * cols):
        h = ((seed * 6364136223846793005 + i * 1442695040888963407 + 7) & 0xFFFFFFFFFFFFFFFF)
        h ^= h >> 33
        u = ((h & 0xFFFFFF) / float(0x800000)) - 1.0
        a_flat.append(u * scale)
    b_flat = [0.0] * (rows * rank)

    n_samples = max(1, len(x_inputs))
    inv_norm = 2.0 / float(n_samples * rows)

    # Precompute base residuals R_n = W_base @ x_n - y_n since W_base is strictly frozen!
    base_res: list[list[float]] = []
    for x, y_true in zip(x_inputs, y_targets):
        r_vec = [0.0] * rows
        for r in range(rows):
            off = r * cols
            acc = 0.0
            for c in range(cols):
                acc += w_base[off + c] * x[c]
            r_vec[r] = acc - y_true[r]
        base_res.append(r_vec)

    for _ in range(steps):
        grad_b = [0.0] * (rows * rank)
        grad_a = [0.0] * (rank * cols)

        for x, r_vec in zip(x_inputs, base_res):
            # z = A @ x  [rank]
            z = [0.0] * rank
            for k in range(rank):
                a_off = k * cols
                s = 0.0
                for c in range(cols):
                    s += a_flat[a_off + c] * x[c]
                z[k] = s

            # err_r = r_vec[r] + alpha * (B_r . z)
            err = [0.0] * rows
            for r in range(rows):
                b_off = r * rank
                d = 0.0
                for k in range(rank):
                    d += b_flat[b_off + k] * z[k]
                err[r] = r_vec[r] + alpha * d

            # grad_B += inv_norm * alpha * outer(err, z)
            # bt_err[k] = sum_r B[r, k] * err[r]
            bt_err = [0.0] * rank
            for r in range(rows):
                e_scaled = inv_norm * alpha * err[r]
                b_off = r * rank
                for k in range(rank):
                    grad_b[b_off + k] += e_scaled * z[k]
                    bt_err[k] += b_flat[b_off + k] * e_scaled

            # grad_A += outer(bt_err, x)
            for k in range(rank):
                a_off = k * cols
                bte = bt_err[k]
                for c in range(cols):
                    grad_a[a_off + c] += bte * x[c]

        for i in range(len(b_flat)):
            b_flat[i] -= lr * grad_b[i]
        for i in range(len(a_flat)):
            a_flat[i] -= lr * grad_a[i]

    return b_flat, a_flat


def train_and_gate_delta_pack(
    *,
    trunk_path: str | Path,
    output_pack_path: str | Path,
    pack_id: str,
    title: str,
    domain_sector: str,
    die_slot: int,
    x_inputs: Sequence[Sequence[float]],
    y_targets: Sequence[Sequence[float]],
    anchor_inputs: Sequence[Sequence[float]] | None = None,
    anchor_targets: Sequence[Sequence[float]] | None = None,
    rank: int = 8,
    alpha: float = 0.5,
    steps: int = 45,
    lr: float = 0.35,
    seed: int = 42,
    max_anchor_regression: float = 1e-3,
    proof_tamper_override: dict[str, Any] | None = None,
    injected_b_flat: Sequence[float] | None = None,
    injected_a_flat: Sequence[float] | None = None,
    workspace_root: Path | None = None,
) -> EvolutionCandidateResult:
    """Train a local LoRA delta die (`Apple MLX` GPU or deterministic CPU) and enforce BOTH
    `build/rhen-verify` and `diff_gate` before crystallizing `output_pack_path`."""
    t0 = time.perf_counter()
    trunk_p = Path(trunk_path)
    out_p = Path(output_pack_path)
    ws_root = workspace_root or Path(__file__).resolve().parents[2]

    q_ex = read_rhen_expert(trunk_p, expert_index=0)
    w_base = dequantize_rhen_expert(q_ex, include_refine=True, include_outliers=True)
    rows, cols = q_ex.rows, q_ex.cols

    anc_x = list(anchor_inputs or [])
    anc_y = list(anchor_targets or [])

    target_before = _mse_dataset(w_base, rows, cols, None, None, rank, alpha, x_inputs, y_targets)
    anchor_before = _mse_dataset(w_base, rows, cols, None, None, rank, alpha, anc_x, anc_y)

    # 1. Gate A: Zero-AI `rhen-verify` (< 1,500 LOC) check BEFORE allowing crystallization
    proof_tmp = out_p.parent / f"_evo_gate_{pack_id}.rhen-proof"
    proof_res = build_and_verify_proof_bundle(
        trunk_p,
        proof_tmp,
        tamper_override=proof_tamper_override,
        workspace_root=ws_root,
    )
    proof_tmp.unlink(missing_ok=True)
    rhen_verify_ok = bool(proof_res.get("overall_valid", False))
    rhen_verify_rc = int(proof_res.get("exit_code", -1))

    if not rhen_verify_ok:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return EvolutionCandidateResult(
            accepted=False,
            rejection_reason=f"rhen_verify_rejected:{proof_res.get('report', {}).get('failure_reason', 'invalid_proof')}",
            runtime_backend="aborted_at_rhen_verify_gate",
            mlx_device="none",
            rhen_verify_passed=False,
            rhen_verify_exit_code=rhen_verify_rc,
            diff_gate_passed=False,
            target_loss_before=target_before,
            target_loss_after=target_before,
            anchor_loss_before=anchor_before,
            anchor_loss_after=anchor_before,
            training_time_ms=elapsed_ms,
        )

    # 2. Local Apple MLX GPU or Deterministic CPU LoRA Calibration
    mlx_py = _find_mlx_python()
    runtime_backend = "deterministic_cpu_lora"
    mlx_device = "cpu"

    if injected_b_flat is not None and injected_a_flat is not None:
        b_flat = [float(v) for v in injected_b_flat]
        a_flat = [float(v) for v in injected_a_flat]
        runtime_backend = "injected_candidate_delta"
    elif mlx_py is not None:
        req_json = json.dumps({
            "rows": rows,
            "cols": cols,
            "rank": rank,
            "alpha": alpha,
            "steps": steps,
            "lr": lr,
            "seed": seed,
            "w_base": w_base,
            "x_inputs": [list(x) for x in x_inputs],
            "y_targets": [list(y) for y in y_targets],
        })
        proc = subprocess.run(
            [mlx_py, "-c", _MLX_SUBPROCESS_SCRIPT],
            input=req_json,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            mlx_out = json.loads(proc.stdout)
            b_flat = [float(v) for v in mlx_out["b_flat"]]
            a_flat = [float(v) for v in mlx_out["a_flat"]]
            runtime_backend = f"apple_mlx_metal_gpu (MLX {mlx_out['mlx_version']})"
            mlx_device = str(mlx_out["device"])
        else:
            b_flat, a_flat = _train_lora_pure_python(
                w_base, rows, cols, rank, alpha, x_inputs, y_targets, steps, lr, seed
            )
    else:
        b_flat, a_flat = _train_lora_pure_python(
            w_base, rows, cols, rank, alpha, x_inputs, y_targets, steps, lr, seed
        )

    # 3. Gate B: Differential Non-Regression Guard (`diff_gate`)
    target_after = _mse_dataset(w_base, rows, cols, b_flat, a_flat, rank, alpha, x_inputs, y_targets)
    anchor_after = _mse_dataset(w_base, rows, cols, b_flat, a_flat, rank, alpha, anc_x, anc_y)

    improved_target = target_after < target_before
    preserved_anchors = (anchor_after <= (anchor_before + max_anchor_regression)) if anc_x else True
    diff_gate_ok = bool(improved_target and preserved_anchors)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not diff_gate_ok:
        reason = "diff_gate_no_target_improvement" if not improved_target else "diff_gate_anchor_regression"
        return EvolutionCandidateResult(
            accepted=False,
            rejection_reason=reason,
            runtime_backend=runtime_backend,
            mlx_device=mlx_device,
            rhen_verify_passed=True,
            rhen_verify_exit_code=0,
            diff_gate_passed=False,
            target_loss_before=target_before,
            target_loss_after=target_after,
            anchor_loss_before=anchor_before,
            anchor_loss_after=anchor_after,
            training_time_ms=elapsed_ms,
        )

    # Both gates PASSED -> crystallize into a new verified `.rhen-pack` die!
    pack = save_delta_pack(
        out_p,
        pack_id=pack_id,
        title=title,
        domain_sector=domain_sector,
        die_slot=die_slot,
        rows=rows,
        cols=cols,
        rank=rank,
        alpha=alpha,
        b_flat=b_flat,
        a_flat=a_flat,
        provenance={
            "kind": "verified_evolutionary_pack",
            "runtime_backend": runtime_backend,
            "mlx_device": mlx_device,
            "rhen_verify_exit_code": 0,
            "target_loss_before": round(target_before, 6),
            "target_loss_after": round(target_after, 6),
            "anchor_loss_before": round(anchor_before, 6),
            "anchor_loss_after": round(anchor_after, 6),
        },
    )
    return EvolutionCandidateResult(
        accepted=True,
        rejection_reason="",
        runtime_backend=runtime_backend,
        mlx_device=mlx_device,
        rhen_verify_passed=True,
        rhen_verify_exit_code=0,
        diff_gate_passed=True,
        target_loss_before=target_before,
        target_loss_after=target_after,
        anchor_loss_before=anchor_before,
        anchor_loss_after=anchor_after,
        training_time_ms=elapsed_ms,
        pack_path=str(out_p),
        pack=pack,
    )
