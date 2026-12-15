"""Isolated Apple Silicon MLX LTX-2.3 Q4 (distilled-1.1) Video DiT Worker.

Executed exclusively by `~/Library/Application Support/Rhenium/engines/ltx-2-mlx/.venv/bin/python`
with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Generates all video shots sequentially in a
single process using `--low-ram` (`low_ram_streaming=True`) and exits immediately so macOS XNU
reclaims 100% of Metal GPU pages.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _snap_8k_plus_1(n_frames: int) -> int:
    n = max(17, min(97, int(n_frames)))
    return ((n - 1) // 8) * 8 + 1


def _plan_distilled_segments(duration_sec: float, fps: int, *, temporal_interp_factor: int = 2) -> list[int]:
    """Plans 1 or 2 fast distilled 8k+1 segments tuned for <=60s Apple Silicon synthesis + 2x temporal interpolation."""
    factor = max(1, min(3, int(temporal_interp_factor)))
    effective_dit_fps = max(8, round(max(16, min(30, int(fps))) / factor))
    total_target = max(17, round(float(duration_sec) * effective_dit_fps))
    if total_target <= 65:
        return [_snap_8k_plus_1(min(65, max(25, total_target)))]
    per_seg = _snap_8k_plus_1(min(57, max(25, round(total_target / 2.0))))
    return [per_seg, per_seg]


def _apply_metal_limits(ram_limit_gb: float = 11.5, cache_limit_gb: float = 1.5) -> None:
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import mlx.core as mx  # type: ignore

        metal = getattr(mx, "metal", None)
        if metal is not None:
            if hasattr(metal, "set_memory_limit"):
                metal.set_memory_limit(int(ram_limit_gb * (1024**3)))
            if hasattr(metal, "set_cache_limit"):
                metal.set_cache_limit(int(cache_limit_gb * (1024**3)))


def _extract_last_frame(mp4_path: Path, out_png: Path, ffmpeg_bin: str) -> Path:
    proc = subprocess.run(
        [ffmpeg_bin, "-y", "-sseof", "-0.1", "-i", str(mp4_path), "-frames:v", "1", str(out_png)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not out_png.is_file():
        raise RuntimeError(f"Failed extracting trailing frame from {mp4_path}: {(proc.stderr or '')[-200:]}")
    return out_png


def _clear_mlx() -> None:
    import contextlib

    gc.collect()
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import mlx.core as mx  # type: ignore

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()


def main(argv: list[str] | None = None) -> int:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("MLX_USE_DEFAULT_DEVICE", "gpu")

    parser = argparse.ArgumentParser(description="RHENIUM Isolated LTX-2.3 Q4 MLX Worker")
    parser.add_argument("--batch-json", required=True)
    args = parser.parse_args(argv)

    manifest = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
    model_dir = Path(manifest["weights_path"]).resolve()
    gemma_dir = Path(manifest["gemma_path"]).resolve()
    result_path = Path(manifest["result_path"])
    ffmpeg_bin = str(manifest.get("ffmpeg_bin") or "ffmpeg")
    tasks: list[dict[str, Any]] = list(manifest.get("tasks") or [])

    required_files = (
        model_dir / "transformer-distilled-1.1.safetensors",
        model_dir / "connector.safetensors",
        model_dir / "vae_decoder.safetensors",
        model_dir / "vae_encoder.safetensors",
    )
    for req in required_files:
        if not req.is_file():
            raise FileNotFoundError(f"Missing required local LTX-2.3 checkpoint file: {req}")
    if not gemma_dir.is_dir() or not (gemma_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing local Gemma-3-12B encoder directory: {gemma_dir}")

    from ltx_pipelines_mlx.distilled import DistilledPipeline  # type: ignore
    from ltx_pipelines_mlx.utils.args import image_conditioning_input  # type: ignore

    _apply_metal_limits(
        float(manifest.get("metal_memory_limit_gb") or 11.5),
        float(manifest.get("metal_cache_limit_gb") or 1.5),
    )

    t_load = time.perf_counter()
    pipe = DistilledPipeline(
        model_dir=str(model_dir),
        gemma_model_id=str(gemma_dir),
        low_memory=True,
        low_ram_streaming=True,
    )
    pipe.verbose = False
    pipe.generate_audio = False
    with contextlib.suppress(ImportError, RuntimeError, AttributeError):
        import mlx.core as mx  # type: ignore

        if hasattr(mx, "compile") and hasattr(pipe, "transformer") and callable(pipe.transformer):
            pipe.transformer = mx.compile(pipe.transformer)
    load_s = round(time.perf_counter() - t_load, 3)

    gen_sig = inspect.signature(pipe.generate_and_save)
    gen_params = set(gen_sig.parameters.keys())
    accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in gen_sig.parameters.values())
    interp_factor = int(manifest.get("temporal_interp_factor") or 2)
    distilled_steps = max(4, min(10, int(manifest.get("distilled_steps") or 8)))

    results: list[dict[str, Any]] = []
    try:
        for idx, task in enumerate(tasks):
            t0 = time.perf_counter()
            dit_w = max(384, ((int(task.get("dit_width", 768)) + 31) // 32) * 32)
            dit_h = max(384, ((int(task.get("dit_height", 448)) + 31) // 32) * 32)
            fps = max(16, min(30, int(task.get("fps", 24))))
            dur_s = max(1.8, float(task.get("duration_sec", 4.0)))
            seed = int(task.get("seed", 42)) & 0x7FFFFFFF
            prompt = str(task["prompt"])
            keyframe_path = Path(task["keyframe_path"])
            if not keyframe_path.is_file():
                raise FileNotFoundError(f"Hero keyframe missing for shot {idx}: {keyframe_path}")

            seg_frames_list = _plan_distilled_segments(dur_s, fps, temporal_interp_factor=interp_factor)
            raw_seg_dir = Path(task["raw_seg_dir"])
            raw_seg_dir.mkdir(parents=True, exist_ok=True)
            seg_mp4s: list[str] = []
            anchor_path = keyframe_path

            with tempfile.TemporaryDirectory(prefix="rhen_ltx23_chain_") as chain_tmp:
                for seg_i, n_frames in enumerate(seg_frames_list):
                    seg_out = raw_seg_dir / f"shot_{idx:03d}_seg_{seg_i:02d}.mp4"
                    if seg_i == 0:
                        seg_strength = float(task.get("image_strength", 0.85))
                        cond = [image_conditioning_input(str(anchor_path), 0, seg_strength, "auto")]
                    else:
                        cond = [image_conditioning_input(str(anchor_path), 0, 0.90, "auto", crf=0)]
                    call_kw: dict[str, Any] = {
                        "prompt": prompt,
                        "output_path": str(seg_out),
                        "height": dit_h,
                        "width": dit_w,
                        "num_frames": n_frames,
                        "frame_rate": float(max(12, round(fps / max(1, interp_factor)))),
                        "seed": (seed + seg_i * 997) & 0x7FFFFFFF,
                        "images": cond,
                        "generated_keyframes": 0,
                    }
                    if accepts_kwargs or "num_inference_steps" in gen_params:
                        call_kw["num_inference_steps"] = distilled_steps
                    if accepts_kwargs or "guidance_scale" in gen_params:
                        call_kw["guidance_scale"] = 1.0
                    pipe.generate_and_save(**call_kw)
                    _clear_mlx()
                    if not seg_out.is_file() or seg_out.stat().st_size < 1024:
                        raise RuntimeError(f"LTX-2.3 Q4 produced empty segment output: {seg_out}")
                    seg_mp4s.append(str(seg_out))
                    if seg_i + 1 < len(seg_frames_list):
                        anchor_path = _extract_last_frame(
                            seg_out,
                            Path(chain_tmp) / f"trail_{idx}_{seg_i}.png",
                            ffmpeg_bin,
                        )

            elapsed_s = round(time.perf_counter() - t0, 3)
            row = {
                "index": idx,
                "shot_index": int(task.get("shot_index", idx)),
                "raw_segment_mp4s": seg_mp4s,
                "native_width": dit_w,
                "native_height": dit_h,
                "fps": fps,
                "planned_frames": seg_frames_list,
                "checkpoint_file": "transformer-distilled-1.1.safetensors",
                "active_engine": "ltx_2_3_mlx_q4",
                "model_load_s": load_s if idx == 0 else 0.0,
                "elapsed_s": elapsed_s,
            }
            results.append(row)
            print(
                "PROGRESS_JSON:" + json.dumps({"done": idx + 1, "total": len(tasks), "shot_index": row["shot_index"]}),
                flush=True,
            )
    finally:
        del pipe
        _clear_mlx()

    result_path.write_text(json.dumps({"results": results}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
