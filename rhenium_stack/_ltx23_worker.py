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
    n = max(17, min(49, int(n_frames)))
    return ((n - 1) // 8) * 8 + 1


def _plan_distilled_segments(
    duration_sec: float,
    fps: int,
    *,
    temporal_interp_factor: int = 2,
    allow_chaining: bool = False,
    max_frames: int = 33,
) -> list[int]:
    """Plans a single fast distilled 8k+1 segment (25-33 frames) tuned for 60-120s Apple Silicon SLA."""
    if not allow_chaining:
        n_frames = 33 if (float(duration_sec) >= 6.5 and int(max_frames) >= 33) else 25
        return [_snap_8k_plus_1(min(int(max_frames), n_frames))]
    factor = max(1, min(3, int(temporal_interp_factor)))
    effective_dit_fps = max(8, round(max(16, min(30, int(fps))) / factor))
    total_target = max(17, round(float(duration_sec) * effective_dit_fps))
    if total_target <= 49:
        return [_snap_8k_plus_1(min(49, max(25, total_target)))]
    per_seg = _snap_8k_plus_1(min(49, max(25, round(total_target / 2.0))))
    return [per_seg, per_seg]


def _thermal_cooldown_step() -> str:
    """Queries live macOS Darwin thermal pressure & pauses 150ms/400ms + clears Metal cache if hot."""
    if os.environ.get("RHENIUM_HEADLESS") == "1" or sys.platform != "darwin":
        return "nominal"
    with contextlib.suppress(OSError, AttributeError, ValueError):
        import ctypes
        import ctypes.util

        lib = ctypes.CDLL(ctypes.util.find_library("System") or "/usr/lib/libSystem.B.dylib")
        token = ctypes.c_int(0)
        if lib.notify_register_check(b"com.apple.system.thermalpressurelevel", ctypes.byref(token)) != 0:
            return "nominal"
        try:
            state = ctypes.c_uint64(0)
            if lib.notify_get_state(token, ctypes.byref(state)) == 0:
                raw = int(state.value)
                if raw >= 30 or raw == 3:
                    _clear_mlx()
                    time.sleep(0.40)
                    return "critical"
                if raw >= 20 or raw == 2:
                    _clear_mlx()
                    time.sleep(0.40)
                    return "serious"
                if raw >= 10 or raw == 1:
                    time.sleep(0.15)
                    return "fair"
        finally:
            with contextlib.suppress(Exception):
                lib.notify_cancel(token)
    return "nominal"



def _load_nag_config_cls():
    """Safely locates NAGConfig inside ltx_pipelines_mlx/ltx_core_mlx without importing CLI entrypoints."""
    import importlib
    from pathlib import Path as _P

    try:
        import ltx_pipelines_mlx as _lpm
    except ImportError:
        return None
    base = _P(_lpm.__file__).parent
    for pkg_root in (base, base.parent / "ltx_core_mlx"):
        if not pkg_root.is_dir():
            continue
        for py_f in pkg_root.rglob("*.py"):
            try:
                txt = py_f.read_text(errors="ignore")
            except OSError:
                continue
            if "class NAGConfig" in txt:
                rel = py_f.relative_to(pkg_root.parent).with_suffix("")
                try:
                    mod = importlib.import_module(".".join(rel.parts))
                    cls = getattr(mod, "NAGConfig", None)
                    if cls is not None:
                        return cls
                except (ImportError, AttributeError):
                    continue
    return None


def _fit_keyframe_lossless(src_path: str, width: int, height: int) -> str:
    """Center-fits keyframe to exact target 64-multiple dimensions so I2V never stretches aspect ratio."""
    from pathlib import Path as _P

    from PIL import Image as _Img
    from PIL import ImageOps as _ImgOps

    src = _P(src_path)
    if not src.is_file():
        return src_path
    dst = src.with_name(f"{src.stem}_fit_{width}x{height}.png")
    with _Img.open(src) as im:
        _ImgOps.fit(im.convert("RGB"), (int(width), int(height)), method=_Img.Resampling.LANCZOS).save(dst, format="PNG")
    return str(dst)



def _read_macos_thermal_level() -> int:
    """Reads Apple Silicon NSProcessInfo.thermalState (0=nominal, 1=fair, 2=serious, 3=critical) with zero subprocess cost."""
    try:
        from Foundation import NSProcessInfo  # type: ignore

        return int(NSProcessInfo.processInfo().thermalState())
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, OSError):
        return 0


def _adaptive_thermal_breathe(last_pass_s: float = 0.0) -> float:
    """Dumps GPU memory and gives the M3 Pro heatsink adaptive breathing room before fans ramp to high RPM."""
    import gc

    _clear_mlx()
    gc.collect()
    level = _read_macos_thermal_level()
    if level >= 2:
        delay = 14.0
    elif level == 1:
        delay = 7.5
    elif last_pass_s >= 65.0:
        delay = 4.5
    else:
        delay = 3.0
    time.sleep(delay)
    return delay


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
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"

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
        min(9.5, float(manifest.get("metal_memory_limit_gb") or 9.5)),
        min(0.5, float(manifest.get("metal_cache_limit_gb") or 0.5)),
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
    interp_factor = max(1, min(3, int(manifest.get("temporal_interp_factor") or 1)))
    allow_chaining = bool(manifest.get("allow_chaining", False))
    budget_target_s = max(600.0, float(manifest.get("budget_target_s") or 600.0))
    active_steps = max(6, min(8, int(manifest.get("distilled_steps") or 8)))
    stepdown_grid: tuple[int, int] | None = None
    max_frames_cap = 97
    nag_cls = _load_nag_config_cls()

    batch_t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    try:
        for idx, task in enumerate(tasks):
            t0 = time.perf_counter()
            if stepdown_grid is not None:
                dit_w = max(256, ((int(stepdown_grid[0]) + 31) // 64) * 64)
                dit_h = max(256, ((int(stepdown_grid[1]) + 31) // 64) * 64)
            else:
                dit_w = max(256, ((int(task.get("dit_width", 640)) + 31) // 64) * 64)
                dit_h = max(256, ((int(task.get("dit_height", 384)) + 31) // 64) * 64)
            fps = max(16, min(30, int(task.get("fps", 24))))
            dur_s = max(1.8, float(task.get("duration_sec", 4.0)))
            seed = int(task.get("seed", 42)) & 0x7FFFFFFF
            prompt = str(task["prompt"])
            use_i2v = bool(task.get("use_i2v", False))
            raw_kf = str(task.get("keyframe_path") or "").strip()
            keyframe_path = Path(raw_kf) if raw_kf else None
            if use_i2v and (keyframe_path is None or not keyframe_path.is_file()):
                raise FileNotFoundError(f"Hero keyframe missing for I2V shot {idx}: {keyframe_path}")

            raw_sub_shots = task.get("sub_shots")
            cutaway_mode = isinstance(raw_sub_shots, list) and len(raw_sub_shots) >= 1
            if cutaway_mode:
                sub_plan: list[tuple[int, str]] = []
                for ss in raw_sub_shots:
                    rf = min(max_frames_cap, max(25, int(ss.get("num_frames") or 57)))
                    rf = 1 + max(3, min(12, round((rf - 1) / 8))) * 8
                    sub_plan.append((rf, str(ss.get("prompt") or prompt)))
            else:
                req_frames = min(max_frames_cap, max(25, int(task.get("num_frames") or 49)))
                req_frames = 1 + max(3, min(12, round((req_frames - 1) / 8))) * 8
                seg_frames_list = (
                    [req_frames]
                    if not allow_chaining
                    else _plan_distilled_segments(
                        dur_s,
                        fps,
                        temporal_interp_factor=interp_factor,
                        allow_chaining=allow_chaining,
                        max_frames=req_frames,
                    )
                )
                sub_plan = [(nf, prompt) for nf in seg_frames_list]

            seg_frames_list = [nf for nf, _ in sub_plan]
            req_frames = max(seg_frames_list) if seg_frames_list else 49
            raw_seg_dir = Path(task["raw_seg_dir"])
            raw_seg_dir.mkdir(parents=True, exist_ok=True)
            seg_mp4s: list[str] = []
            anchor_path = keyframe_path if use_i2v else None
            steps_used = active_steps

            with tempfile.TemporaryDirectory(prefix="rhen_ltx23_chain_") as chain_tmp:
                for seg_i, (n_frames, seg_prompt) in enumerate(sub_plan):
                    seg_out = raw_seg_dir / f"shot_{idx:03d}_seg_{seg_i:02d}.mp4"
                    if os.environ.get("RHENIUM_LTX_HIGH_RES", "0").strip() != "1":
                        if dit_w > dit_h and dit_w > 640:
                            dit_w, dit_h = 640, 384
                        elif dit_h > dit_w and dit_h > 640:
                            dit_w, dit_h = 384, 640
                        elif dit_w == dit_h and dit_w > 512:
                            dit_w, dit_h = 512, 512
                    cond = None
                    if not cutaway_mode and anchor_path is not None and anchor_path.is_file():
                        if seg_i == 0 and use_i2v:
                            seg_strength = min(0.92, max(0.85, float(task.get("image_strength", 0.90))))
                            cond = [
                                image_conditioning_input(
                                    _fit_keyframe_lossless(str(anchor_path), dit_w, dit_h),
                                    0,
                                    seg_strength,
                                    "auto",
                                    crf=0,
                                )
                            ]
                        elif seg_i > 0:
                            cond = [
                                image_conditioning_input(
                                    _fit_keyframe_lossless(str(anchor_path), dit_w, dit_h),
                                    0,
                                    0.72,
                                    "auto",
                                    crf=0,
                                )
                            ]
                    elif cutaway_mode and seg_i == 0 and use_i2v and anchor_path is not None and anchor_path.is_file():
                        seg_strength = min(0.92, max(0.85, float(task.get("image_strength", 0.90))))
                        cond = [
                            image_conditioning_input(
                                _fit_keyframe_lossless(str(anchor_path), dit_w, dit_h),
                                0,
                                seg_strength,
                                "auto",
                                crf=0,
                            )
                        ]
                    call_kw: dict[str, Any] = {
                        "prompt": seg_prompt,
                        "output_path": str(seg_out),
                        "height": dit_h,
                        "width": dit_w,
                        "num_frames": n_frames,
                        "frame_rate": 24.0,
                        "seed": (seed + seg_i * 997) & 0x7FFFFFFF,
                        "generated_keyframes": 0,
                    }
                    if cond is not None:
                        call_kw["images"] = cond
                    if accepts_kwargs or "stage1_steps" in gen_params:
                        call_kw["stage1_steps"] = 8
                    if accepts_kwargs or "stage2_steps" in gen_params:
                        call_kw["stage2_steps"] = 3
                    if accepts_kwargs or "cfg_scale" in gen_params:
                        call_kw["cfg_scale"] = float(task.get("cfg_scale", 1.0))
                    if accepts_kwargs or "stg_scale" in gen_params:
                        call_kw["stg_scale"] = float(task.get("stg_scale", 0.0))
                    if accepts_kwargs or "enable_teacache" in gen_params:
                        call_kw["enable_teacache"] = False
                    if accepts_kwargs or "num_inference_steps" in gen_params:
                        call_kw["num_inference_steps"] = steps_used
                    if accepts_kwargs or "guidance_scale" in gen_params:
                        call_kw["guidance_scale"] = 1.0
                    _use_nag = (
                        os.environ.get("RHENIUM_LTX_ENABLE_NAG", "0").strip() == "1"
                        or float(task.get("cfg_scale", 1.0)) > 1.01
                    )
                    _neg_prompt_guard = (
                        "static frozen frame, slow motion crawl, blurry, astigmatism, double edges, ghosting, "
                        "ringing artifacts, heat haze shimmer, wavy straight lines, melted nose, distorted geometry, "
                        "gibberish dashboard text, garbled UI icons, random letters on screens, watermark, "
                        "sepia filter, monochrome black and white, green tint, heavy yellow color cast, "
                        "red border, red film gate frame, vintage film border, letterbox, pillarbox, bare dune buggy chassis, asphalt car road under train, floating car with rubber tires, plastic CGI"
                    )
                    if _use_nag and nag_cls is not None and "nag" in gen_params:
                        call_kw["nag"] = nag_cls()
                        if "negative_prompt" in gen_params:
                            call_kw["negative_prompt"] = _neg_prompt_guard
                    pipe.generate_and_save(**call_kw)
                    _clear_mlx()
                    is_final_seg = (idx == len(tasks) - 1) and (seg_i == len(sub_plan) - 1)
                    if not is_final_seg:
                        _adaptive_thermal_breathe(time.perf_counter() - t0)
                    if not seg_out.is_file() or seg_out.stat().st_size < 1024:
                        raise RuntimeError(f"LTX-2.3 Q4 produced empty segment output: {seg_out}")
                    seg_mp4s.append(str(seg_out))
                    if (not cutaway_mode) and seg_i + 1 < len(sub_plan):
                        anchor_path = _extract_last_frame(
                            seg_out,
                            Path(chain_tmp) / f"trail_{idx}_{seg_i}.png",
                            ffmpeg_bin,
                        )

            elapsed_s = round(time.perf_counter() - t0, 3)
            total_elapsed_s = time.perf_counter() - batch_t0
            rem_shots = len(tasks) - (idx + 1)
            governor_adjusted = False
            if rem_shots > 0 and (total_elapsed_s + elapsed_s * rem_shots) > budget_target_s:
                # Quality & Zero-Freeze Protection: NEVER cut LTX-2.3 distilled steps (<8 melts geometry)
                # and NEVER crush frame cap to 25 (causes 4-5s frozen frames). Only step down to clean 64-multiple grid.
                governor_adjusted = True
                if dit_w > dit_h:
                    stepdown_grid = (512, 256)
                elif dit_h > dit_w:
                    stepdown_grid = (256, 512)
                else:
                    stepdown_grid = (384, 384)
                max_frames_cap = max(65, min(max_frames_cap, 73))

            row = {
                "index": idx,
                "shot_index": int(task.get("shot_index", idx)),
                "raw_segment_mp4s": seg_mp4s,
                    "cutaway_mode": bool(cutaway_mode and len(seg_mp4s) > 1),
                "native_width": dit_w,
                "native_height": dit_h,
                "fps": fps,
                "temporal_interp_factor": interp_factor,
                "steps_used": steps_used,
                "governor_adjusted": governor_adjusted,
                "planned_frames": seg_frames_list,
                "checkpoint_file": "transformer-distilled-1.1.safetensors",
                "active_engine": "ltx_2_3_mlx_q4",
                "model_load_s": load_s if idx == 0 else 0.0,
                "elapsed_s": elapsed_s,
            }
            results.append(row)
            print(
                "PROGRESS_JSON:" + json.dumps({"done": idx + 1, "total": len(tasks), "shot_index": row["shot_index"], "elapsed_s": elapsed_s, "thermal_state": _read_macos_thermal_level()}),
                flush=True,
            )
    finally:
        del pipe
        _clear_mlx()

    result_path.write_text(json.dumps({"results": results}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
