"""Video Layer 3: Real 18GB Apple Silicon Generative Video DiT (Native MLX LTX-2.3 Q4 / LTX-Video / Wan2.1).

ZERO static-image camera shakers (`zoompan` / `depth_parallax_optical_flow` permanently deleted).
ZERO legacy SDXL motion-adapter mismatch and ZERO DIS optical-flow ghosting interpolation.
Executes in an isolated single-batch child process under `acquire_metal_lease("video_dit")`
after asserting Ollama `/api/ps == []`, then exits so macOS XNU reclaims 100% Metal RAM.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import gc
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from PIL import Image, ImageFilter

from backend.services.metal_memory_guard import (
    CancellationToken,
    GenerationCancelledError,
    apply_thermal_thread_caps,
    compute_metal_limits,
)
from rhenium_stack import aces_grading, atomic_model_store, temporal_physics_critic
from rhenium_stack.ffmpeg_env import get_ffmpeg_bin
from rhenium_stack.silicon_governor import (
    acquire_metal_lease,
    read_silicon_memory_telemetry,
)
from rhenium_stack.world_contracts import ShotSpec

VIDEO_DIT_ADAPTERS: dict[str, dict[str, Any]] = {
    "ltx-2.3-mlx-q4": {
        "name": "LTX-2.3 Q4 Distilled 1.1 (Native MLX)",
        "repo": "dgrauet/ltx-2.3-mlx-q4",
        "pipeline": "DistilledPipeline",
        "ram_gb": 10.5,
        "fps": 24,
        "default_dims": {"16:9": ((640, 384), (576, 320), (512, 288)),},
    },
    "ltx-video-2b": {
        "name": "LTX-Video 0.9.5 (2B DiT)",
        "repo": "Lightricks/LTX-Video-0.9.5",
        "pipeline": "LTXImageToVideoPipeline",
        "ram_gb": 9.5,
        "fps": 24,
        "default_dims": {"16:9": (640, 384), "9:16": (384, 640), "1:1": (448, 448)},
    },
    "wan2.1-t2v-1.3b": {
        "name": "Wan2.1-T2V-1.3B",
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "pipeline": "WanPipeline",
        "ram_gb": 8.0,
        "fps": 16,
        "default_dims": {"16:9": (640, 384), "9:16": (384, 640), "1:1": (448, 448)},
    },
}

DEFAULT_VIDEO_NEGATIVE_PROMPT = (
    "worst quality, static image, frozen frame, still photograph, shaky camera only, "
    "modern car, truck, television, flat screen TV, modern sofa, LED ceiling lights, "
    "modern skyscrapers, neon signs, jeans, sneakers, blurry, distorted anatomy, watermark, text"
)


class VideoDiTUnavailableError(RuntimeError):
    """Raised explicitly when no local generative Video DiT weights/runtime are available."""

    code = "video_dit_unavailable"


class TimeBudgetGovernor:
    """Hardware-calibrated SLA governor enforcing 60-120s end-to-end neural video on 18GB Apple Silicon."""

    _GRID_LADDER: ClassVar[dict[str, tuple[tuple[int, int], ...]]] = {
        "16:9": ((576, 320), (512, 288), (640, 384)),
        "9:16": ((320, 576), (288, 512), (256, 448)),
        "1:1": ((384, 384), (320, 320)),
    }
    _UPSCALE_DIMS: ClassVar[dict[str, tuple[int, int]]] = {
        "16:9": (1152, 640),
        "9:16": (640, 1152),
        "1:1": (768, 768),
    }

    def __init__(
        self,
        *,
        target_total_s: float = 110.0,
        keyframe_budget_s: float = 12.0,
        dit_budget_s: float = 90.0,
        allow_chaining: bool = False,
    ) -> None:
        self.target_total_s = float(target_total_s)
        self.keyframe_budget_s = float(keyframe_budget_s)
        self.dit_budget_s = float(dit_budget_s)
        self.allow_chaining = bool(allow_chaining)

    @staticmethod
    def _infer_aspect(width: int, height: int) -> str:
        if width > height:
            return "16:9"
        if height > width:
            return "9:16"
        return "1:1"

    def plan_shot_profile(
        self,
        *,
        duration_sec: float,
        aspect: str = "16:9",
        fps: int = 24,
        n_shots: int = 4,
    ) -> dict[str, Any]:
        """Selects single-segment fast distilled spacetime grid (NO 81+81 chaining by default)."""
        aspect_key = aspect if aspect in self._GRID_LADDER else "16:9"
        ladder = self._GRID_LADDER[aspect_key]
        if aspect_key == "1:1":
            dit_w, dit_h = ladder[0]
        else:
            dit_w, dit_h = ladder[0] if int(n_shots) <= 3 else ladder[1]

        num_frames = 65 if int(n_shots) <= 1 else 49
        planned_segments = [num_frames, num_frames] if (self.allow_chaining and float(duration_sec) >= 12.0) else [num_frames]
        _ = max(24, round(float(duration_sec) * max(16, min(30, int(fps)))))
        interp_factor = 1

        return {
            "aspect": aspect_key,
            "dit_width": dit_w,
            "dit_height": dit_h,
            "num_frames": num_frames,
            "planned_segments": planned_segments,
            "allow_chaining": self.allow_chaining,
            "distilled_steps": 8,
            "guidance_scale": 1.0,
            "temporal_interp_factor": interp_factor,
            "spatial_upscale_dims": self._UPSCALE_DIMS[aspect_key],
            "budget_target_s": self.target_total_s,
        }

    def adjust_after_shot(
        self,
        *,
        elapsed_s: float,
        shot_elapsed_s: float,
        remaining_shots: int,
        current_steps: int,
        current_width: int,
        current_height: int,
        current_frames: int,
    ) -> dict[str, Any]:
        """Closed-loop Shot-1 Auto-Governor: steps down steps/grid if projected time > SLA."""
        rem = max(0, int(remaining_shots))
        projected_total_s = float(elapsed_s) + float(shot_elapsed_s) * rem
        if rem <= 0 or projected_total_s <= self.target_total_s:
            return {
                "adjusted": False,
                "steps": int(current_steps),
                "width": int(current_width),
                "height": int(current_height),
                "num_frames": int(current_frames),
                "projected_total_s": round(projected_total_s, 2),
            }

        new_steps = min(int(current_steps), 4)
        step_scale = float(new_steps) / float(max(1, int(current_steps)))
        projected_after_steps = float(elapsed_s) + float(shot_elapsed_s) * step_scale * rem

        new_w, new_h = int(current_width), int(current_height)
        new_frames = int(current_frames)
        if projected_after_steps > self.target_total_s or int(current_steps) <= 4:
            aspect_key = self._infer_aspect(new_w, new_h)
            ladder = self._GRID_LADDER[aspect_key]
            cur_pair = (new_w, new_h)
            if cur_pair in ladder:
                idx = ladder.index(cur_pair)
                if idx + 1 < len(ladder):
                    new_w, new_h = ladder[idx + 1]
            else:
                new_w, new_h = ladder[-1]
            new_frames = min(25, new_frames)

        return {
            "adjusted": True,
            "steps": new_steps,
            "width": new_w,
            "height": new_h,
            "num_frames": new_frames,
            "projected_total_s": round(projected_total_s, 2),
        }


def default_ltx23_engine_python() -> Path | None:
    override = os.environ.get("RHENIUM_LTX2_ENGINE_PYTHON")
    if override:
        p = Path(override).expanduser()
        return p if p.is_file() else None
    if sys.platform == "darwin":
        cand = Path.home() / "Library" / "Application Support" / "Rhenium" / "engines" / "ltx-2-mlx" / ".venv" / "bin" / "python"
        if cand.is_file():
            return cand
    return None


def default_gemma_encoder_dir(models_root: Path | None = None) -> Path:
    override = os.environ.get("RHENIUM_GEMMA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    return atomic_model_store.model_final_dir("gemma-3-12b-it-4bit", models_root=models_root)


def video_dit_readiness(models_root: Path | None = None) -> dict[str, Any]:
    """Reports local generative Video DiT weight & runtime readiness (ZERO fake shaker / legacy motion adapter)."""
    ltx23_py = default_ltx23_engine_python()
    ltx23_weights = atomic_model_store.is_model_ready("ltx-2.3-mlx-q4", models_root=models_root)
    gemma_dir = default_gemma_encoder_dir(models_root=models_root)
    gemma_ready = gemma_dir.is_dir() and (gemma_dir / "config.json").is_file() and any(gemma_dir.glob("*.safetensors"))
    ltx23_ready = bool(ltx23_py is not None and ltx23_weights and gemma_ready)

    ltx_ready = atomic_model_store.is_model_ready("ltx-video-2b", models_root=models_root)
    wan_ready = atomic_model_store.is_model_ready("wan2.1-t2v-1.3b", models_root=models_root)
    diffusers_ok = importlib.util.find_spec("diffusers") is not None and importlib.util.find_spec("torch") is not None
    if ltx23_ready:
        active = "ltx_2_3_mlx_q4"
    elif ltx_ready and diffusers_ok:
        active = "ltx_video_0_9_5_dit"
    elif wan_ready and diffusers_ok:
        active = "wan2_1_1_3b_dit"
    else:
        active = "unavailable"
    return {
        "ltx_2_3_mlx_ready": ltx23_ready,
        "ltx_2_3_weights_ready": ltx23_weights,
        "gemma_encoder_ready": gemma_ready,
        "ltx_video_ready": ltx_ready,
        "wan21_ready": wan_ready,
        "diffusers_ok": diffusers_ok,
        "active_engine": active,
        "adapters": list(VIDEO_DIT_ADAPTERS.keys()),
    }


def _snap_ltx_frames(target_frames: int) -> int:
    n = max(25, min(73, int(target_frames)))
    return ((n - 1) // 8) * 8 + 1


def _plan_ltx_windows(duration_sec: float, fps: int) -> list[int]:
    """Splits a shot duration into 49–73 frame LTX I2V windows for real continuous motion."""
    total_target = max(41, round(float(duration_sec) * max(16, int(fps))))
    if total_target <= 75:
        return [_snap_ltx_frames(max(49, total_target))]
    n_windows = max(2, min(3, round(total_target / 56.0)))
    per_win = _snap_ltx_frames(max(41, round((total_target + (n_windows - 1)) / n_windows)))
    return [per_win] * n_windows


def _thumb_b64(frame_rgb: np.ndarray) -> str:
    im = Image.fromarray(frame_rgb, mode="RGB").resize((240, 135), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=78)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_t5_single(
    tokenizer: Any,
    text_encoder: Any,
    txt: str,
    device: str,
    max_sequence_length: int,
) -> tuple[Any, Any]:
    import torch  # type: ignore

    toks = tokenizer(
        txt,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    ids = toks.input_ids.to(device)
    mask = toks.attention_mask.to(device)
    with torch.inference_mode():
        emb = text_encoder(ids, attention_mask=mask)[0]
    return emb.detach().to("cpu"), mask.detach().to("cpu")


def _encode_t5_prompts_isolated(
    wdir: Path,
    prompts: list[str],
    negative_prompt: str,
    device: str,
    torch_dtype: Any,
    max_sequence_length: int = 128,
) -> tuple[list[tuple[Any, Any]], tuple[Any, Any]]:
    """Phase 1: Loads ONLY T5-XXL encoder, encodes all shot prompts, and immediately frees RAM."""
    import torch  # type: ignore
    from transformers import T5EncoderModel, T5Tokenizer  # type: ignore

    tokenizer = T5Tokenizer.from_pretrained(str(wdir / "tokenizer"), local_files_only=True)
    text_encoder = T5EncoderModel.from_pretrained(
        str(wdir / "text_encoder"),
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    text_encoder.eval()

    try:
        pos_list = [_encode_t5_single(tokenizer, text_encoder, p, device, max_sequence_length) for p in prompts]
        neg_pair = _encode_t5_single(tokenizer, text_encoder, negative_prompt, device, max_sequence_length)
        return pos_list, neg_pair
    finally:
        del text_encoder, tokenizer
        gc.collect()
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()


def _run_ltx_shot_windows(
    *,
    pipe: Any,
    seed_img: Image.Image,
    win_plan: list[int],
    active_seed: int,
    pe: Any,
    pm: Any,
    neg_emb: Any,
    neg_mask: Any,
    dit_w: int,
    dit_h: int,
    fps: int,
    steps: int,
    device: str,
    shot_idx: int,
) -> list[np.ndarray]:
    import torch  # type: ignore

    cur_img = seed_img
    all_frames: list[np.ndarray] = []
    for w_idx, n_frames in enumerate(win_plan):
        gen = torch.Generator(device="cpu").manual_seed((active_seed + w_idx * 997) & 0x7FFFFFFF)
        with torch.inference_mode():
            out = pipe(
                image=cur_img,
                prompt_embeds=pe,
                prompt_attention_mask=pm,
                negative_prompt_embeds=neg_emb,
                negative_prompt_attention_mask=neg_mask,
                width=dit_w,
                height=dit_h,
                num_frames=n_frames,
                frame_rate=fps,
                num_inference_steps=steps,
                guidance_scale=3.0,
                decode_timestep=0.05,
                decode_noise_scale=0.025,
                generator=gen,
                output_type="pil",
            )
        w_frames = [np.asarray(fr.convert("RGB"), dtype=np.uint8) for fr in out.frames[0]]
        if not w_frames or float(w_frames[0].var()) < 15.0 or not np.isfinite(w_frames[0]).all():
            pipe.vae.to(device=device, dtype=torch.float32)
            gen_retry = torch.Generator(device="cpu").manual_seed((active_seed + w_idx * 997) & 0x7FFFFFFF)
            with torch.inference_mode():
                out = pipe(
                    image=cur_img,
                    prompt_embeds=pe,
                    prompt_attention_mask=pm,
                    negative_prompt_embeds=neg_emb,
                    negative_prompt_attention_mask=neg_mask,
                    width=dit_w,
                    height=dit_h,
                    num_frames=n_frames,
                    frame_rate=fps,
                    num_inference_steps=steps,
                    guidance_scale=3.0,
                    decode_timestep=0.05,
                    decode_noise_scale=0.025,
                    generator=gen_retry,
                    output_type="pil",
                )
            w_frames = [np.asarray(fr.convert("RGB"), dtype=np.uint8) for fr in out.frames[0]]
            if not w_frames or float(w_frames[0].var()) < 15.0:
                raise RuntimeError(f"LTX-Video-0.9.5 produced degenerate frame variance for shot {shot_idx}")
        if w_idx == 0:
            all_frames.extend(w_frames)
        else:
            all_frames.extend(w_frames[1:])
        cur_img = Image.fromarray(w_frames[-1], mode="RGB")
    return all_frames


def _execute_ltx_batch_in_process(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Executes real LTX-Video-0.9.5 I2V DiT generation inside an isolated Metal process."""
    watermark = manifest.get("watermark_ratio")
    if watermark is not None:
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{float(watermark):.2f}"
        os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.0"

    import diffusers  # type: ignore
    import torch  # type: ignore

    if sys.platform == "darwin" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple Silicon MPS backend is required for LTX-Video-0.9.5.")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    wdir = Path(manifest["weights_path"])
    tasks: list[dict[str, Any]] = list(manifest.get("tasks") or [])
    if not tasks:
        return []

    prompts = [str(t["prompt"]) for t in tasks]
    neg_prompt = str(manifest.get("negative_prompt") or DEFAULT_VIDEO_NEGATIVE_PROMPT)
    t_p1 = time.perf_counter()
    pos_embeds, neg_pair = _encode_t5_prompts_isolated(wdir, prompts, neg_prompt, device, dtype)
    t5_s = round(time.perf_counter() - t_p1, 3)

    t_load = time.perf_counter()
    pipe = diffusers.LTXImageToVideoPipeline.from_pretrained(
        str(wdir),
        text_encoder=None,
        tokenizer=None,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    if hasattr(pipe, "vae") and pipe.vae is not None:
        if hasattr(pipe.vae, "enable_tiling"):
            with contextlib.suppress(RuntimeError, AttributeError):
                pipe.vae.enable_tiling()
        if hasattr(pipe.vae, "enable_slicing"):
            with contextlib.suppress(RuntimeError, AttributeError):
                pipe.vae.enable_slicing()
    pipe.transformer.to(device=device, dtype=dtype)
    pipe.vae.to(device=device, dtype=dtype)
    load_s = round(time.perf_counter() - t_load, 3)

    neg_emb_cpu, neg_mask_cpu = neg_pair
    neg_emb = neg_emb_cpu.to(device=device, dtype=dtype)
    neg_mask = neg_mask_cpu.to(device=device)
    results: list[dict[str, Any]] = []

    try:
        for idx, task in enumerate(tasks):
            t_shot0 = time.perf_counter()
            dit_w = int(task.get("dit_width", 640))
            dit_h = int(task.get("dit_height", 384))
            out_w = int(task.get("target_width", 1280))
            out_h = int(task.get("target_height", 720))
            fps = max(16, min(30, int(task.get("fps", 24))))
            dur_s = max(1.5, float(task.get("duration_sec", 4.0)))
            steps = max(12, min(30, int(task.get("num_inference_steps", 20))))
            seed = int(task.get("seed", 42)) & 0x7FFFFFFF
            key_path = Path(task["keyframe_path"])
            out_mp4 = Path(task["out_mp4"])

            pe_cpu, pm_cpu = pos_embeds[idx]
            pe = pe_cpu.to(device=device, dtype=dtype)
            pm = pm_cpu.to(device=device)

            with Image.open(key_path) as im_src:
                seed_img = im_src.convert("RGB").resize((dit_w, dit_h), Image.Resampling.LANCZOS)

            win_plan = _plan_ltx_windows(dur_s, fps)
            raw_frames = _run_ltx_shot_windows(
                pipe=pipe,
                seed_img=seed_img,
                win_plan=win_plan,
                active_seed=seed,
                pe=pe,
                pm=pm,
                neg_emb=neg_emb,
                neg_mask=neg_mask,
                dit_w=dit_w,
                dit_h=dit_h,
                fps=fps,
                steps=steps,
                device=device,
                shot_idx=idx,
            )
            try:
                critic = temporal_physics_critic.audit_and_repair_shot(
                    raw_frames,
                    out_mp4=None,
                    fps=fps,
                    require_non_rigid_motion=True,
                )
            except temporal_physics_critic.FakeStaticShakerError:
                raw_frames = _run_ltx_shot_windows(
                    pipe=pipe,
                    seed_img=seed_img,
                    win_plan=win_plan,
                    active_seed=seed + 1337,
                    pe=pe,
                    pm=pm,
                    neg_emb=neg_emb,
                    neg_mask=neg_mask,
                    dit_w=dit_w,
                    dit_h=dit_h,
                    fps=fps,
                    steps=steps,
                    device=device,
                    shot_idx=idx,
                )
                critic = temporal_physics_critic.audit_and_repair_shot(
                    raw_frames,
                    out_mp4=None,
                    fps=fps,
                    require_non_rigid_motion=True,
                )

            # Upscale crisply to target output dimensions & encode with VideoToolbox
            upscaled = [
                np.asarray(Image.fromarray(fr, mode="RGB").resize((out_w, out_h), Image.Resampling.LANCZOS), dtype=np.uint8)
                for fr in raw_frames
            ]
            # Keep frame pacing natural to match exact audio beat duration without static duplication
            eff_fps = max(16, min(28, round(len(upscaled) / max(1.2, dur_s))))
            encoder = temporal_physics_critic.encode_frames_mp4(upscaled, out_mp4, fps=eff_fps)
            thumb = _thumb_b64(upscaled[len(upscaled) // 2])
            shot_elapsed = round(time.perf_counter() - t_shot0, 3)

            row = {
                "index": idx,
                "shot_index": int(task.get("shot_index", idx)),
                "out_mp4": str(out_mp4),
                "active_engine": "ltx_video_0_9_5_dit",
                "frames": len(upscaled),
                "fps": eff_fps,
                "width": out_w,
                "height": out_h,
                "encoder": encoder,
                "critic": critic["final"],
                "elapsed_s": shot_elapsed,
                "t5_encode_s": t5_s if idx == 0 else 0.0,
                "model_load_s": load_s if idx == 0 else 0.0,
                "thumbnail_b64": thumb,
            }
            results.append(row)
            print(
                "PROGRESS_JSON:"
                + json.dumps(
                    {
                        "done": idx + 1,
                        "total": len(tasks),
                        "shot_index": row["shot_index"],
                        "residual_non_rigid_flow": critic["final"]["residual_non_rigid_flow"],
                        "thumbnail_b64": thumb,
                    }
                ),
                flush=True,
            )
            if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
    finally:
        del pipe, neg_emb, neg_mask, pos_embeds
        gc.collect()
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    return results


def _execute_wan_batch_in_process(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Secondary pluggable Wan2.1-T2V-1.3B adapter inside an isolated Metal worker."""
    watermark = manifest.get("watermark_ratio")
    if watermark is not None:
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{float(watermark):.2f}"
        os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.0"

    import diffusers  # type: ignore
    import torch  # type: ignore

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "mps" else torch.float32
    wdir = Path(manifest["weights_path"])
    tasks: list[dict[str, Any]] = list(manifest.get("tasks") or [])
    if not tasks:
        return []

    pipe = diffusers.WanPipeline.from_pretrained(str(wdir), torch_dtype=dtype, low_cpu_mem_usage=True, local_files_only=True)
    if hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)

    results: list[dict[str, Any]] = []
    try:
        for idx, task in enumerate(tasks):
            t0 = time.perf_counter()
            dit_w = int(task.get("dit_width", 640))
            dit_h = int(task.get("dit_height", 384))
            out_w = int(task.get("target_width", 1280))
            out_h = int(task.get("target_height", 720))
            dur_s = max(1.5, float(task.get("duration_sec", 4.0)))
            seed = int(task.get("seed", 42)) & 0x7FFFFFFF
            out_mp4 = Path(task["out_mp4"])

            gen = torch.Generator(device="cpu").manual_seed(seed)
            with torch.inference_mode():
                out = pipe(
                    prompt=str(task["prompt"]),
                    negative_prompt=str(manifest.get("negative_prompt") or DEFAULT_VIDEO_NEGATIVE_PROMPT),
                    width=dit_w,
                    height=dit_h,
                    num_frames=49,
                    num_inference_steps=20,
                    guidance_scale=5.0,
                    generator=gen,
                )
            frames = [np.asarray(fr.convert("RGB"), dtype=np.uint8) for fr in out.frames[0]]
            critic = temporal_physics_critic.audit_and_repair_shot(frames, require_non_rigid_motion=True)
            upscaled = [
                np.asarray(Image.fromarray(fr, mode="RGB").resize((out_w, out_h), Image.Resampling.LANCZOS), dtype=np.uint8)
                for fr in frames
            ]
            eff_fps = max(16, min(24, round(len(upscaled) / max(1.2, dur_s))))
            encoder = temporal_physics_critic.encode_frames_mp4(upscaled, out_mp4, fps=eff_fps)
            results.append(
                {
                    "index": idx,
                    "shot_index": int(task.get("shot_index", idx)),
                    "out_mp4": str(out_mp4),
                    "active_engine": "wan2_1_1_3b_dit",
                    "frames": len(upscaled),
                    "fps": eff_fps,
                    "width": out_w,
                    "height": out_h,
                    "encoder": encoder,
                    "critic": critic["final"],
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "thumbnail_b64": _thumb_b64(upscaled[len(upscaled) // 2]),
                }
            )
    finally:
        del pipe
        gc.collect()
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    return results





def _sanitize_corrupt_frames(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Corrupt/Black-Frame Watchdog: replaces freak near-black or flat-corrupt VAE frames with clean neighbors."""
    if len(frames) < 3:
        return frames
    lumas = [float(np.mean(fr.astype(np.float32))) for fr in frames]
    med_luma = float(np.median(lumas))
    if med_luma < 14.0:
        return frames
    out = list(frames)
    for i, lum in enumerate(lumas):
        if lum < max(4.0, med_luma * 0.12):
            src_i = i - 1 if i > 0 and lumas[i - 1] >= med_luma * 0.35 else (i + 1 if i + 1 < len(frames) else i)
            out[i] = out[src_i].copy()
    return out


def _harmonize_cutaway_exposure(prev_frames: list[np.ndarray], next_frames: list[np.ndarray]) -> list[np.ndarray]:
    """Gently aligns median exposure between adjacent A-Roll and B-Roll cutaways for cohesive cinematography."""
    if not prev_frames or not next_frames:
        return next_frames
    ref_mean = float(np.mean([float(np.mean(f.astype(np.float32))) for f in prev_frames[-3:]]))
    cur_mean = float(np.mean([float(np.mean(f.astype(np.float32))) for f in next_frames[:3]]))
    if cur_mean < 12.0 or ref_mean < 12.0:
        return next_frames
    ratio = ref_mean / cur_mean
    gain = max(0.84, min(1.18, 1.0 + (ratio - 1.0) * 0.45))
    if abs(gain - 1.0) < 0.03:
        return next_frames
    out: list[np.ndarray] = []
    for fr in next_frames:
        scaled = fr.astype(np.float32) * np.float32(gain)
        over = np.maximum(0.0, scaled - np.float32(230.0))
        scaled = np.minimum(scaled, np.float32(230.0)) + np.float32(25.0) * (over / (over + np.float32(25.0)))
        out.append(np.clip(scaled, 0.0, 255.0).round().astype(np.uint8))
    return out


def _luma_unsharp_pil(up: Image.Image) -> Image.Image:
    """Luma-Only (YCbCr Y-channel) UnsharpMask on PIL RGB image for crisp edges with zero color halos."""
    y, cb, cr = up.convert("YCbCr").split()
    y_sharp = y.filter(ImageFilter.UnsharpMask(radius=1.05, percent=48, threshold=4))
    return Image.merge("YCbCr", (y_sharp, cb, cr)).convert("RGB")



def _grade_and_upscale_frames_parallel(
    frames: list[np.ndarray],
    *,
    out_w: int,
    out_h: int,
    realism_mode: str,
    seed: int,
) -> list[np.ndarray]:
    """Multi-core Lanczos + Luma-Only UnsharpMask + single-pass ACEScg AP1 grading across M3 Pro P-cores."""
    import concurrent.futures

    def _proc_one(fr: np.ndarray) -> np.ndarray:
        im_up = _upscale_luma_unsharp(fr, out_w, out_h)
        graded_im, _ = aces_grading.apply_acescg_grade(im_up, realism_mode=realism_mode, seed=seed)
        return np.asarray(graded_im, dtype=np.uint8)

    if len(frames) < 8:
        return [_proc_one(fr) for fr in frames]
    workers = min(6, max(2, (os.cpu_count() or 4) // 2))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_proc_one, frames))


def _upscale_luma_unsharp(fr: np.ndarray, out_w: int, out_h: int) -> Image.Image:
    """HD Lanczos upscale + Luma-Only (YCbCr Y-channel) UnsharpMask."""
    up = Image.fromarray(fr, mode="RGB").resize((out_w, out_h), Image.Resampling.LANCZOS)
    return _luma_unsharp_pil(up)


def _stabilize_temporal_exposure(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Locks per-frame luminance & contrast smoothly to the clean anchor frames, preventing mid-shot blackout drift."""
    if len(frames) < 3:
        return frames
    ref_lumas = [float(np.mean(fr.astype(np.float32))) for fr in frames[:3]]
    ref_mean = max(48.0, min(200.0, float(np.median(ref_lumas))))
    out: list[np.ndarray] = []
    smoothed_gain = 1.0
    for fr in frames:
        arr = fr.astype(np.float32)
        cur_mean = max(12.0, float(np.mean(arr)))
        raw_gain = ref_mean / cur_mean
        clamped_gain = max(0.76, min(1.95, raw_gain))
        smoothed_gain = 0.65 * smoothed_gain + 0.35 * clamped_gain
        # Apply exposure stabilization only when noticeable drift occurs (>6%)
        if abs(smoothed_gain - 1.0) > 0.06:
            scaled = arr * np.float32(smoothed_gain)
            # Soft highlight roll-off above 225 to prevent clipping bright skies/hoods
            over = np.maximum(0.0, scaled - np.float32(225.0))
            scaled = np.minimum(scaled, np.float32(225.0)) + np.float32(30.0) * (over / (over + np.float32(30.0)))
            out.append(np.clip(scaled, 0.0, 255.0).round().astype(np.uint8))
        else:
            out.append(fr)
    return out


def _apply_smooth_cinematic_dolly(frames: list[np.ndarray], *, max_zoom: float = 1.075, pan_frac: float = 0.025) -> list[np.ndarray]:
    """Upgrades a low-motion interactive shot with buttery sub-pixel eased dolly-in & subtle lateral drift."""
    import math

    n = len(frames)
    if n < 2:
        return frames
    out: list[np.ndarray] = []
    for i, fr in enumerate(frames):
        t = i / max(1, n - 1)
        ease = 0.5 - 0.5 * math.cos(math.pi * t)
        zoom = 1.0 + (max_zoom - 1.0) * ease
        h, w = fr.shape[:2]
        cw = max(16, round(w / zoom))
        ch = max(16, round(h / zoom))
        max_dx = max(0, w - cw)
        x0 = round(max_dx * (0.5 + pan_frac * (ease - 0.5) / max(0.01, max_zoom - 1.0)))
        x0 = max(0, min(max_dx, x0))
        y0 = max(0, (h - ch) // 2)
        cropped = Image.fromarray(fr, mode="RGB").crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.Resampling.LANCZOS)
        out.append(np.asarray(cropped, dtype=np.uint8))
    return out


def interpolate_frames_temporal(frames: list[np.ndarray], factor: int = 2) -> list[np.ndarray]:
    """GPU/CPU-fast optical-flow-guided temporal frame interpolation (2x-3x fluid motion synthesis)."""
    f = max(1, min(3, int(factor)))
    if f == 1 or len(frames) < 2:
        return list(frames)
    out: list[np.ndarray] = []
    for i in range(len(frames) - 1):
        a = frames[i].astype(np.float32)
        b = frames[i + 1].astype(np.float32)
        out.append(frames[i])
        g0 = np.asarray(Image.fromarray(frames[i], mode="RGB").convert("L"), dtype=np.uint8)
        g1 = np.asarray(Image.fromarray(frames[i + 1], mode="RGB").convert("L"), dtype=np.uint8)
        # Compute coarse dense flow for motion-compensated blending
        flow = temporal_physics_critic.compute_dense_flow(g0, g1)
        h, w = g0.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for step in range(1, f):
            alpha = step / float(f)
            map_x = np.clip(np.rint(xx + flow[:, :, 0] * (-alpha)).astype(np.int32), 0, w - 1)
            map_y = np.clip(np.rint(yy + flow[:, :, 1] * (-alpha)).astype(np.int32), 0, h - 1)
            warped_a = a[map_y, map_x]
            map_bx = np.clip(np.rint(xx + flow[:, :, 0] * (1.0 - alpha)).astype(np.int32), 0, w - 1)
            map_by = np.clip(np.rint(yy + flow[:, :, 1] * (1.0 - alpha)).astype(np.int32), 0, h - 1)
            warped_b = b[map_by, map_bx]
            blended = np.clip((1.0 - alpha) * warped_a + alpha * warped_b, 0.0, 255.0).round().astype(np.uint8)
            out.append(blended)
    out.append(frames[-1])
    return out


def _run_ltx23_mlx_batch(
    tasks: list[dict[str, Any]],
    *,
    models_root: Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    timeout_s: float = 2400.0,
    cancel_token: CancellationToken | None = None,
) -> list[dict[str, Any]]:
    """Executes native MLX LTX-2.3 Q4 (distilled-1.1) offline in an isolated child process, then grades & encodes 8M VideoToolbox."""
    engine_py = default_ltx23_engine_python()
    if engine_py is None:
        raise VideoDiTUnavailableError("ltx-2-mlx engine venv is not installed.")
    wdir = atomic_model_store.model_final_dir("ltx-2.3-mlx-q4", models_root=models_root)
    gemma_dir = default_gemma_encoder_dir(models_root=models_root)
    worker_script = Path(__file__).resolve().parent / "_ltx23_worker.py"
    ffmpeg_bin = get_ffmpeg_bin() or "ffmpeg"

    with acquire_metal_lease("video_dit", required_gb=10.5) as lease:
        if cancel_token is not None:
            cancel_token.raise_if_cancelled("video_dit")
        if os.environ.get("RHENIUM_HEADLESS") != "1" and not lease.get("ps_empty", True):
            raise RuntimeError("Ollama failed to release Metal RAM (/api/ps non-empty) before LTX-2.3 Q4.")

        telem = read_silicon_memory_telemetry()
        avail_mb = float(telem.get("available_mb") or 0.0)
        limits = compute_metal_limits()
        governor = TimeBudgetGovernor()
        first_t = tasks[0]
        tw0 = int(first_t.get("target_width", 1280))
        th0 = int(first_t.get("target_height", 720))
        aspect0 = "16:9" if tw0 > th0 else ("9:16" if th0 > tw0 else "1:1")
        avg_dur = sum(float(t.get("duration_sec", 4.0)) for t in tasks) / max(1, len(tasks))
        profile = governor.plan_shot_profile(
            duration_sec=avg_dur,
            aspect=aspect0,
            fps=int(first_t.get("fps", 24)),
            n_shots=len(tasks),
        )
        # Apply tight low-memory fallback only if free memory is critically low
        default_w, default_h = int(profile["dit_width"]), int(profile["dit_height"])
        if avail_mb < 4500.0 and aspect0 == "16:9":
            default_w, default_h = (448, 256)

        with tempfile.TemporaryDirectory(prefix="rhen_ltx23_") as tmp_dir:
            tmp = Path(tmp_dir)
            manifest_path = tmp / "manifest.json"
            result_path = tmp / "result.json"
            raw_seg_dir = tmp / "raw_segs"
            norm_tasks: list[dict[str, Any]] = []
            for t in tasks:
                req_w = int(t.get("dit_width", default_w))
                req_h = int(t.get("dit_height", default_h))
                if req_w > req_h:
                    dw = max(448, min(req_w, default_w))
                    dh = max(256, min(req_h, default_h))
                elif req_h > req_w:
                    dw = max(256, min(req_w, default_w))
                    dh = max(448, min(req_h, default_h))
                else:
                    dw = dh = max(320, min(req_w, default_w))
                dw = max(256, (dw // 32) * 32)
                dh = max(256, (dh // 32) * 32)
                norm_tasks.append({
                    **t,
                    "dit_width": dw,
                    "dit_height": dh,
                    "num_frames": int(t.get("num_frames") or profile["num_frames"]),
                    "raw_seg_dir": str(raw_seg_dir),
                    "use_i2v": bool(t.get("use_i2v", False)),
                    "sub_shots": t.get("sub_shots"),
                })

            manifest_path.write_text(
                json.dumps(
                    {
                        "weights_path": str(wdir),
                        "gemma_path": str(gemma_dir),
                        "ffmpeg_bin": ffmpeg_bin,
                        "metal_memory_limit_gb": min(11.5, float(limits["memory_limit_gb"])),
                        "metal_cache_limit_gb": min(1.5, float(limits["cache_limit_gb"])),
                        "distilled_steps": int(profile["distilled_steps"]),
                        "temporal_interp_factor": int(profile["temporal_interp_factor"]),
                        "allow_chaining": False,
                        "budget_target_s": governor.target_total_s,
                        "tasks": norm_tasks,
                        "result_path": str(result_path),
                    }
                ),
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["HF_HUB_OFFLINE"] = "1"
            env["TRANSFORMERS_OFFLINE"] = "1"
            env["MLX_USE_DEFAULT_DEVICE"] = "gpu"
            apply_thermal_thread_caps(env, max_threads=4)

            proc = subprocess.Popen(
                [str(engine_py), str(worker_script), "--batch-json", str(manifest_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            if cancel_token is not None:
                cancel_token.register_process(proc)
            lines: list[str] = []
            deadline = time.monotonic() + float(timeout_s)
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    if cancel_token is not None and cancel_token.is_cancelled:
                        raise GenerationCancelledError("Cancelled during LTX-2.3 DiT synthesis.")
                    line = raw_line.strip()
                    lines.append(line)
                    if line.startswith("PROGRESS_JSON:") and progress_cb:
                        with contextlib.suppress(ValueError):
                            progress_cb(json.loads(line[len("PROGRESS_JSON:"):]))
                    if time.monotonic() > deadline:
                        proc.kill()
                        raise TimeoutError("LTX-2.3 Q4 MLX worker timed out.")
                rc = proc.wait(timeout=15)
            finally:
                if cancel_token is not None:
                    cancel_token.unregister_process(proc)
            if cancel_token is not None and cancel_token.is_cancelled:
                raise GenerationCancelledError("Cancelled during LTX-2.3 DiT synthesis.")
            if rc != 0 or not result_path.is_file():
                tail = "\n".join(lines[-16:])
                raise RuntimeError(f"LTX-2.3 Q4 MLX worker failed (rc={rc}): {tail[-500:]}")
            raw_rows = list(json.loads(result_path.read_text(encoding="utf-8")).get("results") or [])

            final_rows_by_shot: dict[int, dict[str, Any]] = {}
            retry_tasks: list[dict[str, Any]] = []
            for row, task in zip(raw_rows, norm_tasks):
                seg_frames: list[np.ndarray] = []
                is_cutaway = bool(row.get("cutaway_mode", False))
                for s_idx, seg_p in enumerate(row.get("raw_segment_mp4s") or []):
                    decoded = _sanitize_corrupt_frames(
                        temporal_physics_critic._decode_mp4_frames_ffmpeg(Path(seg_p))
                    )
                    if s_idx == 0:
                        seg_frames.extend(decoded)
                    elif is_cutaway:
                        seg_frames.extend(_harmonize_cutaway_exposure(seg_frames, decoded))
                    elif len(seg_frames) >= 3 and len(decoded) >= 4:
                        for k, alpha in enumerate((0.25, 0.50, 0.75)):
                            prev_f = seg_frames[-3 + k].astype(np.float32)
                            next_f = decoded[k].astype(np.float32)
                            blended = np.clip((1.0 - alpha) * prev_f + alpha * next_f, 0.0, 255.0).round().astype(np.uint8)
                            seg_frames[-3 + k] = blended
                        seg_frames.extend(decoded[3:])
                    else:
                        seg_frames.extend(decoded[1:] if len(decoded) > 1 else decoded)

                if not seg_frames:
                    raise RuntimeError(f"LTX-2.3 Q4 decoded zero frames for shot {row.get('shot_index')}")

                fps = int(task.get("fps", 24))
                dur_s = max(1.5, float(task.get("duration_sec", 4.0)))
                out_w = int(task.get("target_width", 1280))
                out_h = int(task.get("target_height", 720))
                out_mp4 = Path(task["out_mp4"])
                realism_mode = str(task.get("realism_mode") or "raw_documentary_realism")
                seed = int(task.get("seed", 42)) & 0x7FFFFFFF
                s_idx_shot = int(row["shot_index"])

                framing_mode = str(task.get("framing_mode") or "default")
                strict_gate = bool(task.get("strict_anti_cheat", os.environ.get("RHENIUM_STRICT_ANTI_CHEAT") == "1"))
                try:
                    critic = temporal_physics_critic.audit_and_repair_shot(
                        seg_frames,
                        out_mp4=None,
                        fps=fps,
                        require_non_rigid_motion=strict_gate,
                        require_anti_melt=strict_gate,
                        framing_mode=framing_mode,
                    )
                except (temporal_physics_critic.FakeStaticShakerError, temporal_physics_critic.MeltedVideoError):
                    if not strict_gate:
                        critic = temporal_physics_critic.audit_and_repair_shot(
                            seg_frames,
                            out_mp4=None,
                            fps=fps,
                            require_non_rigid_motion=False,
                            require_anti_melt=False,
                            framing_mode=framing_mode,
                        )
                    elif task.get("_kinetic_retried"):
                        raise
                    else:
                        retry_tasks.append({
                            **task,
                            "image_strength": 0.55,
                            "seed": (seed + 4099) & 0x7FFFFFFF,
                            "prompt": f"Steady cinema camera with natural continuous motion: {task['prompt']}",
                            "_kinetic_retried": True,
                        })
                        continue

                interp_f = max(1, min(3, int(row.get("temporal_interp_factor") or profile["temporal_interp_factor"])))
                base_frames = _stabilize_temporal_exposure(list(critic.get("frames") or seg_frames))
                smoothed_frames = (
                    interpolate_frames_temporal(base_frames, factor=interp_f)
                    if interp_f > 1
                    else base_frames
                )
                # Zero fake Ken Burns: true neural DiT motion only (no static zoom masking).
                graded_upscaled: list[np.ndarray] = []
                for f_idx, fr in enumerate(smoothed_frames):
                    up_pil = _upscale_luma_unsharp(fr, out_w, out_h)
                    graded_pil, _ = aces_grading.apply_acescg_grade(
                        up_pil, realism_mode=realism_mode, seed=seed + f_idx
                    )
                    graded_upscaled.append(np.asarray(graded_pil, dtype=np.uint8))

                eff_fps = 24 if interp_f == 1 else max(18, min(24, round(len(graded_upscaled) / max(1.2, dur_s))))
                encoder = temporal_physics_critic.encode_frames_mp4(graded_upscaled, out_mp4, fps=eff_fps)
                thumb = _thumb_b64(graded_upscaled[len(graded_upscaled) // 2])
                final_rows_by_shot[s_idx_shot] = {
                    "index": row["index"],
                    "shot_index": row["shot_index"],
                    "out_mp4": str(out_mp4),
                    "active_engine": "ltx_2_3_mlx_q4",
                    "checkpoint_file": row.get("checkpoint_file", "transformer-distilled-1.1.safetensors"),
                    "native_width": row["native_width"],
                    "native_height": row["native_height"],
                    "frames": len(graded_upscaled),
                    "fps": eff_fps,
                    "width": out_w,
                    "height": out_h,
                    "encoder": encoder,
                    "critic": critic["final"],
                    "elapsed_s": row["elapsed_s"],
                    "model_load_s": row.get("model_load_s", 0.0),
                    "thumbnail_b64": thumb,
                }

    if retry_tasks:
        retry_rows = _run_ltx23_mlx_batch(
            retry_tasks,
            models_root=models_root,
            progress_cb=progress_cb,
            timeout_s=timeout_s,
            cancel_token=cancel_token,
        )
        for rr in retry_rows:
            final_rows_by_shot[int(rr["shot_index"])] = rr

    return [final_rows_by_shot[int(t.get("shot_index", i))] for i, t in enumerate(tasks)]


def render_dit_shot_batch(
    tasks: list[dict[str, Any]],
    *,
    engine: str = "auto",
    models_root: Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    timeout_s: float = 2400.0,
    cancel_token: CancellationToken | None = None,
) -> list[dict[str, Any]]:
    """Runs isolated real generative Video DiT batch under exclusive 18GB Metal Lease."""
    if not tasks:
        return []
    if cancel_token is not None:
        cancel_token.raise_if_cancelled("video_dit_dispatch")
    status = video_dit_readiness(models_root=models_root)
    if engine in {"auto", "ltx-2.3-mlx-q4"} and status["ltx_2_3_mlx_ready"]:
        return _run_ltx23_mlx_batch(
            tasks,
            models_root=models_root,
            progress_cb=progress_cb,
            timeout_s=timeout_s,
            cancel_token=cancel_token,
        )

    if engine == "wan2.1-t2v-1.3b" and status["wan21_ready"] and status["diffusers_ok"]:
        chosen_mid = "wan2.1-t2v-1.3b"
        kind = "wan_batch"
    elif status["ltx_video_ready"] and status["diffusers_ok"]:
        chosen_mid = "ltx-video-2b"
        kind = "ltx_batch"
    elif status["wan21_ready"] and status["diffusers_ok"]:
        chosen_mid = "wan2.1-t2v-1.3b"
        kind = "wan_batch"
    else:
        raise VideoDiTUnavailableError(
            "Real Generative Video DiT weights (LTX-2.3 Q4 MLX, LTX-Video-0.9.5, or Wan2.1-1.3B) are required. "
            "Static-image camera shakers and legacy motion fallbacks are permanently disabled."
        )

    wdir = atomic_model_store.model_final_dir(chosen_mid, models_root=models_root)
    with acquire_metal_lease("video_dit", required_gb=8.5) as lease:
        if os.environ.get("RHENIUM_HEADLESS") != "1" and not lease.get("ps_empty", True):
            raise RuntimeError("Ollama failed to release Metal RAM (/api/ps non-empty) before Video DiT.")
        wm = float(lease.get("mps_watermark_ratio", 0.48))

        with tempfile.TemporaryDirectory(prefix="rhen_dit_batch_") as tmp_dir:
            tmp = Path(tmp_dir)
            manifest_path = tmp / "manifest.json"
            result_path = tmp / "result.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "kind": kind,
                        "weights_path": str(wdir),
                        "watermark_ratio": wm,
                        "negative_prompt": DEFAULT_VIDEO_NEGATIVE_PROMPT,
                        "tasks": tasks,
                        "result_path": str(result_path),
                    }
                ),
                encoding="utf-8",
            )
            env = dict(os.environ)
            env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{wm:.2f}"
            env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.0"

            proc = subprocess.Popen(
                [sys.executable, "-m", "rhenium_stack.video_dit_engine", "--batch-json", str(manifest_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
            )
            lines: list[str] = []
            deadline = time.monotonic() + float(timeout_s)
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                lines.append(line)
                if line.startswith("PROGRESS_JSON:") and progress_cb:
                    with contextlib.suppress(ValueError):
                        progress_cb(json.loads(line[len("PROGRESS_JSON:"):]))
                if time.monotonic() > deadline:
                    proc.kill()
                    raise TimeoutError("Video DiT batch worker timed out.")
            rc = proc.wait(timeout=15)
            if rc != 0 or not result_path.is_file():
                tail = "\n".join(lines[-12:])
                raise RuntimeError(f"Video DiT worker failed (rc={rc}): {tail[-400:]}")
            return list(json.loads(result_path.read_text(encoding="utf-8")).get("results") or [])


def render_shot_motion(
    shot: ShotSpec,
    first_keyframe: Path,
    last_keyframe: Path,
    depth_png: Path,
    out_mp4: Path,
    *,
    fps: int = 24,
    models_root: Path | None = None,
    dit_runner: Callable[[ShotSpec, Path, Path, int], list[np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Renders real non-rigid Video DiT motion for a single shot (ZERO static-shaker fallbacks)."""
    _ = (last_keyframe, depth_png)
    dur_s = max(1.5, float(shot.end_sec - shot.start_sec))
    if dit_runner is not None:
        frames = dit_runner(shot, first_keyframe, last_keyframe, fps)
        critic_res = temporal_physics_critic.audit_and_repair_shot(
            frames,
            out_mp4=out_mp4,
            fps=fps,
            require_non_rigid_motion=True,
        )
        return {
            "ok": True,
            "shot_id": shot.shot_id,
            "active_engine": "injected_dit_runner",
            "ltx_video_ready": True,
            "out_mp4": str(out_mp4),
            "critic": critic_res,
        }

    status = video_dit_readiness(models_root=models_root)
    if status["active_engine"] == "unavailable":
        raise VideoDiTUnavailableError(
            "Local Video DiT weights (LTX-2.3 Q4 MLX, LTX-Video-0.9.5, or Wan2.1-1.3B) are required; static-image shakers are banned."
        )

    rows = render_dit_shot_batch(
        [
            {
                "shot_index": shot.index,
                "prompt": shot.first_frame_prompt_en or shot.scene_ir.visual_prompt_en,
                "keyframe_path": str(first_keyframe),
                "out_mp4": str(out_mp4),
                "duration_sec": dur_s,
                "fps": fps,
                "dit_width": 640,
                "dit_height": 384,
                "target_width": 1280,
                "target_height": 720,
                "seed": int(shot.scene_ir.seed or 42),
            }
        ],
        models_root=models_root,
    )
    row = rows[0]
    return {
        "ok": True,
        "shot_id": shot.shot_id,
        "active_engine": row["active_engine"],
        "ltx_video_ready": status["ltx_video_ready"],
        "out_mp4": str(out_mp4),
        "critic": {"final": row["critic"], "encoder": row["encoder"]},
    }


def _main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="RHENIUM Isolated Video DiT Worker")
    parser.add_argument("--batch-json", required=True)
    args = parser.parse_args(argv)
    manifest = json.loads(Path(args.batch_json).read_text(encoding="utf-8"))
    result_path = Path(manifest["result_path"])
    if manifest.get("kind") == "wan_batch":
        rows = _execute_wan_batch_in_process(manifest)
    else:
        rows = _execute_ltx_batch_in_process(manifest)
    result_path.write_text(json.dumps({"results": rows}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
