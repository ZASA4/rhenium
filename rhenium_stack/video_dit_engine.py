"""Video Layer 3: Real 18GB Apple Silicon Generative Video DiT (LTX-Video-0.9.5 / Wan2.1-1.3B).

ZERO static-image camera shakers (`zoompan` / `depth_parallax_optical_flow` permanently deleted).
Executes in an isolated single-batch child process under `acquire_metal_lease("video_dit")`
after asserting Ollama `/api/ps == []`, using strict 3-phase sequential memory isolation
(T5 text encoding -> offload -> 2B DiT + tiled 3D VAE -> exit so XNU reclaims 100% RAM).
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
from typing import Any

import numpy as np
from PIL import Image

from rhenium_stack import atomic_model_store, temporal_physics_critic
from rhenium_stack.silicon_governor import acquire_metal_lease
from rhenium_stack.world_contracts import ShotSpec

VIDEO_DIT_ADAPTERS: dict[str, dict[str, Any]] = {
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
    "animatediff-sdxl-motion": {
        "name": "AnimateDiff-SDXL Temporal Motion Transformer (FP16)",
        "repo": "guoyww/animatediff-motion-adapter-sdxl-beta",
        "pipeline": "AnimateDiffSDXLPipeline",
        "ram_gb": 7.5,
        "fps": 24,
        "default_dims": {"16:9": (448, 256), "9:16": (256, 448), "1:1": (320, 320)},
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


def video_dit_readiness(models_root: Path | None = None) -> dict[str, Any]:
    """Reports local generative Video DiT weight & runtime readiness (ZERO fake shaker fallback)."""
    ltx_ready = atomic_model_store.is_model_ready("ltx-video-2b", models_root=models_root)
    wan_ready = atomic_model_store.is_model_ready("wan2.1-t2v-1.3b", models_root=models_root)
    animatediff_ready = (
        atomic_model_store.is_model_ready("animatediff-sdxl-motion", models_root=models_root)
        and atomic_model_store.is_model_ready("sdxl-turbo-local", models_root=models_root)
    )
    diffusers_ok = importlib.util.find_spec("diffusers") is not None and importlib.util.find_spec("torch") is not None
    if ltx_ready and diffusers_ok:
        active = "ltx_video_0_9_5_dit"
    elif wan_ready and diffusers_ok:
        active = "wan2_1_1_3b_dit"
    elif animatediff_ready and diffusers_ok:
        active = "animatediff_sdxl_temporal_dit"
    else:
        active = "unavailable"
    return {
        "ltx_video_ready": ltx_ready,
        "wan21_ready": wan_ready,
        "animatediff_sdxl_ready": animatediff_ready,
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


def _encode_sdxl_single(
    tok1: Any,
    tok2: Any,
    enc1: Any,
    enc2: Any,
    txt: str,
    device: str,
) -> tuple[Any, Any]:
    import torch  # type: ignore

    t1 = tok1(txt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(device)
    t2 = tok2(txt, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids.to(device)
    with torch.inference_mode():
        o1 = enc1(t1, output_hidden_states=True)
        o2 = enc2(t2, output_hidden_states=True)
        h1 = o1.hidden_states[-2]
        h2 = o2.hidden_states[-2]
        pe = torch.cat([h1, h2], dim=-1)
        ppe = o2[0]
    return pe.detach().to("cpu"), ppe.detach().to("cpu")


def _encode_sdxl_prompts_isolated(
    sdxl_dir: Path,
    prompts: list[str],
    negative_prompt: str,
    device: str,
    torch_dtype: Any,
) -> tuple[list[tuple[Any, Any]], tuple[Any, Any]]:
    """Phase 1 for AnimateDiff-SDXL: encodes all prompts with dual CLIP text encoders then frees RAM."""
    import torch  # type: ignore
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer  # type: ignore

    tok1 = CLIPTokenizer.from_pretrained(str(sdxl_dir / "tokenizer"), local_files_only=True)
    tok2 = CLIPTokenizer.from_pretrained(str(sdxl_dir / "tokenizer_2"), local_files_only=True)
    enc1 = CLIPTextModel.from_pretrained(
        str(sdxl_dir / "text_encoder"), torch_dtype=torch_dtype, variant="fp16", local_files_only=True
    ).to(device)
    enc2 = CLIPTextModelWithProjection.from_pretrained(
        str(sdxl_dir / "text_encoder_2"), torch_dtype=torch_dtype, variant="fp16", local_files_only=True
    ).to(device)
    enc1.eval()
    enc2.eval()

    try:
        pos_list = [_encode_sdxl_single(tok1, tok2, enc1, enc2, p, device) for p in prompts]
        neg_pair = _encode_sdxl_single(tok1, tok2, enc1, enc2, negative_prompt, device)
        return pos_list, neg_pair
    finally:
        del enc1, enc2, tok1, tok2
        gc.collect()
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()


def _temporal_upsample_dis_flow(frames: list[np.ndarray], target_count: int) -> list[np.ndarray]:
    """Smoothly interpolates between distinct neural video frames via DIS optical flow (zero static duplication)."""
    if len(frames) <= 1 or target_count <= len(frames):
        return frames
    try:
        import cv2  # type: ignore

        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    except (ImportError, AttributeError):
        return frames

    h, w = frames[0].shape[:2]
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    out: list[np.ndarray] = []
    n_pairs = len(frames) - 1
    for i in range(target_count):
        pos = (i / float(max(1, target_count - 1))) * n_pairs
        idx0 = min(n_pairs - 1, int(pos))
        alpha = pos - idx0
        if alpha < 0.04:
            out.append(frames[idx0])
            continue
        if alpha > 0.96:
            out.append(frames[idx0 + 1])
            continue
        f0 = frames[idx0]
        f1 = frames[idx0 + 1]
        g0 = cv2.cvtColor(f0, cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(f1, cv2.COLOR_RGB2GRAY)
        flow_f = dis.calc(g0, g1, None)
        flow_b = dis.calc(g1, g0, None)
        w0 = cv2.remap(
            f0,
            grid_x - alpha * flow_f[:, :, 0],
            grid_y - alpha * flow_f[:, :, 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        w1 = cv2.remap(
            f1,
            grid_x - (1.0 - alpha) * flow_b[:, :, 0],
            grid_y - (1.0 - alpha) * flow_b[:, :, 1],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        blended = np.clip(w0.astype(np.float32) * (1.0 - alpha) + w1.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        out.append(blended)
    return out


def _execute_animatediff_sdxl_batch_in_process(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Priority-3 Real 3D Temporal-Attention Neural Video Engine (AnimateDiff-SDXL FP16 on MPS)."""
    watermark = manifest.get("watermark_ratio")
    if watermark is not None:
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{float(watermark):.2f}"
        os.environ["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.0"

    import diffusers  # type: ignore
    import torch  # type: ignore

    if sys.platform == "darwin" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple Silicon MPS backend is required for AnimateDiff-SDXL.")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32
    adapter_dir = Path(manifest["weights_path"])
    sdxl_dir = Path(manifest["sdxl_weights_path"])
    tasks: list[dict[str, Any]] = list(manifest.get("tasks") or [])
    if not tasks:
        return []

    prompts = [str(t["prompt"]) for t in tasks]
    neg_prompt = str(manifest.get("negative_prompt") or DEFAULT_VIDEO_NEGATIVE_PROMPT)
    t_p1 = time.perf_counter()
    pos_embeds, neg_pair = _encode_sdxl_prompts_isolated(sdxl_dir, prompts, neg_prompt, device, dtype)
    enc_s = round(time.perf_counter() - t_p1, 3)

    t_load = time.perf_counter()
    adapter = diffusers.MotionAdapter.from_pretrained(
        str(adapter_dir), torch_dtype=dtype, variant="fp16", local_files_only=True
    )
    pipe = diffusers.AnimateDiffSDXLPipeline.from_pretrained(
        str(sdxl_dir),
        motion_adapter=adapter,
        text_encoder=None,
        text_encoder_2=None,
        tokenizer=None,
        tokenizer_2=None,
        torch_dtype=dtype,
        variant="fp16",
        local_files_only=True,
    )
    pipe.scheduler = diffusers.EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear"
    )
    if hasattr(pipe, "enable_attention_slicing"):
        with contextlib.suppress(RuntimeError, AttributeError):
            pipe.enable_attention_slicing(1)
    pipe.unet.to(device=device, dtype=dtype)
    load_s = round(time.perf_counter() - t_load, 3)

    # Phase 2a: Denoise all video latents in single UNet residency (guidance_scale=1.0 for SDXL-Turbo fit)
    del neg_pair
    raw_latents: list[tuple[dict[str, Any], list[Any], float]] = []
    try:
        for idx, task in enumerate(tasks):
            t0 = time.perf_counter()
            dit_w = int(task.get("dit_width", 448))
            dit_h = int(task.get("dit_height", 256))
            dur_s = max(1.5, float(task.get("duration_sec", 4.0)))
            steps = max(4, min(10, int(task.get("num_inference_steps", 5))))
            seed = int(task.get("seed", 42)) & 0x7FFFFFFF
            pe_cpu, ppe_cpu = pos_embeds[idx]
            pe = pe_cpu.to(device=device, dtype=dtype)
            ppe = ppe_cpu.to(device=device, dtype=dtype)
            n_chunks = 2 if dur_s > 3.2 else 1
            chunk_lats: list[Any] = []
            for c_idx in range(n_chunks):
                gen = torch.Generator(device="cpu").manual_seed((seed + c_idx * 37) & 0x7FFFFFFF)
                with torch.inference_mode():
                    out = pipe(
                        prompt_embeds=pe,
                        pooled_prompt_embeds=ppe,
                        num_frames=16,
                        width=dit_w,
                        height=dit_h,
                        num_inference_steps=steps,
                        guidance_scale=1.0,
                        generator=gen,
                        output_type="latent",
                    )
                chunk_lats.append(out.frames.detach().to("cpu"))
            raw_latents.append((task, chunk_lats, time.perf_counter() - t0))
    finally:
        pipe.unet = None
        del adapter, pos_embeds
        gc.collect()
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    # Phase 2b: FP32 Sliced VAE Decode -> Anti-Shaker Gate -> DIS Optical-Flow 24fps -> VideoToolbox
    pipe.vae.to(device=device, dtype=torch.float32)
    if hasattr(pipe.vae, "enable_slicing"):
        with contextlib.suppress(RuntimeError, AttributeError):
            pipe.vae.enable_slicing()
    if hasattr(pipe.vae, "enable_tiling"):
        with contextlib.suppress(RuntimeError, AttributeError):
            pipe.vae.enable_tiling()

    scaling = float(getattr(pipe.vae.config, "scaling_factor", 0.13025))
    results: list[dict[str, Any]] = []
    try:
        for idx, (task, chunk_lats, denoise_s) in enumerate(raw_latents):
            t_dec0 = time.perf_counter()
            out_w = int(task.get("target_width", 1280))
            out_h = int(task.get("target_height", 720))
            fps = max(16, min(30, int(task.get("fps", 24))))
            dur_s = max(1.5, float(task.get("duration_sec", 4.0)))
            out_mp4 = Path(task["out_mp4"])

            chunk_frame_lists: list[list[np.ndarray]] = []
            proc = getattr(pipe, "video_processor", None) or getattr(pipe, "image_processor", None)
            with torch.inference_mode():
                for latents_cpu in chunk_lats:
                    n_f = int(latents_cpu.shape[2])
                    c_frames: list[np.ndarray] = []
                    for fi in range(n_f):
                        lat_f = (latents_cpu[:, :, fi, :, :].to(device=device, dtype=torch.float32)) / scaling
                        dec = pipe.vae.decode(lat_f, return_dict=False)[0]
                        if proc is not None:
                            pil_f = proc.postprocess(dec, output_type="pil")[0]
                            c_frames.append(np.asarray(pil_f.convert("RGB"), dtype=np.uint8))
                        else:
                            arr = ((dec[0].permute(1, 2, 0).detach().cpu().numpy() * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)
                            c_frames.append(arr)
                    chunk_frame_lists.append(c_frames)

            # Smoothly cross-blend chunk boundary over 3 frames if 2 chunks were generated
            if len(chunk_frame_lists) == 1:
                raw_frames = chunk_frame_lists[0]
            else:
                a_fr, b_fr = chunk_frame_lists[0], chunk_frame_lists[1]
                blend_k = min(3, len(a_fr), len(b_fr))
                raw_frames = list(a_fr[:-blend_k])
                for bi in range(blend_k):
                    alpha = (bi + 1) / float(blend_k + 1)
                    mix = np.clip(a_fr[-blend_k + bi].astype(np.float32) * (1.0 - alpha) + b_fr[bi].astype(np.float32) * alpha, 0, 255).astype(np.uint8)
                    raw_frames.append(mix)
                raw_frames.extend(b_fr[blend_k:])

            if not raw_frames or float(raw_frames[0].var()) < 15.0:
                raise RuntimeError(f"AnimateDiff-SDXL produced degenerate frame variance for shot {idx}")

            critic = temporal_physics_critic.audit_and_repair_shot(
                raw_frames,
                out_mp4=None,
                fps=fps,
                require_non_rigid_motion=True,
            )

            # Save middle neural frame for CLIP Pixel Anachronism Auditor if requested
            kf_out = task.get("keyframe_path")
            if kf_out:
                kf_p = Path(kf_out)
                kf_p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(raw_frames[len(raw_frames) // 2], mode="RGB").save(kf_p, format="PNG")

            target_frames = max(len(raw_frames), round(dur_s * fps))
            smooth_frames = _temporal_upsample_dis_flow(raw_frames, target_frames)
            upscaled = [
                np.asarray(Image.fromarray(fr, mode="RGB").resize((out_w, out_h), Image.Resampling.LANCZOS), dtype=np.uint8)
                for fr in smooth_frames
            ]
            encoder = temporal_physics_critic.encode_frames_mp4(upscaled, out_mp4, fps=fps)
            thumb = _thumb_b64(upscaled[len(upscaled) // 2])
            shot_elapsed = round(denoise_s + (time.perf_counter() - t_dec0), 3)

            row = {
                "index": idx,
                "shot_index": int(task.get("shot_index", idx)),
                "out_mp4": str(out_mp4),
                "active_engine": "animatediff_sdxl_temporal_dit",
                "raw_neural_frames": len(raw_frames),
                "frames": len(upscaled),
                "fps": fps,
                "width": out_w,
                "height": out_h,
                "encoder": encoder,
                "critic": critic["final"],
                "elapsed_s": shot_elapsed,
                "text_encode_s": enc_s if idx == 0 else 0.0,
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
    finally:
        pipe.vae = None
        del pipe
        gc.collect()
        if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    return results


def render_dit_shot_batch(
    tasks: list[dict[str, Any]],
    *,
    engine: str = "auto",
    models_root: Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    timeout_s: float = 900.0,
) -> list[dict[str, Any]]:
    """Runs isolated real generative Video DiT batch under exclusive 18GB Metal Lease."""
    if not tasks:
        return []
    status = video_dit_readiness(models_root=models_root)
    sdxl_dir: Path | None = None
    if engine == "wan2.1-t2v-1.3b" and status["wan21_ready"] and status["diffusers_ok"]:
        chosen_mid = "wan2.1-t2v-1.3b"
        kind = "wan_batch"
    elif engine == "animatediff-sdxl-motion" and status["animatediff_sdxl_ready"] and status["diffusers_ok"]:
        chosen_mid = "animatediff-sdxl-motion"
        kind = "animatediff_sdxl_batch"
        sdxl_dir = atomic_model_store.model_final_dir("sdxl-turbo-local", models_root=models_root)
    elif status["ltx_video_ready"] and status["diffusers_ok"]:
        chosen_mid = "ltx-video-2b"
        kind = "ltx_batch"
    elif status["wan21_ready"] and status["diffusers_ok"]:
        chosen_mid = "wan2.1-t2v-1.3b"
        kind = "wan_batch"
    elif status["animatediff_sdxl_ready"] and status["diffusers_ok"]:
        chosen_mid = "animatediff-sdxl-motion"
        kind = "animatediff_sdxl_batch"
        sdxl_dir = atomic_model_store.model_final_dir("sdxl-turbo-local", models_root=models_root)
    else:
        raise VideoDiTUnavailableError(
            "Real Generative Video DiT weights (LTX-Video-0.9.5, Wan2.1-1.3B, or AnimateDiff-SDXL) and torch/diffusers are required. "
            "Static-image camera shakers are permanently disabled."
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
                        "sdxl_weights_path": str(sdxl_dir) if sdxl_dir else None,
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
            "Local Video DiT weights (LTX-Video-0.9.5 or Wan2.1-1.3B) are required; static-image shakers are banned."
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
    elif manifest.get("kind") == "animatediff_sdxl_batch":
        rows = _execute_animatediff_sdxl_batch_in_process(manifest)
    else:
        rows = _execute_ltx_batch_in_process(manifest)
    result_path.write_text(json.dumps({"results": rows}), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
