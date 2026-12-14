"""Video Layer 3: Pluggable Guided Video DiT (LTX-Video / Wan2.1 / Hunyuan) & 3D Depth-Parallax Motion."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rhenium_stack import atomic_model_store
from rhenium_stack.silicon_governor import acquire_metal_lease
from rhenium_stack.temporal_physics_critic import audit_and_repair_shot
from rhenium_stack.world_contracts import CameraPose, MotionSpec, ShotSpec

VIDEO_DIT_ADAPTERS: dict[str, dict[str, Any]] = {
    "ltx-video-2b": {"name": "LTX-Video 2B", "pipeline": "LTXImageToVideoPipeline", "ram_gb": 8.0, "fps": 24},
    "wan2.1-t2v-1.3b": {"name": "Wan2.1-T2V-1.3B", "pipeline": "WanPipeline", "ram_gb": 8.0, "fps": 16},
    "hunyuan-video": {"name": "HunyuanVideo", "pipeline": "HunyuanVideoPipeline", "ram_gb": 12.0, "fps": 24},
}


def video_dit_readiness(models_root: Path | None = None) -> dict[str, Any]:
    """Reports local Video DiT cache & runtime readiness without failing if weights are not cached."""
    ltx_ready = atomic_model_store.is_model_ready("ltx-video-2b", models_root=models_root)
    wan_ready = atomic_model_store.is_model_ready("wan2.1-t2v-1.3b", models_root=models_root)
    diffusers_ok = importlib.util.find_spec("diffusers") is not None and importlib.util.find_spec("torch") is not None
    active = "ltx_video_dit" if (ltx_ready and diffusers_ok) else "depth_parallax_optical_flow"
    return {
        "ltx_video_ready": ltx_ready,
        "wan21_ready": wan_ready,
        "diffusers_ok": diffusers_ok,
        "active_engine": active,
        "adapters": list(VIDEO_DIT_ADAPTERS.keys()),
    }


def synthesize_depth_parallax_motion(
    first_frame: Image.Image,
    last_frame: Image.Image,
    depth_map: Path | np.ndarray,
    camera_poses: list[CameraPose],
    motion: MotionSpec,
    *,
    num_frames: int = 24,
) -> list[np.ndarray]:
    """Multi-plane 3D-Proxy inverse-depth parallax + bidirectional flow + dust/atmosphere motion."""
    f0 = np.asarray(first_frame.convert("RGB"), dtype=np.float32)
    h, w = f0.shape[:2]
    f1 = np.asarray(last_frame.convert("RGB").resize((w, h)), dtype=np.float32)
    if isinstance(depth_map, np.ndarray):
        d_raw = depth_map.astype(np.float32)
    else:
        with Image.open(depth_map) as dim:
            d_raw = np.asarray(dim.convert("L").resize((w, h)), dtype=np.float32)
    depth_norm = np.clip(d_raw / max(1.0, float(d_raw.max())), 0.05, 1.0)

    # Inverse-depth velocity scaling: foreground pixels shift faster along camera trajectory
    p_start = camera_poses[0].position_m if camera_poses else (0.0, -22.0, 5.2)
    p_end = camera_poses[-1].position_m if camera_poses else (1.5, -18.0, 4.8)
    dx_cam = float(p_end[0] - p_start[0])
    dz_cam = float(p_end[2] - p_start[2])
    dy_zoom = float(p_end[1] - p_start[1])

    grid_y, grid_x = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    cx, cy = w * 0.5, h * 0.5
    rng = np.random.default_rng(17)
    dust_field = rng.normal(0.0, 1.0, (max(8, h // 4), max(8, w // 4))).astype(np.float32)
    dust_full = np.asarray(Image.fromarray(np.clip(dust_field * 25.0 + 128.0, 0, 255).astype(np.uint8)).resize((w, h)), dtype=np.float32) - 128.0

    # Actor motion local mask (foreground lower-center band)
    actor_vx = float((motion.actor_motion or {}).get("velocity_mps", 1.0)) * 6.0
    actor_mask = ((depth_norm > 0.55) & (grid_y > h * 0.45)).astype(np.float32)

    frames: list[np.ndarray] = []
    for fi in range(max(2, num_frames)):
        t = fi / max(1, num_frames - 1)
        # Bidirectional temporal blend weighted by depth parallax
        zoom = 1.0 + (0.08 if abs(dy_zoom) > 0.5 else 0.04) * t * (0.6 + 0.8 * depth_norm)
        shift_x = (-dx_cam * 6.0 * t) * (0.4 + 1.2 * depth_norm) + actor_vx * t * actor_mask
        shift_y = (-dz_cam * 4.0 * t) * (0.4 + 1.0 * depth_norm)

        sx = np.clip(cx + (grid_x - cx) / zoom - shift_x, 0.0, w - 1.0)
        sy = np.clip(cy + (grid_y - cy) / zoom - shift_y, 0.0, h - 1.0)
        ix, iy = np.round(sx).astype(np.int32), np.round(sy).astype(np.int32)

        warped_0 = f0[iy, ix]
        # Reverse warp from last_frame back to current t
        t_rev = 1.0 - t
        sx_r = np.clip(cx + (grid_x - cx) / (1.0 + 0.05 * t_rev) + shift_x * (t_rev / max(0.1, t + 0.1)) * 0.3, 0.0, w - 1.0)
        sy_r = np.clip(cy + (grid_y - cy) / (1.0 + 0.05 * t_rev) + shift_y * (t_rev / max(0.1, t + 0.1)) * 0.3, 0.0, h - 1.0)
        warped_1 = f1[np.round(sy_r).astype(np.int32), np.round(sx_r).astype(np.int32)]

        blended = warped_0 * (1.0 - t) + warped_1 * t
        # Drifting atmospheric dust advection
        drift_px = int(fi * 3) % w
        dust_shift = np.roll(dust_full, drift_px, axis=1) * 0.14 * (1.0 - depth_norm * 0.4)
        out = np.clip(blended + dust_shift[:, :, None], 0.0, 255.0).astype(np.uint8)
        frames.append(out)
    return frames


def render_shot_motion(
    shot: ShotSpec,
    first_keyframe: Path,
    last_keyframe: Path,
    depth_png: Path,
    out_mp4: Path,
    *,
    fps: int = 24,
    models_root: Path | None = None,
) -> dict[str, Any]:
    """Renders real motion for a shot via LTX-Video DiT (when cached) or 3D-Proxy Optical-Flow."""
    status = video_dit_readiness(models_root=models_root)
    n_frames = max(16, round(max(1.0, shot.end_sec - shot.start_sec) * fps))
    n_frames = min(n_frames, 72)  # crisp bounded frame budget per shot segment

    if status["active_engine"] == "ltx_video_dit":
        with acquire_metal_lease("video_dit", required_gb=8.0):
            import diffusers  # type: ignore
            import torch  # type: ignore

            wdir = atomic_model_store.model_final_dir("ltx-video-2b", models_root=models_root)
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "mps" else torch.float32
            pipe = diffusers.LTXImageToVideoPipeline.from_pretrained(str(wdir), torch_dtype=dtype).to(device)
            try:
                with Image.open(first_keyframe) as im:
                    res = pipe(
                        prompt=shot.first_frame_prompt_en,
                        image=im.convert("RGB"),
                        num_frames=((n_frames - 1) // 8) * 8 + 1,
                        num_inference_steps=20,
                    )
                frames = [np.asarray(fr.convert("RGB"), dtype=np.uint8) for fr in res.frames[0]]
            finally:
                del pipe
    else:
        with Image.open(first_keyframe) as im0, Image.open(last_keyframe) as im1:
            frames = synthesize_depth_parallax_motion(
                im0, im1, depth_png, shot.scene_ir.camera.trajectory_poses, shot.motion, num_frames=n_frames
            )

    critic_res = audit_and_repair_shot(frames, out_mp4=out_mp4, fps=fps)
    return {
        "ok": True,
        "shot_id": shot.shot_id,
        "active_engine": status["active_engine"],
        "ltx_video_ready": status["ltx_video_ready"],
        "out_mp4": str(out_mp4),
        "critic": critic_res,
    }
