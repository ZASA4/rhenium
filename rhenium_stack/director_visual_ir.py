"""Director, Real 3D Camera-Projected Spatial Proxy & Optics Physics Engine (RHENIUM v1.0)."""
from __future__ import annotations

import math
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from rhenium_stack.world_contracts import (
    CameraPose,
    CameraRig,
    MapSpec,
    OpticsConfig,
    SceneGraphIR,
    SceneObject3D,
    VisualGroundingPack,
    WorldBible,
)

_CINEMA_RE = ("cinematic", "drama", "dramatic", "epic", "rim light", "anamorphic", "سينمائ", "درامي", "ملحمي")
_DOC_RE = ("documentary", "realistic", "historical", "photojournal", "candid", "35mm", "وثائقي", "واقعي", "تاريخي", "فوتوغرافي")


def calibrate_realism_vs_cinema(prompt: str, era_tag: str = "") -> tuple[Literal["raw_documentary_realism", "cinematic_drama"], str, dict[str, Any]]:
    """Analytically classifies scene intent into raw documentary realism vs cinematic drama."""
    low = f"{prompt} {era_tag}".lower()
    if any(k in low for k in _CINEMA_RE) and not any(k in low for k in ("raw documentary", "وثائقي واقعي")):
        return ("cinematic_drama", "Dramatic/cinematic cues; 35mm anamorphic contrast & warm rim light.", {"focal_mm": 35.0, "f_stop": 2.4, "sun_elev": 16.0, "rayleigh": 0.30, "mie": 0.24})
    if any(k in low for k in _DOC_RE) or era_tag in {"abbasid", "umayyad", "ottoman", "andalusian", "mamluk"}:
        return ("raw_documentary_realism", "Historical/documentary realism; natural daylight, 35mm candid optics.", {"focal_mm": 35.0, "f_stop": 5.6, "sun_elev": 34.0, "rayleigh": 0.22, "mie": 0.14})
    return ("raw_documentary_realism", "Default natural documentary calibration.", {"focal_mm": 50.0, "f_stop": 4.0, "sun_elev": 30.0, "rayleigh": 0.20, "mie": 0.12})


def compute_pinhole_intrinsics(focal_mm: float, sensor_width_mm: float, width: int, height: int) -> np.ndarray:
    fx = (focal_mm / max(1.0, sensor_width_mm)) * width
    return np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def compute_look_at_extrinsics(pos: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    p, t = np.array(pos, dtype=np.float64), np.array(target, dtype=np.float64)
    fwd = (t - p) / max(1e-6, np.linalg.norm(t - p))
    up_ref = np.array([0.0, 1.0, 0.0] if abs(float(fwd[2])) > 0.98 else [0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_ref)
    right /= max(1e-6, np.linalg.norm(right))
    up = np.cross(right, fwd)
    r_mat = np.vstack([right, -up, fwd])
    return r_mat, -r_mat @ p


def compute_dof_coc_mm(focal_mm: float, f_stop: float, focus_dist_m: float = 18.0, obj_dist_m: float = 24.0) -> float:
    f_m, s1, s2 = focal_mm / 1000.0, max(0.5, focus_dist_m), max(0.5, obj_dist_m)
    return round(min(0.25, abs(s2 - s1) / s2 * (f_m * f_m) / max(1e-4, f_stop * (s1 - f_m)) * 1000.0), 4)


def generate_camera_trajectory(camera_style: str, start_pos: tuple[float, float, float], look_at: tuple[float, float, float], num_steps: int = 8) -> list[CameraPose]:
    poses: list[CameraPose] = []
    sx, sy, sz = start_pos
    for i in range(max(2, num_steps)):
        u = i / max(1, num_steps - 1)
        ease = u * u * (3.0 - 2.0 * u)
        if camera_style == "zoom_in":
            pos = (sx, sy * (1.0 - 0.28 * ease), sz * (1.0 - 0.1 * ease))
        elif camera_style == "pan_left":
            pos = (sx - 4.5 * (ease - 0.5), sy, sz)
        elif camera_style == "pan_right":
            pos = (sx + 4.5 * (ease - 0.5), sy, sz)
        elif camera_style == "orbit":
            ang = 0.35 * (ease - 0.5)
            pos = (sx * math.cos(ang) - sy * math.sin(ang), sx * math.sin(ang) + sy * math.cos(ang), sz)
        else:
            pos = (sx, sy, sz + 0.25 * math.sin(u * math.pi))
        poses.append(CameraPose(t=round(u, 3), position_m=tuple(round(v, 3) for v in pos), look_at_m=look_at))
    return poses


def compile_scene_ir(
    prompt: str,
    *,
    research_pack: VisualGroundingPack,
    world_bible: WorldBible | None = None,
    time_t: float = 0.0,
    camera_style: str = "zoom_in",
    seed: int = 42,
    signage_text: str | None = None,
    map_spec: MapSpec | None = None,
) -> SceneGraphIR:
    mode, rationale, opt = calibrate_realism_vs_cinema(prompt, research_pack.era_tag)
    focal_mm = float(opt["focal_mm"])
    cam_pos, look_at = (0.0, -22.0, 5.2), (0.0, 0.0, 4.5)
    az_rad, el_rad = math.radians(135.0), math.radians(float(opt["sun_elev"]))
    sun_vec = (round(math.cos(el_rad) * math.cos(az_rad), 4), round(math.cos(el_rad) * math.sin(az_rad), 4), round(math.sin(el_rad), 4))
    prims = list(research_pack.identity_anchors.get("primitives") or ["ArchStructure", "TerrainPlane"])
    mat_tag = next(iter(research_pack.pbr_materials.keys()), "baked_brick")
    objs = [SceneObject3D(object_id="terrain_ground", entity_ref="courtyard_ground", primitive="TerrainPlane", position_m=(0.0, 0.0, 0.0), size_m=(48.0, 48.0, 0.2), material_tag="limestone_earth", era_tag=research_pack.era_tag)]
    if "SpiralTower" in prims:
        objs.append(SceneObject3D(object_id="hero_tower", entity_ref="spiral_minaret", primitive="SpiralTower", position_m=(0.0, 4.0, 7.5), size_m=(7.0, 7.0, 15.0), material_tag=mat_tag, era_tag=research_pack.era_tag))
    elif "Dome" in prims:
        objs.append(SceneObject3D(object_id="hero_dome", entity_ref="central_dome", primitive="Dome", position_m=(0.0, 4.0, 6.0), size_m=(8.0, 8.0, 6.0), material_tag=mat_tag, era_tag=research_pack.era_tag))
    if "ArchStructure" in prims:
        objs.append(SceneObject3D(object_id="arcade_left", entity_ref="courtyard_arcade", primitive="ArchStructure", position_m=(-6.5, 0.0, 2.5), size_m=(4.5, 2.0, 5.0), material_tag=mat_tag, era_tag=research_pack.era_tag))
    objs.append(SceneObject3D(object_id="actor_1", entity_ref="historical_observer", primitive="ActorCapsule", position_m=(3.5, -5.5, 0.9), size_m=(0.7, 0.7, 1.8), material_tag="woven_linen_robe", era_tag=research_pack.era_tag))
    if signage_text:
        objs.append(SceneObject3D(object_id="signage_1", entity_ref="epigraphy_plaque", primitive="SignageQuad", position_m=(-6.5, -1.2, 3.8), size_m=(3.8, 0.2, 1.2), material_tag="carved_stone_plaque", era_tag=research_pack.era_tag, signage_text=signage_text))

    mat_desc = ", ".join(f"{k} ({v.get('albedo_hex', '')})" for k, v in research_pack.pbr_materials.items())
    prop_desc = ", ".join(f"{k}={v}" for k, v in research_pack.proportions.items())
    vis_prompt = (
        f"{mode.replace('_', ' ')} 35mm full-frame f/{opt['f_stop']} documentary photograph of {research_pack.subject}, "
        f"era {research_pack.era_tag}, physical proportions [{prop_desc}], authentic materials [{mat_desc}], "
        f"ornament {research_pack.ornament_spec.get('pattern', 'geometric')}, natural directional sunlight elevation {opt['sun_elev']} deg, "
        f"atmospheric Rayleigh scatter {opt['rayleigh']}, crisp architectural masonry and foreground figure grounding, accurate shadow geometry, zero gibberish text"
    )
    lang: Literal["ar", "en"] = "ar" if any("\u0600" <= c <= "\u06ff" for c in prompt) else "en"
    return SceneGraphIR(
        scene_id=f"sc_{uuid.uuid4().hex[:8]}", bible_id=world_bible.bible_id if world_bible else None, time_t=time_t, era_tag=research_pack.era_tag,
        language=lang, narration=prompt, visual_prompt_en=vis_prompt,
        camera=CameraRig(focal_mm=focal_mm, f_stop=float(opt["f_stop"]), position_m=cam_pos, look_at_m=look_at, fov_deg=round(2.0 * math.degrees(math.atan(18.0 / focal_mm)), 2), dof_coc_mm=compute_dof_coc_mm(focal_mm, float(opt["f_stop"])), trajectory_poses=generate_camera_trajectory(camera_style, cam_pos, look_at)),
        optics=OpticsConfig(sun_elevation_deg=float(opt["sun_elev"]), sun_vector=sun_vec, rayleigh_scatter=float(opt["rayleigh"]), mie_haze=float(opt["mie"]), realism_mode=mode, realism_rationale=rationale),
        objects=objs, map_spec=map_spec, signage_items=[{"object_id": "signage_1", "text": signage_text}] if signage_text else [],
        identity_vectors={k: v["vec"] for k, v in research_pack.identity_anchors.items() if isinstance(v, dict) and "vec" in v}, seed=seed,
    )


def _object_tris(obj: SceneObject3D) -> np.ndarray:
    cx, cy, cz = obj.position_m
    sx, sy, sz = obj.size_m
    if obj.primitive == "TerrainPlane":
        hx, hy = sx * 0.5, sy * 0.5
        v = np.array([[cx - hx, cy - hy, 0.0], [cx + hx, cy - hy, 0.0], [cx + hx, cy + hy, 0.0], [cx - hx, cy + hy, 0.0]], dtype=np.float64)
        return v[np.array([(0, 1, 2), (0, 2, 3)])]
    if obj.primitive in {"SpiralTower", "Minaret", "Dome", "ActorCapsule"}:
        tiers, segs, tris, z0 = (6 if obj.primitive == "SpiralTower" else 4), 10, [], cz - sz * 0.5
        for ti in range(tiers):
            r0, r1 = (sx * 0.5) * (1.0 - 0.65 * (ti / tiers)), (sx * 0.5) * (1.0 - 0.65 * ((ti + 1) / tiers))
            za, zb = z0 + sz * (ti / tiers), z0 + sz * ((ti + 1) / tiers)
            for k in range(segs):
                a0, a1 = 2 * math.pi * k / segs, 2 * math.pi * (k + 1) / segs
                p00, p10 = [cx + r0 * math.cos(a0), cy + r0 * math.sin(a0), za], [cx + r0 * math.cos(a1), cy + r0 * math.sin(a1), za]
                p01, p11 = [cx + r1 * math.cos(a0), cy + r1 * math.sin(a0), zb], [cx + r1 * math.cos(a1), cy + r1 * math.sin(a1), zb]
                tris.append(np.array([[p00, p10, p11], [p00, p11, p01]], dtype=np.float64))
        return np.concatenate(tris, axis=0)
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    v = np.array([[cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz], [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz], [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz], [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz]], dtype=np.float64)
    return v[np.array([(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)])]


def render_3d_proxy(scene_ir: SceneGraphIR, out_dir: Path, *, width: int = 512, height: int = 288) -> dict[str, Any]:
    """True pinhole K*[R|t] Z-buffer rasterizer writing Metric Depth, World Normals & Instance Mask."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    K = compute_pinhole_intrinsics(scene_ir.camera.focal_mm, scene_ir.camera.sensor_width_mm, width, height)
    R, t_vec = compute_look_at_extrinsics(scene_ir.camera.position_m, scene_ir.camera.look_at_m)
    zbuf = np.full((height, width), np.inf, dtype=np.float32)
    nbuf = np.zeros((height, width, 3), dtype=np.float32)
    nbuf[:, :, 2] = 1.0
    ibuf = np.zeros((height, width), dtype=np.uint8)
    bboxes, signage_quads = {}, {}

    for oid_idx, obj in enumerate(scene_ir.objects, start=1):
        tris = _object_tris(obj)
        cam_pts = (R @ tris.reshape(-1, 3).T).T + t_vec
        proj = (K @ cam_pts.T).T
        z_cam = cam_pts[:, 2].reshape(-1, 3)
        u_px = (proj[:, 0] / np.maximum(0.1, proj[:, 2])).reshape(-1, 3)
        v_px = (proj[:, 1] / np.maximum(0.1, proj[:, 2])).reshape(-1, 3)
        if obj.primitive == "SignageQuad":
            cx, cy, cz = obj.position_m
            hx, hz = obj.size_m[0] * 0.5, obj.size_m[2] * 0.5
            cp = (R @ np.array([[cx - hx, cy, cz + hz], [cx + hx, cy, cz + hz], [cx + hx, cy, cz - hz], [cx - hx, cy, cz - hz]], dtype=np.float64).T).T + t_vec
            pr = (K @ cp.T).T
            signage_quads[obj.object_id] = [[round(float(pr[k, 0] / max(0.1, pr[k, 2])), 2), round(float(pr[k, 1] / max(0.1, pr[k, 2])), 2)] for k in range(4)]

        for ti in range(len(tris)):
            if np.any(z_cam[ti] <= 0.2):
                continue
            nrm = np.cross(tris[ti, 1] - tris[ti, 0], tris[ti, 2] - tris[ti, 0])
            n_len = np.linalg.norm(nrm)
            if n_len < 1e-6:
                continue
            nrm = (nrm / n_len).astype(np.float32)
            xs, ys = u_px[ti], v_px[ti]
            x0, x1 = max(0, math.floor(xs.min())), min(width - 1, math.ceil(xs.max()))
            y0, y1 = max(0, math.floor(ys.min())), min(height - 1, math.ceil(ys.max()))
            denom = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
            if x1 <= x0 or y1 <= y0 or abs(denom) < 1e-5:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32), np.arange(y0, y1 + 1, dtype=np.float32))
            w0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / denom
            w1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / denom
            inside = (w0 >= 0.0) & (w1 >= 0.0) & ((1.0 - w0 - w1) >= 0.0)
            if np.any(inside):
                z_i = w0 * z_cam[ti, 0] + w1 * z_cam[ti, 1] + (1.0 - w0 - w1) * z_cam[ti, 2]
                sub_z = zbuf[y0 : y1 + 1, x0 : x1 + 1]
                closer = inside & (z_i < sub_z)
                if np.any(closer):
                    sub_z[closer] = z_i[closer]
                    nbuf[y0 : y1 + 1, x0 : x1 + 1][closer] = nrm
                    ibuf[y0 : y1 + 1, x0 : x1 + 1][closer] = oid_idx
        ys_i, xs_i = np.where(ibuf == oid_idx)
        if ys_i.size > 0 and obj.primitive != "TerrainPlane":
            bboxes[obj.object_id] = [int(xs_i.min()), int(ys_i.min()), int(xs_i.max()), int(ys_i.max())]

    finite = np.isfinite(zbuf)
    far = float(np.max(zbuf[finite])) if np.any(finite) else 60.0
    z_clean = np.where(finite, zbuf, far + 10.0)
    z_min, z_max = float(z_clean.min()), max(float(z_clean.max()), float(z_clean.min()) + 1.0)
    depth_u8 = np.clip((1.0 - (z_clean - z_min) / (z_max - z_min)) * 255.0, 0, 255).astype(np.uint8)
    norm_u8 = np.clip((nbuf + 1.0) * 127.5, 0, 255).astype(np.uint8)
    depth_p, norm_p, mask_p = out_dir / "proxy_depth.png", out_dir / "proxy_normal.png", out_dir / "proxy_instance.png"
    Image.fromarray(depth_u8, mode="L").save(depth_p)
    Image.fromarray(norm_u8, mode="RGB").save(norm_p)
    Image.fromarray(ibuf, mode="L").save(mask_p)
    return {"depth_png": str(depth_p), "normal_png": str(norm_p), "instance_mask_png": str(mask_p), "depth_std": round(float(depth_u8.std()), 2), "normal_channels": 3, "instance_bboxes": bboxes, "signage_quads_2d": signage_quads, "elapsed_s": round(time.perf_counter() - t0, 3)}
