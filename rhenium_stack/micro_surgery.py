"""Stage 3: Instance Micro-Surgery (ROI Detection + Local High-Res Refine + Multi-Band Blend)."""
from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image


def detect_local_rois(
    image: Image.Image,
    *,
    instance_bboxes: dict[str, list[int]] | None = None,
    vlm_defect_regions: list[str] | None = None,
    max_rois: int = 3,
) -> tuple[list[dict[str, Any]], str]:
    """Detects high-salience ROIs via 3D Proxy bboxes, VLM defect hints, OpenCV Haar faces, or Sobel saliency."""
    w, h = image.size
    rois: list[dict[str, Any]] = []
    source = "sobel_saliency"

    if instance_bboxes:
        for obj_id, bb in instance_bboxes.items():
            if len(bb) == 4:
                x0, y0, x1, y1 = [int(v) for v in bb]
                if (x1 - x0) >= 12 and (y1 - y0) >= 12:
                    rois.append({"label": obj_id, "bbox": [max(0, x0), max(0, y0), min(w, x1), min(h, y1)], "source": "3d_proxy"})
        if rois:
            source = "3d_proxy_instance_mask"

    if not rois and vlm_defect_regions:
        region_map = {
            "face": [int(w * 0.30), int(h * 0.12), int(w * 0.70), int(h * 0.58)],
            "hands": [int(w * 0.25), int(h * 0.42), int(w * 0.75), int(h * 0.85)],
            "horse": [int(w * 0.18), int(h * 0.28), int(w * 0.82), int(h * 0.88)],
            "foreground": [int(w * 0.15), int(h * 0.35), int(w * 0.85), int(h * 0.92)],
            "center": [int(w * 0.22), int(h * 0.20), int(w * 0.78), int(h * 0.80)],
        }
        for reg in vlm_defect_regions[:max_rois]:
            rl = str(reg).lower()
            matched_bb = next((bb for key, bb in region_map.items() if key in rl), region_map["center"])
            rois.append({"label": f"vlm_{rl[:20]}", "bbox": matched_bb, "source": "vlm_critic"})
        if rois:
            source = "vlm_defect_regions"

    if not rois:
        with contextlib.suppress(ImportError, RuntimeError, AttributeError):
            import cv2  # type: ignore

            gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
            cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
            clf = cv2.CascadeClassifier(cascade_path)
            if not clf.empty():
                faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))
                for idx, (fx, fy, fw, fh) in enumerate(faces[:max_rois]):
                    rois.append({"label": f"face_{idx}", "bbox": [int(fx), int(fy), int(fx + fw), int(fy + fh)], "source": "cv2_haar"})
                if rois:
                    source = "cv2_haar_face"

    if not rois:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
        gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
        grad = gx + gy
        gh, gw = max(24, h // 3), max(24, w // 3)
        best_score, best_box = -1.0, [w // 4, h // 4, (3 * w) // 4, (3 * h) // 4]
        for yy in range(0, max(1, h - gh + 1), max(8, h // 8)):
            for xx in range(0, max(1, w - gw + 1), max(8, w // 8)):
                sc = float(grad[yy : yy + gh, xx : xx + gw].mean())
                if sc > best_score:
                    best_score = sc
                    best_box = [xx, yy, min(w, xx + gw), min(h, yy + gh)]
        rois.append({"label": "focal_roi_0", "bbox": best_box, "source": "sobel_saliency"})

    return rois[:max_rois], source


def _downsample_2x(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    h2, w2 = max(1, h // 2), max(1, w // 2)
    trimmed = arr[: h2 * 2, : w2 * 2]
    return trimmed.reshape(h2, 2, w2, 2, *arr.shape[2:]).mean(axis=(1, 3))


def _upsample_to(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return np.asarray(pil.resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.float32)


def laplacian_pyramid_blend(
    base_rgb: np.ndarray,
    patch_rgb: np.ndarray,
    mask_f32: np.ndarray,
    levels: int = 3,
) -> np.ndarray:
    """Multi-band Laplacian pyramid blend eliminating patch boundary seams."""
    a, b, m = base_rgb.astype(np.float32), patch_rgb.astype(np.float32), mask_f32.astype(np.float32)
    gp_a, gp_b, gp_m = [a], [b], [m]
    for _ in range(levels):
        if min(gp_a[-1].shape[:2]) < 16:
            break
        gp_a.append(_downsample_2x(gp_a[-1]))
        gp_b.append(_downsample_2x(gp_b[-1]))
        gp_m.append(_downsample_2x(gp_m[-1]))

    lp_a, lp_b = [gp_a[-1]], [gp_b[-1]]
    for lvl in range(len(gp_a) - 1, 0, -1):
        th, tw = gp_a[lvl - 1].shape[:2]
        lp_a.append(gp_a[lvl - 1] - _upsample_to(gp_a[lvl], th, tw))
        lp_b.append(gp_b[lvl - 1] - _upsample_to(gp_b[lvl], th, tw))

    blended = lp_a[0] * (1.0 - gp_m[-1][:, :, None]) + lp_b[0] * gp_m[-1][:, :, None]
    for idx in range(1, len(lp_a)):
        m_lvl = gp_m[len(gp_a) - 1 - idx][:, :, None]
        th, tw = lp_a[idx].shape[:2]
        blended = _upsample_to(blended, th, tw) + (lp_a[idx] * (1.0 - m_lvl) + lp_b[idx] * m_lvl)
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def _refine_crop_local(crop: Image.Image) -> Image.Image:
    """High-resolution 2x Lanczos local unsharp-residual detail restoration inside ROI only."""
    cw, ch = crop.size
    up = crop.resize((cw * 2, ch * 2), Image.Resampling.LANCZOS)
    arr = np.asarray(up, dtype=np.float32)
    padded = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = (
        padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
        + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
        + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
    ) / 9.0
    refined = np.clip(arr + 0.42 * (arr - blur), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(refined, mode="RGB").resize((cw, ch), Image.Resampling.LANCZOS)


def create_flux2_crop_refiner(
    weights_path: Any,
    *,
    instruction: str = "",
    seed: int = 42,
    strength: float = 0.38,
) -> Callable[[Image.Image, str], Image.Image]:
    """Builds a FLUX.2-klein-4B MLX local ROI refiner callback for surgical crop restoration."""
    import tempfile
    from pathlib import Path

    from rhenium_stack import mlx_image_engine

    wdir = Path(weights_path)

    def _refine(crop: Image.Image, label: str) -> Image.Image:
        cw, ch = crop.size
        rw = max(256, min(768, ((cw + 15) // 16) * 16))
        rh = max(256, min(768, ((ch + 15) // 16) * 16))
        with tempfile.TemporaryDirectory(prefix="rhen_surg_") as td:
            src_png = Path(td) / "crop_in.png"
            dst_png = Path(td) / "crop_out.png"
            crop.convert("RGB").resize((rw, rh), Image.Resampling.LANCZOS).save(src_png, format="PNG")
            prompt = instruction.strip() or f"restore crisp photorealistic anatomical and architectural detail in {label}, natural lighting, sharp focus"
            mlx_image_engine.render_flux2_klein_batch(
                [
                    {
                        "prompt": prompt,
                        "width": rw,
                        "height": rh,
                        "seed": seed,
                        "reference_image": str(src_png),
                        "image_strength": strength,
                        "out_path": str(dst_png),
                    }
                ],
                wdir,
            )
            with Image.open(dst_png) as out_im:
                return out_im.convert("RGB").resize((cw, ch), Image.Resampling.LANCZOS)

    return _refine


def run_instance_micro_surgery(
    image: Image.Image,
    *,
    instance_bboxes: dict[str, list[int]] | None = None,
    vlm_defect_regions: list[str] | None = None,
    local_refiner: Callable[[Image.Image, str], Image.Image] | None = None,
    pad_scale: float = 1.35,
) -> tuple[Image.Image, dict[str, Any]]:
    """Crops detected ROIs (1.35x padded), refines locally, and merges via Poisson/Laplacian blend."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    rois, detector = detect_local_rois(rgb, instance_bboxes=instance_bboxes, vlm_defect_regions=vlm_defect_regions)
    work = np.asarray(rgb, dtype=np.uint8).copy()
    applied: list[dict[str, Any]] = []
    blend_mode = "laplacian_pyramid"

    for roi in rois:
        x0, y0, x1, y1 = roi["bbox"]
        bw, bh = max(8, x1 - x0), max(8, y1 - y0)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        nw, nh = bw * pad_scale, bh * pad_scale
        px0, py0 = max(0, int(cx - nw * 0.5)), max(0, int(cy - nh * 0.5))
        px1, py1 = min(w, int(cx + nw * 0.5)), min(h, int(cy + nh * 0.5))
        if (px1 - px0) < 16 or (py1 - py0) < 16:
            continue

        crop_pil = Image.fromarray(work[py0:py1, px0:px1], mode="RGB")
        refined_pil = local_refiner(crop_pil, str(roi["label"])) if local_refiner else _refine_crop_local(crop_pil)
        patch_arr = np.asarray(refined_pil.resize((px1 - px0, py1 - py0), Image.Resampling.LANCZOS), dtype=np.uint8)

        yy = np.linspace(-1.0, 1.0, py1 - py0, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, px1 - px0, dtype=np.float32)[None, :]
        rad = np.sqrt(xx * xx + yy * yy)
        feather = np.clip((1.0 - rad) * 2.2, 0.0, 1.0)

        work[py0:py1, px0:px1] = laplacian_pyramid_blend(work[py0:py1, px0:px1], patch_arr, feather)
        applied.append({"label": roi["label"], "bbox": [px0, py0, px1, py1]})

    return Image.fromarray(work, mode="RGB"), {
        "applied_count": len(applied),
        "detector": detector,
        "blend_mode": blend_mode,
        "rois": applied,
    }
