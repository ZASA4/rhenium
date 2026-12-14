"""Neuro-Symbolic Dispatcher: Cartography, Arabic/English Calligraphy, Girih Ornament & Relit Compositing."""
from __future__ import annotations

import contextlib
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rhenium_stack import cartographic_engine
from rhenium_stack.world_contracts import SceneGraphIR

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def _load_font(size: int) -> Any:
    candidates = [
        "/System/Library/Fonts/GeezaPro.ttc",
        "/System/Library/Fonts/Supplemental/Al Nile.ttc",
        "/System/Library/Fonts/Supplemental/Baghdad.ttc",
        "/System/Library/Fonts/SFArabic.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for fp in candidates:
        if Path(fp).is_file():
            with contextlib.suppress(OSError, ValueError):
                return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def _shape_bilingual(text: str) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean or not _ARABIC_RE.search(clean):
        return clean
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(clean))
    except (ImportError, ValueError, RuntimeError):
        return clean


def render_bilingual_signage(
    text: str,
    *,
    width: int = 512,
    height: int = 160,
    style: str = "carved_stone",
) -> Image.Image:
    """Renders razor-sharp Arabic & English inscriptions onto an RGBA stone/banner plate."""
    bg = (196, 174, 140, 245) if style == "carved_stone" else (24, 34, 48, 240)
    fg = (42, 32, 22, 255) if style == "carved_stone" else (244, 232, 198, 255)
    border = (128, 102, 72, 255) if style == "carved_stone" else (216, 174, 88, 255)

    plate = Image.new("RGBA", (width, height), bg)
    draw = ImageDraw.Draw(plate)
    draw.rectangle([4, 4, width - 5, height - 5], outline=border, width=4)
    draw.rectangle([10, 10, width - 11, height - 11], outline=border, width=2)

    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()][:2] or [text.strip()]
    font = _load_font(max(22, height // (3 if len(lines) > 1 else 2) - 8))
    y_cursor = (height - len(lines) * (font.size + 8)) // 2 if hasattr(font, "size") else 24
    for ln in lines:
        shaped = _shape_bilingual(ln)
        bbox = draw.textbbox((0, 0), shaped, font=font)
        tw = bbox[2] - bbox[0]
        x = max(16, (width - tw) // 2)
        draw.text((x + 1, y_cursor + 1), shaped, font=font, fill=(0, 0, 0, 90))
        draw.text((x, y_cursor), shaped, font=font, fill=fg)
        y_cursor += (bbox[3] - bbox[1]) + 10
    return plate


def render_girih_ornament(
    size: int = 256,
    folds: int = 8,
    palette: tuple[tuple[int, int, int], tuple[int, int, int]] | None = None,
) -> Image.Image:
    """Deterministic mathematical Islamic star / girih tessellation shader."""
    c_bg, c_fg = palette or ((188, 158, 118), (64, 48, 34))
    img = Image.new("RGBA", (size, size), (*c_bg, 235))
    draw = ImageDraw.Draw(img)
    cx, cy = size * 0.5, size * 0.5
    for ring, rad in enumerate((size * 0.44, size * 0.30, size * 0.16)):
        pts: list[tuple[float, float]] = []
        for k in range(folds * 2):
            ang = math.pi * k / folds + (ring * math.pi / (folds * 2))
            r = rad if k % 2 == 0 else rad * 0.58
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        draw.polygon(pts, outline=(*c_fg, 240), width=3)
    return img


def compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Computes exact 3x3 perspective homography H mapping src_pts -> dst_pts via SVD."""
    a_rows: list[list[float]] = []
    for (x, y), (u, v) in zip(src_pts, dst_pts, strict=True):
        a_rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        a_rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(a_rows, dtype=np.float64))
    h_mat = vt[-1].reshape(3, 3)
    return h_mat / (h_mat[2, 2] if abs(h_mat[2, 2]) > 1e-8 else 1.0)


def composite_symbolic_layer(
    base_image: Image.Image,
    symbolic_rgba: Image.Image,
    dst_quad_2d: list[list[float]],
    normal_map_png: Path | np.ndarray,
    sun_vector: tuple[float, float, float] = (0.62, -0.62, 0.47),
) -> tuple[Image.Image, dict[str, Any]]:
    """Perspective-warps deterministic signage onto 3D quad with Lambertian normal relighting."""
    base = base_image.convert("RGB")
    bw, bh = base.size
    sw, sh = symbolic_rgba.size
    src_pts = np.array([[0.0, 0.0], [sw - 1.0, 0.0], [sw - 1.0, sh - 1.0], [0.0, sh - 1.0]], dtype=np.float64)
    dst_pts = np.array(dst_quad_2d, dtype=np.float64)
    dst_pts[:, 0] = np.clip(dst_pts[:, 0], 0.0, bw - 1.0)
    dst_pts[:, 1] = np.clip(dst_pts[:, 1], 0.0, bh - 1.0)

    h_inv = np.linalg.inv(compute_homography_dlt(src_pts, dst_pts))
    x_min, y_min = max(0, int(dst_pts[:, 0].min()) - 2), max(0, int(dst_pts[:, 1].min()) - 2)
    x_max, y_max = min(bw - 1, int(dst_pts[:, 0].max()) + 2), min(bh - 1, int(dst_pts[:, 1].max()) + 2)
    if x_max <= x_min or y_max <= y_min:
        return base, {"composited": False, "reason": "degenerate_quad"}

    gx, gy = np.meshgrid(np.arange(x_min, x_max + 1, dtype=np.float64), np.arange(y_min, y_max + 1, dtype=np.float64))
    denom = h_inv[2, 0] * gx + h_inv[2, 1] * gy + h_inv[2, 2]
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    sx = (h_inv[0, 0] * gx + h_inv[0, 1] * gy + h_inv[0, 2]) / denom
    sy = (h_inv[1, 0] * gx + h_inv[1, 1] * gy + h_inv[1, 2]) / denom
    valid = (sx >= 0.0) & (sx <= sw - 1.0) & (sy >= 0.0) & (sy <= sh - 1.0)
    if not np.any(valid):
        return base, {"composited": False, "reason": "empty_warp"}

    sym_arr = np.asarray(symbolic_rgba.convert("RGBA"), dtype=np.float32)
    ix = np.clip(np.round(sx).astype(np.int32), 0, sw - 1)
    iy = np.clip(np.round(sy).astype(np.int32), 0, sh - 1)
    sampled = sym_arr[iy, ix]

    # Sample surface normals from 3D Proxy normal map & apply Lambertian shading dot(N, L)
    if isinstance(normal_map_png, np.ndarray):
        n_arr = normal_map_png
    else:
        with Image.open(normal_map_png) as nim:
            n_arr = np.asarray(nim.convert("RGB").resize((bw, bh)), dtype=np.float32)
    n_roi = (n_arr[y_min : y_max + 1, x_min : x_max + 1].astype(np.float32) / 127.5) - 1.0
    l_vec = np.array(sun_vector, dtype=np.float32)
    l_vec /= max(1e-6, float(np.linalg.norm(l_vec)))
    lambert = np.clip(np.sum(n_roi * l_vec[None, None, :], axis=2), 0.25, 1.05)

    base_arr = np.asarray(base, dtype=np.float32).copy()
    roi_bg = base_arr[y_min : y_max + 1, x_min : x_max + 1]
    ambient_tint = np.clip(np.mean(roi_bg, axis=(0, 1)) / 160.0, 0.72, 1.15)
    alpha = np.where(valid, sampled[:, :, 3] / 255.0, 0.0)[:, :, None] * 0.92
    lit_rgb = np.clip(sampled[:, :, :3] * lambert[:, :, None] * ambient_tint[None, None, :], 0.0, 255.0)
    roi_bg[:] = roi_bg * (1.0 - alpha) + lit_rgb * alpha

    return Image.fromarray(np.clip(base_arr, 0, 255).astype(np.uint8), mode="RGB"), {
        "composited": True,
        "lambert_mean": round(float(lambert[valid].mean()), 3),
        "pixels_warped": int(np.sum(valid)),
    }


def render_cartography_from_ir(scene_ir: SceneGraphIR, out_path: Path, *, width: int = 1920, height: int = 1080) -> dict[str, Any]:
    """Dispatches SceneGraphIR.map_spec deterministically to 50m Arabic Cartography v2."""
    ms = scene_ir.map_spec
    focus = {
        "highlight_empire": ms.region_key if ms else "islamic_world",
        "highlight_cities": [c.get("ar") or c.get("en") for c in (ms.cities if ms else [])],
    }
    return cartographic_engine.render_historical_map(
        scene_ir.narration,
        out_path,
        width=width,
        height=height,
        map_focus=focus,
        title_ar=ms.title_ar if ms else None,
    )
