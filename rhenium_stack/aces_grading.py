"""Stage 4: True Float32 Linear ACEScg (AP1) + Hill RRT/ODT Filmic Color Grading (RHENIUM v1.0)."""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

# Rec.709 / sRGB D65 Linear -> ACEScg AP1 D60 (Bradford chromatic adaptation)
M_SRGB_TO_AP1 = np.array(
    [
        [0.613097, 0.339523, 0.047379],
        [0.070194, 0.916354, 0.013452],
        [0.020616, 0.109570, 0.869815],
    ],
    dtype=np.float32,
)
M_AP1_TO_SRGB = np.linalg.inv(M_SRGB_TO_AP1).astype(np.float32)


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB EOTF -> float32 scene-referred linear."""
    x = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 linear -> sRGB display OETF."""
    x = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055).astype(np.float32)


def rrt_odt_hill_ap1(ap1_linear: np.ndarray) -> np.ndarray:
    """Stephen Hill ACES RRT+ODT rational polynomial filmic curve in AP1 linear space."""
    v = np.maximum(0.0, ap1_linear.astype(np.float32))
    a = v * (v + 0.0245786) - 0.000090537
    b = v * (0.983729 * v + 0.4329510) + 0.238081
    return np.clip(a / np.maximum(b, 1e-6), 0.0, 1.0).astype(np.float32)


def apply_acescg_grade(
    image: Image.Image,
    *,
    realism_mode: str = "raw_documentary_realism",
    exposure_ev: float = 0.0,
    seed: int = 42,
) -> tuple[Image.Image, dict[str, Any]]:
    """Grades neural + symbolic composite in true float32 ACEScg AP1 space."""
    rgb_u8 = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    lin_srgb = srgb_to_linear(rgb_u8)
    ap1 = np.einsum("ij,hwj->hwi", M_SRGB_TO_AP1, lin_srgb)

    # Adaptive exposure guard: prevent shadow crush on dark scenes & highlight clipping on bright scenes
    base_luma = ap1[:, :, 0] * 0.2722 + ap1[:, :, 1] * 0.6741 + ap1[:, :, 2] * 0.0537
    mean_luma = float(np.mean(base_luma)) if base_luma.size else 0.22
    p98_luma = float(np.percentile(base_luma, 98)) if base_luma.size else 0.85
    auto_ev = 0.0
    if mean_luma < 0.14:
        auto_ev = min(0.45, (0.14 - mean_luma) * 3.0)
    elif p98_luma > 0.88:
        auto_ev = -min(0.22, (p98_luma - 0.88) * 1.4)

    ev_boost = float(exposure_ev) + auto_ev + (0.04 if realism_mode == "raw_documentary_realism" else 0.08)
    ap1 *= np.float32(2.0 ** ev_boost)

    luma = ap1[:, :, 0] * 0.2722 + ap1[:, :, 1] * 0.6741 + ap1[:, :, 2] * 0.0537
    sat = 1.03 if realism_mode == "raw_documentary_realism" else 1.09
    ap1 = np.maximum(0.0, luma[:, :, None] + (ap1 - luma[:, :, None]) * np.float32(sat))

    # Shadow-preserving hybrid filmic ODT: blends Hill ACES curve with soft-knee linear to avoid LDR shadow crush
    hill_ap1 = rrt_odt_hill_ap1(ap1)
    soft_knee_ap1 = ap1 / (np.float32(1.0) + np.float32(0.14) * np.maximum(0.0, ap1 - np.float32(0.55)))
    filmic_mix = np.float32(0.32 if realism_mode == "raw_documentary_realism" else 0.44)
    graded_ap1 = (np.float32(1.0) - filmic_mix) * soft_knee_ap1 + filmic_mix * (hill_ap1 * np.float32(1.12))
    # Gentle shadow-floor recovery prevents black crush on dark asphalt, wheels, and foliage
    shadow_mask = np.clip((np.float32(0.08) - graded_ap1) / np.float32(0.08), 0.0, 1.0)
    graded_ap1 = np.clip(graded_ap1 + shadow_mask * np.float32(0.012), 0.0, 0.985)
    out_lin_srgb = np.einsum("ij,hwj->hwi", M_AP1_TO_SRGB, graded_ap1)
    out_srgb = linear_to_srgb(out_lin_srgb)

    # Luminance-weighted subtle physical film grain unifying neural + symbolic pixels
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)
    grain_sigma = 0.0045 if realism_mode == "raw_documentary_realism" else 0.0065
    h, w = out_srgb.shape[:2]
    grain = rng.normal(0.0, grain_sigma, (h, w, 1)).astype(np.float32)
    midtone_weight = np.clip(1.0 - np.abs(out_srgb * 2.0 - 1.0) * 0.5, 0.2, 1.0)
    out_srgb = np.clip(out_srgb + grain * midtone_weight, 0.0, 1.0)

    final_img = Image.fromarray((out_srgb * 255.0).round().astype(np.uint8), mode="RGB")
    return final_img, {
        "color_space": "ACEScg_AP1",
        "dtype_linear": str(ap1.dtype),
        "rrt_odt": "hill_aces_ap1",
        "realism_mode": realism_mode,
        "grain_sigma": grain_sigma,
    }
