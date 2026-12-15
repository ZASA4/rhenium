"""Video Layer 4: Temporal & Physics Critic (Homography Anti-Shaker, Residual Non-Rigid Flow & Repair)."""
from __future__ import annotations

import contextlib
import functools
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rhenium_stack.ffmpeg_env import get_ffmpeg_bin, get_ffprobe_bin

MIN_RESIDUAL_NON_RIGID_FLOW = 0.22
MIN_SPATIAL_MOTION_ENTROPY = 0.35
MIN_LAPLACIAN_VAR = 25.0
MIN_ANTI_MELT_SSIM = 0.70

FRAMING_THRESHOLDS: dict[str, tuple[float, float]] = {
    "default": (MIN_RESIDUAL_NON_RIGID_FLOW, MIN_SPATIAL_MOTION_ENTROPY),
    "static": (0.14, 0.25),
    "automotive": (0.14, 0.25),
}


class FakeStaticShakerError(RuntimeError):
    """Raised when a video shot fails the homography-subtracted non-rigid motion gate."""

    code = "FAKE_STATIC_SHAKER"


class MeltedVideoError(RuntimeError):
    """Raised when a video shot fails the anti-melt sharpness or temporal SSIM gate."""

    code = "MELTED_WATERCOLOR_OUTPUT"


@functools.lru_cache(maxsize=1)
def _vt_available(ffmpeg_bin: str) -> bool:
    if sys.platform != "darwin" or not ffmpeg_bin:
        return False
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        p = subprocess.run([ffmpeg_bin, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=6, check=False)
        return "h264_videotoolbox" in (p.stdout or "")
    return False


def _numpy_block_flow(p0: np.ndarray, p1: np.ndarray, *, block: int = 8, radius: int = 5) -> np.ndarray:
    """Fast vectorized block-matching optical flow in pure NumPy (zero cv2 required)."""
    a = p0.astype(np.float32)
    b = p1.astype(np.float32)
    h, w = a.shape
    bh, bw = h // block, w // block
    if bh < 2 or bw < 2:
        return np.zeros((h, w, 2), dtype=np.float32)
    hc, wc = bh * block, bw * block
    a_c = a[:hc, :wc]
    pad_b = np.pad(b[:hc, :wc], radius, mode="edge")
    best_sad = np.full((bh, bw), np.inf, dtype=np.float32)
    best_u = np.zeros((bh, bw), dtype=np.float32)
    best_v = np.zeros((bh, bw), dtype=np.float32)
    for dv in range(-radius, radius + 1):
        for du in range(-radius, radius + 1):
            shifted = pad_b[radius + dv:radius + dv + hc, radius + du:radius + du + wc]
            sad = np.abs(a_c - shifted).reshape(bh, block, bw, block).mean(axis=(1, 3))
            # Slight tie-breaker preferring zero displacement on flat/uniform patches
            cost = sad + 0.05 * (abs(du) + abs(dv))
            better = cost < best_sad
            best_sad = np.where(better, cost, best_sad)
            best_u = np.where(better, float(du), best_u)
            best_v = np.where(better, float(dv), best_v)
    flow_grid = np.stack([best_u, best_v], axis=-1)
    up = np.repeat(np.repeat(flow_grid, block, axis=0), block, axis=1)
    out = np.zeros((h, w, 2), dtype=np.float32)
    out[:hc, :wc] = up
    return out


def compute_dense_flow(prev_gray: np.ndarray, next_gray: np.ndarray) -> np.ndarray:
    """Computes dense optical flow (cv2 Farneback on Mac, vectorized pure-NumPy block flow on CI)."""
    try:
        import cv2  # type: ignore

        flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        return flow.astype(np.float32)
    except (ImportError, RuntimeError, AttributeError, ValueError):
        return _numpy_block_flow(prev_gray, next_gray)


def compute_ssim(a_gray: np.ndarray, b_gray: np.ndarray) -> float:
    """Structural similarity index between consecutive grayscale frames."""
    a, b = a_gray.astype(np.float64), b_gray.astype(np.float64)
    mu_a, mu_b = a.mean(), b.mean()
    va, vb = a.var(), b.var()
    cov = np.mean((a - mu_a) * (b - mu_b))
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (va + vb + c2)
    return round(float(num / max(1e-6, den)), 4)


def compute_frame_sharpness(gray: np.ndarray) -> dict[str, float]:
    """Computes pure-NumPy 3x3 discrete Laplacian variance & Sobel edge contrast (anti-melt gate)."""
    g = gray.astype(np.float32)
    if g.shape[0] < 4 or g.shape[1] < 4:
        return {"laplacian_var": 0.0, "edge_contrast": 0.0}
    p = np.pad(g, 1, mode="edge")
    lap = (
        p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        - 4.0 * p[1:-1, 1:-1]
    )
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    ) * 0.25
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    ) * 0.25
    edge = np.sqrt(gx * gx + gy * gy)
    return {
        "laplacian_var": round(float(lap.var()), 2),
        "edge_contrast": round(float(edge.mean()), 2),
    }


def estimate_camera_homography(prev_gray: np.ndarray, next_gray: np.ndarray) -> tuple[np.ndarray, str]:
    """Estimates global 2D camera motion (ORB+RANSAC refined by subpixel ECC Homography)."""
    ident = np.eye(3, dtype=np.float32)
    try:
        import cv2  # type: ignore
    except ImportError:
        return ident, "identity"

    H_init: np.ndarray | None = None
    method = "identity"
    orb = cv2.ORB_create(nfeatures=800)
    kp0, des0 = orb.detectAndCompute(prev_gray, None)
    kp1, des1 = orb.detectAndCompute(next_gray, None)
    if des0 is not None and des1 is not None and len(kp0) >= 8 and len(kp1) >= 8:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des0, des1)
        if len(matches) >= 8:
            matches = sorted(matches, key=lambda m: m.distance)[:200]
            pts0 = np.float32([kp0[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            pts1 = np.float32([kp1[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(pts0, pts1, cv2.RANSAC, 1.5)
            inliers = int(mask.sum()) if mask is not None else 0
            if H is not None and inliers >= 6:
                det = float(np.linalg.det(H[:2, :2]))
                if 0.25 <= abs(det) <= 4.0 and np.isfinite(H).all():
                    H_init = H.astype(np.float32)
                    method = "orb_ransac"

    # Subpixel ECC refinement (preserves localized non-rigid foreground motion while locking background camera)
    warp_ecc = (H_init.copy() if H_init is not None else np.eye(3, dtype=np.float32))
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
    with contextlib.suppress(cv2.error, RuntimeError, ValueError):
        _, warp_ecc = cv2.findTransformECC(
            prev_gray.astype(np.float32),
            next_gray.astype(np.float32),
            warp_ecc,
            cv2.MOTION_HOMOGRAPHY,
            criteria,
        )
        if np.isfinite(warp_ecc).all() and 0.25 <= abs(float(np.linalg.det(warp_ecc[:2, :2]))) <= 4.0:
            return warp_ecc.astype(np.float32), f"{method}+ecc" if H_init is not None else "ecc_homography"

    return (H_init, method) if H_init is not None else (ident, "identity")


def compute_camera_compensated_residual_flow(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
) -> dict[str, float]:
    """Subtracts global camera homography H and measures residual non-rigid subject motion + entropy."""
    h0, w0 = prev_gray.shape[:2]
    target_w = 320
    scale = target_w / float(max(1, w0))
    target_h = max(64, round(h0 * scale))

    if w0 != target_w or h0 != target_h:
        p0 = np.asarray(Image.fromarray(prev_gray).resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.uint8)
        p1 = np.asarray(Image.fromarray(next_gray).resize((target_w, target_h), Image.Resampling.BILINEAR), dtype=np.uint8)
    else:
        p0, p1 = prev_gray, next_gray

    H, method = estimate_camera_homography(p0, p1)
    try:
        import cv2  # type: ignore

        warped_p0 = cv2.warpPerspective(
            p0, H, (target_w, target_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        ones = np.full((target_h, target_w), 255, dtype=np.uint8)
        warped_mask = cv2.warpPerspective(ones, H, (target_w, target_h), flags=cv2.INTER_NEAREST, borderValue=0)
        erode_k = max(5, min(15, min(target_w, target_h) // 16))
        kernel = np.ones((erode_k, erode_k), dtype=np.uint8)
        valid_mask = cv2.erode(warped_mask, kernel) > 0
        # Also trim outer 6px margin to avoid border interpolation noise
        valid_mask[:6, :] = False
        valid_mask[-6:, :] = False
        valid_mask[:, :6] = False
        valid_mask[:, -6:] = False
        flow = compute_dense_flow(warped_p0, p1)
        mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
    except ImportError:
        # Pure-NumPy subpixel 2D FFT Phase Correlation + affine PIL warp (zero cv2 required on Linux CI)
        f0 = np.fft.fft2(p0.astype(np.float32) - float(p0.mean()))
        f1 = np.fft.fft2(p1.astype(np.float32) - float(p1.mean()))
        cross = f0 * np.conj(f1)
        cross /= np.maximum(np.abs(cross), 1e-8)
        corr = np.abs(np.fft.ifft2(cross))
        py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
        py_i, px_i = int(py), int(px)
        ly, ry = (py_i - 1) % target_h, (py_i + 1) % target_h
        lx, rx = (px_i - 1) % target_w, (px_i + 1) % target_w
        den_y = float(corr[ly, px_i] - 2.0 * corr[py_i, px_i] + corr[ry, px_i])
        den_x = float(corr[py_i, lx] - 2.0 * corr[py_i, px_i] + corr[py_i, rx])
        sub_dy = float(np.clip(0.5 * (corr[ly, px_i] - corr[ry, px_i]) / (den_y if abs(den_y) > 1e-6 else -1.0), -0.5, 0.5))
        sub_dx = float(np.clip(0.5 * (corr[py_i, lx] - corr[py_i, rx]) / (den_x if abs(den_x) > 1e-6 else -1.0), -0.5, 0.5))
        dy = (py_i if py_i <= target_h // 2 else py_i - target_h) + sub_dy
        dx = (px_i if px_i <= target_w // 2 else px_i - target_w) + sub_dx

        p0_im = Image.fromarray(p0, mode="L")
        cand_neg = np.asarray(p0_im.transform((target_w, target_h), Image.Transform.AFFINE, (1.0, 0.0, dx, 0.0, 1.0, dy), resample=Image.Resampling.BILINEAR), dtype=np.uint8)
        cand_pos = np.asarray(p0_im.transform((target_w, target_h), Image.Transform.AFFINE, (1.0, 0.0, -dx, 0.0, 1.0, -dy), resample=Image.Resampling.BILINEAR), dtype=np.uint8)
        my = round(abs(dy)) + 8
        mx = round(abs(dx)) + 8
        if my * 2 >= target_h or mx * 2 >= target_w:
            aligned_p0 = p0
            valid_mask = np.ones((target_h, target_w), dtype=bool)
        else:
            mad_neg = float(np.abs(cand_neg[my:-my, mx:-mx].astype(np.float32) - p1[my:-my, mx:-mx].astype(np.float32)).mean())
            mad_pos = float(np.abs(cand_pos[my:-my, mx:-mx].astype(np.float32) - p1[my:-my, mx:-mx].astype(np.float32)).mean())
            aligned_p0 = cand_neg if mad_neg <= mad_pos else cand_pos
            valid_mask = np.zeros((target_h, target_w), dtype=bool)
            valid_mask[my:-my, mx:-mx] = True

        flow = compute_dense_flow(aligned_p0, p1)
        mag = np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2)
        method = "fft_phase_corr"

    if not np.any(valid_mask):
        return {
            "residual_non_rigid_flow": 0.0,
            "p90_residual_flow": 0.0,
            "spatial_motion_entropy": 0.0,
            "method": method,
        }

    masked_vals = mag[valid_mask]
    residual_mean = float(masked_vals.mean())
    p90 = float(np.percentile(masked_vals, 90))

    # Spatial motion entropy over an 8x6 grid
    grid_x, grid_y = 8, 6
    cell_energies: list[float] = []
    mag_masked = np.where(valid_mask, mag, 0.0)
    ys = np.linspace(0, target_h, grid_y + 1, dtype=int)
    xs = np.linspace(0, target_w, grid_x + 1, dtype=int)
    for gy in range(grid_y):
        for gx in range(grid_x):
            patch_m = valid_mask[ys[gy]:ys[gy + 1], xs[gx]:xs[gx + 1]]
            if not np.any(patch_m):
                cell_energies.append(0.0)
            else:
                patch_vals = mag_masked[ys[gy]:ys[gy + 1], xs[gx]:xs[gx + 1]][patch_m]
                # Soft-threshold sub-0.08px interpolation jitter
                active = np.maximum(0.0, patch_vals - 0.06)
                cell_energies.append(float(active.mean()))

    e_arr = np.asarray(cell_energies, dtype=np.float64)
    total_e = float(e_arr.sum())
    if total_e < 1e-4 or residual_mean < 0.08:
        entropy = 0.0
    else:
        p_dist = e_arr / total_e
        nz = p_dist[p_dist > 1e-9]
        raw_h = -float(np.sum(nz * np.log2(nz))) / math.log2(grid_x * grid_y)
        # Gate by fraction of active non-rigid motion cells so single-pixel artifacts score low
        active_frac = float(np.sum(e_arr > 0.08)) / float(len(e_arr))
        gain = min(1.0, active_frac / 0.16)
        entropy = round(max(0.0, min(1.0, raw_h * (0.45 + 0.55 * gain))), 4)

    return {
        "residual_non_rigid_flow": round(residual_mean, 4),
        "p90_residual_flow": round(p90, 4),
        "spatial_motion_entropy": entropy,
        "method": method,
    }


def audit_frame_sequence(
    frames: list[np.ndarray],
    *,
    require_non_rigid_motion: bool = False,
    require_anti_melt: bool = False,
    framing_mode: str = "default",
    min_residual_flow: float | None = None,
    min_spatial_entropy: float | None = None,
    min_laplacian_var: float = MIN_LAPLACIAN_VAR,
    min_anti_melt_ssim: float = MIN_ANTI_MELT_SSIM,
) -> dict[str, Any]:
    """Audits camera-compensated non-rigid motion, flicker delta, SSIM stability, and anti-melt sharpness."""
    cal_flow, cal_ent = FRAMING_THRESHOLDS.get(framing_mode, FRAMING_THRESHOLDS["default"])
    eff_min_flow = float(cal_flow if min_residual_flow is None else min_residual_flow)
    eff_min_ent = float(cal_ent if min_spatial_entropy is None else min_spatial_entropy)
    if len(frames) < 2:
        sharp = compute_frame_sharpness(np.asarray(Image.fromarray(frames[0]).convert("L"), dtype=np.uint8)) if frames else {"laplacian_var": 0.0, "edge_contrast": 0.0}
        return {
            "passed": not require_non_rigid_motion,
            "frame_count": len(frames),
            "mean_flow_mag": 0.0,
            "max_flow_mag": 0.0,
            "residual_non_rigid_flow": 0.0,
            "p90_residual_flow": 0.0,
            "spatial_motion_entropy": 0.0,
            "max_flicker_delta": 0.0,
            "min_ssim": 1.0,
            "laplacian_var": sharp["laplacian_var"],
            "edge_contrast": sharp["edge_contrast"],
            "anti_melt_passed": sharp["laplacian_var"] >= float(min_laplacian_var),
            "defective_intervals": [],
            "rejection_code": "FAKE_STATIC_SHAKER" if require_non_rigid_motion else None,
        }

    grays = [np.asarray(Image.fromarray(f).convert("L"), dtype=np.uint8) for f in frames]
    flow_mags: list[float] = []
    flickers: list[float] = []
    ssims: list[float] = []
    bad_frames: list[tuple[int, str]] = []

    for i in range(1, len(grays)):
        flow = compute_dense_flow(grays[i - 1], grays[i])
        mag = float(np.sqrt(flow[:, :, 0] ** 2 + flow[:, :, 1] ** 2).mean())
        luma_delta = abs(float(grays[i].mean()) - float(grays[i - 1].mean()))
        ssim_val = compute_ssim(grays[i - 1], grays[i])
        flow_mags.append(mag)
        flickers.append(luma_delta)
        ssims.append(ssim_val)
        if luma_delta > 28.0 or ssim_val < 0.45:
            bad_frames.append((i, "flicker_or_morph_spike"))

    sharp_samples = [compute_frame_sharpness(grays[idx]) for idx in range(0, len(grays), max(1, len(grays) // 8))]
    med_lap = round(float(np.median([s["laplacian_var"] for s in sharp_samples])), 2) if sharp_samples else 0.0
    med_edge = round(float(np.median([s["edge_contrast"] for s in sharp_samples])), 2) if sharp_samples else 0.0

    # Sample up to 16 evenly spaced consecutive pairs for fast homography-subtracted verification
    pair_indices = list(range(1, len(grays)))
    if len(pair_indices) > 16:
        step = max(1, len(pair_indices) // 16)
        pair_indices = pair_indices[::step][:16]

    res_flows: list[float] = []
    p90_flows: list[float] = []
    entropies: list[float] = []
    for idx in pair_indices:
        comp = compute_camera_compensated_residual_flow(grays[idx - 1], grays[idx])
        res_flows.append(comp["residual_non_rigid_flow"])
        p90_flows.append(comp["p90_residual_flow"])
        entropies.append(comp["spatial_motion_entropy"])

    mean_res_flow = round(float(np.mean(res_flows)), 4) if res_flows else 0.0
    max_res_flow = round(float(np.max(res_flows)), 4) if res_flows else 0.0
    mean_p90_flow = round(float(np.mean(p90_flows)), 4) if p90_flows else 0.0
    mean_entropy = round(float(np.mean(entropies)), 4) if entropies else 0.0
    min_ssim_val = round(float(np.min(ssims)), 4)

    intervals: list[dict[str, Any]] = []
    for f_idx, reason in bad_frames:
        if intervals and f_idx <= intervals[-1]["f_end"] + 1:
            intervals[-1]["f_end"] = f_idx
        else:
            intervals.append({"f_start": f_idx, "f_end": f_idx, "reason": reason})

    shaker_rejected = require_non_rigid_motion and (
        mean_res_flow < eff_min_flow and mean_entropy < eff_min_ent
    )
    anti_melt_ok = (med_lap >= float(min_laplacian_var)) and (min_ssim_val >= float(min_anti_melt_ssim))
    melt_rejected = require_anti_melt and not anti_melt_ok
    rejection_code = (
        "FAKE_STATIC_SHAKER"
        if shaker_rejected
        else ("MELTED_WATERCOLOR_OUTPUT" if melt_rejected else None)
    )

    return {
        "passed": len(intervals) == 0 and not shaker_rejected and not melt_rejected,
        "frame_count": len(frames),
        "mean_flow_mag": round(float(np.mean(flow_mags)), 4),
        "max_flow_mag": round(float(np.max(flow_mags)), 4),
        "residual_non_rigid_flow": mean_res_flow,
        "max_residual_non_rigid_flow": max_res_flow,
        "p90_residual_flow": mean_p90_flow,
        "spatial_motion_entropy": mean_entropy,
        "max_flicker_delta": round(float(np.max(flickers)), 2),
        "min_ssim": min_ssim_val,
        "laplacian_var": med_lap,
        "edge_contrast": med_edge,
        "anti_melt_passed": anti_melt_ok,
        "defective_intervals": intervals,
        "rejection_code": rejection_code,
    }


def repair_defective_intervals(
    frames: list[np.ndarray],
    intervals: list[dict[str, Any]],
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Performs targeted temporal inpainting ONLY inside defective frame intervals."""
    out = [f.copy() for f in frames]
    repaired_indices: list[int] = []
    for iv in intervals:
        s = max(1, int(iv["f_start"]))
        e = min(len(out) - 2, int(iv["f_end"]))
        if s > e:
            s = e = min(len(out) - 1, int(iv["f_start"]))
        left = out[max(0, s - 1)].astype(np.float32)
        right = out[min(len(out) - 1, e + 1)].astype(np.float32)
        span = max(2, e - s + 2)
        for idx in range(s, e + 1):
            alpha = (idx - (s - 1)) / span
            interp = np.clip(left * (1.0 - alpha) + right * alpha, 0.0, 255.0).astype(np.uint8)
            out[idx] = interp
            repaired_indices.append(idx)
    return out, {"repaired_count": len(repaired_indices), "repaired_indices": repaired_indices}


def encode_frames_mp4(frames: list[np.ndarray], out_mp4: Path, fps: int = 24) -> str:
    """Encodes verified frames into H.264 MP4 via Apple Silicon h264_videotoolbox (libx264 CI fallback)."""
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to encode shot video.")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    enc = "h264_videotoolbox" if _vt_available(ffmpeg) else "libx264"
    enc_args = (
        ["-c:v", "h264_videotoolbox", "-b:v", "8M", "-bf", "0", "-allow_sw", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        if enc == "h264_videotoolbox"
        else ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    )
    with tempfile.TemporaryDirectory(prefix="rhen_vt_") as tmp_dir:
        tmp = Path(tmp_dir)
        for i, fr in enumerate(frames):
            Image.fromarray(fr, mode="RGB").save(tmp / f"f_{i:05d}.png")
        proc = subprocess.run(
            [ffmpeg, "-y", "-framerate", str(fps), "-i", str(tmp / "f_%05d.png"), *enc_args, str(out_mp4)],
            capture_output=True, text=True, timeout=90, check=False,
        )
        if proc.returncode != 0 or not out_mp4.is_file():
            raise RuntimeError(f"Shot encode failed: {(proc.stderr or '')[-240:]}")
    return enc


def audit_and_repair_shot(
    frames: list[np.ndarray],
    *,
    out_mp4: Path | None = None,
    fps: int = 24,
    require_non_rigid_motion: bool = False,
    require_anti_melt: bool = False,
    framing_mode: str = "default",
    min_residual_flow: float | None = None,
    min_spatial_entropy: float | None = None,
    min_laplacian_var: float = MIN_LAPLACIAN_VAR,
    min_anti_melt_ssim: float = MIN_ANTI_MELT_SSIM,
) -> dict[str, Any]:
    """Audits homography-subtracted motion + flicker + anti-melt sharpness, repairs defective intervals, and optionally encodes MP4."""
    cal_flow, cal_ent = FRAMING_THRESHOLDS.get(framing_mode, FRAMING_THRESHOLDS["default"])
    eff_min_flow = float(cal_flow if min_residual_flow is None else min_residual_flow)
    eff_min_ent = float(cal_ent if min_spatial_entropy is None else min_spatial_entropy)
    initial = audit_frame_sequence(
        frames,
        require_non_rigid_motion=require_non_rigid_motion,
        require_anti_melt=require_anti_melt,
        framing_mode=framing_mode,
        min_residual_flow=eff_min_flow,
        min_spatial_entropy=eff_min_ent,
        min_laplacian_var=min_laplacian_var,
        min_anti_melt_ssim=min_anti_melt_ssim,
    )
    if require_non_rigid_motion and initial.get("rejection_code") == "FAKE_STATIC_SHAKER":
        raise FakeStaticShakerError(
            "Shot rejected as FAKE_STATIC_SHAKER: "
            f"residual_non_rigid_flow={initial['residual_non_rigid_flow']} (<{eff_min_flow}), "
            f"spatial_motion_entropy={initial['spatial_motion_entropy']} (<{eff_min_ent})"
        )
    fixed_frames = frames
    repair_info: dict[str, Any] = {"repaired_count": 0, "repaired_indices": []}
    repair_intervals = list(initial["defective_intervals"])
    if (
        require_anti_melt
        and float(initial.get("laplacian_var") or 0.0) >= float(min_laplacian_var)
        and float(initial.get("min_ssim") or 1.0) < float(min_anti_melt_ssim)
    ):
        grays = [np.asarray(Image.fromarray(f).convert("L"), dtype=np.uint8) for f in frames]
        low_idxs = [
            i for i in range(1, len(grays))
            if compute_ssim(grays[i - 1], grays[i]) < float(min_anti_melt_ssim)
        ]
        if 0 < len(low_idxs) <= max(2, int(0.05 * len(frames))):
            seen = {int(iv["f_start"]) for iv in repair_intervals}
            for li in low_idxs:
                if li not in seen:
                    repair_intervals.append({"f_start": li, "f_end": li, "reason": "isolated_ssim_dip"})
                    seen.add(li)
    if repair_intervals:
        fixed_frames, repair_info = repair_defective_intervals(frames, repair_intervals)
    final_audit = audit_frame_sequence(
        fixed_frames,
        require_non_rigid_motion=require_non_rigid_motion,
        require_anti_melt=require_anti_melt,
        framing_mode=framing_mode,
        min_residual_flow=eff_min_flow,
        min_spatial_entropy=eff_min_ent,
        min_laplacian_var=min_laplacian_var,
        min_anti_melt_ssim=min_anti_melt_ssim,
    )
    if require_non_rigid_motion and final_audit.get("rejection_code") == "FAKE_STATIC_SHAKER":
        raise FakeStaticShakerError(
            "Shot rejected as FAKE_STATIC_SHAKER: "
            f"residual_non_rigid_flow={final_audit['residual_non_rigid_flow']} (<{eff_min_flow}), "
            f"spatial_motion_entropy={final_audit['spatial_motion_entropy']} (<{eff_min_ent})"
        )
    if require_anti_melt and final_audit.get("rejection_code") == "MELTED_WATERCOLOR_OUTPUT":
        raise MeltedVideoError(
            "Shot rejected as MELTED_WATERCOLOR_OUTPUT: "
            f"laplacian_var={final_audit['laplacian_var']} (<{min_laplacian_var}), "
            f"min_ssim={final_audit['min_ssim']} (<{min_anti_melt_ssim})"
        )
    encoder = encode_frames_mp4(fixed_frames, out_mp4, fps=fps) if out_mp4 is not None else None
    return {"initial": initial, "repair": repair_info, "final": final_audit, "encoder": encoder, "frames": fixed_frames}


def _decode_mp4_frames_ffmpeg(mp4_path: Path) -> list[np.ndarray]:
    """Cross-platform MP4 RGB24 decoder via ffprobe + ffmpeg (zero cv2 required)."""
    ffmpeg = get_ffmpeg_bin()
    ffprobe = get_ffprobe_bin()
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required to audit MP4 video without cv2.")
    pr = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(mp4_path)],
        capture_output=True, text=True, timeout=15, check=False,
    )
    st = (json.loads(pr.stdout or "{}").get("streams") or [{}])[0]
    w, h = int(st.get("width") or 0), int(st.get("height") or 0)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Could not determine MP4 dimensions for {mp4_path}")
    dec = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True, timeout=45, check=False,
    )
    if dec.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed for {mp4_path}")
    frame_bytes = w * h * 3
    raw = dec.stdout
    n_frames = len(raw) // frame_bytes
    return [
        np.frombuffer(raw[i * frame_bytes:(i + 1) * frame_bytes], dtype=np.uint8).reshape((h, w, 3)).copy()
        for i in range(n_frames)
    ]


def verify_mp4_non_rigid_motion(
    mp4_path: Path,
    *,
    min_residual_flow: float = MIN_RESIDUAL_NON_RIGID_FLOW,
    min_spatial_entropy: float = MIN_SPATIAL_MOTION_ENTROPY,
) -> dict[str, Any]:
    """Decodes an MP4 file and runs the Homography-Subtracted Non-Rigid Motion Verifier."""
    frames: list[np.ndarray] = []
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video for motion audit: {mp4_path}")
        try:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
    except ImportError:
        frames = _decode_mp4_frames_ffmpeg(mp4_path)

    return audit_frame_sequence(
        frames,
        require_non_rigid_motion=True,
        min_residual_flow=min_residual_flow,
        min_spatial_entropy=min_spatial_entropy,
    )
