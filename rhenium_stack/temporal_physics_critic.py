"""Video Layer 4: Temporal & Physics Critic (Dense Optical Flow, Flicker/SSIM Audit & Targeted Repair)."""
from __future__ import annotations

import contextlib
import functools
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from rhenium_stack.ffmpeg_env import get_ffmpeg_bin


@functools.lru_cache(maxsize=1)
def _vt_available(ffmpeg_bin: str) -> bool:
    if sys.platform != "darwin" or not ffmpeg_bin:
        return False
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        p = subprocess.run([ffmpeg_bin, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=6, check=False)
        return "h264_videotoolbox" in (p.stdout or "")
    return False


def compute_dense_flow(prev_gray: np.ndarray, next_gray: np.ndarray) -> np.ndarray:
    """Computes dense optical flow (cv2 Farneback on Mac, vectorized Lucas-Kanade fallback on CI)."""
    try:
        import cv2  # type: ignore

        flow = cv2.calcOpticalFlowFarneback(prev_gray, next_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        return flow.astype(np.float32)
    except (ImportError, RuntimeError, AttributeError, ValueError):
        p0, p1 = prev_gray.astype(np.float32), next_gray.astype(np.float32)
        ix = np.diff(p0, axis=1, prepend=p0[:, :1])
        iy = np.diff(p0, axis=0, prepend=p0[:1, :])
        it = p1 - p0
        denom = ix * ix + iy * iy + 12.0
        u = -(ix * it) / denom
        v = -(iy * it) / denom
        return np.stack([u, v], axis=-1).astype(np.float32)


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


def audit_frame_sequence(frames: list[np.ndarray]) -> dict[str, Any]:
    """Audits frame-to-frame optical flow magnitude, flicker delta, and SSIM stability."""
    if len(frames) < 2:
        return {"passed": True, "mean_flow_mag": 0.0, "max_flicker_delta": 0.0, "min_ssim": 1.0, "defective_intervals": []}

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

    intervals: list[dict[str, Any]] = []
    for f_idx, reason in bad_frames:
        if intervals and f_idx <= intervals[-1]["f_end"] + 1:
            intervals[-1]["f_end"] = f_idx
        else:
            intervals.append({"f_start": f_idx, "f_end": f_idx, "reason": reason})

    return {
        "passed": len(intervals) == 0,
        "frame_count": len(frames),
        "mean_flow_mag": round(float(np.mean(flow_mags)), 4),
        "max_flow_mag": round(float(np.max(flow_mags)), 4),
        "max_flicker_delta": round(float(np.max(flickers)), 2),
        "min_ssim": round(float(np.min(ssims)), 4),
        "defective_intervals": intervals,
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
        ["-c:v", "h264_videotoolbox", "-b:v", "6M", "-allow_sw", "0", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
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


def audit_and_repair_shot(frames: list[np.ndarray], *, out_mp4: Path | None = None, fps: int = 24) -> dict[str, Any]:
    """Audits optical flow + flicker, repairs defective intervals, and optionally encodes MP4."""
    initial = audit_frame_sequence(frames)
    fixed_frames = frames
    repair_info: dict[str, Any] = {"repaired_count": 0, "repaired_indices": []}
    if not initial["passed"]:
        fixed_frames, repair_info = repair_defective_intervals(frames, initial["defective_intervals"])
    final_audit = audit_frame_sequence(fixed_frames)
    encoder = encode_frames_mp4(fixed_frames, out_mp4, fps=fps) if out_mp4 is not None else None
    return {"initial": initial, "repair": repair_info, "final": final_audit, "encoder": encoder}
