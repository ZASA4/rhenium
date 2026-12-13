"""Real Video Music Removal & Vocal Isolation (Demucs Tier 1 + FFmpeg Spectral Tier 2, zero video re-encode)."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rhenium_stack.ffmpeg_env import get_ffmpeg_bin, get_ffprobe_bin

_LOG = logging.getLogger(__name__)
_HTDEMUCS_FILENAME = "955717e8-8726e21a.th"


def demucs_checkpoint_path() -> Path:
    """Returns the managed local Demucs htdemucs checkpoint path."""
    override = os.environ.get("RHENIUM_DATA_DIR")
    base = Path(override).expanduser() if override else (
        Path.home() / "Library" / "Application Support" / "Rhenium"
        if sys.platform == "darwin"
        else Path.home() / ".local" / "share" / "rhenium"
    )
    return base / "models" / "demucs" / _HTDEMUCS_FILENAME


def demucs_available() -> bool:
    """Returns True if demucs Python package or CLI is available in the local environment."""
    return importlib.util.find_spec("demucs") is not None or shutil.which("demucs") is not None


def _probe_video(path: Path) -> dict[str, Any]:
    ffprobe = get_ffprobe_bin()
    if not ffprobe or not path.is_file():
        return {}
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type,codec_name,pix_fmt:format=duration", "-of", "json", str(path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        return {}
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError:
        return {}
    streams = data.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), {})
    astream = next((s for s in streams if s.get("codec_type") == "audio"), {})
    dur = float(data.get("format", {}).get("duration") or 0.0)
    return {
        "video_codec": vstream.get("codec_name"),
        "pix_fmt": vstream.get("pix_fmt"),
        "audio_codec": astream.get("codec_name"),
        "duration_sec": round(dur, 2),
    }


def _run_demucs_isolation(input_video: Path, output_video: Path, progress_cb: Callable[[int, str], None] | None = None) -> dict[str, Any]:
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for vocal isolation.")
    with tempfile.TemporaryDirectory(prefix="rhen_demucs_") as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "audio.wav"
        if progress_cb:
            progress_cb(15, "Extracting lossless audio track")
        ext_proc = subprocess.run(
            [ffmpeg, "-y", "-i", str(input_video), "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(wav_path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if ext_proc.returncode != 0 or not wav_path.is_file():
            raise RuntimeError("Could not extract audio stream for Demucs.")

        if progress_cb:
            progress_cb(35, "Running Demucs htdemucs neural vocal separation (--segment 5)")
        from rhenium_stack.silicon_governor import acquire_metal_lease
        from rhenium_stack.thermal_scheduler import worker_nice_env

        demucs_out = tmp_dir / "separated"
        demucs_env = worker_nice_env(dict(os.environ))
        ckpt = demucs_checkpoint_path()
        if ckpt.is_file():
            torch_home = tmp_dir / "torch_home"
            hub_ckpts = torch_home / "hub" / "checkpoints"
            hub_ckpts.mkdir(parents=True, exist_ok=True)
            target_ckpt = hub_ckpts / _HTDEMUCS_FILENAME
            if not target_ckpt.exists():
                try:
                    target_ckpt.symlink_to(ckpt.resolve())
                except OSError:
                    shutil.copy2(ckpt, target_ckpt)
            demucs_env["TORCH_HOME"] = str(torch_home)
        demucs_cmd = [
            sys.executable, "-m", "demucs.separate",
            "-n", "htdemucs", "--two-stems=vocals", "--segment", "5",
            "-o", str(demucs_out), str(wav_path),
        ]

        def _demucs_preexec() -> None:
            with contextlib.suppress(OSError, AttributeError):
                os.nice(12)

        with acquire_metal_lease("demucs", required_gb=3.0) as lease:
            demucs_env["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = f"{float(lease.get('mps_watermark_ratio', 0.48)):.2f}"
            demucs_env["PYTORCH_MPS_LOW_WATERMARK_RATIO"] = "0.0"
            d_proc = subprocess.run(
                demucs_cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=600,
                env=demucs_env,
                preexec_fn=_demucs_preexec if os.name == "posix" else None,
            )
        vocals_wav = demucs_out / "htdemucs" / "audio" / "vocals.wav"
        if d_proc.returncode != 0 or not vocals_wav.is_file():
            raise RuntimeError("Demucs separation failed.")

        if progress_cb:
            progress_cb(85, "Muxing isolated vocals with original video stream (-c:v copy)")
        mux_proc = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(input_video), "-i", str(vocals_wav),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", "-shortest", str(output_video),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if mux_proc.returncode != 0 or not output_video.is_file():
            raise RuntimeError("Failed to mux Demucs vocals into MP4.")

    meta = _probe_video(output_video)
    return {
        "ok": True,
        "output_path": str(output_video),
        "tier": "demucs_neural",
        "tier_label": "Demucs Neural Studio (htdemucs)",
        "video_stream_copied": True,
        "demucs_available": True,
        "size_bytes": output_video.stat().st_size,
        **meta,
    }


def _run_ffmpeg_spectral_isolation(input_video: Path, output_video: Path, progress_cb: Callable[[int, str], None] | None = None) -> dict[str, Any]:
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required for vocal isolation.")
    if progress_cb:
        progress_cb(40, "Isolating speech band via FFmpeg spectral pass (-c:v copy)")
    # Center-sum + speech-formant bandpass (180Hz-3.6kHz) + FFT denoise + gentle vocal leveling
    af = "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=180,lowpass=f=3600,afftdn=nf=-25,acompressor=threshold=-18dB:ratio=3:attack=5:release=50"
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(input_video),
            "-map", "0:v:0", "-map", "0:a:0?",
            "-c:v", "copy", "-af", af,
            "-c:a", "aac", "-b:a", "192k", "-ac", "2",
            "-movflags", "+faststart", str(output_video),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0 or not output_video.is_file() or output_video.stat().st_size == 0:
        raise RuntimeError("FFmpeg vocal isolation failed.")
    meta = _probe_video(output_video)
    return {
        "ok": True,
        "output_path": str(output_video),
        "tier": "ffmpeg_spectral",
        "tier_label": "Quick Spectral Isolation (FFmpeg)",
        "video_stream_copied": True,
        "demucs_available": demucs_available(),
        "size_bytes": output_video.stat().st_size,
        **meta,
    }


def remove_music_from_video(
    input_video: Path,
    output_video: Path,
    *,
    prefer_neural: bool = True,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Removes background music from video while copying video frames verbatim (`-c:v copy`)."""
    if not input_video.is_file():
        raise FileNotFoundError(f"Input video not found: {input_video}")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    if prefer_neural and demucs_available():
        try:
            return _run_demucs_isolation(input_video, output_video, progress_cb=progress_cb)
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            _LOG.debug("Demucs fallback to FFmpeg spectral isolation: %s", type(exc).__name__)
    return _run_ffmpeg_spectral_isolation(input_video, output_video, progress_cb=progress_cb)
