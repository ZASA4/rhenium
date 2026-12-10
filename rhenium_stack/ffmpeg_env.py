"""Shared ffmpeg/ffprobe binary resolution for macOS GUI bundles and headless Linux CI."""
from __future__ import annotations

import contextlib
import os
import shutil
from pathlib import Path

_STANDARD_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")


def _is_executable(path: str | Path) -> bool:
    p = Path(path)
    return p.is_file() and os.access(p, os.X_OK)


def get_ffmpeg_bin() -> str | None:
    """Resolve a working ffmpeg executable across PATH, Homebrew, /usr/local/bin, and imageio_ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for d in _STANDARD_BIN_DIRS:
        cand = Path(d) / "ffmpeg"
        if _is_executable(cand):
            return str(cand)
    with contextlib.suppress(ImportError, OSError, RuntimeError):
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and _is_executable(exe):
            return str(exe)
    return None


def get_ffprobe_bin() -> str | None:
    """Resolve a working ffprobe executable across PATH, Homebrew, /usr/local/bin, or alongside ffmpeg."""
    found = shutil.which("ffprobe")
    if found:
        return found
    for d in _STANDARD_BIN_DIRS:
        cand = Path(d) / "ffprobe"
        if _is_executable(cand):
            return str(cand)
    ffmpeg = get_ffmpeg_bin()
    if ffmpeg:
        sibling = Path(ffmpeg).parent / "ffprobe"
        if _is_executable(sibling):
            return str(sibling)
    return None


def expanded_media_env() -> dict[str, str]:
    """Return process environment with Homebrew/local binary paths prepended to PATH."""
    parts: list[str] = list(_STANDARD_BIN_DIRS)
    ffmpeg = get_ffmpeg_bin()
    if ffmpeg:
        ffdir = str(Path(ffmpeg).parent)
        if ffdir not in parts:
            parts.append(ffdir)
    for item in os.environ.get("PATH", "").split(os.pathsep):
        if item and item not in parts:
            parts.append(item)
    return {**os.environ, "PATH": os.pathsep.join(parts)}
