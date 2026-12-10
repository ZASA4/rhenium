"""Universal Low-RAM Video/Media Downloader powered by yt-dlp + ffmpeg."""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rhenium_stack.ffmpeg_env import get_ffmpeg_bin
from rhenium_stack.web_and_file_ingestor import SSRFBlocked, validate_public_url  # noqa: F401


def _format_bytes(size_bytes: int | None) -> str:
    if not size_bytes or size_bytes <= 0:
        return "—"
    mb = size_bytes / (1024 * 1024)
    if mb >= 1024:
        return f"{mb / 1024:.2f} GB"
    if mb >= 1:
        return f"{mb:.1f} MB"
    return f"{max(1, size_bytes // 1024)} KB"


def sort_qualities_smallest_to_largest(formats: list[dict[str, Any]], duration_sec: float | None = None) -> list[dict[str, Any]]:
    """Builds a deduplicated quality ladder sorted strictly from smallest to largest."""
    by_height: dict[int, dict[str, Any]] = {}
    best_audio_bytes = 0

    for fmt in formats or []:
        if not isinstance(fmt, dict):
            continue
        vcodec = str(fmt.get("vcodec") or "none")
        acodec = str(fmt.get("acodec") or "none")
        sz = int(fmt.get("filesize") or fmt.get("filesize_approx") or 0)
        if sz <= 0 and fmt.get("tbr") and duration_sec:
            sz = int((float(fmt["tbr"]) * 1000.0 / 8.0) * float(duration_sec))
        if vcodec == "none" and acodec != "none":
            best_audio_bytes = max(best_audio_bytes, sz)
            continue
        height = int(fmt.get("height") or 0)
        if height <= 0:
            continue
        prev = by_height.get(height)
        if prev is None or sz > int(prev.get("_raw_vsize") or 0):
            by_height[height] = {
                "format_id": f"h:{height}",
                "height": height,
                "label": f"{height}p 4K" if height >= 2160 else f"{height}p",
                "_raw_vsize": sz,
            }

    ladder: list[dict[str, Any]] = []
    for height in sorted(by_height.keys()):
        entry = by_height[height]
        est = int(entry["_raw_vsize"]) + (best_audio_bytes if entry["_raw_vsize"] else 0)
        ladder.append({
            "format_id": entry["format_id"],
            "label": entry["label"],
            "height": height,
            "filesize_bytes": est if est > 0 else None,
            "filesize_label": _format_bytes(est if est > 0 else None),
            "kind": "video",
        })

    if not ladder:
        for h in (144, 240, 360, 480, 720, 1080):
            ladder.append({
                "format_id": f"h:{h}",
                "label": f"{h}p",
                "height": h,
                "filesize_bytes": None,
                "filesize_label": "Auto",
                "kind": "video",
            })

    best_est = ladder[-1]["filesize_bytes"] if ladder else None
    ladder.append({
        "format_id": "best",
        "label": "Best Available",
        "height": 99999,
        "filesize_bytes": best_est,
        "filesize_label": _format_bytes(best_est),
        "kind": "video",
    })
    ladder.append({
        "format_id": "audio_m4a",
        "label": "Audio Only (M4A)",
        "height": 0,
        "filesize_bytes": best_audio_bytes or None,
        "filesize_label": _format_bytes(best_audio_bytes or None),
        "kind": "audio",
    })
    ladder.append({
        "format_id": "audio_mp3",
        "label": "Audio Only (MP3)",
        "height": 0,
        "filesize_bytes": best_audio_bytes or None,
        "filesize_label": _format_bytes(best_audio_bytes or None),
        "kind": "audio",
    })
    return ladder


def _ytdlp_opts(use_safari_cookies: bool = False) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "concurrent_fragment_downloads": 1,
        "buffersize": 1024 * 64,
        "http_chunk_size": 1024 * 1024,
    }
    ffmpeg = get_ffmpeg_bin()
    if ffmpeg:
        opts["ffmpeg_location"] = str(Path(ffmpeg).parent)
    if use_safari_cookies:
        opts["cookiesfrombrowser"] = ("safari",)
    return opts


def sanitize_media_filename(
    title: str,
    ext: str = ".mp4",
    dest_dir: Path | None = None,
    max_len: int = 96,
) -> str:
    """Preserves real Arabic/English title cleanly while stripping only filesystem-unsafe chars."""
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", (title or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-")
    if not cleaned:
        cleaned = "Rhenium Media"
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" ._-")
    candidate = f"{cleaned}{clean_ext}"
    if dest_dir is None:
        return candidate
    idx = 2
    while (dest_dir / candidate).exists() and idx < 200:
        suffix = f" ({idx})"
        base = cleaned[: max(8, max_len - len(suffix))].rstrip(" ._-")
        candidate = f"{base}{suffix}{clean_ext}"
        idx += 1
    return candidate


def parse_quality_selection(
    text: str,
    qualities: list[dict[str, Any]] | None = None,
) -> str | None:
    """Parses natural Arabic/English quality reply (e.g. '1080p', 'أعلى دقة', 'صوت فقط') into format_id."""
    low = (text or "").strip().lower()
    if not low:
        return None
    if any(k in low for k in ("mp3", "صوت mp3")):
        return "audio_mp3"
    if any(k in low for k in ("m4a", "صوت فقط", "فقط صوت", "audio only", "audio")):
        return "audio_m4a"
    if any(k in low for k in ("4k", "2160")):
        return "h:2160"
    m_height = re.search(r"\b(144|240|360|480|720|1080|1440|2160)\s*p?\b", low)
    if m_height:
        return f"h:{int(m_height.group(1))}"
    if any(k in low for k in ("أعلى دقة", "اعلى دقة", "أعلى جودة", "اعلى جودة", "أفضل جودة", "افضل جودة", "best", "highest", "full hd")):
        return "best"
    if any(k in low for k in ("أقل دقة", "اقل دقة", "أقل جودة", "اقل جودة", "smallest", "lowest")):
        if qualities:
            vids = [q for q in qualities if q.get("kind") == "video" and int(q.get("height") or 0) > 0]
            if vids:
                vids.sort(key=lambda q: int(q.get("height") or 0))
                return str(vids[0]["format_id"])
        return "h:360"
    return None


def probe_media_url(url: str, *, use_safari_cookies: bool = False) -> dict[str, Any]:
    """Probes any public URL via yt-dlp after strict SSRF validation."""
    safe_url = validate_public_url(url)
    import yt_dlp

    opts = {**_ytdlp_opts(use_safari_cookies), "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(safe_url, download=False)
    if not isinstance(info, dict):
        raise TypeError("Could not extract media metadata.")
    duration = float(info["duration"]) if info.get("duration") else None
    qualities = sort_qualities_smallest_to_largest(list(info.get("formats") or []), duration_sec=duration)
    return {
        "ok": True,
        "url": safe_url,
        "title": str(info.get("title") or "Untitled Media"),
        "uploader": str(info.get("uploader") or info.get("channel") or ""),
        "duration_sec": duration,
        "thumbnail": str(info.get("thumbnail") or ""),
        "extractor": str(info.get("extractor_key") or info.get("extractor") or "generic"),
        "qualities": qualities,
    }


def _selector_for_format(format_id: str) -> tuple[str, bool, str | None]:
    fmt = (format_id or "best").strip()
    if fmt == "audio_m4a":
        return "bestaudio/best", True, "m4a"
    if fmt == "audio_mp3":
        return "bestaudio/best", True, "mp3"
    if fmt.startswith("h:") and fmt[2:].isdigit():
        h = int(fmt[2:])
        return f"bv*[height<={h}]+ba/b[height<={h}]/best[height<={h}]/best", False, None
    return "bestvideo+bestaudio/best", False, None


def _remux_safari_mp4(src: Path, dst: Path) -> Path:
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        if src != dst:
            shutil.copy2(src, dst)
        return dst
    cmd = [
        ffmpeg, "-y", "-i", str(src),
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-movflags", "+faststart", str(dst),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        cmd_reenc = [
            ffmpeg, "-y", "-i", str(src),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-profile:v", "baseline", "-level", "3.0",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst),
        ]
        proc2 = subprocess.run(cmd_reenc, check=False, capture_output=True, text=True, timeout=300)
        if proc2.returncode != 0 or not dst.is_file():
            raise RuntimeError("Failed to remux downloaded media to MP4.")
    return dst


def download_media_url(
    url: str,
    *,
    format_id: str = "best",
    output_dir: Path | None = None,
    use_safari_cookies: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Streams downloaded media directly to disk via yt-dlp (<100MB RAM) and remuxes MP4 cleanly."""
    safe_url = validate_public_url(url)
    import yt_dlp

    dest_dir = (output_dir or (Path.home() / "Library" / "Application Support" / "Rhenium" / "media_library" / "downloads")).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    selector, audio_only, audio_codec = _selector_for_format(format_id)

    def _hook(d: dict[str, Any]) -> None:
        if not progress_cb:
            return
        status = d.get("status")
        if status == "downloading":
            total = int(d.get("total_bytes") or d.get("total_bytes_estimate") or 0)
            downloaded = int(d.get("downloaded_bytes") or 0)
            pct = round((downloaded / total) * 100.0, 1) if total > 0 else None
            speed = d.get("speed")
            progress_cb({
                "status": "downloading",
                "percent": pct,
                "downloaded_bytes": downloaded,
                "total_bytes": total,
                "speed_mbps": round((float(speed) * 8.0) / 1_000_000.0, 2) if speed else None,
            })
        elif status == "finished":
            progress_cb({"status": "remuxing", "percent": 98.0})

    with tempfile.TemporaryDirectory(prefix="rhen_dl_", dir=str(dest_dir)) as tmp_dir:
        tmp_root = Path(tmp_dir)
        opts: dict[str, Any] = {
            **_ytdlp_opts(use_safari_cookies),
            "format": selector,
            "outtmpl": str(tmp_root / "media.%(ext)s"),
            "progress_hooks": [_hook],
        }
        if audio_only and audio_codec:
            opts["postprocessors"] = [{"key": "FFmpegExtractAudio", "preferredcodec": audio_codec, "preferredquality": "192"}]
        else:
            opts["merge_output_format"] = "mp4"

        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(safe_url, download=True)
            raw_path = Path(ydl.prepare_filename(info))

        real_title = str((info.get("title") if isinstance(info, dict) else None) or "Rhenium Media").strip()
        if audio_only and audio_codec:
            alt = raw_path.with_suffix(f".{audio_codec}")
            src_media = alt if alt.is_file() else raw_path
            target_ext = f".{audio_codec}"
            final_name = sanitize_media_filename(real_title, ext=target_ext, dest_dir=dest_dir)
            final_path = dest_dir / final_name
            shutil.move(str(src_media), str(final_path))
        else:
            mp4_cand = raw_path.with_suffix(".mp4")
            if mp4_cand.is_file():
                raw_path = mp4_cand
            remuxed_tmp = tmp_root / "playable.mp4"
            playable = _remux_safari_mp4(raw_path, remuxed_tmp)
            final_name = sanitize_media_filename(real_title, ext=".mp4", dest_dir=dest_dir)
            final_path = dest_dir / final_name
            shutil.move(str(playable), str(final_path))

    if not final_path.is_file() or final_path.stat().st_size == 0:
        raise FileNotFoundError("Downloaded media file was not created on disk.")

    return {
        "ok": True,
        "url": safe_url,
        "title": real_title,
        "duration_sec": float(info["duration"]) if isinstance(info, dict) and info.get("duration") else None,
        "file_path": str(final_path),
        "file_name": final_path.name,
        "kind": "audio" if audio_only else "video",
        "format_id": format_id,
        "size_bytes": final_path.stat().st_size,
    }
