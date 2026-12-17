"""Studio Surgical Remix Engine: <3s Zero-Reencode Audio Remix & Single-Shot Splice (RHENIUM v1.0)."""
from __future__ import annotations

import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from rhenium_stack import arabic_editorial_gate, neural_tts


def remix_video_audio_fast(
    video_mp4: Path,
    narration_ar: str,
    out_mp4: Path,
    *,
    voice_id: str | None = None,
    audio_wav: Path | None = None,
) -> dict[str, Any]:
    """Replaces video narration via `-c:v copy` (ZERO video re-encoding, <3s) with Arabic Editorial Gate + EBU R128."""
    t0 = time.perf_counter()
    src_video = Path(video_mp4)
    if not src_video.is_file():
        raise FileNotFoundError(f"Source video not found for fast audio remix: {src_video}")
    ffmpeg = neural_tts.get_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("FFmpeg binary not available for audio remix.")

    repaired_ar = arabic_editorial_gate.repair_arabic_documentary_script(narration_ar)
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="rhen_fast_remix_") as td:
        tmp_dir = Path(td)
        if audio_wav is not None and Path(audio_wav).is_file():
            narr_path = Path(audio_wav)
        else:
            sel_voice = voice_id or neural_tts.DEFAULT_VOICE_ID
            res = neural_tts.synthesize_scenes_concurrent(
                [{"index": 0, "narration_ar": repaired_ar}],
                tmp_dir / "tts",
                voice_id=sel_voice,
                max_concurrency=1,
            )
            narr_path = Path(res[0]["wav_path"])

        # Single-pass broadcast mastering + stream-copy video (-c:v copy -> ZERO GPU/CPU video decode/encode)
        af_chain = (
            "highpass=f=75,equalizer=f=3200:t=q:w=1.2:g=1.8,"
            "equalizer=f=6800:t=q:w=2.0:g=-1.5,loudnorm=I=-16:TP=-1.0:LRA=11,alimiter=limit=0.95"
        )
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(src_video),
                "-i",
                str(narr_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-af",
                af_chain,
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size < 1024:
            raise RuntimeError(f"Fast audio remix failed: {(proc.stderr or '')[-240:]}")

    return {
        "out_mp4": str(out_mp4),
        "repaired_narration_ar": repaired_ar,
        "video_reencoded": False,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def splice_rerolled_shot(
    segment_mp4s: list[Path],
    shot_index: int,
    replacement_mp4: Path,
    out_mp4: Path,
) -> dict[str, Any]:
    """Surgically replaces ONE shot inside a multi-shot film via lossless concat stream-copy (<0.5s)."""
    t0 = time.perf_counter()
    if not segment_mp4s or not (0 <= shot_index < len(segment_mp4s)):
        raise IndexError(f"shot_index {shot_index} out of range for {len(segment_mp4s)} segments")
    rep_p = Path(replacement_mp4)
    if not rep_p.is_file():
        raise FileNotFoundError(f"Replacement shot not found: {rep_p}")
    ffmpeg = neural_tts.get_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("FFmpeg binary not available for shot splice.")

    ordered = [Path(p) for p in segment_mp4s]
    ordered[shot_index] = rep_p
    for p in ordered:
        if not p.is_file():
            raise FileNotFoundError(f"Segment missing for splice: {p}")

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rhen_splice_") as td:
        list_file = Path(td) / "concat.txt"
        lines = [f"file '{str(p.resolve()).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in ordered]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        proc = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size < 1024:
            raise RuntimeError(f"Shot splice failed: {(proc.stderr or '')[-240:]}")

    return {
        "out_mp4": str(out_mp4),
        "replaced_shot_index": shot_index,
        "total_shots": len(ordered),
        "video_reencoded": False,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
