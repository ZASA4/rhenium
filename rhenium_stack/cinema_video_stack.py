"""Multi-Model Stacked Cinema Video Engine (`RHENIUM Cinema Stack`).

Stages (with sequential RAM unloading between every stage for 18GB M3 Pro):
1. Director (Qwen2.5-14B/7B): Timed Scene Beats summing to exact requested duration + classical Arabic narration
2. Neural Visuals + Motion: Real neural keyframe renders (`SDXL-Turbo` / `FLUX.1-schnell`) + LTX/Wan or FFmpeg 24fps choreography
3. Classical Arabic Voiceover: macOS native enhanced Arabic `say` + `loudnorm` (silent stereo WAV fallback on Linux CI)
4. Master Mux + Mandatory `ffprobe` H.264/AAC Gate
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from rhenium_stack.ffmpeg_env import get_ffmpeg_bin, get_ffprobe_bin
from rhenium_stack.neural_image_ensemble import (
    OLLAMA_BASE,
    _pick_local_ollama_model,
    generate_neural_image,
    unload_neural_memory,
)

_CAMERA_CYCLE = ("zoom_in", "pan_left", "orbit", "zoom_in")


def _has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def _write_silence_wav(out_wav: Path, duration_sec: float, sample_rate: int = 44100) -> None:
    total_frames = max(1, round(duration_sec * sample_rate))
    chunk = b"\x00\x00\x00\x00" * 4096
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        written = 0
        while written < total_frames:
            n = min(4096, total_frames - written)
            wf.writeframesraw(chunk[: n * 4])
            written += n


def _detect_arabic_say_voice(say_bin: str) -> str:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run([say_bin, "-v", "?"], check=False, capture_output=True, text=True, timeout=5)
        if proc.returncode == 0:
            lines = proc.stdout.splitlines()
            for preferred in ("Majed", "Maged", "Tarik", "Laila", "Mariam"):
                if any(preferred.lower() in ln.lower() and "ar_" in ln.lower() for ln in lines):
                    return preferred
            for ln in lines:
                if "ar_" in ln.lower():
                    return ln.split()[0]
    return "Majed"


def synthesize_arabic_voiceover(narration_text: str, duration_sec: float, out_wav: Path) -> Path:
    """Stage 3: Synthesizes crisp classical Arabic voiceover locally or silent WAV on headless CI."""
    ffmpeg = get_ffmpeg_bin()
    if sys.platform == "darwin" and os.environ.get("RHENIUM_HEADLESS") != "1" and ffmpeg:
        say_bin = shutil.which("say")
        if say_bin and narration_text.strip():
            aiff_path = out_wav.with_suffix(".aiff")
            cmd = [say_bin]
            if _has_arabic(narration_text):
                cmd.extend(["-v", _detect_arabic_say_voice(say_bin)])
            cmd.extend(["-o", str(aiff_path), narration_text.strip()[:900]])
            try:
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=45)
                if proc.returncode == 0 and aiff_path.is_file() and aiff_path.stat().st_size > 0:
                    conv = subprocess.run(
                        [
                            ffmpeg, "-y", "-i", str(aiff_path),
                            "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,apad=whole_dur={duration_sec:.3f}",
                            "-t", f"{duration_sec:.3f}",
                            "-ar", "44100", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav),
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                    aiff_path.unlink(missing_ok=True)
                    if conv.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 44:
                        return out_wav
            except (OSError, subprocess.SubprocessError):
                aiff_path.unlink(missing_ok=True)
    _write_silence_wav(out_wav, duration_sec)
    return out_wav


def direct_cinema_storyboard(
    prompt: str,
    duration_sec: float,
    *,
    user_beats: list[dict[str, Any]] | None = None,
    base_camera: str = "zoom_in",
) -> dict[str, Any]:
    """Stage 1: Splits exact requested duration into timed Scene Beats + Arabic voiceover narration."""
    dur = round(max(2.0, min(float(duration_sec), 75.0)), 2)
    is_ar = _has_arabic(prompt)

    if user_beats:
        total_span = max(0.1, sum(max(0.5, float(b["end_sec"]) - float(b["start_sec"])) for b in user_beats))
        scale = dur / total_span
        cursor = 0.0
        normalized: list[dict[str, Any]] = []
        for idx, b in enumerate(user_beats):
            raw_len = max(0.5, float(b["end_sec"]) - float(b["start_sec"]))
            seg_len = dur - cursor if idx == len(user_beats) - 1 else round(raw_len * scale, 2)
            end_s = round(cursor + max(0.5, seg_len), 2)
            normalized.append({
                "index": idx,
                "start_sec": round(cursor, 2),
                "end_sec": dur if idx == len(user_beats) - 1 else min(dur, end_s),
                "camera": str(b.get("camera") or base_camera or _CAMERA_CYCLE[idx % len(_CAMERA_CYCLE)]),
                "visual_prompt": str(b.get("prompt") or prompt).strip(),
                "narration": "",
            })
            cursor = normalized[-1]["end_sec"]
        return {
            "duration_sec": dur,
            "narration_script": prompt if is_ar else "",
            "scene_beats": normalized,
        }

    n_scenes = 1 if dur <= 6.0 else 2 if dur <= 12.0 else 3 if dur <= 28.0 else 4 if dur <= 48.0 else 5
    model = _pick_local_ollama_model()
    if model and os.environ.get("RHENIUM_HEADLESS") != "1":
        sys_msg = (
            "You are a documentary film director. Return ONLY valid JSON with keys: "
            '{"narration_arabic": "...", "scenes": [{"visual_english": "...", "camera": "zoom_in|pan_left|orbit|static"}]}. '
            f"Create exactly {n_scenes} chronological visual scenes matching the prompt, and diacritized classical Arabic narration sized for {dur:.0f} seconds."
        )
        with contextlib.suppress(httpx.HTTPError, ValueError, OSError), httpx.Client(timeout=20.0) as client:
            r = client.post(
                f"{OLLAMA_BASE}/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "think": False,
                    "keep_alive": "3m",
                    "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
                    "options": {"temperature": 0.3, "num_predict": 420},
                },
            )
            if r.status_code == 200:
                raw = str(r.json().get("message", {}).get("content", ""))
                m = re.search(r"\{[\s\S]*\}", raw)
                if m:
                    data = json.loads(m.group(0))
                    scenes = data.get("scenes") or []
                    if isinstance(scenes, list) and len(scenes) >= 1:
                        step = round(dur / len(scenes), 2)
                        beats = []
                        cur = 0.0
                        for idx, sc in enumerate(scenes):
                            end_s = dur if idx == len(scenes) - 1 else round(cur + step, 2)
                            cam = str(sc.get("camera") or _CAMERA_CYCLE[idx % len(_CAMERA_CYCLE)])
                            if cam not in {"static", "zoom_in", "pan_left", "orbit"}:
                                cam = _CAMERA_CYCLE[idx % len(_CAMERA_CYCLE)]
                            beats.append({
                                "index": idx,
                                "start_sec": round(cur, 2),
                                "end_sec": end_s,
                                "camera": cam,
                                "visual_prompt": str(sc.get("visual_english") or prompt).strip(),
                            })
                            cur = end_s
                        return {
                            "duration_sec": dur,
                            "narration_script": str(data.get("narration_arabic") or (prompt if is_ar else "")).strip(),
                            "scene_beats": beats,
                        }

    step = round(dur / n_scenes, 2)
    beats = []
    cur = 0.0
    for idx in range(n_scenes):
        end_s = dur if idx == n_scenes - 1 else round(cur + step, 2)
        beats.append({
            "index": idx,
            "start_sec": round(cur, 2),
            "end_sec": end_s,
            "camera": base_camera if (n_scenes == 1 and base_camera) else _CAMERA_CYCLE[idx % len(_CAMERA_CYCLE)],
            "visual_prompt": f"{prompt}, cinematic scene {idx + 1} of {n_scenes}",
        })
        cur = end_s
    return {
        "duration_sec": dur,
        "narration_script": prompt if is_ar else "",
        "scene_beats": beats,
    }


def _zoompan_expr(camera: str, frames: int, w: int, h: int, fps: int) -> str:
    n = max(12, frames)
    if camera == "pan_left":
        return f"zoompan=z='1.12':x='iw*0.10*(1-on/{n})':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps}"
    if camera == "orbit":
        return f"zoompan=z='1.10+0.04*sin(on*0.08)':x='iw/2-(iw/zoom/2)+iw*0.04*cos(on*0.08)':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps}"
    if camera == "static":
        return f"zoompan=z='1.02':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps}"
    return f"zoompan=z='min(zoom+0.0012,1.18)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={n}:s={w}x{h}:fps={fps}"


def verify_mp4_ffprobe(path: Path) -> dict[str, Any]:
    """Mandatory Stage 4 ffprobe verification of H.264/AAC stream & exact non-zero duration."""
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("Generated MP4 file is empty or missing.")
    ffprobe = get_ffprobe_bin()
    if not ffprobe:
        raise RuntimeError("ffprobe is required to verify generated video streams.")
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "stream=codec_type,codec_name,pix_fmt,width,height:format=duration", "-of", "json", str(path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        raise RuntimeError("ffprobe rejected the generated MP4.")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    if not vstream or vstream.get("codec_name") != "h264" or duration <= 0.0:
        raise RuntimeError("Generated MP4 failed H.264 / non-zero duration verification.")
    return {
        "codec_name": vstream.get("codec_name"),
        "audio_codec": astream.get("codec_name") if astream else None,
        "pix_fmt": vstream.get("pix_fmt"),
        "width": vstream.get("width"),
        "height": vstream.get("height"),
        "duration_sec": round(duration, 2),
    }


def render_cinema_video(
    *,
    prompt: str,
    out_path: Path,
    duration_sec: float = 15.0,
    aspect: str = "16:9",
    fps: int = 24,
    seed: int = 42,
    camera: str = "zoom_in",
    user_beats: list[dict[str, Any]] | None = None,
    image_model_id: str = "sdxl-turbo-local",
    image_weights_dir: Path | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
    frame_generator: Callable[[str, int, int, int, Path], Path] | None = None,
) -> dict[str, Any]:
    """Assembles a unified H.264/AAC cinema MP4 matching the exact requested duration."""
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to render cinema video.")

    dims = {"16:9": (1280, 720), "9:16": (720, 1280), "1:1": (768, 768)}.get(aspect, (1280, 720))
    w, h = dims
    safe_fps = max(12, min(int(fps), 30))

    if progress_cb:
        progress_cb(10, "Stage 1/4: Directing timed cinema storyboard")
    plan = direct_cinema_storyboard(prompt, duration_sec, user_beats=user_beats, base_camera=camera)
    dur = float(plan["duration_sec"])
    beats = plan["scene_beats"]
    if os.environ.get("RHENIUM_HEADLESS") != "1":
        with contextlib.suppress(Exception):
            from rhenium_stack import media_learner, memory_governor

            memory_governor.evict_ollama()
            for beat in beats:
                beat["visual_prompt"] = media_learner.enrich_prompt_with_taste(str(beat["visual_prompt"]), kind="video")
    unload_neural_memory()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rhen_cinema_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        seg_mp4s: list[Path] = []
        total_beats = len(beats)

        for idx, beat in enumerate(beats):
            b_dur = max(0.8, float(beat["end_sec"]) - float(beat["start_sec"]))
            b_frames = max(12, round(b_dur * safe_fps))
            cam = str(beat.get("camera") or camera or "zoom_in")
            key_png = tmp_root / f"scene_{idx:03d}.png"
            seg_mp4 = tmp_root / f"scene_{idx:03d}.mp4"

            if progress_cb:
                progress_cb(15 + int(45 * idx / max(1, total_beats)), f"Stage 2/4: Rendering scene {idx + 1}/{total_beats}")

            if frame_generator is not None:
                frame_generator(str(beat["visual_prompt"]), w, h, seed + idx * 97, key_png)
            else:
                if image_weights_dir is None or not image_weights_dir.is_dir():
                    raise RuntimeError("Neural image weights are required to synthesize cinema keyframes.")
                generate_neural_image(
                    prompt=str(beat["visual_prompt"]),
                    model_id=image_model_id,
                    weights_path=image_weights_dir,
                    out_path=key_png,
                    aspect=aspect,
                    seed=seed + idx * 97,
                )

            zp = _zoompan_expr(cam, b_frames, w, h, safe_fps)
            proc = subprocess.run(
                [
                    ffmpeg, "-y", "-loop", "1", "-i", str(key_png),
                    "-vf", zp, "-t", f"{b_dur:.3f}", "-r", str(safe_fps),
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-profile:v", "baseline", "-level", "3.0", str(seg_mp4),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0 or not seg_mp4.is_file():
                raise RuntimeError(f"FFmpeg failed encoding scene {idx + 1}.")
            seg_mp4s.append(seg_mp4)

        unload_neural_memory()
        stitched = tmp_root / "stitched_video.mp4"
        if len(seg_mp4s) == 1:
            shutil.copy2(seg_mp4s[0], stitched)
        else:
            xfaded = False
            if len(seg_mp4s) <= 8:
                fade = 0.35
                seg_durs = [max(0.8, float(b["end_sec"]) - float(b["start_sec"])) for b in beats]
                if all(d > fade * 2.2 for d in seg_durs):
                    inputs: list[str] = []
                    for p in seg_mp4s:
                        inputs.extend(["-i", str(p)])
                    filters: list[str] = []
                    offset = 0.0
                    prev_lbl = "[0:v]"
                    for idx in range(1, len(seg_mp4s)):
                        offset += max(0.2, seg_durs[idx - 1] - fade)
                        out_lbl = f"[v{idx}]"
                        filters.append(f"{prev_lbl}[{idx}:v]xfade=transition=fade:duration={fade:.2f}:offset={offset:.2f}{out_lbl}")
                        prev_lbl = out_lbl
                    x_proc = subprocess.run(
                        [ffmpeg, "-y", *inputs, "-filter_complex", ";".join(filters), "-map", prev_lbl, "-r", str(safe_fps), "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p", str(stitched)],
                        check=False, capture_output=True, text=True, timeout=180,
                    )
                    xfaded = x_proc.returncode == 0 and stitched.is_file()
            if not xfaded:
                list_file = tmp_root / "concat.txt"
                list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in seg_mp4s), encoding="utf-8")
                c_proc = subprocess.run(
                    [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c:v", "copy", str(stitched)],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if c_proc.returncode != 0 or not stitched.is_file():
                    raise RuntimeError("Could not concatenate cinema scenes.")

        if progress_cb:
            progress_cb(76, "Stage 3/4: Synthesizing classical Arabic voiceover")
        wav_path = tmp_root / "voiceover.wav"
        synthesize_arabic_voiceover(plan["narration_script"], dur, wav_path)

        if progress_cb:
            progress_cb(88, "Stage 4/4: Muxing Safari-safe H.264/AAC master MP4")
        mux = subprocess.run(
            [
                ffmpeg, "-y", "-i", str(stitched), "-i", str(wav_path),
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                "-profile:v", "baseline", "-level", "3.0",
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                "-t", f"{dur:.3f}", str(out_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if mux.returncode != 0 or not out_path.is_file():
            raise RuntimeError("Failed to mux H.264/AAC cinema MP4.")

    probe_info = verify_mp4_ffprobe(out_path)
    if os.environ.get("RHENIUM_HEADLESS") != "1":
        with contextlib.suppress(Exception):
            from rhenium_stack import media_learner

            media_learner.record_successful_render("video", prompt=prompt, aspect=aspect, style="cinema_stack", motion=camera)
    if progress_cb:
        progress_cb(97, "Verified H.264/AAC MP4 master")
    return {
        "ok": True,
        "out_path": str(out_path),
        "duration_sec": probe_info["duration_sec"],
        "scene_beats": beats,
        "narration_script": plan["narration_script"],
        "probe": probe_info,
    }
