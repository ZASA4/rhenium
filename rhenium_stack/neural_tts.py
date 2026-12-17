"""Broadcast Concurrent Neural Arabic TTS Engine for RHENIUM v1.0.

ZERO macOS `say` / Siri voices. Uses Tier-1 Neural `edge-tts` with concurrent per-scene
synthesis (`asyncio.gather`, max concurrency 4) and Tier-2 Offline `Piper ONNX`
(`ar_JO-kareem-medium.onnx`), locked to ONE consistent voice per video and mastered via
FFmpeg EBU R128 loudnorm + 70Hz highpass + 15ms boundary micro-fades.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

from backend.services.arabic_tts_normalizer import ArabicTTSNormalizer
from rhenium_stack.ffmpeg_env import get_ffmpeg_bin, get_ffprobe_bin
from rhenium_stack.precision_gate import strip_unrequested_cjk

DEFAULT_VOICE_ID = "ar-SA-HamedNeural"

NARRATOR_VOICES: list[dict[str, str]] = [
    {"id": "ar-SA-HamedNeural", "label_ar": "حامد الوثائقي", "label_en": "Hamed (Documentary)", "tier": "edge_tts"},
    {"id": "ar-IQ-BasselNeural", "label_ar": "باسل", "label_en": "Bassel (Warm)", "tier": "edge_tts"},
    {"id": "ar-EG-ShakirNeural", "label_ar": "شاكر", "label_en": "Shakir (Deep)", "tier": "edge_tts"},
    {"id": "ar-SA-ZariyahNeural", "label_ar": "زارية", "label_en": "Zariyah (Clear)", "tier": "edge_tts"},
    {"id": "piper-ar-kareem", "label_ar": "كريم Offline", "label_en": "Kareem (Offline ONNX)", "tier": "piper_offline"},
]

_EASTERN_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_UNITS = ("", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة")
_TEENS = (
    "عشرة", "أحد عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر",
    "خمسة عشر", "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر",
)
_TENS = ("", "عشرة", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون")
_HUNDREDS = ("", "مئة", "مئتان", "ثلاثمئة", "أربعمئة", "خمسمئة", "ستمئة", "سبعمئة", "ثمانمئة", "تسعمئة")

# Deterministic Arabic->IPA fallback table when espeak-ng binary is absent (e.g., Linux CI without espeak-ng)
_AR_CHAR_TO_IPA: dict[str, str] = {
    "ا": "aː", "أ": "ʔa", "إ": "ʔi", "آ": "ʔaː", "ء": "ʔ", "ؤ": "ʔu", "ئ": "ʔi",
    "ب": "b", "ت": "t", "ث": "θ", "ج": "dʒ", "ح": "ħ", "خ": "x", "د": "d", "ذ": "ð",
    "ر": "r", "ز": "z", "س": "s", "ش": "ʃ", "ص": "sˤ", "ض": "dˤ", "ط": "tˤ", "ظ": "ðˤ",
    "ع": "ʕ", "غ": "ɣ", "ف": "f", "ق": "q", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "ة": "a", "و": "w", "ي": "j", "ى": "aː",
    "َ": "a", "ُ": "u", "ِ": "i", "ً": "an", "ٌ": "un", "ٍ": "in", "ْ": "",
}


def _int_to_arabic_words(n: int) -> str:
    if n == 0:
        return "صفر"
    if n < 0:
        return f"سالب {_int_to_arabic_words(-n)}"
    if n >= 10000:
        return str(n)
    parts: list[str] = []
    thousands, rem = divmod(n, 1000)
    if thousands == 1:
        parts.append("ألف")
    elif thousands == 2:
        parts.append("ألفان")
    elif thousands > 2:
        parts.append(f"{_UNITS[thousands]} آلاف")
    hundreds, rem2 = divmod(rem, 100)
    if hundreds:
        parts.append(_HUNDREDS[hundreds])
    if 1 <= rem2 <= 9:
        parts.append(_UNITS[rem2])
    elif 10 <= rem2 <= 19:
        parts.append(_TEENS[rem2 - 10])
    elif rem2 >= 20:
        tens, unit = divmod(rem2, 10)
        if unit:
            parts.append(f"{_UNITS[unit]} و{_TENS[tens]}")
        else:
            parts.append(_TENS[tens])
    return " و".join(parts)


def preprocess_arabic_for_tts(text: str, *, normalizer: ArabicTTSNormalizer | None = None) -> str:
    """Normalizes Arabic narration, disambiguates era/unit markers, diacritizes proper nouns, and converts digits."""
    clean = strip_unrequested_cjk(text or "", text or "")
    clean = re.sub(r"https?://\S+", " ", clean)
    clean = re.sub(r"[*`#_\[\]()<>~]", " ", clean)
    clean = clean.translate(_EASTERN_AR_DIGITS)
    norm = normalizer or ArabicTTSNormalizer()
    clean = norm.normalize(clean)
    from rhenium_stack.arabic_editorial_gate import (
        _KM_NUM_RE,
        _fix_km_numeral_agreement,
        normalize_arabic_diacritics,
    )

    clean = normalize_arabic_diacritics(clean)
    clean = _KM_NUM_RE.sub(_fix_km_numeral_agreement, clean)
    clean = re.sub(
        r"\b(\d{1,4})\b",
        lambda m: _int_to_arabic_words(int(m.group(1))),
        clean,
    )
    clean = clean.replace("؛", "، ").replace("،", "، ").replace("...", ". ")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def piper_arabic_model_paths() -> tuple[Path, Path]:
    """Resolves pre-provisioned offline Piper Arabic ONNX model & config paths."""
    override = os.environ.get("RHENIUM_DATA_DIR") or os.environ.get("RHENIUM_VAULT_DIR")
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser().resolve() / "models" / "tts" / "piper_ar")
    if sys.platform == "darwin":
        candidates.append(Path.home() / "Library" / "Application Support" / "Rhenium" / "models" / "tts" / "piper_ar")
    else:
        candidates.append(Path.home() / ".local" / "share" / "rhenium" / "models" / "tts" / "piper_ar")

    for base in candidates:
        onnx_p = base / "ar_JO-kareem-medium.onnx"
        cfg_p = base / "ar_JO-kareem-medium.onnx.json"
        if onnx_p.is_file() and cfg_p.is_file():
            return onnx_p, cfg_p
    base = candidates[-1]
    return base / "ar_JO-kareem-medium.onnx", base / "ar_JO-kareem-medium.onnx.json"


def piper_offline_ready() -> bool:
    onnx_p, cfg_p = piper_arabic_model_paths()
    return onnx_p.is_file() and onnx_p.stat().st_size > 1_000_000 and cfg_p.is_file()


def _text_to_ipa_for_piper(text: str) -> str:
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if espeak:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            proc = subprocess.run(
                [espeak, "-v", "ar", "-q", "--ipa=3", text],
                capture_output=True,
                text=True,
                timeout=10.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return re.sub(r"\s+", " ", proc.stdout.strip())
    # Pure Python deterministic Arabic-to-IPA fallback without mangling definite articles or short vowels
    vowels = {"َ", "ُ", "ِ", "ً", "ٌ", "ٍ", "ا", "أ", "إ", "آ", "و", "ي", "ى", "ة"}
    out: list[str] = []
    words = text.split()
    for w_idx, word in enumerate(words):
        if w_idx > 0:
            out.append(" ")
        i = 0
        cons_run = 0
        if word.startswith("ال") and len(word) > 2:
            out.append("ʔal")
            i = 2
            cons_run = 0
        while i < len(word):
            ch = word[i]
            if ch in _AR_CHAR_TO_IPA:
                is_vowel = ch in vowels or ch == "ْ"
                if not is_vowel and cons_run >= 2:
                    out.append("a")
                    cons_run = 0
                out.append(_AR_CHAR_TO_IPA[ch])
                cons_run = 0 if is_vowel else cons_run + 1
            elif ch in ",.،؛؟!":
                out.append(",")
                cons_run = 0
            i += 1
    return "".join(out) or "a"


def synthesize_piper_offline(text: str, out_wav: Path) -> Path:
    """Synthesizes offline Arabic speech using local Piper ONNX (`ar_JO-kareem-medium`)."""
    onnx_p, cfg_p = piper_arabic_model_paths()
    if not (onnx_p.is_file() and cfg_p.is_file()):
        raise FileNotFoundError(f"Offline Piper Arabic model missing at {onnx_p}")

    clean_text = preprocess_arabic_for_tts(text)
    if not clean_text:
        raise ValueError("Empty text for Piper TTS.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    # Path A: native piper-tts package if installed
    with contextlib.suppress(ImportError, RuntimeError, OSError):
        from piper.voice import PiperVoice  # type: ignore

        voice = PiperVoice.load(str(onnx_p), config_path=str(cfg_p))
        with wave.open(str(out_wav), "wb") as wf:
            voice.synthesize(clean_text, wf)
        if out_wav.is_file() and out_wav.stat().st_size > 100:
            return out_wav

    # Path B: direct onnxruntime inference + espeak-ng IPA phonemizer
    import onnxruntime as ort  # type: ignore

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    pid_map: dict[str, list[int]] = cfg.get("phoneme_id_map") or {}
    sample_rate = int((cfg.get("audio") or {}).get("sample_rate") or 22050)
    inf = cfg.get("inference") or {}
    noise_scale = float(inf.get("noise_scale", 0.667))
    length_scale = float(inf.get("length_scale", 1.0)) * 0.90
    noise_w = float(inf.get("noise_w", 0.8))

    ipa = _text_to_ipa_for_piper(clean_text)
    bos_ids = pid_map.get("^", [1])
    pad_ids = pid_map.get("_", [0])
    eos_ids = pid_map.get("$", [2])

    phoneme_ids: list[int] = [*bos_ids]
    for ch in ipa:
        mapped = pid_map.get(ch)
        if mapped:
            phoneme_ids.extend(mapped)
            phoneme_ids.extend(pad_ids)
    phoneme_ids.extend(eos_ids)

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    arr_in = np.array([phoneme_ids], dtype=np.int64)
    arr_len = np.array([len(phoneme_ids)], dtype=np.int64)
    arr_scales = np.array([noise_scale, length_scale, noise_w], dtype=np.float32)

    audio = sess.run(None, {"input": arr_in, "input_lengths": arr_len, "scales": arr_scales})[0]
    audio_f = np.squeeze(audio).astype(np.float32)
    pcm = np.clip(audio_f * 32767.0, -32767.0, 32767.0).astype("<i2")

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_wav


def _write_silence_wav(out_wav: Path, duration_sec: float, sample_rate: int = 48000) -> Path:
    total_frames = max(1, round(duration_sec * sample_rate))
    chunk = b"\x00\x00\x00\x00" * 4096
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        written = 0
        while written < total_frames:
            n = min(4096, total_frames - written)
            wf.writeframesraw(chunk[: n * 4])
            written += n
    return out_wav


def probe_audio_duration_sec(audio_path: Path) -> float:
    ffprobe = get_ffprobe_bin()
    if ffprobe and audio_path.is_file():
        with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
            proc = subprocess.run(
                [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "json", str(audio_path)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                dur = float((json.loads(proc.stdout or "{}").get("format") or {}).get("duration") or 0.0)
                if dur > 0.0:
                    return round(dur, 3)
    with contextlib.suppress(wave.Error, OSError), wave.open(str(audio_path), "rb") as wf:
        return round(wf.getnframes() / float(max(1, wf.getframerate())), 3)
    return 0.0


def measure_audio_mean_volume_db(media_path: Path) -> float | None:
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg or not media_path.is_file():
        return None
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(media_path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    m = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", proc.stderr or "")
    return float(m.group(1)) if m else None


def master_audio_broadcast(in_path: Path, out_wav: Path) -> dict[str, Any]:
    """Applies 70Hz highpass, EBU R128 loudnorm (-16 LUFS), and 15ms micro-fades."""
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        if in_path != out_wav:
            shutil.copy2(in_path, out_wav)
        return {"duration_sec": probe_audio_duration_sec(out_wav), "mean_volume_db": None}

    raw_dur = max(0.25, probe_audio_duration_sec(in_path))
    fade_out_start = max(0.05, raw_dur - 0.015)
    af = (
        f"highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11,"
        f"afade=t=in:st=0:d=0.015,afade=t=out:st={fade_out_start:.3f}:d=0.015,volumedetect"
    )
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg, "-y", "-i", str(in_path),
            "-af", af,
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le", str(out_wav),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0 or not out_wav.is_file() or out_wav.stat().st_size <= 44:
        raise RuntimeError(f"FFmpeg audio mastering failed: {proc.stderr[:240]}")
    dur = 0.0
    with contextlib.suppress(wave.Error, OSError), wave.open(str(out_wav), "rb") as wf:
        dur = round(wf.getnframes() / float(max(1, wf.getframerate())), 3)
    if dur <= 0.0:
        dur = probe_audio_duration_sec(out_wav)
    m_vol = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", proc.stderr or "")
    mean_db = float(m_vol.group(1)) if m_vol else measure_audio_mean_volume_db(out_wav)
    return {"duration_sec": dur, "mean_volume_db": mean_db}


async def _synthesize_edge_tts_async(text: str, voice: str, out_mp3: Path) -> Path:
    import edge_tts  # type: ignore

    last_err: Exception | None = None
    for attempt in range(2):
        try:
            comm = edge_tts.Communicate(text, voice=voice, rate="+10%")
            await comm.save(str(out_mp3))
            if out_mp3.is_file() and out_mp3.stat().st_size >= 400:
                return out_mp3
            last_err = RuntimeError("edge-tts returned empty audio.")
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            last_err = exc
        if attempt == 0:
            await asyncio.sleep(0.4)
    raise last_err or RuntimeError("edge-tts returned empty audio.")


async def preflight_select_voice(voice_id: str = DEFAULT_VOICE_ID) -> tuple[str, str]:
    """Preflight single-voice lock so a video NEVER mixes two different voices."""
    valid_ids = {v["id"] for v in NARRATOR_VOICES}
    chosen = voice_id if voice_id in valid_ids else DEFAULT_VOICE_ID
    if chosen == "piper-ar-kareem":
        if piper_offline_ready():
            return ("piper_offline", "piper-ar-kareem")
        return ("headless_silence", "headless_silence")

    if os.environ.get("RHENIUM_HEADLESS") == "1":
        return ("headless_silence", "headless_silence")

    for attempt in range(2):
        with contextlib.suppress(ImportError, OSError, RuntimeError, TimeoutError, ValueError):
            import edge_tts  # type: ignore

            comm = edge_tts.Communicate("بسم الله", voice=chosen, rate="+10%")

            async def _probe(c: Any = comm) -> int:
                audio_bytes = 0
                async for chunk in c.stream():
                    if chunk.get("type") == "audio":
                        audio_bytes += len(chunk.get("data") or b"")
                        if audio_bytes > 500:
                            return audio_bytes
                return audio_bytes

            got = await asyncio.wait_for(_probe(), timeout=10.0)
            if got > 500:
                return ("edge_tts", chosen)
        if attempt == 0:
            await asyncio.sleep(0.35)

    if piper_offline_ready():
        return ("piper_offline", "piper-ar-kareem")
    return ("headless_silence", "headless_silence")


async def _synthesize_all_async(
    scenes: list[dict[str, Any]],
    out_dir: Path,
    *,
    voice_id: str = DEFAULT_VOICE_ID,
    max_concurrency: int = 4,
    force_tier: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    if force_tier == "edge_tts":
        tier, locked_voice = ("edge_tts", voice_id if voice_id != "piper-ar-kareem" else DEFAULT_VOICE_ID)
    elif force_tier == "piper_offline":
        tier, locked_voice = ("piper_offline", "piper-ar-kareem")
    else:
        tier, locked_voice = await preflight_select_voice(voice_id)

    sem = asyncio.Semaphore(max(1, min(int(max_concurrency), 6)))

    async def _one(idx: int, sc: dict[str, Any]) -> dict[str, Any]:
        raw_text = str(sc.get("narration_ar") or sc.get("narration") or "").strip()
        clean_text = preprocess_arabic_for_tts(raw_text) or "مشهد وثائقي"
        raw_audio = out_dir / f"raw_{idx:03d}.mp3"
        master_wav = out_dir / f"scene_{idx:03d}.wav"

        async with sem:
            if tier == "edge_tts":
                await asyncio.wait_for(_synthesize_edge_tts_async(clean_text, locked_voice, raw_audio), timeout=20.0)
                stats = await asyncio.to_thread(master_audio_broadcast, raw_audio, master_wav)
                raw_audio.unlink(missing_ok=True)
            elif tier == "piper_offline":
                raw_wav = out_dir / f"piper_{idx:03d}.wav"
                await asyncio.to_thread(synthesize_piper_offline, clean_text, raw_wav)
                stats = await asyncio.to_thread(master_audio_broadcast, raw_wav, master_wav)
                raw_wav.unlink(missing_ok=True)
            else:
                target_dur = max(1.0, float(sc.get("target_sec") or 3.0))
                await asyncio.to_thread(_write_silence_wav, master_wav, target_dur)
                stats = {"duration_sec": target_dur, "mean_volume_db": -91.0}

        return {
            "index": idx,
            "wav_path": str(master_wav),
            "duration_sec": float(stats["duration_sec"]),
            "mean_volume_db": stats.get("mean_volume_db"),
            "text_clean": clean_text,
            "voice": locked_voice,
            "tier": tier,
        }

    clips = await asyncio.gather(*(_one(i, s) for i, s in enumerate(scenes)))
    elapsed_s = round(time.perf_counter() - t0, 3)
    return {
        "ok": True,
        "tier": tier,
        "voice": locked_voice,
        "elapsed_s": elapsed_s,
        "clips": sorted(clips, key=lambda c: c["index"]),
    }


def generate_ambient_bed_wav(
    out_wav: Path,
    duration_sec: float,
    *,
    mood: str = "desert_historical",
    sample_rate: int = 48000,
) -> Path:
    """Synthesizes a subtle -26 dB stereo documentary ambient bed (wind + warm historical room tone)."""
    _ = mood
    dur = max(1.0, float(duration_sec))
    n_samples = round(dur * sample_rate)
    rng = np.random.default_rng(101)
    # Brown-filtered desert wind + warm low-frequency harmonic drone
    white = rng.normal(0.0, 1.0, (n_samples, 2)).astype(np.float32)
    wind = np.cumsum(white, axis=0)
    # Leaky integrator to prevent DC drift
    alpha = 0.992
    for ch in range(2):
        acc = 0.0
        col = white[:, ch]
        out_col = wind[:, ch]
        for idx in range(0, len(col), 4096):
            blk = col[idx:idx + 4096]
            # Vectorized short-window smoothing
            k = np.exp(-np.arange(min(128, len(blk)), dtype=np.float32) * (1.0 - alpha))
            out_col[idx:idx + len(blk)] = np.convolve(blk, k, mode="same") * 0.08 + acc * 0.05
            acc = float(out_col[idx + len(blk) - 1]) if len(blk) else acc

    t = np.linspace(0.0, dur, n_samples, dtype=np.float32)
    swell = 0.65 + 0.35 * np.sin(2.0 * np.pi * 0.14 * t)[:, None]
    pad = (
        0.22 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 165.0 * t)
    )[:, None]
    bed = (0.18 * wind * swell + pad).astype(np.float32)
    rms = float(np.sqrt(np.mean(bed * bed))) or 1.0
    target_rms = 10 ** (-42.0 / 20.0)
    bed = bed * (target_rms / rms)

    fade_n = min(n_samples // 4, int(1.0 * sample_rate))
    if fade_n > 0:
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
        bed[:fade_n] *= ramp
        bed[-fade_n:] *= ramp[::-1]

    pcm = np.clip(bed * 32767.0, -32767.0, 32767.0).astype("<i2")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_wav


def mix_narration_with_ambient_bed(
    narration_wav: Path,
    ambient_wav: Path,
    out_wav: Path,
) -> dict[str, Any]:
    """Ducks the ambient bed beneath narration using FFmpeg sidechaincompress and masters output."""
    ffmpeg = get_ffmpeg_bin()
    if not ffmpeg:
        shutil.copy2(narration_wav, out_wav)
        return {"duration_sec": probe_audio_duration_sec(out_wav), "sidechain_ducked": False}

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    fc = (
        "[0:a]asplit=2[narr][sc];"
        "[1:a][sc]sidechaincompress=threshold=0.025:ratio=2.2:attack=60:release=650[bed];"
        "[narr][bed]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[out]"
    )
    proc = subprocess.run(
        [
            ffmpeg, "-y",
            "-i", str(narration_wav),
            "-i", str(ambient_wav),
            "-filter_complex", fc,
            "-map", "[out]",
            "-ar", "48000", "-ac", "2", "-c:a", "pcm_s16le",
            str(out_wav),
        ],
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    if proc.returncode != 0 or not out_wav.is_file():
        raise RuntimeError(f"Ambient sidechain mix failed: {(proc.stderr or '')[-240:]}")
    return {
        "duration_sec": probe_audio_duration_sec(out_wav),
        "mean_volume_db": measure_audio_mean_volume_db(out_wav),
        "sidechain_ducked": True,
    }


def synthesize_scenes_concurrent(
    scenes: list[dict[str, Any]],
    out_dir: Path,
    *,
    voice_id: str = DEFAULT_VOICE_ID,
    max_concurrency: int = 4,
    force_tier: str | None = None,
) -> dict[str, Any]:
    """Synchronously runs concurrent per-scene Arabic neural TTS locked to a single consistent voice."""
    return asyncio.run(
        _synthesize_all_async(
            scenes,
            out_dir,
            voice_id=voice_id,
            max_concurrency=max_concurrency,
            force_tier=force_tier,
        )
    )
