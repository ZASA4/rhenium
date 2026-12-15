"""System 5: Broadcast-Grade Arabic Pronunciation Engine, Glossary & .srt Sidecars."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

_LENGTH_CONTEXT_RE = re.compile(
    r"(?:ارتفاع|طول|مسافة|عمق|عرض|مساحة|بُعد|بعد|طولها|ارتفاعها|ارتفاعه|طوله)\s*(?:نحو|حوالي|قرابة|أكثر\s+من|يبلغ|تبلغ)?\s*$"
)
_GREGORIAN_YEAR_RE = re.compile(r"(\d+)\s*م(?=\s|[.,،؛:!?]|$)")
_HIJRI_YEAR_RE = re.compile(r"(\d+)\s*هـ(?=\s|[.,،؛:!?]|$)")

DEFAULT_DIACRITIZATION_DICT: dict[str, str] = {
    "واسط": "وَاسِط",
    "الحجاج": "الْحَجَّاج",
    "الكوفة": "الْكُوفَة",
    "البصرة": "الْبَصْرَة",
    "سامراء": "سَامَرَّاء",
    "الأموية": "الْأُمَوِيَّة",
    "الأموي": "الْأُمَوِيّ",
    "خراسان": "خُرَاسَان",
    "السند": "السِّنْد",
    "المأمون": "الْمَأْمُون",
    "المتوكل": "الْمُتَوَكِّل",
    "بغداد": "بَغْدَاد",
    "دمشق": "دِمَشْق",
    "سمرقند": "سَمَرْقَنْد",
    "قرطبة": "قُرْطُبَة",
    "غرناطة": "غَرْنَاطَة",
    "جرير": "جَرِير",
}


def default_overrides_path() -> Path:
    override = os.environ.get("RHENIUM_DATA_DIR") or os.environ.get("RHENIUM_VAULT_DIR")
    if override:
        base = Path(override).expanduser().resolve()
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "Rhenium"
    else:
        base = Path.home() / ".local" / "share" / "rhenium"
    return base / "knowledge" / "pronunciation_overrides.json"


def sanitize_arabic_script(text: str) -> str:
    """Prompt-side Arabic script quality check ensuring clean MSA spelling before TTS."""
    out = (text or "").strip()
    if not out:
        return ""
    # Fix doubled definite-article tatweel glitches (e.g. الـلـبيئة -> البيئة, الـالـ -> ال)
    out = re.sub(r"الـ+لـ+", "ال", out)
    out = re.sub(r"الـ+الـ+", "ال", out)
    # Strip decorative tatweels while preserving Hijri suffix `هـ`
    out = re.sub(r"(?<!\dه)ـ+", "", out)
    # Collapse corrupted stacked diacritics (>2 consecutive harakat)
    out = re.sub(r"([\u064B-\u065F\u0670]){3,}", r"\1", out)
    # Repair known garbled phrase artifacts before speech synthesis
    out = re.sub(r"(?<!\w)[حخ]ط\s+وحسم(?!\w)", "خطوة حاسمة", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


class ArabicTTSNormalizer:
    """Disambiguates Arabic era markers (`م`/`هـ` vs `متر`), diacritizes proper nouns, and applies user overrides."""

    def __init__(self, overrides_path: Path | None = None) -> None:
        self.overrides_path = overrides_path or default_overrides_path()

    def load_overrides(self) -> dict[str, str]:
        if not self.overrides_path.is_file():
            return {}
        try:
            raw = json.loads(self.overrides_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return {str(k): str(v) for k, v in raw.items() if str(k).strip() and str(v).strip()}
        except (OSError, ValueError, TypeError):
            pass
        return {}

    def save_overrides(self, mapping: dict[str, str]) -> dict[str, str]:
        self.overrides_path.parent.mkdir(parents=True, exist_ok=True)
        clean = {str(k).strip(): str(v).strip() for k, v in mapping.items() if str(k).strip() and str(v).strip()}
        fd, tmp_name = tempfile.mkstemp(prefix=".rhen_pron_", suffix=".tmp", dir=str(self.overrides_path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(clean, fh, ensure_ascii=False, indent=2)
                fh.flush()
            os.replace(tmp_path, self.overrides_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return clean

    def set_override(self, word: str, replacement: str) -> dict[str, str]:
        current = self.load_overrides()
        current[str(word).strip()] = str(replacement).strip()
        return self.save_overrides(current)

    def remove_override(self, word: str) -> dict[str, str]:
        current = self.load_overrides()
        current.pop(str(word).strip(), None)
        return self.save_overrides(current)

    def normalize(self, text: str) -> str:
        out = sanitize_arabic_script(text)
        if not out:
            return ""

        # 1. Hijri markers: e.g. 83هـ -> 83 هجري
        out = _HIJRI_YEAR_RE.sub(lambda m: f"{m.group(1)} هجري", out)

        # 2. Gregorian markers vs length measurements:
        # Preserve real meters if preceded by length/height cues; otherwise `702م` -> `702 ميلادي`
        def _replace_meem(match: re.Match[str]) -> str:
            prefix = out[max(0, match.start() - 32):match.start()]
            if _LENGTH_CONTEXT_RE.search(prefix):
                return f"{match.group(1)} متراً"
            return f"{match.group(1)} ميلادي"

        out = _GREGORIAN_YEAR_RE.sub(_replace_meem, out)

        # 3. Surgical whole-word proper-noun replacements ONLY (never blanket auto-diacritize general words)
        combined: dict[str, str] = {**DEFAULT_DIACRITIZATION_DICT, **self.load_overrides()}
        for word, rep in sorted(combined.items(), key=lambda kv: len(kv[0]), reverse=True):
            escaped = re.escape(word)
            out = re.sub(
                rf"(?<![\u0621-\u064A\w]){escaped}(?![\u0621-\u064A\w])",
                rep,
                out,
            )

        out = re.sub(r"\s+", " ", out).strip()
        return out


def _fmt_srt_ts(seconds: float) -> str:
    ms_total = max(0, round(float(seconds) * 1000.0))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem2 = divmod(rem, 60_000)
    secs, ms = divmod(rem2, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def write_srt_sidecar(synced_beats: list[dict[str, Any]], out_srt: Path) -> Path:
    """Generates a synchronized .srt caption sidecar aligned to per-scene narration timestamps."""
    lines: list[str] = []
    cue_idx = 1
    for beat in synced_beats:
        txt = str(beat.get("narration_ar") or beat.get("narration") or "").strip()
        if not txt:
            continue
        start_s = float(beat.get("start_sec") or 0.0)
        end_s = max(start_s + 0.5, float(beat.get("end_sec") or (start_s + 2.5)))
        lines.append(str(cue_idx))
        lines.append(f"{_fmt_srt_ts(start_s)} --> {_fmt_srt_ts(end_s)}")
        lines.append(txt)
        lines.append("")
        cue_idx += 1
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    out_srt.write_text("\n".join(lines), encoding="utf-8")
    return out_srt
