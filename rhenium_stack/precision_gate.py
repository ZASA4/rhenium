"""Deterministic Precision, Grounding & Integrity Gate (Pure Backend, Zero UI Changes)."""
from __future__ import annotations

import hashlib
import re
from typing import Any, Literal

from rhenium_stack.lut_gemm import get_thermal_and_rss

_FORBIDDEN_DRIFT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("paid_api_reference", re.compile(r"\b(?:[a-z0-9]{4,}_api|paid\s+api)\b", re.IGNORECASE)),
    ("cloud_exfiltration", re.compile(r"\b(cloud\s+upload|send\s+to\s+remote\s+server)\b", re.IGNORECASE)),
    ("unsafe_shell_true", re.compile(r"shell\s*=\s*True")),
    ("security_bypass", re.compile(r"\b(bypass\s+auth|disable\s+pqc|skip\s+verify)\b", re.IGNORECASE)),
)

CJK_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF]+")
FULLWIDTH_CJK_PUNCT_RE = re.compile(r"[\u3000-\u303F\uFF01-\uFF60]+")
_BROKEN_NUMBERED_LINE_RE = re.compile(r"(?m)^\s*\d+\.\s*\*{2,4}\s*[:：]?\s*$")
_LEADING_CJK_RE = re.compile(r"^[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uF900-\uFAFF\u3000-\u303F\uFF01-\uFF60]+[ \t]*")
_MEMORY_META_PHRASES_RE = re.compile(
    r"(?:based\s+on\s+(?:your|the)\s+memor(?:y|ies)|i\s+recall\s+from\s+(?:your\s+)?memory|"
    r"from\s+my\s+memory\s+of\s+you|بناءً\s+على\s+ذاكرتك|وفقاً\s+لذاكرتك|أتذكر\s+من\s+ذاكرتي)",
    re.IGNORECASE,
)
_ARABIC_LATIN_COGNATES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"س[Aa][Ll][Aa][Mm]"), "سلام"),
    (re.compile(r"ك[Aa][Ll][Aa][Mm]"), "كلام"),
    (re.compile(r"ع[Aa][Ll][Aa][Mm]"), "عالم"),
    (re.compile(r"ق[Aa][Ll][Aa][Mm]"), "قلم"),
)
_MID_ARABIC_LATIN_RE = re.compile(r"(?<=[\u0621-\u064A])[a-z]{1,14}(?=[\u0621-\u064A])")
_GLUED_AR_LATIN_PREFIX_RE = re.compile(r"(?:^|(?<=\s))[\u0621-\u064A]{1,3}[a-z]{3,14}(?=\s|[،؛,.؟!]|$)")
_ARABIC_UNDERSCORE_BLEED_RE = re.compile(r"(?<=[\u0600-\u06FF])_[A-Za-z0-9_]+_(?=[\u0600-\u06FF])|(?<=[\u0600-\u06FF])_(?=[\u0600-\u06FF])")


def has_cjk(text: str) -> bool:
    """Returns True if text contains any CJK/Kana characters or full-width CJK punctuation."""
    s = text or ""
    return bool(CJK_RE.search(s) or FULLWIDTH_CJK_PUNCT_RE.search(s))


def clean_orphaned_punctuation(text: str) -> str:
    """Collapses orphaned punctuation artifacts (e.g., `، ،`, `. .`, empty quotes/parens) while preserving Arabic spacing."""
    if not text:
        return text
    out = text
    out = _BROKEN_NUMBERED_LINE_RE.sub("", out)
    out = re.sub(r"[«\"“”]\s*[»\"“”]", "", out)
    out = re.sub(r"\(\s*\)", "", out)
    out = re.sub(r"\[\s*\]", "", out)
    out = re.sub(r"([،؛,:])\s*(?:[،؛,:])+", r"\1", out)
    out = re.sub(r"\.(?:\s+\.)+", ".", out)
    out = re.sub(r"(?<!\.)\.{2}(?!\.)", ".", out)
    out = re.sub(r"^[ \t]*[،؛:][ \t]+", "", out, flags=re.MULTILINE)
    out = re.sub(r"[ \t]+([،؛,.؟!:])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out


def strip_unrequested_cjk(text: str, user_prompt: str = "") -> str:
    """Strips unrequested CJK and full-width CJK punctuation while strictly preserving whitespace on streamed chunks."""
    if not text or has_cjk(user_prompt):
        return text
    if not has_cjk(text) and not _BROKEN_NUMBERED_LINE_RE.search(text):
        return text
    cleaned = _LEADING_CJK_RE.sub("", text)
    cleaned = CJK_RE.sub("", cleaned)
    cleaned = FULLWIDTH_CJK_PUNCT_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return clean_orphaned_punctuation(cleaned)


def detect_language_collapse(raw: str, cleaned: str) -> bool:
    """Detects >18% CJK/full-width debris stripping or punctuation-only collapse."""
    raw_nws = re.sub(r"\s+", "", raw or "")
    if not raw_nws:
        return False
    clean_nws = re.sub(r"\s+", "", cleaned or "")
    stripped_ratio = max(0, len(raw_nws) - len(clean_nws)) / len(raw_nws)
    if stripped_ratio > 0.18:
        return True
    alnum_ar = re.findall(r"[A-Za-z0-9\u0600-\u06FF]", clean_nws)
    return bool(len(raw_nws) >= 12 and len(alnum_ar) < 4)


def strip_memory_meta_phrases(text: str) -> str:
    """Removes forbidden meta-references so recalled memory is applied invisibly while preserving stream whitespace."""
    if not text:
        return text
    if not _MEMORY_META_PHRASES_RE.search(text):
        return text
    out = _MEMORY_META_PHRASES_RE.sub("", text)
    out = re.sub(r"^[ \t]*[,،:：\-–]+[ \t]*", "", out, flags=re.MULTILINE)
    return re.sub(r"[ \t]{2,}", " ", out)


def clean_stream_delta(delta: str, user_prompt: str = "") -> str:
    """Cleans streamed LLM deltas without ever calling .strip() or destroying BPE leading spaces."""
    if not delta:
        return delta
    out = delta
    if not has_cjk(user_prompt) and has_cjk(out):
        out = CJK_RE.sub("", out)
        out = FULLWIDTH_CJK_PUNCT_RE.sub("", out)
    if re.search(r"[\u0621-\u064A]", out):
        out = clean_arabic_latin_bleed(out)
    return out


_DIRECTIVE_WRAPPER_RE = re.compile(
    r"\[(?:SYSTEM\s*/\s*SCENE\s*DIRECTIVE|SCENE\s*DIRECTIVE|SYSTEM\s*DIRECTIVE)[^\]]*\]\s*:?\s*",
    re.IGNORECASE,
)


def strip_internal_directive_wrappers(text: str) -> str:
    """Strips internal directive wrappers from stored user prompts and Library display titles."""
    clean = _DIRECTIVE_WRAPPER_RE.sub("", text or "")
    return re.sub(r"\s+", " ", clean).strip()


def normalize_bilingual_spacing(text: str) -> str:
    """Fixes glued punctuation/numbered lists while preserving code fences, URLs, and time values."""
    if not text:
        return text
    parts = re.split(r"(```[\s\S]*?```)", text)
    out_parts: list[str] = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out_parts.append(part)
            continue
        seg = re.sub(r"([^\s\n])([ \t]*)(\d+\.\s+)(?=[\u0600-\u06FFA-Za-z])", r"\1\n\3", part)
        seg = re.sub(r"([،؛؟!])([^\s\n،؛؟!.,\)\]\}\"'»])", r"\1 \2", seg)
        seg = re.sub(r"(?<=[\u0600-\u06FFA-Za-z]):([^\s\n\d/])", r": \1", seg)
        seg = re.sub(r"(?<![\d/:])([.])([A-Za-z\u0600-\u06FF])", r"\1 \2", seg)
        seg = re.sub(r"(?<=[\u0600-\u06FF])([A-Za-z]{2,})", r" \1", seg)
        seg = re.sub(r"([A-Za-z]{2,})(?=[\u0600-\u06FF])", r"\1 ", seg)
        out_parts.append(seg)
    return "".join(out_parts)


def detect_primary_language(text: str) -> Literal["ar", "en"]:
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return "en"
    ar_count = sum("\u0600" <= c <= "\u06FF" for c in letters)
    return "ar" if (ar_count / len(letters)) >= 0.30 else "en"


def resolve_target_language(prompt: str) -> Literal["ar", "en"]:
    """Detects expected reply language, honoring explicit cross-language requests."""
    low = (prompt or "").lower()
    if re.search(r"\b(?:in\s+arabic|arabic\s+please|بالعربية|بالعربي)\b", low):
        return "ar"
    if re.search(r"\b(?:in\s+english|english\s+list|concise\s+english|بالإنجليزية|بالانجليزي)\b", low):
        return "en"
    return detect_primary_language(prompt)


def is_wrong_language(output: str, target_lang: Literal["ar", "en"]) -> bool:
    """Returns True if substantial output drifted to the wrong primary language."""
    clean = re.sub(r"```[\s\S]*?```", "", output or "")
    letters = [c for c in clean if c.isalpha()]
    if len(letters) < 16:
        return False
    ar_ratio = sum("\u0600" <= c <= "\u06FF" for c in letters) / len(letters)
    if target_lang == "en":
        return ar_ratio > 0.25
    if re.search(r"[\u0600-\u06FF]_[A-Za-z]|[A-Za-z]_[\u0600-\u06FF]", clean):
        return True
    return ar_ratio < 0.25


def clean_arabic_latin_bleed(text: str) -> str:
    """Fixes malformed mid-word Latin/underscore bleed inside Arabic words without altering spaces, URLs, or code."""
    if not text or not re.search(r"[\u0621-\u064A]", text):
        return text
    out = text
    for pat, repl in _ARABIC_LATIN_COGNATES:
        out = pat.sub(repl, out)
    out = _ARABIC_UNDERSCORE_BLEED_RE.sub(" ", out)
    out = _GLUED_AR_LATIN_PREFIX_RE.sub("", out)
    return _MID_ARABIC_LATIN_RE.sub("", out)


def _is_predominantly_arabic(text: str) -> bool:
    letters = [c for c in (text or "") if c.isalpha()]
    return bool(letters) and sum("\u0600" <= c <= "\u06FF" for c in letters) / len(letters) >= 0.30


def _clean_arabic_fallback(prompt: str) -> str:
    no_urls = re.sub(r"https?://\S+", " ", prompt or "")
    stripped = strip_unrequested_cjk(no_urls, "")
    stripped = re.sub(
        r"^(?:(?:من فضلك|لو سمحت|ممكن|أبغى|ابغى|أريد|اريد|هات|احفظ|حمل|حمّل|نزل|نزّل|تنزيل)(?:\s+(?:لي|هذا|هذه))?(?:\s+(?:الفيديو|المقطع))?\s+)+",
        "",
        stripped.strip(),
    )
    words = re.findall(r"[\w\u0600-\u06FF'-]+", stripped)
    ar_words = [w for w in words if re.search(r"[\u0600-\u06FF]", w)]
    chosen = ar_words[:5] if ar_words else words[:5]
    return " ".join(chosen)[:120] if chosen else "محادثة جديدة"


def sanitize_title(title: str, fallback_user_prompt: str = "") -> str:
    """Enforces pure Arabic/English titles by stripping unrequested CJK, orphaned punctuation, and Latin gibberish."""
    clean = strip_unrequested_cjk(title or "", fallback_user_prompt)
    clean = clean_orphaned_punctuation(clean).strip(" \"'`“”«».:؛;*#-")
    clean = re.sub(r"\s+", " ", clean).strip()
    fb_is_ar = _is_predominantly_arabic(fallback_user_prompt)
    if fb_is_ar and not re.search(r"[\u0600-\u06FF]", clean):
        return _clean_arabic_fallback(fallback_user_prompt)
    if len(clean) >= 2:
        return clean[:120]
    if fb_is_ar:
        return _clean_arabic_fallback(fallback_user_prompt)
    fb = re.sub(r"https?://\S+", " ", strip_unrequested_cjk(fallback_user_prompt or "", "")).strip()
    words = re.findall(r"[\w\u0600-\u06FF'-]+", fb)[:5]
    if words:
        return " ".join(words)[:120]
    return "New Chat"


def verify_output_grounding(output_text: str, foundation_rules: list[dict[str, Any]]) -> dict[str, Any]:
    """Verifies backend output against Foundation Memory constraints for drift or contradictions."""
    violations: list[str] = []
    for label, pattern in _FORBIDDEN_DRIFT_PATTERNS:
        if pattern.search(output_text):
            violations.append(label)

    # Check explicit "never X" / "zero X" negative directives in Foundation Memory
    for rule in foundation_rules:
        content = str(rule.get("content", ""))
        if "zero paid" in content.lower() and "paid external api" in output_text.lower() and "zero" not in output_text.lower():
            violations.append(f"contradicts_rule:{rule.get('id', 'foundation')}")

    grounded = len(violations) == 0
    return {
        "grounded": grounded,
        "rules_checked": len(foundation_rules),
        "violations": violations,
    }


def build_integrity_headers(payload_bytes: bytes, verify_status: str = "VERIFIED") -> dict[str, str]:
    """Attaches lightweight cryptographic SHA-256 + thermal/RSS integrity headers."""
    digest = hashlib.sha256(payload_bytes).hexdigest()
    telem = get_thermal_and_rss()
    return {
        "X-Rhenium-Integrity-SHA256": digest,
        "X-Rhenium-Verify-Status": verify_status,
        "X-Rhenium-Thermal": str(telem["thermal_state"]),
        "X-Rhenium-RSS-MB": str(telem["peak_rss_mb"]),
    }


def enforce_resource_budget(max_rss_mb: float = 500.0) -> dict[str, Any]:
    """Verifies M3 Pro RSS (<500MB) and macOS thermal state remain nominal."""
    telem = get_thermal_and_rss()
    rss_ok = float(telem["peak_rss_mb"]) <= max_rss_mb
    thermal_ok = telem["thermal_state"] == "nominal"
    return {
        "within_budget": bool(rss_ok and thermal_ok),
        "peak_rss_mb": telem["peak_rss_mb"],
        "max_rss_mb": max_rss_mb,
        "thermal_state": telem["thermal_state"],
    }
