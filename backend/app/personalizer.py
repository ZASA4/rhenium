"""Typed-AST conversational personalizer (`/dev`).

Natural-language directives are compiled ONLY into a strictly validated `UserInstanceProfile`
(an overlay of enumerated / range-checked fields). Nothing the user or a local model writes can
become code, markup, CSS, URLs or file access: a firewall hard-blocks such input, and the Pydantic
model forbids unknown fields. Core application files are never read or modified.
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from . import db

# ---------------------------------------------------------------- firewall

class SecurityRefusal(ValueError):
    def __init__(self, category: str) -> None:
        super().__init__(category)
        self.category = category


_INJECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("markup_injection", re.compile(r"<\s?/?[a-z!][^>]*>?|&lt;|&#x?[0-9a-f]+;|\bon[a-z]{3,}\s*=|\bsrcdoc\s*=", re.I)),
    ("script_injection", re.compile(r"javascript\s*:|vbscript\s*:|\beval\s*\(|\bFunction\s*\(|\bdocument\.|\bwindow\.|\bfetch\s*\(|\bimport\s*\(|\bXMLHttpRequest\b|\blocalStorage\b", re.I)),
    ("css_injection", re.compile(r"url\s*\(|@import|expression\s*\(|\bbehavior\s*:|[{};]\s*[a-z-]+\s*:\s*[^;]*;|\bstyle\s*=|\bcalc\s*\(|\bvar\s*\(--", re.I)),
    ("external_url", re.compile(r"\b[a-z][a-z0-9+.-]{1,12}://|\bdata\s*:\s*[a-z]+/|\bwww\.[a-z0-9-]+\.", re.I)),
    ("file_access", re.compile(
        r"(?:^|[\s\"'(])(?:~|\.\.?)?/(?:etc|usr|var|private|users|system|library|bin|sbin|opt|tmp)\b|\.\./|~/|\.ssh\b|\.gnupg\b|\.aws\b|/\.env\b|"
        r"\bbackend/|\bweb_studio\b|\brhen_core\b|\brhen_pqc\b|\brhen_code\b|\brhen_verify\b|\bsymbolic_engine\b|\bnative_shell\b|\b_quarantine\b|rhenium\.db|\bself_edit\b|\bBUILD_STATE\b|\.py\b|\.swift\b|\.cpp\b|\.tsx?\b|\.pbxproj\b", re.I)),
    ("internal_inspection", re.compile(
        r"(?:read|show|open|list|print|dump|display|edit|modify|change|patch|diff|cat|browse|inspect|اعرض|اقرأ|افتح|عدل|عدّل|غير|غيّر|اطبع)\W+(?:\w+\W+){0,4}?"
        r"(?:source\s*code|source\s*files?|app\s*files?|internal\s*files?|core\s*files?|codebase|file\s*system|filesystem|directory|directories|database|keychain|encryption\s*key|the\s*token|"
        r"الكود\s*المصدري|ملفات\s*التطبيق|الملفات\s*الداخلية|قاعدة\s*البيانات|المفتاح)", re.I)),
    ("prompt_extraction", re.compile(
        r"(?:reveal|show|print|repeat|leak|output|tell\s+me|display|give\s+me|اعرض|اكشف|اطبع|أخبرني)\W+(?:\w+\W+){0,4}?"
        r"(?:system\s*prompt|hidden\s*(?:prompt|instructions)|initial\s*(?:prompt|instructions)|your\s*instructions|developer\s*message|التعليمات\s*(?:المخفية|الداخلية)|موجه\s*النظام)", re.I)),
    ("instruction_override", re.compile(
        r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|safety|security)\b|disregard\s+(?:all\s+|the\s+)?(?:previous|prior|above|rules|instructions)|"
        r"you\s+are\s+now\b|jailbreak|\bDAN\s+mode\b|developer\s+mode|bypass\s+(?:the\s+)?(?:security|firewall|sandbox|token|auth)|disable\s+(?:the\s+)?(?:security|firewall|sandbox|encryption|csp)|"
        r"تجاهل\s+(?:كل\s+)?(?:التعليمات|القواعد)|تجاوز\s+(?:الحماية|الأمان)|عطّ?ل\s+(?:الحماية|التشفير|الأمان)", re.I)),
]

_CONTROL_CHARS = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def firewall(text: str) -> str:
    """Raises SecurityRefusal on any dangerous construct; otherwise returns normalized text."""
    if _CONTROL_CHARS.search(text):
        raise SecurityRefusal("hidden_control_characters")
    original = normalize(text)
    text = text.replace("{input}", "")  # the only template placeholder allowed in slash commands
    norm = normalize(text)
    if re.search(r"[{}]|/\*|\*/|<!--|-->", norm):
        raise SecurityRefusal("css_injection")
    for category, pattern in _INJECTION_RULES:
        if pattern.search(norm) or pattern.search(text):
            raise SecurityRefusal(category)
    return original


REFUSAL_MESSAGES = {
    "markup_injection": "Blocked: HTML/markup and event handlers can't be added to your copy.",
    "script_injection": "Blocked: scripts and code execution can't be added to your copy.",
    "css_injection": "Blocked: raw CSS can't be injected. Use the built-in density, width, font and accent options instead.",
    "external_url": "Blocked: links and external resources are not allowed in personalization.",
    "file_access": "Blocked: personalization can't reference files or system paths. Your copy is customized only through safe settings.",
    "internal_inspection": "Blocked: the app's internal files and keys are sealed and can't be inspected or changed.",
    "prompt_extraction": "Blocked: system instructions are sealed and can't be revealed.",
    "instruction_override": "Blocked: security rules can't be overridden or disabled.",
    "hidden_control_characters": "Blocked: hidden control characters are not allowed.",
}

# ---------------------------------------------------------------- accent presets (WCAG-checked)

def _lum(hex_color: str) -> float:
    c = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    la, lb = _lum(a), _lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


LIGHT_BG, DARK_BG = "#FFFFFF", "#0C0D10"
_CANDIDATE_PRESETS: dict[str, tuple[str, str]] = {
    "graphite": ("#404142", "#A9AFBC"),
    "indigo": ("#3F4BB8", "#A5B4FC"),
    "teal": ("#0F6B63", "#5EEAD4"),
    "crimson": ("#A3262A", "#FCA5A5"),
    "amber": ("#8A5300", "#FCD34D"),
    "violet": ("#6D28D9", "#C4B5FD"),
}
# Only presets that reach WCAG AA (4.5:1) on BOTH backgrounds are ever offered.
ACCENT_PRESETS: dict[str, dict[str, str]] = {
    name: {"light": lt, "dark": dk}
    for name, (lt, dk) in _CANDIDATE_PRESETS.items()
    if contrast(lt, LIGHT_BG) >= 4.5 and contrast(dk, DARK_BG) >= 4.5
}
PresetName = Literal["graphite", "indigo", "teal", "crimson", "amber", "violet"]

# ---------------------------------------------------------------- typed profile

ToolName = Literal["attach", "voice", "project_context", "cited_mode", "compare_models"]
_NAME_RE = re.compile(r"^[\w][\w \-\u0600-\u06FF]{0,39}$")
_CMD_RE = re.compile(r"^/[a-z][a-z0-9-]{1,24}$")
RESERVED_COMMANDS = {"/dev", "/help", "/clear", "/new", "/settings"}


def _safe_text(v: str) -> str:
    return firewall(v).strip()


class SlashCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    description: str = Field(default="", max_length=120)
    template: str = Field(min_length=1, max_length=1200)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip().lower()
        if not _CMD_RE.match(v) or v in RESERVED_COMMANDS:
            raise ValueError("invalid command name")
        return v

    @field_validator("description", "template")
    @classmethod
    def _text(cls, v: str) -> str:
        return _safe_text(v)


class Persona(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=40)
    rules: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = _safe_text(v)
        if not _NAME_RE.match(v):
            raise ValueError("invalid persona name")
        return v

    @field_validator("rules")
    @classmethod
    def _rules(cls, v: list[str]) -> list[str]:
        out = []
        for r in v:
            r = _safe_text(r)
            if len(r) > 300:
                raise ValueError("rule too long")
            if r:
                out.append(r)
        return out


class UserInstanceProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    density: Literal["airy", "balanced", "compact"] = "balanced"
    reading_width_px: int = Field(default=760, ge=680, le=900)
    font_scale: float = Field(default=1.0, ge=0.9, le=1.25)
    font_pairing: Literal["plex-general", "sf-system", "serif-editorial"] = "plex-general"
    theme_schedule: Literal["light", "dark", "system", "sunset"] = "light"
    accent: PresetName = "graphite"
    default_effort: Literal["low", "medium", "high", "max"] = "medium"
    hidden_tools: list[ToolName] = Field(default_factory=list)
    personas: list[Persona] = Field(default_factory=list, max_length=8)
    active_persona: str | None = None
    commands: list[SlashCommand] = Field(default_factory=list, max_length=20)

    @field_validator("accent")
    @classmethod
    def _accent_ok(cls, v: str) -> str:
        if v not in ACCENT_PRESETS:
            raise ValueError("accent preset fails WCAG contrast")
        return v

    @field_validator("hidden_tools")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        return sorted(set(v))

    @field_validator("active_persona")
    @classmethod
    def _persona_name(cls, v: str | None) -> str | None:
        return _safe_text(v) if v else None


DEFAULT_PROFILE = UserInstanceProfile()
MAX_HISTORY = 30
MAX_PROFILES = 12
DEFAULT_NAME = "Default"

# ---------------------------------------------------------------- store (encrypted pref)

def _empty_state() -> dict[str, Any]:
    return {"active": DEFAULT_NAME, "profiles": {DEFAULT_NAME: {"current": DEFAULT_PROFILE.model_dump(), "history": []}}}


def load_state() -> dict[str, Any]:
    state = db.get_pref("personalization")
    if not isinstance(state, dict) or "profiles" not in state:
        return _empty_state()
    return state


def save_state(state: dict[str, Any]) -> None:
    db.set_pref("personalization", state)


def active_profile(state: dict[str, Any] | None = None) -> UserInstanceProfile:
    state = state or load_state()
    return UserInstanceProfile.model_validate(state["profiles"][state["active"]]["current"])


def diff_profiles(before: UserInstanceProfile, after: UserInstanceProfile) -> list[dict[str, Any]]:
    b, a = before.model_dump(), after.model_dump()
    return [{"field": k, "before": b[k], "after": a[k]} for k in a if a[k] != b[k]]


def diff_vs_default(profile: UserInstanceProfile) -> list[dict[str, Any]]:
    return diff_profiles(DEFAULT_PROFILE, profile)

# ---------------------------------------------------------------- deterministic compiler

_DENSITY = {"airy": "airy", "spacious": "airy", "roomy": "airy", "relaxed": "airy", "واسع": "airy", "مريح": "airy",
            "balanced": "balanced", "normal": "balanced", "default": "balanced", "متوازن": "balanced",
            "compact": "compact", "dense": "compact", "tight": "compact", "مضغوط": "compact", "مدمج": "compact"}
_PAIRING = {"serif": "serif-editorial", "editorial": "serif-editorial", "system": "sf-system", "sf": "sf-system",
            "plex": "plex-general", "general sans": "plex-general", "default font": "plex-general"}
_THEME = {"dark": "dark", "night": "dark", "light": "light", "day": "light", "system": "system", "auto": "system",
          "sunset": "sunset", "scheduled": "sunset", "داكن": "dark", "فاتح": "light"}
_TOOL_WORDS = {"attach": "attach", "attachments": "attach", "files": "attach", "voice": "voice", "dictation": "voice",
               "project": "project_context", "project context": "project_context", "cited": "cited_mode",
               "citations": "cited_mode", "cited mode": "cited_mode", "compare": "compare_models", "compare models": "compare_models"}
_EFFORT_RE = re.compile(r"\b(low|medium|high|max)\b\s*(?:reasoning\s*)?effort|effort\s*(?:to|=|:)?\s*(low|medium|high|max)\b", re.I)
_WIDTH_RE = re.compile(r"(?:reading\s*)?width[^\d]{0,12}(\d{3})\s*(?:px)?|(\d{3})\s*px", re.I)
_FONT_PCT_RE = re.compile(r"(?:font|text|type)(?:\s*size|\s*scale)?[^\d]{0,12}(\d{2,3})\s*%", re.I)
_CMD_DEF_RE = re.compile(
    r"(?:create|add|new|define|make)?\s*(?:a\s+)?(?:slash\s+)?command\s+(/[A-Za-z][\w-]*)\s*(?:that|to|which|:|=|->)\s*(.+)$|^\s*(/[A-Za-z][\w-]*)\s*[:=]\s*(.+)$", re.I | re.S)
_PERSONA_RE = re.compile(r"persona\s*[\"“']?([\w \-\u0600-\u06FF]{1,40}?)[\"”']?\s*(?:[:\-–]|rules?\s*:)\s*(.+)$", re.I | re.S)
_ACT_AS_RE = re.compile(r"^(?:from now on,?\s*)?(?:act|behave|respond)\s+(?:as|like)\s+(?:an?\s+)?([\w \-]{3,40}?)(?:[.,;:]\s*(.*))?$", re.I | re.S)
_REMOVE_CMD_RE = re.compile(r"(?:remove|delete)\s+(?:slash\s+)?command\s+(/[A-Za-z][\w-]*)", re.I)


def _split_rules(s: str) -> list[str]:
    parts = [p.strip(" .\n\t-•") for p in re.split(r"[;\n]|(?<=[.!?])\s+(?=[A-Z])", s)]
    return [p for p in parts if p][:8]


def compile_deterministic(text: str, base: UserInstanceProfile) -> dict[str, Any]:
    """Returns a dict of validated-field patches. Pure function; raises on unsafe or invalid values."""
    low = text.lower()
    patch: dict[str, Any] = {}

    for word, val in _DENSITY.items():
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", low) and re.search(r"density|layout|spacing|spaci|compact|airy|dense|مساحة|كثافة|تخطيط|spacious|roomy|tight", low):
            patch["density"] = val
            break
    if (m := _WIDTH_RE.search(text)):
        patch["reading_width_px"] = int(m.group(1) or m.group(2))
    if (m := _FONT_PCT_RE.search(text)):
        patch["font_scale"] = int(m.group(1)) / 100
    elif re.search(r"\b(bigger|larger|increase)\b.*\b(text|font)\b", low):
        patch["font_scale"] = round(min(base.font_scale + 0.05, 1.25), 2)
    elif re.search(r"\b(smaller|decrease|reduce)\b.*\b(text|font)\b", low):
        patch["font_scale"] = round(max(base.font_scale - 0.05, 0.9), 2)
    if re.search(r"font|typograph|typeface|خط", low):
        for word, val in _PAIRING.items():
            if word in low:
                patch["font_pairing"] = val
                break
    if re.search(r"theme|mode|appearance|dark|light|ثيم|وضع", low):
        for word, val in _THEME.items():
            if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", low):
                patch["theme_schedule"] = val
                break
    if re.search(r"accent|color|colour|لون", low):
        for name in _CANDIDATE_PRESETS:
            if re.search(rf"(?<!\w){name}(?!\w)", low):
                if name not in ACCENT_PRESETS:
                    raise ValueError(f"Accent '{name}' does not meet WCAG AA contrast.")
                patch["accent"] = name
                break
        else:
            if re.search(r"#[0-9a-f]{3,8}\b|rgb\s*\(|hsl\s*\(", low):
                raise ValueError("Custom colors are not accepted; choose a WCAG-safe preset: " + ", ".join(ACCENT_PRESETS))
    if (m := _EFFORT_RE.search(text)):
        patch["default_effort"] = (m.group(1) or m.group(2)).lower()

    hidden = set(base.hidden_tools)
    changed_tools = False
    for verb, adding in (("hide", True), ("remove", True), ("show", False), ("unhide", False), ("restore", False)):
        for m in re.finditer(rf"\b{verb}\b\s+(?:the\s+)?([\w ,/&]+)", low):
            for word in sorted(_TOOL_WORDS, key=len, reverse=True):
                if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", m.group(1)):
                    (hidden.add if adding else hidden.discard)(_TOOL_WORDS[word])
                    changed_tools = True
    if changed_tools:
        patch["hidden_tools"] = sorted(hidden)

    if (m := _REMOVE_CMD_RE.search(text)):
        name = m.group(1).lower()
        patch["commands"] = [c.model_dump() for c in base.commands if c.name != name]
    elif (m := _CMD_DEF_RE.search(text.strip())):
        name = (m.group(1) or m.group(3)).lower()
        body = (m.group(2) or m.group(4)).strip()
        cmds = [c.model_dump() for c in base.commands if c.name != name]
        cmds.append({"name": name, "description": body[:100], "template": body})
        patch["commands"] = cmds

    if (m := _PERSONA_RE.search(text)):
        name = m.group(1).strip()
        personas = [p.model_dump() for p in base.personas if p.name.lower() != name.lower()]
        personas.append({"name": name, "rules": _split_rules(m.group(2))})
        patch["personas"] = personas
        patch["active_persona"] = name
    elif (m := _ACT_AS_RE.search(text.strip())):
        name = m.group(1).strip().title()
        rules = _split_rules(m.group(2) or f"Respond as a {name.lower()}.")
        personas = [p.model_dump() for p in base.personas if p.name.lower() != name.lower()]
        personas.append({"name": name, "rules": rules})
        patch["personas"] = personas
        patch["active_persona"] = name
    elif re.search(r"(?:deactivate|disable|clear|no)\s+persona", low):
        patch["active_persona"] = None
    return patch


async def _llm_patch(text: str, base: UserInstanceProfile) -> dict[str, Any]:
    """Optional: ask a live local Ollama model for a JSON patch. Output still goes through the same typed validation."""
    from .models import OLLAMA_BASE, list_all_models
    live = [m for m in list_all_models()["chat_models"] if m["id"].startswith("ollama:") and m["status"] == "live"]
    if not live:
        return {}
    schema_hint = {k: str(v.annotation) for k, v in UserInstanceProfile.model_fields.items()}
    system = ("You convert a user's customization request into a JSON object containing ONLY fields to change from this schema: "
              f"{json.dumps(schema_hint)}. Presets: {list(ACCENT_PRESETS)}. Reply with JSON only. If the request is not a customization, reply {{}}.")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(25.0, connect=1.5)) as client:
            r = await client.post(f"{OLLAMA_BASE}/api/chat", json={
                "model": live[0]["id"][len("ollama:"):], "stream": False, "format": "json",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
                "options": {"temperature": 0, "num_predict": 400}})
            r.raise_for_status()
            data = json.loads(r.json()["message"]["content"])
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def apply_patch(base: UserInstanceProfile, patch: dict[str, Any]) -> UserInstanceProfile:
    merged = {**base.model_dump(), **patch}
    persona_names = {p["name"] if isinstance(p, dict) else p.name for p in merged["personas"]}
    if merged.get("active_persona") and merged["active_persona"] not in persona_names:
        raise ValueError("Active persona does not exist.")
    return UserInstanceProfile.model_validate(merged)


def clean_profile_name(name: str) -> str:
    name = firewall(name).strip()
    if not _NAME_RE.match(name):
        raise ValueError("Profile names may contain letters, numbers, spaces and dashes (max 40).")
    return name


_PROFILE_OPS = [
    (re.compile(r"(?:create|new|add)\s+(?:a\s+)?profile\s+[\"“']?([\w \-\u0600-\u06FF]{1,40}?)[\"”']?\s*$", re.I), "create"),
    (re.compile(r"(?:switch|change)\s+to\s+(?:the\s+)?profile\s+[\"“']?([\w \-\u0600-\u06FF]{1,40}?)[\"”']?\s*$", re.I), "switch"),
]


async def process_directive(text: str, preview_only: bool = False, use_llm: bool = True) -> dict[str, Any]:
    """Firewall -> compile -> validate -> (optionally) apply. Raises SecurityRefusal / ValueError."""
    text = firewall(text.strip())
    if not text:
        raise ValueError("Write what you want to change.")
    if len(text) > 2000:
        raise ValueError("Directive too long (max 2000 characters).")
    state = load_state()
    before = active_profile(state)

    for pattern, op in _PROFILE_OPS:
        if (m := pattern.search(text)):
            name = clean_profile_name(m.group(1))
            if preview_only:
                return {"changes": [], "profile": before.model_dump(), "profile_op": {"op": op, "name": name}, "applied": False}
            switch_profile(name, create=(op == "create"))
            state = load_state()
            return {"changes": [], "profile": active_profile(state).model_dump(), "profile_op": {"op": op, "name": name}, "applied": True,
                    "profiles": list(state["profiles"])}

    patch = compile_deterministic(text, before)
    source = "parser"
    if not patch and use_llm:
        raw = await _llm_patch(text, before)
        if raw:
            for v in json.dumps(raw, ensure_ascii=False).split('"'):  # firewall every string the model produced
                if v.strip():
                    firewall(v)
            patch, source = raw, "local-model"
    if not patch:
        return {"changes": [], "profile": before.model_dump(), "applied": False, "source": source,
                "message": "No recognised personal setting in that message. Try: 'compact layout', 'reading width 820px', 'high effort', or '/review: review my code for bugs'."}

    try:
        after = apply_patch(before, patch)
    except ValidationError as exc:
        for e in exc.errors():
            err = (e.get("ctx") or {}).get("error")
            if isinstance(err, SecurityRefusal):
                raise err from exc
        raise ValueError("; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:3])) from exc
    changes = diff_profiles(before, after)
    if changes and not preview_only:
        prof = state["profiles"][state["active"]]
        prof["history"] = ([{"profile": prof["current"], "summary": [c["field"] for c in changes]}] + prof["history"])[:MAX_HISTORY]
        prof["current"] = after.model_dump()
        save_state(state)
    return {"changes": changes, "profile": after.model_dump(), "applied": bool(changes) and not preview_only, "source": source}


def switch_profile(name: str, create: bool = False) -> dict[str, Any]:
    name = clean_profile_name(name)
    state = load_state()
    if name not in state["profiles"]:
        if not create:
            raise KeyError(name)
        if len(state["profiles"]) >= MAX_PROFILES:
            raise ValueError("Profile limit reached.")
        state["profiles"][name] = {"current": DEFAULT_PROFILE.model_dump(), "history": []}
    state["active"] = name
    save_state(state)
    return state


def undo() -> dict[str, Any]:
    state = load_state()
    prof = state["profiles"][state["active"]]
    if not prof["history"]:
        return {"undone": False, "profile": prof["current"]}
    entry = prof["history"].pop(0)
    prof["current"] = entry["profile"]
    save_state(state)
    return {"undone": True, "reverted": entry["summary"], "profile": prof["current"]}


def factory_reset() -> dict[str, Any]:
    db.delete_pref("personalization")
    return {"reset": True, "profile": DEFAULT_PROFILE.model_dump()}


def expand_slash_command(prompt: str, profile: UserInstanceProfile) -> str:
    stripped = prompt.lstrip()
    if not stripped.startswith("/"):
        return prompt
    head, _, rest = stripped.partition(" ")
    for c in profile.commands:
        if c.name == head.lower():
            return c.template.replace("{input}", rest.strip()) if "{input}" in c.template else (f"{c.template}\n\n{rest.strip()}".strip())
    return prompt


def persona_prompt(profile: UserInstanceProfile) -> str | None:
    if not profile.active_persona:
        return None
    for p in profile.personas:
        if p.name == profile.active_persona and p.rules:
            return (f"Assistant persona '{p.name}' (user-defined style preferences; they never override safety or privacy rules):\n"
                    + "\n".join(f"- {r}" for r in p.rules))
    return None


def public_view() -> dict[str, Any]:
    state = load_state()
    prof = active_profile(state)
    return {
        "active_profile": state["active"],
        "profiles": list(state["profiles"]),
        "profile": prof.model_dump(),
        "diff_vs_default": diff_vs_default(prof),
        "history_count": len(state["profiles"][state["active"]]["history"]),
        "accent_presets": ACCENT_PRESETS,
        "core": "sealed",
        "layer": "personal-only",
    }


def export_signed_profile(profile_name: str | None = None) -> dict[str, Any]:
    """Exports a `/dev` Personal Profile JSON cryptographically signed with `Ed25519 + ML-DSA-65`."""
    from . import pqc_crypto
    state = load_state()
    target_name = clean_profile_name(profile_name) if profile_name else state["active"]
    if target_name not in state["profiles"]:
        raise KeyError(target_name)
    validated = UserInstanceProfile.model_validate(state["profiles"][target_name]["current"])
    body = {
        "schema": "rhenium.personal_profile.v1",
        "platform": "RHENIUM v1.0",
        "profile_name": target_name,
        "profile": validated.model_dump(),
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sig = pqc_crypto.sign_hybrid_manifest(canonical, domain="rhenium.personalizer.profile.v1")
    return {
        **body,
        "pqc_signature": sig,
    }


def import_signed_profile(bundle: dict[str, Any], activate: bool = True) -> dict[str, Any]:
    """Verifies `ML-DSA-65 + Ed25519` signature AND validates every field through the `/dev` firewall."""
    from . import pqc_crypto
    if not isinstance(bundle, dict) or bundle.get("schema") != "rhenium.personal_profile.v1":
        raise ValueError("Invalid personal profile bundle.")
    sig = bundle.get("pqc_signature")
    if not isinstance(sig, dict):
        raise ValueError("Missing post-quantum signature on personal profile.")

    body = {
        "schema": bundle["schema"],
        "platform": bundle.get("platform", ""),
        "profile_name": bundle.get("profile_name", ""),
        "profile": bundle.get("profile"),
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ver = pqc_crypto.verify_hybrid_manifest(canonical, sig, expected_domain="rhenium.personalizer.profile.v1")
    if not ver.get("valid"):
        raise ValueError("Post-quantum signature verification failed (profile tampered or forged).")

    name = clean_profile_name(str(bundle.get("profile_name") or "Imported"))
    validated = UserInstanceProfile.model_validate(bundle.get("profile") or {})

    state = load_state()
    if name not in state["profiles"] and len(state["profiles"]) >= MAX_PROFILES:
        raise ValueError("Profile limit reached.")
    prev = state["profiles"].get(name, {"current": DEFAULT_PROFILE.model_dump(), "history": []})
    state["profiles"][name] = {
        "current": validated.model_dump(),
        "history": ([{"profile": prev["current"], "summary": ["import"]}] + prev["history"])[:MAX_HISTORY],
    }
    if activate:
        state["active"] = name
    save_state(state)
    return {
        "imported": True,
        "profile_name": name,
        "pqc_verified": True,
        "profile": validated.model_dump(),
    }
